"""第四档的牌效搜索。只使用手牌和可见信息，不模拟对手出牌。"""

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import log2
from time import perf_counter
from typing import Protocol

import rust_search
import soul_opponents
import strategy as ai
import tiles
from fast_shape import _two_sided
from soul_defense import Battle
from soul_score import Table, payment, red_tiles

BUDGET = 0.24
MAX_OPTIONS = 4


@dataclass(frozen=True)
class State:
    base: tuple
    live: tuple  # 含已经送出的牌，可供荣和
    stock: tuple  # 估计可摸张数
    past: frozenset
    reds: frozenset
    depth: int

    def draw_cut(self, draw, cut, depth):
        full = ai._add(self.base, draw)
        base = tiles._remove(full, cut)
        return State(
            base,
            tiles._remove(self.live, draw),
            tiles._remove(self.stock, draw),
            self.past | {cut},
            self.reds if base[cut] else self.reds - {cut},
            depth,
        )


@dataclass(frozen=True)
class Entry:
    """一向听直接进听的物理张数。各属性可重叠，有役按不立直能荣和判断。"""
    total: int
    wide: int
    yaku: int
    furiten: int
    dead: int
    thin: int
    ron: float
    tsumo: float
    # 第一摸进听后按当时选定的切牌累计。自摸扣掉送牌，荣和只看真的可荣和张。
    draw_pairs: int = 0
    ron_pairs: int = 0
    draw_points: int = 0

    @property
    def bonus(self):
        return (self.wide + .5 * self.yaku - self.furiten - 2 * self.dead
                - .5 * self.thin) / max(1, self.total)


@dataclass(frozen=True)
class Forecast:
    routes: tuple
    ready3: float
    tsumo5: float
    gain5: float
    quality: float
    upgrades: tuple
    paths: int
    waits: tuple = ()
    ron5: float = 0.0
    closed: bool = True
    entry: Entry | None = None
    upgrade_gain: float = 0.

    def summary(self):
        return {
            "routes": self.routes,
            "ready3": round(self.ready3, 4),
            "tsumo5": round(self.tsumo5, 4),
            "gain5": round(self.gain5),
            "ron5": round(self.ron5),
            "quality": round(self.quality, 2),
            "upgrades": self.upgrades,
            "paths": self.paths,
            "waits": self.waits,
            "entry": asdict(self.entry) if self.entry else None,
            "upgrade_gain": round(self.upgrade_gain),
        }


@lru_cache(maxsize=16384)
def _outs(base, need, depth):
    # 在不同模拟分支之间复用牌形，剩余枚数由各自分支过滤。
    return ai._outs(base, need, depth, tuple(4 - n for n in base))


def _effective(state, need):
    return tuple(i for i in _outs(state.base, need, state.depth) if state.stock[i])


def routes(base, table, depth):
    """评估平行路线。普通形/七对/国士用向听，其他路线用必须换掉的牌数作筛选。"""
    native = rust_search.routes(base, table, depth)
    if native is not None:
        return native
    shown = [tiles._IDS[x] for _, group in table.melds for x in group]
    plans = []
    for i in table.honors:
        if base[i] >= 2 or shown.count(i) >= 3:
            plans.append(("役牌", 0.6 if base[i] == 2 else 1.0))
            break
    if not shown:
        pairs = sum(n >= 2 for n in base)
        seven = 6 - pairs + max(0, base.count(0) - 27)
        kokushi = (
            13
            - sum(base[i] > 0 for i in tiles._ORPHANS)
            - any(base[i] >= 2 for i in tiles._ORPHANS)
        )
        if seven <= depth + 1:
            plans.append(("七对子", 1.1 / (1 + max(0, seven - depth))))
        if kokushi <= depth + 1:
            plans.append(("国士无双", 1.8 / (1 + max(0, kokushi - depth))))
    if not any(i in tiles._ORPHANS for i in shown):
        outside = sum(base[i] for i in tiles._ORPHANS)
        if outside <= min(2, depth):
            plans.append(("断幺九", 0.7 / (outside + 1)))
    if all(kind != "chi" for kind, _ in table.melds):
        triplets = sum(n >= 3 for n in base)
        missing = 4 - len(table.melds) - triplets
        toitoi = 2 * missing - min(missing + 1, base.count(2))
        if toitoi <= depth + 1:
            plans.append(("对对和", 1.0 / (1 + max(0, toitoi - depth))))
    for suit in range(3):
        if any(i < 27 and i // 9 != suit for i in shown):
            continue
        other = sum(base[:27]) - sum(base[9 * suit : 9 * suit + 9])
        if other <= min(3, depth):
            pure = not any(base[27:]) and not any(i >= 27 for i in shown)
            plans.append(
                ("清一色" if pure else "混一色", (2.2 if pure else 1.3) / (1 + other))
            )
            break
    return tuple(name for name, _ in plans) or ("普通形",), sum(v for _, v in plans)


# 从后向前更新各阶段概率，防止同一张摸牌先推进向听、又在这一巡被当成和牌张。
def distribution(sizes, total, turns=5):
    """逐巡推进。sizes 是这条路径各次有效摸牌的张数，末项为自摸张数。"""
    result = rust_search.distribution(sizes, total, turns)
    if result is not None:
        return result
    p = [1.0] + [0.0] * len(sizes)
    ready = 0.0
    for turn in range(turns):
        # 未命中时沿用当前牌形，已摸的无效牌从总量扣除。
        for j in range(min(turn, len(sizes) - 1), -1, -1):
            chance = min(1, sizes[j] / (total - turn)) if total > turn else 0
            mass = p[j] * chance
            p[j] -= mass
            p[j + 1] += mass
        if turn == 2:
            ready = p[-2] + p[-1]
    return ready, p[-1]


@dataclass(frozen=True)
class Wait:
    live: int
    drawable: int
    average: float
    quality: float
    details: tuple

    @property
    def ron(self):
        return sum(w[1] * w[3] for w in self.details)

    def wide(self, base, need):
        wins = {tiles._IDS[w[0]] for w in self.details if w[3] or (w[2] and w[4])}
        return self.live >= 4 and (len(wins) >= 3 or _two_sided(base, need, wins))

    def outcome(self, sizes, total):
        ready, win = distribution([*sizes, self.drawable], total)
        # 只估一名对手近似随机舍牌时的荣和收入，送出的牌仍有荣和机会。
        per_tile = win / self.drawable if self.drawable else distribution([*sizes, 1], total)[1]
        return ready, win, win * self.average, self.quality, self.ron * per_tile


class Search:
    def __init__(self, table, need, deadline, riichi, *, score=payment):
        self.table = table
        self.need = need
        self.deadline = deadline
        self.riichi = riichi
        self.score = score
        self._native_score = rust_search.scorer(table, need) if score is payment else None
        self.cache = {}
        self.waits = {}

    def check(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError

    def winning(self, base):
        return _outs(base, self.need, 0)

    def effective(self, state):
        return _effective(state, self.need)

    def wait(self, state, offer=True):
        key = state, offer
        if key not in self.waits:
            self.waits[key] = self._wait(state, offer)
        return self.waits[key]

    def _wait(self, state, offer):
        native = rust_search.wait(self, state, offer)
        if native is not None:
            return native
        outs = self.winning(state.base)
        furiten = not state.past.isdisjoint(outs)
        declare = offer and self.riichi and self.table.closed and not furiten
        live = draw = tsumo = ron = ron_count = 0
        details = []
        for i in outs:
            if not state.live[i]:
                continue
            self.check()
            args = state.base, i, state.reds, self.table
            r = self.score(*args, False, declare)
            t = self.score(*args, True, declare)
            if not furiten and r.points:
                ron_count += state.live[i]
                ron += state.live[i] * r.points
            if t.points:
                draw += state.stock[i]
                tsumo += state.stock[i] * t.points
            if r.points and not furiten:
                live += state.live[i]
            elif t.points:
                live += state.stock[i]
            details.append(
                (
                    ai.NAMES[i],
                    state.live[i],
                    state.stock[i],
                    0 if furiten else r.points,
                    t.points,
                    r.han,
                    r.fu,
                    t.han,
                    t.fu,
                    r.yaku,
                    t.yaku,
                )
            )
        # 荣和机会和自摸机会分开。仅用相对分比较听口，不把未知的对手打牌率当概率。
        quality = (draw + ron_count) * 0.5 + (tsumo + ron) / 8000
        return Wait(live, draw, tsumo / max(1, draw), quality, tuple(details))

    def next_state(self, state, draw, depth, offer=True):
        """模拟摸牌后所有满足目标向听的切牌。已听牌时直接按逐张计分结果选择。"""
        key = state, draw, depth, offer
        if key in self.cache:
            return self.cache[key]
        self.check()
        if depth > 0 and type(self) is Search:
            cut = rust_search.child(self, state, draw, depth, rust_search._SOUL)
            if cut is not None:
                best = None if cut == rust_search._NONE else state.draw_cut(draw, cut, depth)
                self.cache[key] = best
                return best
        if depth == 0 and type(self) is Search:
            result = rust_search.ready(self, state, draw, offer)
            if result is not None:
                best = None if result == rust_search._NONE else result
                self.cache[key] = best
                return best
        full = ai._add(state.base, draw)
        best = None
        best_score = -1e9
        for cut, count in enumerate(state.base):
            if not count or cut == draw:
                continue
            after = tiles._remove(full, cut)
            if ai.distance(after, self.need) != depth:
                continue
            child = state.draw_cut(draw, cut, depth)
            if depth == 0:
                w = self.wait(child, offer)
                score = w.quality + .8 * w.wide(child.base, self.need)
            else:
                self.check()
                stock = sum(child.stock[i] for i in _effective(child, self.need))
                score = stock + 0.12 * ai._shape(after)
                score -= 2.7 * self.table.dora.count(cut)
                if cut in state.reds and not after[cut]:
                    score -= 2
            if score > best_score:
                best_score, best = score, child
        self.cache[key] = best
        return best

    def improvements(self, state, effective):
        """检查保持向听的换搭。只接受有效进张确实增加的改良。"""
        if type(self) is Search:
            result = rust_search.improvements(self, state, effective, rust_search._SOUL)
            if result is not None:
                return result
        current = sum(state.stock[i] for i in effective)
        better = {}
        for draw, count in enumerate(state.stock):
            if not count or draw in effective:
                continue
            if draw >= 27:
                if not state.base[draw]:
                    continue
            elif not any(
                state.base[j]
                for j in range(
                    max(draw - 2, draw // 9 * 9), min(draw + 3, draw // 9 * 9 + 9)
                )
            ):
                continue
            child = self.next_state(state, draw, state.depth)
            if (
                child
                and sum(child.stock[i] for i in _effective(child, self.need)) > current
            ):
                better[draw] = child
        return better

    def rebuild(self, battle, past, left, stock):
        """从已合法的舍牌中比较至多两条退一向听路线，所有直接进张都要完成计分。"""
        choices = []
        for tile, index in battle.positions.items():
            self.check()
            if battle.scores[tile] != 1 or battle.cuts[tile].loss >= 120:
                continue
            base = tiles._remove(battle.counts, tile)
            remaining = battle.hand[:index] + battle.hand[index + 1:]
            root = State(base, left, stock, frozenset(past) | {tile}, red_tiles(remaining), 1)
            outs = _effective(root, self.need)
            copies = sum(stock[i] for i in outs)
            if copies >= 12:
                choices.append((ai.Decision(index, 1, outs, copies, False, copies), root))
        results = []
        for d, root in sorted(choices, key=lambda pair: -pair[0].copies)[:2]:
            f = self.project(root, 0, False)
            self.check()
            if f.entry.wide >= 6 and f.entry.furiten * 2 < d.copies:
                results.append((replace(d, forecast=f), False))
        return results

    def silent(self, state, original, battle=None):
        """默听时允许先改良一次。首巡以后的未命中沿用相同的候选集合。"""
        better = []
        won = set(_outs(state.base, self.need, 0))
        for draw, copies in enumerate(state.stock):
            if not copies or draw in won:
                continue
            child = self.next_state(state, draw, 0, offer=False)
            if child:
                w = self.wait(child, False)
                if w.quality > original.quality and w.drawable >= original.drawable:
                    better.append((draw, copies, w, child))
        hits = original.drawable + sum(n for _, n, _, _ in better)
        total = sum(state.stock)
        win = gain = bonus = 0.0
        miss = 1.0
        for turn in range(min(5, total)):
            rate = miss / (total - turn)
            win += rate * original.drawable
            gain += rate * original.drawable * original.average
            for _, n, w, _ in better:
                _, chance = distribution([w.drawable], total - turn - 1, 4 - turn)
                win += rate * n * chance
                gain += rate * n * chance * w.average
                if turn < 4:
                    bonus += rate * n * (w.quality - original.quality) * (4 - turn) / 5
            miss *= max(0, 1 - hits / (total - turn))
        extra = 0.
        if battle and better:
            for draw, n, w, child in better:
                self.check()
                cut = next(i for i, v in enumerate(state.base) if v > child.base[i])
                future = self.wait(child) if self.table.closed and self.riichi else None
                extra += battle.upgrade_value(original, w, future, cut, n, hits)
        return win, gain, bonus, tuple(ai.NAMES[i] for i, *_ in better), extra

    def path(self, root, q, improved):
        """沿有效摸牌的条件分布分层取样。无效摸牌概率在 distribution 中按巡展开。"""
        if type(self) is Search:
            native = rust_search.path(self, root, q, improved, rust_search._SOUL)
            if native is not None:
                sizes, state = native
                if state is None:
                    return 0, 0, 0, 0, 0
                return self.wait(state).outcome(sizes, sum(root.stock))
        state = root
        sizes = []
        while state.depth:
            self.check()
            choices = _effective(state, self.need)
            if state is root:
                choices += tuple(improved)
            count = sum(state.stock[i] for i in choices)
            if not count:
                return 0, 0, 0, 0, 0
            sizes.append(count)
            x = q * count
            for i in choices:
                if x < state.stock[i]:
                    break
                x -= state.stock[i]
            # 将落在本张区间内的余量映射回 [0, 1)，用于下一层的条件分布。
            q = x / state.stock[i]
            if state is root and i in improved:
                state = improved[i]
            else:
                state = self.next_state(state, i, state.depth - 1)
            if state is None:
                return 0, 0, 0, 0, 0
        return self.wait(state).outcome(sizes, sum(root.stock))

    def followups(self, child, choices, count, samples=2):
        """换搭后按剩余枚数分层抽样。直接进听始终全枚举。"""
        for j in range(samples):
            x = (j + .5) * count / samples
            for i in choices:
                x -= child.stock[i]
                if x < 0:
                    yield i, 1 / samples
                    break

    def direct_waits(self, root, effective):
        """每种第一摸只选一次进听切牌，再用这一听口的真实余枚计算后续组合。"""
        direct = sum(root.stock[i] for i in effective)
        wide = yaku = furiten = dead = thin = 0
        draw_pairs = ron_pairs = draw_points = 0
        ron = tsumo = 0.
        rows = []
        for draw in effective:
            self.check()
            n = root.stock[draw]
            child = self.next_state(root, draw, 0)
            if not child:
                continue
            w = self.wait(child)
            outs = self.winning(child.base)
            wide += n * w.wide(child.base, self.need)
            furiten += n * (not child.past.isdisjoint(outs))
            dead += n * (not w.live)
            thin += n * (0 < w.live <= 2)
            available = income = points = 0
            for r in w.details:
                if r[3]:
                    available += r[1]
                    income += r[1] * r[3]
                points += r[2] * r[4]
            if available:
                silent = self.wait(child, False) if self.table.closed and self.riichi else w
                yaku += n * bool(silent.ron)
            # 第二摸看的是 child 的剩余库存，不能把第一摸重复算作和牌张。
            draw_pairs += n * w.drawable
            ron_pairs += n * available
            draw_points += n * points
            ron += n * income / max(1, available)
            tsumo += n * w.average
            rows.append((n, w))
        stats = Entry(direct, wide, yaku, furiten, dead, thin,
                      ron / max(1, direct), tsumo / max(1, direct),
                      draw_pairs, ron_pairs, draw_points)
        return tuple(rows), stats

    def one_away(self, root, effective, improved):
        """直接进听始终全枚举。额外换搭仅参与自己的概率分支，不能覆盖直接进张。"""
        total = sum(root.stock)
        direct, stats = self.direct_waits(root, effective)
        hits = stats.total + sum(root.stock[i] for i in improved)
        # 复用直接进听的听口时，进听概率仍按本层的全部有效张重算。
        rows = [(n / hits, w.outcome((hits,), total)) for n, w in direct]
        # 各改良张按库存占比进入，后续进张按区间中点抽样。
        for draw, child in improved.items():
            self.check()
            choices = self.effective(child)
            if type(self) is Search or getattr(type(self), "defer_children", False):
                native = rust_search.followups(self, child, choices, total, hits,
                                               root.stock[draw], type(self) is not Search)
                if native is not None:
                    rows.extend(native)
                    continue
            count = sum(child.stock[i] for i in choices)
            for i, weight in self.followups(child, choices, count):
                result = self.next_state(child, i, 0)
                if not result:
                    continue
                outcome = self.wait(result).outcome((hits, count), total)
                rows.append((weight * root.stock[draw] / hits, outcome))
        return rows, stats

    def project(self, root, samples, upgrade):
        effective = self.effective(root)
        improved = self.improvements(root, effective) if upgrade else {}
        entry = None
        if root.depth == 1:
            rows, entry = self.one_away(root, effective, improved)
        else:
            rows = [
                (1 / samples, self.path(root, (j + 0.5) / samples, improved))
                for j in range(samples)
            ]
        values = [sum(weight * row[k] for weight, row in rows) for k in range(5)]
        names, _ = routes(root.base, self.table, root.depth)
        return Forecast(
            names,
            *values[:4],
            tuple(ai.NAMES[i] for i in improved),
            len(rows),
            ron5=values[4],
            closed=self.table.closed,
            entry=entry,
        )


class OpponentModel(Protocol):
    def read(self, rival, position): ...
    def risk(self, tile, rivals, seen, position, red=False): ...


@dataclass(frozen=True)
class Modules:
    """每个实验版本可以单独替换对手模型、攻守、推演或计分。"""

    model: OpponentModel = soul_opponents
    defense: Callable[..., Battle] = Battle
    search: type[Search] = Search
    score: Callable = payment
    reserve_seconds: float = 0.0
    prior: Callable | None = None


def projected(d, f):
    """替换完整的一层预测，基础分不重复计入上轮收益。"""
    value = (9 * f.ready3 + 24 * f.tsumo5 + .36 * f.quality
             + 2.5 * log2(1 + f.gain5 / 100) + (4 * f.entry.bonus if f.entry else 0))
    return replace(d, score=d.score - d.future + value, future=value, forecast=f)


# 搜索比较使用同一手牌和可见信息。给后续判断预留时间，避免最后一个候选耗尽整个操作窗口。
def select_discard(
    hand,
    options,
    left,
    drawable,
    past,
    position,
    shown,
    melds,
    riichi,
    *,
    deep,
    started,
    deadline=None,
    battle=None,
    modules=Modules(),
    review=None,
):
    """按照完整推演层比较进攻候选，有可靠桌面时再与退向听方案比较。"""
    best = options[0]
    depth = best.shanten
    need = (len(hand) - 2) // 3
    if len(melds) != 4 - need or Counter(x for _, g in melds for x in g) != Counter(
        shown
    ):
        # 缺少已确认的副露时不猜测番数，但仍可比较牌形与放铳损失。
        return battle.choose([(d, False) for d in options]) if battle else best
    table = Table.read(position, melds)
    enough = not position or not position.scores or position.scores[-1] >= 1000
    limit = started + BUDGET if deadline is None else deadline
    search = modules.search(table, need, limit - modules.reserve_seconds, enough, score=modules.score)
    ids, counts = tiles._parse(hand)
    roots = []
    for d in options:
        cut = ids[d.index]
        base = tiles._remove(counts, cut)
        red = red_tiles(hand[: d.index] + hand[d.index + 1 :])
        root = State(base, left, drawable, frozenset(past) | {cut}, red, depth)
        _, bonus = routes(base, table, depth)
        roots.append((replace(d, score=d.score + bonus) if depth else d, root))
    roots.sort(
        key=lambda pair: (pair[0].copies > 0, not pair[0].furiten, pair[0].score),
        reverse=True,
    )
    if modules.prior and (not battle or (deep and depth and len(roots) > MAX_OPTIONS)):
        roots = modules.prior(roots, battle)
    primary = [(d, False) for d, _ in roots]
    stressed = battle and battle.stressed

    def score_wait(d, root, declare):
        w = search.wait(root, declare)
        _, win = distribution([w.drawable], sum(drawable))
        f = Forecast(
            routes(root.base, table, 0)[0],
            1,
            win,
            win * w.average,
            w.quality,
            (),
            1,
            w.details,
            closed=table.closed,
        )
        return replace(d, forecast=f, score=w.quality, copies=w.live)

    try:
        if not depth:
            scored = []
            for d, root in roots:
                declare = (
                    enough and table.closed and not d.furiten and riichi is not False
                )
                offered = score_wait(d, root, declare)
                scored.append((offered, declare))
                if battle and declare and not battle.locked:
                    scored.append((score_wait(d, root, False), False))
            primary = scored
            # 一张舍牌可有立直和默听两个分支。只给默听加改良收益，整层算完才替换。
            if deep and not stressed and (not battle or (not battle.locked and battle.turns > 1)):
                upgraded = []
                by_index = {d.index: root for d, root in roots}
                for d, declare in scored:
                    if declare:
                        upgraded.append((d, True))
                        continue
                    root = by_index[d.index]
                    win, gain, bonus, names, extra = search.silent(
                        root, search.wait(root, False), battle
                    )
                    f = replace(d.forecast, tsumo5=win, gain5=gain, upgrades=names,
                                upgrade_gain=extra)
                    upgraded.append(
                        (replace(d, score=d.score + bonus, forecast=f), False)
                    )
                primary = upgraded
                # 仅在早巡、低压且所有听口都差时比较主动改良。锁定立直后不得拆听。
                if (battle and battle.can_rebuild and table.closed
                        and all(d.furiten or d.copies <= 4 for d, _ in scored)):
                    primary = upgraded + search.rebuild(battle, past, left, drawable)
        elif (
            deep and roots[0][0].copies and depth <= 4 and not (stressed and depth >= 3)
        ):
            pool = [(d, r) for d, r in roots if d.copies]
            selected = pool[:MAX_OPTIONS]
            if battle and len(pool) > MAX_OPTIONS:
                # 给低风险进攻留一个搜索位置，避免单纯按进张截断安全选项。
                safest = min(
                    pool, key=lambda pair: battle.cuts[ids[pair[0].index]].loss
                )
                if safest not in selected:
                    selected[-1] = safest
            for samples, upgrade in ((8, False), (32, True)):
                # 四向听改良后至少还要五次进张才自摸，已超过五巡窗口。
                if (stressed or depth == 4) and upgrade:
                    break
                if upgrade and depth >= 2:
                    # 第一轮抽样已较慢时减少第二轮路径，避免把预算耗在未完成的一层上。
                    elapsed = perf_counter() - started
                    if elapsed > BUDGET * 0.45:
                        break
                    if elapsed > BUDGET * 0.16:
                        samples = 16
                layer = []
                for d, root in selected:
                    f = search.project(root, samples, upgrade)
                    search.check()
                    layer.append((projected(d, f), False))
                primary = layer
                if review and upgrade:
                    primary = review(search, battle, selected, primary)
    except TimeoutError:
        # 丢弃半轮，不能因为遍历顺序偏向某个候选。
        pass
    if battle and (depth or primary[0][0].forecast or battle.unscored_waits):
        return battle.choose(primary)
    return max(
        (d for d, _ in primary), key=lambda d: (d.copies > 0, not d.furiten, d.score)
    )
