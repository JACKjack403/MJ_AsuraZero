"""大果出牌专用。先比较全部合法舍牌，再把有限的推演次数分给不同路线。"""

from dataclasses import replace
from functools import lru_cache, partial
import os
from time import perf_counter

import rust_search
import rust_tiles
import soul
import strategy as ai
import tiles
from daguo_shape import flexibility, progress_features, structure
from daguo_table import END_WALL
from daguo_wait import AttackSearch
from efficiency import _combine, _suit
from soul_score import red_tiles


# 仅影响大果舍牌搜索，进程启动后固定。未构建、旧版或自检不通过时整组沿用原路径。
def _fast_enabled():
    return (os.getenv("ASURA_DAGUO_FAST", "1") == "1" and rust_tiles.backend is not None
            and rust_tiles.backend.supports_cuts)


FAST = _fast_enabled()
_ALL_KINDS = (1,) * 34


# 舍牌搜索的两轮与可选的七对切换共用这一段时间，外层倒计时还可提前截断。
SEARCH_SECONDS = .125
# 为整层提交、最后排序和返回动作留余量，不能把 125 毫秒都用在扩展节点上。
FINISH_SECONDS = .010


def _search_limit(started, deadline):
    return min(deadline, started + SEARCH_SECONDS - FINISH_SECONDS)


def _combine_forecasts(direct, refined):
    """两轮各自完整走完才合并。首轮的直接进张仍是可选路线，不能被几条换搭样本盖掉。"""
    count = direct.paths + refined.paths
    weight = refined.paths / count

    def mix(a, b):
        return a + weight * (b - a)

    return replace(refined, paths=count,
                   ready3=mix(direct.ready3, refined.ready3),
                   tsumo5=mix(direct.tsumo5, refined.tsumo5),
                   gain5=mix(direct.gain5, refined.gain5),
                   ron5=mix(direct.ron5, refined.ron5),
                   quality=mix(direct.quality, refined.quality))


@lru_cache(maxsize=8192)
def _suit_outs(suit, rest, need, depth):
    # 同一花色补一张时，其余三门的拆法不变。缓存的是进张种类，不含牌河和库存。
    result = []
    for j, n in enumerate(suit):
        # 普通形中，新孤张既不能组成面子也不能搭对。特殊形在 _kinds 另行合并。
        if not n and (len(suit) == 7 or not any(suit[max(0, j-2):j+3])):
            continue
        after = suit[:j] + (n+1,) + suit[j+1:]
        if any(2*(need-m) - min(need-m, b-p) - p < depth
               for m, b, p in _combine(_suit(after), rest)):
            result.append(j)
    return tuple(result)


def _split(base):
    """每门牌与其余三门的拆法配对，摸一张和切一张都只需重算发生变化的那一门。"""
    suits = (base[:9], base[9:18], base[18:27], base[27:])
    a, b, c, d = map(_suit, suits)
    ab, cd = _combine(a, b), _combine(c, d)
    rest = (_combine(b, cd), _combine(a, cd), _combine(ab, d), _combine(ab, c))
    return zip(suits, rest)


@lru_cache(maxsize=8192)
def _suit_cuts(suit, rest, need, depth):
    result = []
    for j, n in enumerate(suit):
        if n:
            groups = _combine(_suit(tiles._remove(suit, j)), rest)
            if min(2*(need-m) - min(need-m, b-p) - p for m, b, p in groups) == depth:
                result.append(j)
    return tuple(result)


@lru_cache(maxsize=8192)
def _cuts(full, need, depth):
    """只缓存向听合格的牌种。摸切限制、余枚、振听和计分仍逐分支判断。"""
    if FAST:
        result = rust_tiles.backend.cuts(full, need, depth)
        if result is not None:
            return result
    return _original_cuts(full, need, depth)


def _original_cuts(full, need, depth):
    special = False
    if need == 4:
        zeros = full.count(0)
        pairs = 34 - zeros - full.count(1)
        # 切牌不能推进七对、国士。能到指定向听的特殊形及四枚相同的牌仍逐张核实。
        special = (6 - pairs + max(0, zeros-27) <= depth
                   or sum(not full[i] for i in tiles._ORPHANS) <= depth + 1)
    if special or 4 in full:
        return tuple(i for i, n in enumerate(full)
                     if n and ai.distance(tiles._remove(full, i), need) == depth)
    return tuple(9*k+j for k, (suit, rest) in enumerate(_split(full))
                 for j in _suit_cuts(suit, rest, need, depth))


@lru_cache(maxsize=8192)
def _kinds(base, need, depth):
    # 不用实际库存过滤，已见尽的和牌张仍要判断振听。四枚在手沿用原来的假听检查。
    if FAST and 4 not in base:
        result = rust_tiles.backend.outs(base, need, depth, _ALL_KINDS)
        if result is not None:
            return result
    return _original_kinds(base, need, depth)


def _original_kinds(base, need, depth):
    # 听牌也按花色复用拆解。用全部和牌种类判振听，不能提前过滤已见尽的和牌张。
    if 4 in base:
        return soul._outs(base, need, depth)
    kinds = {9*k+j for k, (suit, rest) in enumerate(_split(base))
             for j in _suit_outs(suit, rest, need, depth)}
    if need == 4:
        zeros = base.count(0)
        pairs = 34 - zeros - base.count(1)
        if 6 - pairs + max(0, zeros-27) == depth:
            kinds.update(i for i, n in enumerate(base) if n == 1 or (not n and zeros > 27))
        missing = [i for i in tiles._ORPHANS if not base[i]]
        pair = any(base[i] > 1 for i in tiles._ORPHANS)
        if len(missing) - pair == depth:
            kinds.update(missing if pair else tiles._ORPHANS)
    # 四枚在手时原算法还会核实是否需要第五枚，不能用普通拆法代替。
    if depth == 1 and 3 in base:
        kinds = {i for i in kinds if base[i] != 3 or ai.distance(ai._add(base, i), need) == 0}
    return tuple(sorted(kinds))


def _ordinary(base):
    groups = _combine(_combine(_suit(base[:9]), _suit(base[9:18])),
                      _combine(_suit(base[18:27]), _suit(base[27:])))
    return min(2*(4-m) - min(4-m, b-p) - p for m, b, p in groups)


def keep_triplet(battle, rows):
    """七对领先时，比较同向听单张切法能否保住暗刻和下一摸的普通形机会。"""
    best, top = rows[0]
    depth = battle.depth
    counts = battle.counts
    cut = battle.ids[best.index]
    if (depth not in (1, 2) or best.shanten != depth or counts[cut] != 3
            or battle.need != 4 or battle.table.melds or battle.locked
            or battle.pace >= 10 or battle.turns < 5 or not battle.payers
            or battle.flow.declared or not best.forecast or not best.copies
            or 4 in counts or sum(n >= 2 for n in counts) != 6 - depth):
        return None
    # 只有拆刻会让普通形落后七对至少两步，才考虑让出即时进张。
    if (_ordinary(counts) != depth + 1
            or _ordinary(tiles._remove(counts, cut)) < depth + 2):
        return None
    margin = .16 if cut in battle.table.honors else .12
    for i, (other, choice) in enumerate(rows[1:], 1):
        tile = battle.ids[other.index]
        lost = best.copies - other.copies
        if (counts[tile] != 1 or other.shanten != depth or not other.forecast
                or tile in battle.table.dora or choice.tile.startswith("0")
                or lost > 3 or 3 * other.copies < 2 * best.copies
                or choice.net < (1 - margin) * top.net or choice.gain < .75 * top.gain):
            continue
        if depth == 1:
            a, b = best.forecast.entry, other.forecast.entry
            if not a or not b or b.dead > a.dead or b.furiten > a.furiten:
                continue
        base = tiles._remove(counts, tile)
        if _ordinary(base) != depth + 1:
            continue
        # 只算能让普通形追平的独立摸牌。与七对进张重合的不再计入。
        extra = sum(battle.stock[9*k+j] for k, (suit, rest) in enumerate(_split(base))
                    for j in _suit_outs(suit, rest, 4, depth + 1)
                    if 9*k+j not in other.outs)
        if extra >= 3 * max(1, lost):
            return i
    return None


def _pair_routes(battle, base, outs):
    """只对四、五对的门清手初筛。重叠进张沿用实数，不叠加成两份。"""
    pairs = [i for i, n in enumerate(base) if n >= 2]
    stock = battle.stock
    singles = [i for i, n in enumerate(base) if n == 1 and stock[i]]
    missing = 7 - len(pairs)
    ordinary = _ordinary(base)
    normal = 0.
    if ordinary <= battle.depth + 1:
        linked = sum(i < 27 and i % 9 < 8 and base[i+1] >= 2 for i in pairs)
        normal = (.32 * linked + .18 * structure(base, stock, 4)) / (1 + max(0, ordinary-battle.depth))
    if len(pairs) < 4 or len(singles) < missing or missing - 1 > battle.depth + 1:
        return 0., normal
    premium = sum(base[i] >= 2 for i in battle.table.dora)
    live = sum(stock[i] for i in singles)
    good = sum(i not in battle.past and (i >= 27 or i % 9 in (0, 8)) for i in singles)
    seven = (.12 * live + .28 * min(2, good) + .35 * min(2, premium))
    if missing - 1 > battle.depth:
        seven *= .4
    # 同巡既有配对进张也有普通形进张，保留两种方向的转换余地。
    if ordinary == battle.depth and any(i not in singles for i in outs):
        normal += .35
    return seven, normal


# 名额有限时保留不同发展方向，避免几个相似的普通牌形挤掉对子路线的比较机会。
def _shortlist(battle, options):
    if FAST:
        native = rust_search.shortlist(battle, options, soul.MAX_OPTIONS)
        if native is not None:
            return native
    pool = [d for d in options if d.copies]
    paired = (battle.need == 4 and not battle.table.melds and battle.depth <= 3
              and sum(n >= 2 for n in battle.counts) in (4, 5))
    if paired:
        ranked = []
        for d in pool:
            base = tiles._remove(battle.counts, battle.ids[d.index])
            seven, normal = _pair_routes(battle, base, d.outs)
            score = (max(seven, normal) + .4 * min(seven, normal)) * (1 - battle.flow.late)
            ranked.append((replace(d, score=d.score + score), seven, normal))
        ranked.sort(key=lambda row: row[0].score, reverse=True)
        pool = [row[0] for row in ranked]
        options = pool + [d for d in options if not d.copies]
    if len(pool) <= soul.MAX_OPTIONS:
        return options
    table, stock = battle.table, battle.stock
    fastest = max(pool, key=lambda d: d.copies)
    picked = [pool[0]]
    if fastest != picked[0]:
        picked.append(fastest)
    if paired:
        for column in (1, 2):
            row = max(ranked, key=lambda r: r[column] + r[0].copies / fastest.copies)
            if row[column] and row[0].copies >= .65 * fastest.copies and row[0] not in picked:
                picked.append(row[0])
        return (picked + [d for d in pool if d not in picked])[:soul.MAX_OPTIONS]
    candidates = []
    for d in pool:
        if d.copies < .65 * fastest.copies:
            continue
        cut = battle.ids[d.index]
        base = tiles._remove(battle.counts, cut)
        shape = structure(base, stock, battle.need)
        bonus = sum(base[i] for i in table.dora) - battle.hand[d.index].startswith("0")
        pairs = sum(n >= 2 for n in base)
        seven = 0.
        if battle.need == 4 and pairs >= 4:
            singles = [stock[i] for i, n in enumerate(base) if n == 1 and stock[i]]
            if len(singles) >= 7 - pairs:
                seven = pairs + min(2., sum(singles)/6)
        # 同向听里给两面复合形、打点与活对子各一次入选机会，重复候选不占名额。
        _, routes = soul.routes(base, table, battle.depth)
        candidates.append((d, shape, bonus + routes, seven))
    for column in (1, 3, 2):
        best = max(candidates, key=lambda row: row[column] + 2 * row[0].copies / fastest.copies)
        if best[column] and best[0] not in picked:
            picked.append(best[0])
    picked += [d for d in pool if d not in picked]
    return picked[:soul.MAX_OPTIONS]


class DiscardSearch(AttackSearch):
    cuts = staticmethod(_cuts)
    defer_children = FAST

    def __init__(self, *args, started, **kwargs):
        super().__init__(*args, **kwargs)
        # 只收紧大果内部可选推演的时间，短考沿用更早的原截止时间。
        self.deadline = _search_limit(started, self.deadline)
        self.started = started
        self.direct = {}
        self.refine = None
        self.progress_cache = {}
        self.entry_cache = {}
        self.upgrade_cache = {}
        self.exact = False

    def winning(self, base):
        return _kinds(base, self.need, 0)

    def effective(self, state):
        return tuple(i for i in _kinds(state.base, self.need, state.depth) if state.stock[i])

    def direct_waits(self, root, effective):
        # 仅在本次搜牌内复用。root 包含送牌后的库存、舍牌史和赤牌。
        if root not in self.entry_cache:
            self.entry_cache[root] = super().direct_waits(root, effective)
        return self.entry_cache[root]

    def followups(self, child, choices, count, samples=3):
        # 一向听换搭先按三个区间比较。分差小且有余量才逐种复核。
        if self.exact or len(choices) <= samples:
            return ((i, child.stock[i] / count) for i in choices)
        return super().followups(child, choices, count, samples)

    def progress(self, child):
        if FAST:
            return self.progress_for(child.base, child.stock, child.depth)
        # 同一手里不同出牌顺序会到达相同牌形。这里不含振听、宝牌和计分结果。
        key = child.base, child.stock, child.depth
        if key in self.progress_cache:
            return self.progress_cache[key]
        count = sum(child.stock[i] for i in self.effective(child))
        shape = .12 * ai._shape(child.base, self.table.honors) + .45 * flexibility(child.base, child.stock)
        shape += .65 * structure(child.base, child.stock, self.need)
        self.progress_cache[key] = count, shape
        return count, shape

    def progress_for(self, base, stock, depth):
        key = base, stock, depth
        cached = self.progress_cache.get(key)
        if cached is None:
            result = rust_search.progress(base, stock, self.need, depth, self.table.honors)
            if result is None:
                count = sum(stock[i] for i in _kinds(base, self.need, depth) if stock[i])
                links, flex, blocks = progress_features(base, stock, self.need, self.table.honors)
            else:
                count, links, flex, blocks = result
            cached = count, .12 * links + .45 * flex + .65 * blocks
            self.progress_cache[key] = cached
        return cached

    def improvements(self, state, effective):
        if self.model.turns <= state.depth:
            return {}
        # 复核只改变换搭后的进张枚举，不改变第一摸可选的换搭。
        if state in self.upgrade_cache:
            return self.upgrade_cache[state]
        if FAST:
            result = rust_search.improvements(self, state, effective, rust_search._DAGUO)
            if result is not None:
                self.upgrade_cache[state] = result
                return result
        width, shape = self.progress(state)
        better = {}
        for i, n in enumerate(state.stock):
            if not n or i in effective:
                continue
            start, stop = (max(i-2, i//9*9), min(i+3, i//9*9+9)) if i < 27 else (i, i+1)
            if not any(state.base[start:stop]):
                continue
            child = self.next_state(state, i, state.depth)
            if child:
                count, quality = self.progress(child)
                if count > width or (count == width and quality > shape + 1.):
                    better[i] = child
        self.upgrade_cache[state] = better
        return better

    def path(self, root, q, improved):
        # 分层抽样。复用已搜索的进张和计分，沿同一条路径统计进听宽度和最终好形。
        if FAST:
            native = rust_search.path(self, root, q, improved, rust_search._DAGUO)
            if native is not None:
                sizes, state = native
                if state is None:
                    return 0, 0, 0, 0, 0
                return self._outcome(root, state, sizes)
        state, sizes = root, []
        while state.depth:
            self.check()
            choices = self.effective(state)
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
            q = x / state.stock[i]
            if state is root and i in improved:
                state = improved[i]
            else:
                state = self.next_state(state, i, state.depth - 1)
            if state is None:
                return 0, 0, 0, 0, 0
        return self._outcome(root, state, sizes)

    def _outcome(self, root, state, sizes):
        wait = self.wait(state)
        if not wait.live:
            return 0., 0., 0., 0., 0.
        ready, win, gain, quality, ron = wait.outcome(sizes, sum(root.stock))
        if self.model.turns >= len(sizes):
            silent = self.wait(state, False)
            yaku = sum(w[1] for w in silent.details if w[3]) / max(1, wait.live)
            shape = (6 * wait.wide(state.base, self.need) + 3 * yaku
                     - 4 * (not wait.ron) - 3 * (wait.live <= 2))
            quality += (shape + min(24, sizes[-1]) * .18) * (1 - self.model.flow.late)
        return ready, win, gain, quality, ron

    def project(self, root, samples, upgrade):
        if not upgrade:
            # 一向听仍逐张遍历。更远的手先做完整的小样本比较。
            result = super().project(root, min(samples, 6 if root.depth >= 3 else 8), False)
            self.direct[root] = result
            return result
        if self.refine is None:
            now = perf_counter()
            self.refine = self.deadline - now > max(.035, 2 * (now - self.started))
        if not self.refine:
            return self.direct[root]
        refined = super().project(root, min(samples, 12 if root.depth >= 3 else 16), True)
        # 一向听两次都已完整枚举直接进听，不能重复加权。
        return refined if root.depth == 1 else _combine_forecasts(self.direct[root], refined)


def _next_width(search, d, root):
    """逐种摸一张再切一张。分别统计连续推进的组合数和同向听改良的平均增量。"""
    if FAST:
        native = rust_search.next_width(search, d, root)
        if native is not None:
            return native
    progress = extra = 0
    for draw, copies in enumerate(root.stock):
        if not copies:
            continue
        search.check()
        advances = draw in d.outs
        depth = d.shanten - advances
        # 没有进张时可以摸切，原有进张不会减少。
        best = 0 if advances else d.copies
        full = ai._add(root.base, draw)
        for cut in _cuts(full, search.need, depth):
            if cut == draw:
                continue
            outs = _kinds(tiles._remove(full, cut), search.need, depth)
            width = sum(root.stock[i] for i in outs) - (draw in outs)
            best = max(best, width)
        if advances:
            progress += copies * best
        else:
            extra += copies * (best - d.copies)
    return progress, progress / d.copies + extra / sum(root.stock)


def _compare_width(search, battle, selected, layer, values):
    """两、三向听只复核原本相差不到一张进张分的牌。不可为远期改良丢掉大量即期进张。"""
    first = values.index(max(values))
    unit = 9 if battle.depth == 2 else 3
    best = selected[first][0]

    def bonus(d):
        return battle.table.dora.count(battle.ids[d.index]) + battle.hand[d.index].startswith("0")

    # 这层只校正速度。没有增加当前进张时，不单凭下一步理论宽度改切宝牌。
    close = [i for i, (d, _) in enumerate(selected)
             if i != first and values[first] - values[i] < unit and d.copies >= best.copies - 2
             and (d.copies > best.copies or bonus(d) <= bonus(best))]
    if not close or battle.turns < 2:
        return layer
    count, width = _next_width(search, *selected[first])
    checked = list(layer)
    for i in close:
        d, _ = layer[i]
        pairs, expected = _next_width(search, *selected[i])
        if d.copies < best.copies and pairs <= count:
            continue
        extra = min(1., max(0., expected - width)) * (1 - battle.flow.late)
        checked[i] = (replace(d, score=d.score + extra), False)
    search.check()
    return checked


def _review(search, battle, selected, layer):
    """只复核分差小的进攻路线。超时由外层丢弃本次复核，回到上一完整层。"""
    if not search.refine or len(layer) < 2 or search.deadline - perf_counter() < .015:
        return layer
    values = [battle._attack(d, False).net for d, _ in layer]
    if battle.depth > 1:
        return _compare_width(search, battle, selected, layer, values)
    best = max(values)
    margin = battle.entry_margin(best)
    first = layer[values.index(best)][0]
    # 只把有实际两摸依据的竞争者纳入同一轮复核。复核失败仍沿用上一完整层。
    close = [i for i, value in enumerate(values)
             if best - value <= margin
             or (best - value <= 2 * margin and battle.faster_entry(first, layer[i][0]))]
    if len(close) < 2 or search.deadline - perf_counter() < .025:
        return layer
    checked = list(layer)
    search.exact = True
    for i in close:
        if layer[i][0].forecast.upgrades:
            d, root = selected[i]
            f = search.project(root, 32, True)
            search.check()
            checked[i] = (soul.projected(d, f), False)
    # 直接进听的张数、好形、有役、振听和平均点数均相同时，让实际听口质量
    # 区分二面与多面等差别。修正最多为半张进张分，不为好形放弃明显的打点。
    top = max(close, key=lambda i: battle._attack(checked[i][0], False).net)
    forecast = checked[top][0].forecast
    for i in close:
        d, _ = checked[i]
        if d.forecast.entry == forecast.entry and d.forecast.quality > forecast.quality:
            extra = min(.5, (d.forecast.quality - forecast.quality) / 2) * (1 - battle.flow.late)
            checked[i] = (replace(d, score=d.score + extra), False)
    search.check()
    return checked


def _switch(battle, best, started, until, modules):
    # 仅早巡五对且七对进张极窄时，额外考察一种拆对后的普通二向听。
    # 只使用已确认的候选牌位。时间不够、未算完、收益不明确都保留原选择。
    if (battle.need != 4 or battle.table.melds or battle.pace > 6 or battle.locked
            or best.copies > 5 or battle.counts.count(2) != 5
            or 3 in battle.counts or 4 in battle.counts or until - perf_counter() < .045):
        return best
    stock = battle.stock
    best_base = tiles._remove(battle.counts, battle.ids[best.index])
    old = best.forecast
    if best.copies and (not old or not old.entry or old.entry.wide):
        return best
    if _ordinary(best_base) <= 1:
        return best
    choices = []
    for i, j in battle.positions.items():
        if (battle.counts[i] != 2 or battle.distances[i] != 2 or i in battle.table.dora
                or battle.hand[j].startswith("0")):
            continue
        base = tiles._remove(battle.counts, i)
        if _ordinary(base) != 2:
            continue
        outs = tuple(k for k in _kinds(base, 4, 2) if stock[k])
        width = sum(stock[k] for k in outs)
        if width >= 24:
            choices.append((width + structure(base, stock, 4), j, width, base, outs))
    if not choices or until - perf_counter() < .035:
        return best
    _, j, width, base, outs = max(choices)
    reds = red_tiles(battle.hand[:j] + battle.hand[j+1:])
    root = soul.State(base, battle.left, stock, battle.past | {battle.ids[j]}, reds, 2)
    scores = battle.position.scores
    search = DiscardSearch(battle.table, 4, until, not scores or scores[-1] >= 1000,
                           score=modules.score, model=battle.waits, started=started)
    try:
        f = search.project(root, 8, False)
        search.check()
    except TimeoutError:
        return best
    income = f.gain5 + .68 * battle.payers * f.ron5
    prior = old.gain5 + .68 * battle.payers * old.ron5 if old else 0.
    ready = old.ready3 if old else 0.
    # 速度或打点至少有一项明显胜出，另一项不允许大幅落后。
    quicker = f.ready3 >= ready + .04 and income >= max(60., prior * .9)
    richer = income >= prior * 1.35 + 60 and f.ready3 >= max(.06, .85 * ready)
    if not (quicker or richer):
        return best
    return battle.choose([(ai.Decision(j, 2, outs, width, False, width, forecast=f), False)])


# 深算与路线切换共享截止时刻。后者是窄条件下的额外比较，不能为它重新开一轮搜索。
def select_discard(hand, options, *args, deep, started, deadline, battle, modules):
    """只从大果分支进入。保留共用的合法性检查、整层提交及超时处理。"""
    until = _search_limit(started, deadline - modules.reserve_seconds)
    if battle.depth and battle.flow.wall <= END_WALL:
        battle.endgame_options = options
    if deep and 1 <= battle.depth <= 4 and options[0].copies:
        if until - perf_counter() > .025:
            options = _shortlist(battle, options)
        else:
            deep = False
    search = partial(DiscardSearch, model=battle.waits, started=started)
    best = soul.select_discard(hand, options, *args, deep=deep, started=started,
                               deadline=deadline, battle=battle,
                               modules=replace(modules, search=search), review=_review)
    if deep and battle.depth == 1:
        return _switch(battle, best, started, until, modules)
    return best
