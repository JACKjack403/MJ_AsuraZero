"""大果出牌专用。先比较全部合法舍牌，再把有限的推演次数分给不同路线。"""

from dataclasses import replace
from functools import lru_cache, partial
from time import perf_counter

import soul
import strategy as ai
import tiles
from daguo_shape import flexibility, structure
from daguo_wait import AttackSearch
from efficiency import _combine, _suit


@lru_cache(maxsize=8192)
def _suit_outs(suit, rest, need, depth):
    # 同一花色补一张时，其余三门的拆法不变。缓存的是进张种类，不含牌河和库存。
    result = []
    for j, n in enumerate(suit):
        after = suit[:j] + (n+1,) + suit[j+1:]
        if any(2*(need-m) - min(need-m, b-p) - p < depth
               for m, b, p in _combine(_suit(after), rest)):
            result.append(j)
    return tuple(result)


@lru_cache(maxsize=8192)
def _kinds(base, need, depth):
    if not depth or 4 in base:
        return soul._outs(base, need, depth)
    suits = (base[:9], base[9:18], base[18:27], base[27:])
    a, b, c, d = map(_suit, suits)
    ab, cd = _combine(a, b), _combine(c, d)
    rest = (_combine(b, cd), _combine(a, cd), _combine(ab, d), _combine(ab, c))
    kinds = {9*k+j for k in range(4) for j in _suit_outs(suits[k], rest[k], need, depth)}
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


def _shortlist(battle, options):
    pool = [d for d in options if d.copies]
    if len(pool) <= soul.MAX_OPTIONS:
        return options
    table, stock = battle.table, battle.stock
    fastest = max(pool, key=lambda d: d.copies)
    picked = [pool[0]]
    if fastest != picked[0]:
        picked.append(fastest)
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
    def __init__(self, *args, started, **kwargs):
        super().__init__(*args, **kwargs)
        # 只收紧大果内部可选推演的时间，短考沿用更早的原截止时间。
        self.deadline = min(self.deadline, started + .125)
        self.started = started
        self.direct = {}
        self.refine = None

    def effective(self, state):
        return tuple(i for i in _kinds(state.base, self.need, state.depth) if state.stock[i])

    def progress(self, child):
        count = sum(child.stock[i] for i in self.effective(child))
        shape = .12 * ai._shape(child.base) + .45 * flexibility(child.base, child.stock)
        shape += .65 * structure(child.base, child.stock, self.need)
        return count, shape

    def improvements(self, state, effective):
        if self.model.turns <= state.depth:
            return {}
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
        return better

    def path(self, root, q, improved):
        # 分层抽样。复用已搜索的进张和计分，沿同一条路径统计进听宽度和最终好形。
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
        wait = self.wait(state)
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
            self.refine = self.deadline - now > max(.035, 2.5 * (now - self.started))
        if not self.refine:
            return self.direct[root]
        return super().project(root, min(samples, 12 if root.depth >= 3 else 16), True)


def select_discard(hand, options, *args, deep, started, deadline, battle, modules):
    """只从大果分支进入。保留共用的合法性检查、整层提交及超时处理。"""
    if deep and 1 <= battle.depth <= 4 and options[0].copies:
        if deadline - perf_counter() > .025:
            options = _shortlist(battle, options)
        else:
            deep = False
    search = partial(DiscardSearch, model=battle.waits, started=started)
    return soul.select_discard(hand, options, *args, deep=deep, started=started,
                               deadline=deadline, battle=battle,
                               modules=replace(modules, search=search))
