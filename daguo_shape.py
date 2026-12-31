"""大果未听时的候选初筛。分数以少量进张为单位，实际和牌仍逐张计役计点。"""

from functools import lru_cache

import rust_search
import strategy as ai
import tiles
from efficiency import _suit
from soul_score import red_tiles


@lru_cache(maxsize=8192)
def _links(suit, stock):
    """对每种补张只计一次。可同时补多个搭子的牌按改良能力折算。"""
    runs = links = 0.
    for i in range(7):
        a, b, c = suit[i:i+3]
        if a and b and c:
            runs += 1
            # 四五连形与中膨形可以拆出不同的两面。
            links += .4 * (b >= 2) + .6 * (i > 0 and suit[i-1] > 0)
    for j, n in enumerate(stock):
        if not n:
            continue
        # 补入 j 后可组成的顺子，兼顾两嵌和复合搭子。
        ways = sum(all(suit[k] for k in range(i, i+3) if k != j)
                   for i in range(max(0, j-2), min(j, 6)+1))
        if ways:
            links += n * (.08 + .10 * (ways > 1))
    return runs, links


def flexibility(base, stock):
    return sum(_links(base[i:i+9], stock[i:i+9])[1] for i in (0, 9, 18))


@lru_cache(maxsize=8192)
def _blocks(suit, stock):
    """按实际补张合并重复受入。另按每门合法拆法数分组，避免同一张牌占两组。"""
    ends = set()
    gaps = set()
    compound = 0
    for i in range(1, 7):
        if not (suit[i] and suit[i+1] and stock[i-1] and stock[i+2]):
            continue
        ends.update((i-1, i+2))
        # 四连、中膨、带对两面保留多个拆法，按组合加分，不重复计进张。
        compound += bool(suit[i-1] and suit[i+2]) + .5 * (suit[i] + suit[i+1] >= 3)
    for i in range(1, 8):
        if suit[i-1] and suit[i+1] and stock[i]:
            gaps.add(i)
    live = sum(stock[i] for i in ends)
    blocks = max(m+b for m, b, _ in _suit(suit))
    return blocks, live * .10 + sum(stock[i] for i in gaps - ends) * .04 + .35 * compound


# 搭子是否能继续生长取决于剩余牌。仅按相邻数字计数会把已经没有进张的搭子也算进去。
def structure(base, stock, need):
    groups = [_blocks(base[i:i+9], stock[i:i+9]) for i in (0, 9, 18)]
    pairs = sum(n >= 2 for n in base)
    # 缺雀头和两组活对子分开估。第六搭子的价值在于能替换较差的搭子。
    blocks = sum(n for n, _ in groups) + sum(n >= 2 for n in base[27:])
    heads = sum(n == 2 and stock[i] > 0 for i, n in enumerate(base))
    return _structure_score(sum(v for _, v in groups), need, blocks, pairs, heads)


def _structure_score(weight, need, blocks, pairs, heads):
    return (weight + .35 * min(need+1, blocks)
            + .25 * (blocks > need+1) + .45 * bool(pairs) + .4 * (heads == 2))


@lru_cache(maxsize=8192)
def _suit_features(suit, stock):
    # 每门单独补零到标准 34 项，沿用原有连张和面子算法。字牌与役牌在整手合并时计入。
    links = ai._shape(suit + (0,) * 25, ())
    blocks, weight = _blocks(suit, stock)
    return (links, _links(suit, stock)[1], blocks, weight, any(n >= 2 for n in suit),
            sum(n == 2 and stock[i] > 0 for i, n in enumerate(suit)))


@lru_cache(maxsize=2048)
def _honor_features(honors, stock):
    return (ai._shape((0,) * 27 + honors, ()), sum(n >= 2 for n in honors),
            sum(n == 2 and stock[i] > 0 for i, n in enumerate(honors)))


def progress_features(base, stock, need, honors):
    """只复用相同牌形、相同库存的单门特征。保留万筒索求和顺序及本手自风。"""
    a = _suit_features(base[:9], stock[:9])
    b = _suit_features(base[9:18], stock[9:18])
    c = _suit_features(base[18:27], stock[18:27])
    melds, pairs, heads = _honor_features(base[27:], stock[27:])
    links = a[0] + b[0] + c[0] + melds + 2 * sum(base[i] >= 2 for i in honors)
    flex = sum((a[1], b[1], c[1]))
    value = _structure_score(sum((a[3], b[3], c[3])), need, a[2] + b[2] + c[2] + pairs,
                             a[4] or b[4] or c[4] or pairs, a[5] + b[5] + c[5] + heads)
    return links, flex, value


# 三色同顺和一气通贯的三个顺子起点。
_RUNS = tuple((i, i+9, i+18) for i in range(7)) + tuple((i, i+3, i+6) for i in (0, 9, 18))


class Development:
    def __init__(self, hand, table, stock, depth, position, *, early=0., late=0., value=None):
        self.pricing = value
        self.early, self.late = early, late
        self.table = table
        self.depth = depth
        self.stock = stock
        self.red = red_tiles(hand)
        self.fixed = {min(tiles._IDS[x] for x in group)
                      for kind, group in table.melds if kind == "chi"}
        self.exposed = tuple(x for _, group in table.melds for x in group)
        self.shown = tiles._parse(self.exposed)[1]
        self.fixed_bonus = sum(self.shown[i] for i in table.dora) + len(red_tiles(self.exposed))
        if value is None:
            visible = (*self.exposed, *position.own, *position.indicators,
                       *(x for r in position.rivals for row in (r.river, *r.groups) for x in row))
            self.red_seen = self.red | red_tiles(visible)
        self._model = rust_search.development_model(self)

    def _sequences(self, base, runs, pairs):
        # 接近成型的顺子役才有价值。副露必须已经组成所需顺子，不能拆开重用。
        best = 0.
        if len(self.table.melds) - len(self.fixed) <= 1:
            for group in _RUNS:
                remaining = [i for i in group if i not in self.fixed]
                if len(remaining) + len(self.table.melds) > 4:
                    continue
                missing = [j for i in remaining for j in range(i, i+3) if not base[j]]
                if len(missing) <= min(2, self.depth + 1):
                    chance = 1.
                    for j in missing:
                        chance *= self.stock[j] / 7
                    best = max(best, chance * (2 if self.table.closed else 1))
        if self.table.closed and not self.table.melds:
            # 平和须有非役牌雀头，三组已成顺子或接近成型的两面才值得加权。
            if any(base[i] >= 2 and i not in self.table.honors for i in pairs):
                open_ends = any(base[i] and base[i+1] and self.stock[i-1] and self.stock[i+2]
                                for i in range(27) if 1 <= i % 9 <= 6)
                if open_ends:
                    best += min(1., runs / 3)
            if len(pairs) >= 2:
                double = 0.
                for i in range(27):
                    if i % 9 > 6 or min(base[i:i+3]) < 1:
                        continue
                    missing = [j for j in range(i, i+3) if base[j] < 2]
                    if not missing:
                        double = 1.
                    elif len(missing) == 1:
                        double = max(double, self.stock[missing[0]] / 6)
                best += double
        return best

    def _special(self, base, pairs):
        """估算几条互斥路线的可达性。需要补的对子、刻子、幺九张须有库存。"""
        stock = self.stock
        best = 0.
        if not self.table.melds:
            if len(pairs) >= 4:
                available = [stock[i] for i, n in enumerate(base) if n == 1 and stock[i]]
                if len(available) >= 7 - len(pairs):
                    best = min(1.5, sum(available) / 8)
            missing = [i for i in tiles._ORPHANS if not base[i]]
            if len(missing) <= self.depth + 1 and all(stock[i] for i in missing):
                best = max(best, 2. / (1 + len(missing)))
        if not self.fixed:
            sets = sum(n >= 3 for n in base) + len(self.table.melds)
            active = sum(base[i] == 2 and stock[i] > 0 for i in pairs)
            if sets + active >= 4:
                best = max(best, .25 * active + .4 * sets)
        for start in (0, 9, 18):
            outside = [i for i in range(27) if not start <= i < start+9]
            if any(self.shown[i] for i in outside):
                continue
            cost = sum(base[i] for i in outside)
            if cost <= min(2, self.depth):
                pure = not any(self.shown[27:]) and not any(base[27:])
                best = max(best, (2. if pure else 1.2) / (1 + cost))
        return best

    # 发展潜力参与未听牌候选的相对排序。这里的加分不代表已经成立的役或实际结算点数。
    def value(self, base, red_cut, outs=()):
        native = rust_search.development(self._model, base, red_cut, outs)
        if native is not None:
            return native
        table, stock = self.table, self.stock
        pairs = [i for i, n in enumerate(base) if n >= 2]
        suits = [_links(base[i:i+9], stock[i:i+9]) for i in (0, 9, 18)]
        links = sum(x[1] for x in suits)
        runs = sum(x[0] for x in suits)
        # 留雀头、活对子、刻子和双用途搭子。对子多时不强行固定普通形。
        alive = sum(stock[i] for i in pairs if base[i] == 2)
        shape = .45 * links + .45 * bool(pairs) + .09 * alive
        sets = sum(n >= 3 for n in base) + sum(k == "ankan" for k, _ in table.melds)
        triplets = min(1., (sets + alive / 5) / 3) if sets >= 2 else 0.
        ordinary = max(triplets, self._sequences(base, runs, pairs), self._special(base, pairs))
        # 混全带幺九要求每组含幺九，含 456 的副露或中张太多时不追。
        if not any(3 <= i % 9 <= 5 and self.shown[i] for i in range(27)):
            middle = sum(base[i] for i in range(27) if 3 <= i % 9 <= 5)
            ends = sum(base[i] + self.shown[i] for i in tiles._ORPHANS)
            if middle <= 1 and ends >= 6:
                ordinary = max(ordinary, (1. if table.closed else .5) / (1 + middle))

        useful = sum(base[i] >= 3 or self.shown[i] >= 3 for i in table.honors)
        bonus = self.fixed_bonus + len(self.red) - red_cut + sum(base[i] for i in table.dora)
        established = bonus + useful + int(table.closed)
        if self.pricing:
            extra, scale = self.pricing.potential(base, outs, established)
            shape = (shape + extra) * (1 + .18 * self.early - .60 * self.late)
            return shape + scale * (1 - .78 * self.late) * min(3., ordinary) + .35 * min(4, bonus)

        # 换牌仍按原有的邻接牌估值。
        # 附近的活搭子可接宝牌或以赤五替换普通五。已见尽的宝牌不加分。
        for i in set(table.dora):
            if i < 27 and stock[i] and not base[i]:
                neighbours = range(max(i-2, i//9*9), min(i+3, i//9*9+9))
                shape += .14 * stock[i] * min(2, sum(bool(base[j]) for j in neighbours))
        for i in (4, 13, 22):
            if base[i] and i not in self.red_seen:
                shape += .07 * stock[i]

        # 已接近满贯时优先兑现速度。较远的手役只作候选排序，防止重复奖励已有番数。
        scale = 1. if established <= 3 else .65 if established == 4 else .38
        # 序盘保留复合形。剩余自摸减少时淡化远期手役，不打折已在手的宝牌。
        shape *= 1 + .18 * self.early - .60 * self.late
        scale *= 1 - .78 * self.late
        return shape + scale * min(3., ordinary) + .35 * min(4, bonus)
