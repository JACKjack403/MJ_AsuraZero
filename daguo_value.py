"""大果舍牌估值。只折算额外番的期望，不改计分器给出的役、番符及和牌资格。"""

from functools import lru_cache
from math import comb

import tiles
from soul_score import previous, red_tiles


@lru_cache(maxsize=256)
def _base_points(han, fu):
    if han >= 13:
        return 8000
    if han >= 11:
        return 6000
    if han >= 8:
        return 4000
    if han >= 6:
        return 3000
    return min(2000, fu * 2 ** (han + 2))


@lru_cache(maxsize=2048)
def _price(table, han, fu, tsumo):
    basic = _base_points(han, fu)
    dealer = table.dealer == "self"
    if not tsumo:
        return (basic * (6 if dealer else 4) + 99) // 100 * 100
    main = (2 * basic + 99) // 100 * 100
    other = main if dealer else (basic + 99) // 100 * 100
    return table.tsumo(main, other)


# 先把各档加番结果换成点数再取期望。满贯等上限使平均番数直接计价产生偏差。
def _expected(points, han, fu, tsumo, table, odds):
    if not points or not han or not fu or han >= 13 or len(odds) == 1:
        return points
    current = _price(table, han, fu, tsumo)
    if not current:
        return points
    extra = sum(p * (_price(table, min(13, han+j), fu, tsumo) - current)
                for j, p in enumerate(odds) if j and p)
    return points + extra


# 按每种指示牌能增加的番数分桶，再做不放回组合计数。返回值的下标是增加的番数。
@lru_cache(maxsize=2048)
def _ura(bins, draws):
    """按每枚里指示能增加的番数分五组，不放回抽取，最多五张指示。"""
    total = sum(bins)
    if not draws or not total or bins[0] == total:
        return (1.,)
    draws = min(5, draws, total)
    if draws == 1:
        return tuple(n / total for n in bins)
    ways = {(0, 0): 1}
    for han, count in enumerate(bins):
        if not count:
            continue
        new = {}
        for (taken, gain), weight in ways.items():
            for k in range(min(draws - taken, count) + 1):
                key = taken + k, gain + k * han
                new[key] = new.get(key, 0) + weight * comb(count, k)
        ways = new
    denom = comb(total, draws)
    return tuple(ways.get((draws, h), 0) / denom for h in range(4*draws + 1))


@lru_cache(maxsize=2048)
def _plus(odds, chance):
    if chance <= 0:
        return odds
    chance = min(1., chance)
    return tuple(a * (1 - chance) + b * chance
                 for a, b in zip(odds + (0.,), (0.,) + odds))


class DiscardValue:
    def __init__(self, table, position, stock, hand, river, shown, sent):
        self.table = table
        self.stock = stock
        groups = tuple(x for _, group in table.melds for x in group)
        self.fixed = tiles._parse(groups)[1]
        visible = (*hand, *groups, *river, *shown, *position.own, *position.own_called,
                   *position.indicators,
                   *(x for r in position.rivals for row in (r.river, *r.groups) for x in row))
        unseen = {4, 13, 22} - red_tiles(visible)
        self.sent = unseen & red_tiles(sent or ())
        self.red = tuple(i for i in sorted(unseen - self.sent) if stock[i])
        self.bonuses = tuple((i, table.dora.count(i), i in self.red)
                             for i in sorted(set(table.dora) | set(self.red)) if stock[i])

    def potential(self, base, outs, established):
        # 尚未听牌时用30符作粗估。只评估已有进张，赤五同时为宝牌时合并跨档。
        start = max(1, established)
        current = _base_points(start, 30)
        step = _base_points(start + 1, 30) - current
        gain = 0.
        for i, bonus, red in self.bonuses:
            if i in outs:
                gain += (self.stock[i] - red) * (_base_points(start + bonus, 30) - current)
                if red:
                    gain += _base_points(start + bonus + 1, 30) - current
            elif red and base[i]:
                # 可替换普通五，但不会直接降低向听。
                gain += .25 * step
        return min(1.4, .24 * gain / 1000), min(1., .25 + .85 * step / 1000)

    def odds(self, base, win, stock, total, available, effective, flow, declare):
        """自摸与荣和共享里宝分布。已知送出的赤五只可能从他家打出。"""
        odds = (1.,)
        if declare:
            if self.table.indicators:
                bins = [total - bool(available), 0, 0, 0, 0]
                for i, n in enumerate(base):
                    copies = n + self.fixed[i] + (i == win)
                    if copies:
                        j = previous(i)
                        mass = stock[j] - (j == win and bool(available))
                        bins[min(4, copies)] += mass
                        bins[0] -= mass
                odds = _ura(tuple(bins), len(self.table.indicators))
            rounds = max(1, flow.turns, flow.throws / max(1, flow.payers))
            odds = _plus(odds, .60 / rounds)

        # 推演中每种赤五最多一枚。摸入后仍留在手里和最后和到同色五互斥。
        for i in self.red:
            if i != win and base[i] and stock[i] < self.stock[i]:
                odds = _plus(odds, min(base[i], self.stock[i] - stock[i]) / self.stock[i])
        if win in self.red:
            held = min(base[win], self.stock[win] - available)
            draw = _plus(odds, (held + bool(available)) / self.stock[win])
            if effective == available:
                return draw, draw
            ron = _plus(odds, (held + available / effective) / self.stock[win])
            return ron, draw
        if win in self.sent and effective > available:
            return _plus(odds, flow.payers / (3 * effective)), odds
        return odds, odds
