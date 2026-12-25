"""大果专用听口估值。和牌资格、番符和余枚仍由原计分器给出。"""

from dataclasses import dataclass
from functools import lru_cache

import strategy as ai
import tiles
from daguo_shape import flexibility
from fast_shape import _two_sided
from soul import Search, Wait, _effective, _outs, distribution
from soul_score import previous


@dataclass(frozen=True)
class Quote:
    gain: float
    speed: float
    cost: float
    finish: float
    ron_points: float

    @property
    def net(self):
        return self.gain + self.speed - self.cost


@lru_cache(maxsize=256)
def _base_points(han, fu):
    # 只用于估算额外番的边际价值。实际支付和修罗退场折算以原计分结果为准。
    if han >= 13:
        return 8000
    if han >= 11:
        return 6000
    if han >= 8:
        return 4000
    if han >= 6:
        return 3000
    return min(2000, fu * 2 ** (han + 2))


def _shape(base, need, wins):
    if len(wins) >= 3:
        return "多面"
    if _two_sided(base, need, wins):
        return "两面"
    if len(wins) >= 2:
        return "双碰" if all(base[i] == 2 for i in wins) else "复合"
    if not wins:
        return "空听"
    i = next(iter(wins))
    if need == 4 and base.count(2) == 6 and base[i] == 1:
        return "七对"
    if base[i] and tiles._melds(tiles._remove(base, i)) == need:
        return "单骑"
    if base[i] >= 2 and need and tiles._complete(tiles._remove(base, i, i), need - 1):
        return "双碰"
    if i < 27 and i % 9 in (2, 6):
        step = -1 if i % 9 == 2 else 1
        if base[i+step] and base[i+2*step] and need and tiles._complete(
                tiles._remove(base, i+step, i+2*step), need - 1):
            return "边张"
    return "嵌张"


class WaitModel:
    def __init__(self, table, need, payers, pace, turns):
        self.table = table
        self.need = need
        self.payers = payers
        self.pace = pace
        self.turns = turns

    def rank(self, net, copies, cut, red):
        # 同分时进听推演和现场使用同一规则，不依赖遍历顺序或摸牌位置。
        return bool(copies), net, copies, -self.table.dora.count(cut) - int(red), -cut

    def quick(self, base, live, past, outs):
        """听牌计分层超时时只给同等张数的选择排序，不推断番数或立直。"""
        wins = {i for i in outs if live[i]}
        if not wins or not past.isdisjoint(outs):
            return 0.
        shape = _shape(base, self.need, wins)
        return sum(live[i] * (self.ease(i, live, past, shape, False) - 1) for i in wins)

    def ease(self, i, live, past, shape, declare):
        """相对出和难度的启发式先验，只影响荣和，不改变物理余枚和自摸概率。"""
        if i >= 27:
            weight = 1.24 if i in self.table.honors else 1.48
            if live[i] == 2 and shape in ("七对", "单骑"):
                weight += .32
            factor = .78
        else:
            rank = i % 9
            edge = min(rank, 8 - rank)
            weight = (1.18, 1., .85, .72, .68)[edge]
            factor = (.71, .60, .51, .44, .42)[edge]
            # 自家牌河（含本次宣言牌）形成的筋。中张只有一侧成筋时折半。
            sides = (i - 3,) if rank > 5 else (i + 3,) if rank < 3 else (i - 3, i + 3)
            suji = sum(j in past for j in sides) / len(sides)
            wall = (rank > 0 and not live[i-1]) or (rank < 8 and not live[i+1])
            weight += .11 * wall
            factor += .27 * suji + .09 * wall
            if shape in ("七对", "单骑") and edge >= 3 and not suji and not wall:
                # 早巡无筋中张锁手后难以靠荣和兑现，后期换听的时间也会减少。
                factor *= min(1., .48 + .045 * self.pace)
        if i in self.table.dora:
            weight *= .62
        return weight * (min(.95, factor) if declare else 1.)

    def _bonus(self, base, win, stock, total, han, fu):
        """估计里宝牌及一发的平均增值比例。里指示命中对子按两番，满贯以上按档位。"""
        if not han or not fu or han >= 13:
            return 0.
        points = _base_points(han, fu)
        extra = 0.
        if self.table.indicators:
            for i, count in enumerate(base):
                copies = count + (i == win)
                if copies:
                    extra += stock[previous(i)] * (_base_points(han + copies, fu) - points)
            extra *= len(self.table.indicators) / total
        # 仅第一个未被打断的巡目有一发机会。不给所有和牌固定多算一番。
        extra += .60 / self.turns * (_base_points(han + 1, fu) - points)
        return min(8000 - points, extra) / points

    def evaluate(self, base, live, stock, past, details, declare):
        total = max(1, sum(stock))
        wins = {tiles._IDS[w[0]] for w in details if w[3] or (w[2] and w[4])}
        shape = _shape(base, self.need, wins)
        draw = draw_points = ron = ron_points = copies = 0
        for name, n, available, r, t, rh, rf, th, tf, *_ in details:
            i = tiles._IDS[name]
            if t:
                draw += available
                if declare:
                    t *= 1 + self._bonus(base, i, stock, total, th, tf)
                draw_points += available * t
            if r:
                mass = n * self.ease(i, live, past, shape, declare)
                ron += mass
                if declare:
                    r *= 1 + self._bonus(base, i, stock, total, rh, rf)
                ron_points += mass * r
            copies += n if r else available if t else 0
        # 先等在场各家的舍牌，再到自摸。每个分支首次和牌后停止累计。
        ron_rate = 1 - (1 - min(.45, ron / total)) ** self.payers
        ron_income = ron_rate * ron_points / ron if ron else 0.
        survive, gain = 1., 0.
        for turn in range(min(self.turns, total)):
            gain += survive * ron_income
            survive *= 1 - ron_rate
            hit = min(1., draw / (total - turn))
            gain += survive * hit * draw_points / max(1, draw)
            survive *= 1 - hit
        cost = survive * 1000 * min(.93, .18 + self.pace * .012) if declare else 0.
        speed = 900 * (1 - survive) + (min(100, 12 * copies) if copies else -80)
        return Quote(gain, speed, cost, 1 - survive, ron_points)


@dataclass(frozen=True)
class ProjectedWait(Wait):
    """保留真实张数与逐张番符。只有计算未来路径的期望时才折算出和难度。"""
    quote: Quote

    def outcome(self, sizes, total):
        ready, win, gain, quality, ron = super().outcome(sizes, total)
        # 上层收入公式仍会乘通用的 0.68，先抵消它，避免重复折扣。
        adjusted = ron * self.quote.ron_points / (.68 * self.ron) if self.ron else 0.
        return ready, win, gain, .5 * quality + self.quote.net / 400, adjusted


class AttackSearch(Search):
    def __init__(self, *args, model, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = model
        self.projections = {}

    def wait(self, state, offer=True):
        if offer and state in self.projections:
            return self.projections[state]
        return super().wait(state, offer)

    def _continuation(self, child, offer):
        silent = super().wait(child, False)
        best, value = silent, self.quote(child, silent, False)
        if offer and self.table.closed and self.riichi:
            declared = super().wait(child, True)
            if declared.ron:
                quote = self.quote(child, declared, True)
                if quote.net > value.net:
                    best, value = declared, quote
        return ProjectedWait(best.live, best.drawable, best.average, best.quality,
                             best.details, value)

    def next_state(self, state, draw, depth, offer=True):
        key = state, draw, depth, offer
        if key in self.cache:
            return self.cache[key]
        # 只展开到下一次进听，不在每个子节点递归枚举默听改良。
        self.check()
        full = ai._add(state.base, draw)
        best, rank = None, None
        for cut, n in enumerate(state.base):
            if not n or cut == draw or ai.distance(tiles._remove(full, cut), self.need) != depth:
                continue
            self.check()
            child = state.draw_cut(draw, cut, depth)
            if depth:
                count = sum(child.stock[i] for i in _effective(child, self.need))
                shape = .12 * ai._shape(child.base) + .45 * flexibility(child.base, child.stock)
                shape -= 2.7 * self.table.dora.count(cut)
                shape -= 2 * (cut in state.reds and not child.base[cut])
                score = (bool(count), count + shape, count)
            else:
                w = self._continuation(child, offer)
                if offer:
                    self.projections[child] = w
                score = self.model.rank(w.quote.net, w.live, cut,
                                        cut in state.reds and not child.base[cut])
            if rank is None or score > rank:
                best, rank = child, score
        self.cache[key] = best
        return best

    def quote(self, state, wait, declare):
        return self.model.evaluate(state.base, state.live, state.stock, state.past,
                                   wait.details, declare)

    def silent(self, state, original, battle=None):
        """保听换牌。即使枚数相同或略少，也比较荣和难度和实际增值。"""
        baseline = self.quote(state, original, False)
        total = sum(state.stock)
        won = _outs(state.base, self.need, 0)
        changes = []
        for i, n in enumerate(state.stock):
            if not n or i in won:
                continue
            self.check()
            child = self.next_state(state, i, 0, offer=False)
            if not child:
                continue
            w = self.wait(child, False)
            better = self.quote(child, w, False)
            # 摸走一张使未知牌总数减一，本身不算换听收益。
            if not w.live or better.net <= baseline.net + max(1., baseline.net / max(1, total-1)):
                continue
            if self.table.closed and self.riichi:
                declared = self.wait(child, True)
                if declared.ron:
                    better = max(better, self.quote(child, declared, True), key=lambda q: q.net)
            changes.append((i, n, better.net - baseline.net))

        # 只记首次成功改良相对于维持原听口的增量，预留未和、剩余巡数的折扣。
        hits = sum(n for _, n, _ in changes)
        increment = sum(n * delta for _, n, delta in changes)
        turns = self.model.turns
        miss, extra = 1., 0.
        for k in range(min(turns - 1, total)):
            remaining = (turns - k - 1) / turns
            extra += miss * remaining * increment / (total - k)
            miss *= max(0., 1 - hits / (total - k)) * (1 - baseline.finish) ** (1 / turns)
        _, win = distribution([original.drawable], total)
        return win, win * original.average, 0., tuple(ai.NAMES[i] for i, _, _ in changes), .8 * extra
