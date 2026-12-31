"""大果专用听口估值。和牌资格、番符和余枚仍由原计分器给出。"""

from dataclasses import dataclass

import rust_search
import strategy as ai
import tiles
from daguo_shape import flexibility
from daguo_table import Flow
from daguo_value import _base_points, _expected
from fast_shape import _two_sided
from soul import Search, Wait, _effective, distribution
from soul_score import previous


@dataclass(frozen=True)
class Quote:
    gain: float
    speed: float
    cost: float
    finish: float
    reach: float
    rates: tuple
    draw_value: float
    draw_mass: float

    @property
    def net(self):
        return self.gain + self.speed - self.cost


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
    def __init__(self, table, need, flow, value=None, reads=None):
        self.value = value
        self.reads = reads
        self.table = table
        self.need = need
        self.flow = flow
        self.pace = flow.pace
        self.turns = flow.turns
        self._valuation = rust_search.valuation(table, need, flow, value, reads)

    def priority(self, net, details, declare):
        """只在确有立直可选时比较。先保留可荣和听口，再对接近的方案取舍。"""
        ron = [w for w in details if w[1] and w[3]]
        if not self.flow.throws or not ron:
            return False, net
        # 一杯口已计入实际点数。仅给相近的选择留小幅余量，部分和牌有役按张数折算。
        total = sum(w[1] for w in ron)
        kept = sum(w[1] for w in ron if "Iipeiko" in w[9])
        value = net + .04 * max(0., net) * kept / total
        if not declare:
            limit = 12000 if self.table.dealer == "self" else 8000
            # 满贯以上直接比较收益。早巡七对中张允许短暂换听。
            tile = tiles._IDS[ron[0][0]]
            early_pair = (self.pace < 6 and len(ron) == 1 and "Chiitoitsu" in ron[0][9]
                          and tile < 27 and 3 <= tile % 9 <= 5)
            if not early_pair and min(w[3] for w in ron) < limit:
                value -= .08 * max(0., net)
        return True, value

    def rank(self, priority, copies, cut, red):
        # 同分时进听推演和现场使用同一规则，不依赖遍历顺序或摸牌位置。
        return bool(copies), priority, copies, -self.table.dora.count(cut) - int(red), -cut

    def playable(self, net, details):
        # 没有立直按钮时也要区分可荣和与振听、自摸限定。只剩自摸时按实际收益比较。
        return bool(self.flow.throws and any(w[1] and w[3] for w in details)), net

    def upgrade_weight(self):
        # 门清等改良或等下巡才可立直的收益不能当作当巡已到手的打点。
        return .4 * (1 - self.flow.late) if self.table.closed else .8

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
            factor = (.71, .70, .69, .67, .65)[edge]
            # 自家牌河（含本次宣言牌）形成的筋。中张只有一侧成筋时折半。
            sides = (i - 3,) if rank > 5 else (i + 3,) if rank < 3 else (i - 3, i + 3)
            suji = sum(j in past for j in sides) / len(sides)
            wall = (rank > 0 and not live[i-1]) or (rank < 8 and not live[i+1])
            weight += .11 * wall
            factor += .27 * suji + .09 * wall
            if shape == "七对" and edge >= 3 and not suji and not wall:
                # 早巡无筋中张锁手后难以靠荣和兑现，后期换听的时间也会减少。
                factor *= min(1., .30 + .085 * self.pace)
        if i in self.table.dora:
            weight *= .62
        if self.reads:
            weight *= self.reads.ron[i]
            if shape == "七对":
                weight *= self.reads.single(i, live[i], declare)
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
        # 末尾不完整的一圈仍可荣和。等到下一摸才立直时，也要计入这部分机会。
        rounds = max(1, self.turns, self.flow.throws / max(1, self.flow.payers))
        extra += .60 / rounds * (_base_points(han + 1, fu) - points)
        return min(8000 - points, extra) / points

    # 先逐个听口区分可摸枚数和可荣和机会，再按巡序聚合。两者共享同一牌池，不能直接相加当作剩余张数。
    def evaluate(self, base, live, stock, past, details, declare):
        total = max(1, sum(stock))
        parts = rust_search.evaluate(self._valuation, base, live, stock, past, details, declare)
        if parts is None:
            parts = self._parts(base, live, stock, past, details, declare, total)
        outs, draw, draw_points, copies = parts
        gain, finish, reach, rates = self.flow.income(outs, draw, draw_points, total)
        cost = (1 - finish) * 1000 * min(.93, .18 + self.pace * .012) if declare else 0.
        speed = (900 + 450 * self.flow.late) * finish
        speed += (1 - self.flow.late) * (min(100, 12 * copies) if copies else -80)
        return Quote(gain, speed, cost, finish, reach, rates, draw_points / draw if draw else 0., draw)

    def _parts(self, base, live, stock, past, details, declare, total):
        wins = {tiles._IDS[w[0]] for w in details if w[3] or (w[2] and w[4])}
        shape = _shape(base, self.need, wins)
        outs = []
        draw = draw_points = copies = 0
        for name, n, available, r, t, rh, rf, th, tf, *_ in details:
            i = tiles._IDS[name]
            # 送出的牌能被打出但不能自摸，收牌者退场的可能性随在场人数折算。
            effective = available + (n - available) * self.flow.payers / 3
            if self.value and (r or t):
                ron, draw_odds = self.value.odds(base, i, stock, total, available, effective,
                                                 self.flow, declare)
                r = _expected(r, rh, rf, False, self.table, ron)
                t = _expected(t, th, tf, True, self.table, draw_odds)
            elif declare:
                # 吃碰杠比较仍用原估值，避免和新杠指示的估算重叠。
                if t:
                    t *= 1 + self._bonus(base, i, stock, total, th, tf)
                if r:
                    r *= 1 + self._bonus(base, i, stock, total, rh, rf)
            if t:
                mass = available * self.reads.draw[i] if self.reads else available
                draw += mass
                draw_points += mass * t
            if r:
                mass = effective * self.ease(i, live, past, shape, declare)
                locked = mass
                if declare and self.flow.declared:
                    locked = effective * self.ease(i, live, past, shape, False)
                outs.append((i, mass, r, locked))
            copies += n if r else available if t else 0
        return outs, draw, draw_points, copies

    def quote(self, state, wait, declare=False):
        return self.evaluate(state.base, state.live, state.stock, state.past, wait.details, declare)

    def ready_value(self, state, silent, declared, *, delayed):
        """跳过后，只有前面没和、能再摸切，才有下一巡立直的增益。"""
        args = state.base, state.live, state.stock, state.past
        now = self.evaluate(*args, silent, False)
        if not declared:
            return now.net
        if not delayed:
            return max(now.net, self.evaluate(*args, declared, True).net)
        if not now.reach:
            return now.net
        future = WaitModel(self.table, self.need, self.flow.after_draw(same_window=True),
                           self.value, self.reads)
        extra = future.evaluate(*args, declared, True).net - future.evaluate(*args, silent, False).net
        return now.net + now.reach * self.upgrade_weight() * max(0., extra)


@dataclass(frozen=True)
class ProjectedWait(Wait):
    """保留真实张数与逐张番符。只有计算未来路径的期望时才折算出和难度。"""
    quote: Quote
    flow: Flow
    priority: tuple

    def outcome(self, sizes, total):
        # 进张只发生在自己摸牌时，荣和只从进听后的下一家开始。不能重复赢同一局。
        if not self.live:
            # 副露无役和空听可以在流局时保听，但不能贡献进攻速度。
            return 0., 0., 0., 0., 0.
        result = rust_search.outcome(self.flow.windows, self.quote.rates, sizes, total,
                                     self.quote.draw_mass)
        ready, win, ron = result if result is not None else self._probabilities(sizes, total)
        n = len(self.flow.windows)
        quality = .5 * self.quality + self.quote.net / 400
        if self.flow.turns < len(sizes):
            quality = 0.
        # 对外仍用通用推演的单家荣和字段，上层会乘回人数及 0.68。
        return (ready / n, win / n, win * self.quote.draw_value / n, quality,
                ron / (n * .68 * max(1, self.flow.payers)))

    def _probabilities(self, sizes, total):
        ready = win = ron = 0.
        for path, rates in zip(self.flow.windows, self.quote.rates):
            p = [1.] + [0.] * len(sizes)
            taken = 0
            for seat in path:
                if seat != 3:
                    hit, points = rates[seat]
                    ron += p[-1] * points
                    p[-1] *= 1 - hit
                    continue
                left = max(1, total - taken)
                hit = p[-1] * min(1., self.quote.draw_mass / left)
                p[-1] -= hit
                win += hit
                for j in range(min(taken, len(sizes) - 1), -1, -1):
                    hit = p[j] * min(1., sizes[j] / left)
                    p[j] -= hit
                    p[j+1] += hit
                    if j == len(sizes) - 1 and taken < 3:
                        ready += hit
                taken += 1
        return ready, win, ron


class AttackSearch(Search):
    defer_children = False

    def __init__(self, *args, model, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = model
        self.future = WaitModel(self.table, self.need, model.flow.after_draw(), model.value, model.reads)
        self.projections = {}

    def wait(self, state, offer=True):
        if offer and state in self.projections:
            return self.projections[state]
        return super().wait(state, offer)

    def _continuation(self, child, offer):
        silent = super().wait(child, False)
        if offer and self.table.closed and self.riichi:
            declared = super().wait(child, True)
            can_ron = bool(declared.ron)
            # 有对手出牌且仅立直能荣和，priority 首项已分胜负。保留默听番符，
            # 跳过必败分支的逐家收益计算。没有后续舍牌时仍需比较自摸。
            if can_ron and self.future.flow.throws and not silent.ron:
                best = declared
                value = self.future.quote(child, declared, True)
                priority = self.future.priority(value.net, declared.details, True)
            else:
                best, value = silent, self.future.quote(child, silent)
                priority = self.future.priority(value.net, silent.details, False)
                if can_ron:
                    quote = self.future.quote(child, declared, True)
                    choice = self.future.priority(quote.net, declared.details, True)
                    if choice >= priority:
                        best, value, priority = declared, quote, choice
        else:
            best, value = silent, self.future.quote(child, silent)
            priority = self.future.playable(value.net, silent.details)
        return ProjectedWait(best.live, best.drawable, best.average, best.quality,
                             best.details, value, self.model.flow, priority)

    def progress(self, child):
        count = sum(child.stock[i] for i in _effective(child, self.need))
        shape = .12 * ai._shape(child.base, self.table.honors) + .45 * flexibility(child.base, child.stock)
        return count, shape

    def improvements(self, state, effective):
        if self.model.turns <= state.depth:
            return {}
        if type(self) is AttackSearch:
            result = rust_search.improvements(self, state, effective, rust_search._ATTACK)
            if result is not None:
                return result
        return super().improvements(state, effective)

    @staticmethod
    def cuts(full, need, depth):
        return (i for i, n in enumerate(full)
                if n and ai.distance(tiles._remove(full, i), need) == depth)

    def next_state(self, state, draw, depth, offer=True):
        key = state, draw, depth, offer
        if key in self.cache:
            return self.cache[key]
        # 只展开到下一次进听，不在每个子节点递归枚举默听改良。
        self.check()
        if depth > 0 and (type(self).defer_children or type(self) is AttackSearch):
            variant = rust_search._DAGUO if type(self).defer_children else rust_search._ATTACK
            cut = rust_search.child(self, state, draw, depth, variant)
            if cut is not None:
                best = None if cut == rust_search._NONE else state.draw_cut(draw, cut, depth)
                self.cache[key] = best
                return best
        if depth == 0 and (type(self).defer_children or type(self) is AttackSearch):
            result = rust_search.ready(self, state, draw, offer, attack=True)
            if result is not None:
                best = None if result == rust_search._NONE else result
                self.cache[key] = best
                return best
        full = ai._add(state.base, draw)
        best, rank = None, None
        # 未听分支只用牌形、库存与深度比较。每种摸牌共享一次扣减，选定后再构造完整状态。
        # 进听、振听和荣和估值仍逐个构造，绝不共享不同舍牌产生的牌河和赤牌集合。
        defer = self.defer_children and depth > 0
        stock = None
        for cut in self.cuts(full, self.need, depth):
            if cut == draw:
                continue
            self.check()
            if defer:
                if stock is None:
                    stock = tiles._remove(state.stock, draw)
                base = tiles._remove(full, cut)
            else:
                child = state.draw_cut(draw, cut, depth)
                base = child.base
            if depth:
                count, shape = self.progress_for(base, stock, depth) if defer else self.progress(child)
                shape -= 2.7 * self.table.dora.count(cut)
                shape -= 2 * (cut in state.reds and not base[cut])
                score = (bool(count), count + shape, count)
            else:
                # 不同的摸切顺序有时到达完全相同的手牌、库存与振听历史。
                w = self.projections.get(child) if offer else None
                if w is None:
                    w = self._continuation(child, offer)
                    if offer:
                        self.projections[child] = w
                score = self.model.rank(w.priority, w.live, cut,
                                        cut in state.reds and not child.base[cut])
            if rank is None or score > rank:
                best, rank = (cut if defer else child), score
        if defer and best is not None:
            best = state.draw_cut(draw, best, depth)
        self.cache[key] = best
        return best

    # 比较基准必须固定在同一摸牌之前，否则每次减少一张未知牌都会看起来像听口改善。
    def silent(self, state, original, battle=None):
        """保听换牌。即使枚数相同或略少，也比较荣和难度和实际增值。"""
        baseline = self.future.quote(state, original)
        total = sum(state.stock)
        won = self.winning(state.base)
        changes = []
        for i, n in enumerate(state.stock):
            if not n or i in won:
                continue
            self.check()
            child = self.next_state(state, i, 0, offer=False)
            if not child:
                continue
            w = self.wait(child, False)
            better = self.future.quote(child, w)
            # 摸走一张使未知牌总数减一，本身不算换听收益。
            if not w.live or better.net <= baseline.net + max(1., baseline.net / max(1, total-1)):
                continue
            if self.table.closed and self.riichi:
                declared = self.wait(child, True)
                if declared.ron:
                    better = max(better, self.future.quote(child, declared, True), key=lambda q: q.net)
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
        _, win = distribution([original.drawable], total, turns)
        # 剩余摸牌越少，越不值得为还未摸到的改良放弃本巡立直。
        return (win, win * original.average, 0., tuple(ai.NAMES[i] for i, _, _ in changes),
                self.model.upgrade_weight() * extra)
