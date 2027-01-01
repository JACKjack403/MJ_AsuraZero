"""修罗残局。只在荒牌流局时估算听牌收支，名次仍按四家总点数比较。"""

from dataclasses import replace
from itertools import combinations, product
from math import prod
from time import perf_counter

import soul_sim
import rust_table
import tiles
from soul_defense import Battle
from table_state import SEATS

PLACE_VALUE = 500


def settlement(active, ready):
    """座位编号与 Position.scores 一致。结果按上、对、下、自排列。"""
    active = frozenset(active)
    ready = active.intersection(ready)
    if not ready or ready == active:
        return (0, 0, 0, 0)
    pool = (len(active) - 1) * 1000
    receive, pay = pool // len(ready), pool // (len(active) - len(ready))
    return tuple(receive if i in ready else -pay if i in active else 0 for i in range(4))


def rank(scores):
    if len(scores) != 4:
        return None
    # 同点时缺少起家顺序，以两个名次的中间值估计。
    return 1 + sum((score > scores[3]) + 0.5 * (score == scores[3]) for score in scores[:3])


def placement(scores, changes):
    if len(scores) != 4:
        return 0.0
    after = tuple(s + delta for s, delta in zip(scores, changes))
    return PLACE_VALUE * (rank(scores) - rank(after))


def wall_left(position, river=(), melds=(), *, discarding=True):
    """用 70 张可摸牌和累计舍牌估算。吃碰后的一次舍牌没有消耗摸牌。"""
    own = max(len(river), len(position.own) + len(position.own_called))
    used = own + sum(len(r.river) + len(r.called) for r in position.rivals)
    free = sum(kind in ("chi", "pon") for kind, _ in melds)
    free += sum(len(g) == 3 for r in position.rivals for g in r.groups)
    extra = sum(kind == "ankan" for kind, _ in melds)
    return min(70, max(0, 70 - used + free - extra - int(discarding)))


# 流局收支随听牌人数变化。这里比较的是牌局结束时的分数影响，与本巡进张枚数分开计算。
def draw_values(rivals, payers, scores, *, place=placement):
    """枚举至多三家的听牌组合。只知道退场人数时，对所有可能座位等权取平均。"""
    result = rust_table.draw(rivals, payers, scores, SEATS) if place is placement else None
    if result is not None:
        return result
    groups = tuple(combinations(rivals, payers))
    points = [0.0, 0.0]
    places = [0.0, 0.0]
    for group in groups:
        seats = tuple(SEATS.index(r.seat) for r in group)
        for flags in product((False, True), repeat=payers):
            chance = prod(r.ready if on else 1 - r.ready for r, on in zip(group, flags))
            ready = [s for s, on in zip(seats, flags) if on]
            for me in (0, 1):
                delta = settlement((*seats, 3), ready + [3] * me)
                points[me] += chance * delta[3] / len(groups)
                places[me] += chance * place(scores, delta) / len(groups)
    return tuple(points), tuple(places)


def ready_chance(d, draws, stock, base, exposed):
    if not d.shanten:
        # 无役、振听、和牌张已在外面打光仍可形式听牌。自己用完四枚不能等第五枚。
        return float(any(base[i] + exposed[i] < 4 for i in d.outs))
    if d.shanten > draws or not d.copies:
        return 0.0
    total = sum(stock)
    outs = min(total, sum(stock[i] for i in d.outs))
    if not outs:
        return 0.0
    hit = 1 - prod(max(0, 1 - outs / (total - i)) for i in range(min(total, draws)))
    if d.shanten == 1:
        return hit
    return min(hit, d.forecast.ready3 if d.forecast else hit**d.shanten * 0.35)


class Endgame(Battle):
    unscored_waits = True

    def __init__(
        self,
        position,
        hand,
        positions,
        scores,
        left,
        stock,
        locked,
        *,
        model,
        table,
        deep,
        deadline,
    ):
        super().__init__(position, hand, positions, scores, left, stock, locked, model=model)
        self.wall = wall_left(position, table.river, table.melds)
        self.exposed = tiles._parse(table.shown)[1]
        self.draws = self.wall // (1 + self.payers)
        self.can_rebuild = deep and not locked and self.draws >= 8 and self.pace <= 8
        self.weight = min(1.0, max(0.0, (6 - self.draws) / 5))
        # 只知人数时保留每家风险，按仍在场的概率折算，避免把一人当成三人。
        scale = min(1.0, self.payers / len(self.rivals))
        self.pressure *= scale
        self.incoming *= scale
        if scale < 1:

            def mixed(risk):
                rows = tuple((s, p * scale, loss * scale) for s, p, loss in risk.by_seat)
                groups = tuple(combinations(risk.by_seat, self.payers))
                safe = sum(prod(1 - p for _, p, _ in group) for group in groups) / len(groups)
                return replace(risk, chance=1 - safe, loss=risk.loss * scale, by_seat=rows)

            self.risks = tuple(mixed(r) for r in self.risks)
            self.cuts = {i: mixed(r) for i, r in self.cuts.items()}
            self.draw_loss *= scale
            self.reserve = sum(n for i, n in enumerate(self.counts) if self.safe(i))
        # 退场后仍可能有很多次自摸，不能把自己的第十八巡直接当作最后一巡。
        horizon = min(5, max(int(self.wall > 0), self.draws))
        self.incoming *= horizon / self.turns
        self.turns = horizon
        self.duel = self.payers == 1 and position.opponents == 1
        if self.duel and position.lead > 0:
            self.protection = max(self.protection, 1.12)
        self.points, self.places = draw_values(self.rivals, self.payers, position.scores)
        self.paths = ()
        if deep and (self.duel or self.depth <= 2 or self.weight):
            self.paths = soul_sim.paths(
                position, left, stock, self.wall, min(deadline, perf_counter() + 0.012)
            )
        self.details = {}

    def _ready(self, d, declare):
        if self.draws:
            return super()._ready(d, declare)
        # 末巡可能还有对手舍牌，但自己已无自摸。待牌明细已经排除了振听和无役荣和。
        waits = d.forecast.waits
        total = max(1, sum(self.stock))
        share = min(self.wall, self.payers) / total
        ron = min(1, share * sum(w[1] for w in waits if w[3]))
        gain = share * sum(w[1] * w[3] for w in waits)
        return gain, ron, (1 - ron) * 1000 if declare else 0

    def _rank_risk(self, risk):
        if not self.position.scores:
            return 0.0
        delta = 0.0
        for seat, p, loss in risk.by_seat:
            if p:
                change = [0.0] * 4
                change[SEATS.index(seat)] = loss / p
                change[-1] = -loss / p
                delta += p * placement(self.position.scores, change)
        return delta

    def _evaluate(self, d, declare, retreat=False):
        row = super()._evaluate(d, declare, retreat)
        cut = self.ids[d.index]
        base = tiles._remove(self.counts, cut)
        ready = ready_chance(d, self.draws, self.stock, base, self.exposed)
        bonus = soul_sim.bonus(self.paths, d)
        native = rust_table.endgame(self, row, d, ready, bonus, cut, SEATS)
        if native is not None:
            net, draw, place = native
        else:
            # 临近流局时才给收付罚符明显权重。双方都还有和牌机会，不能当作确定收入。
            # 未计番符时只按对手压力折减流局权重，不推断和牌点数和逆转名次。
            finish = row.gain / 6000 if row.gain is not None else 0.
            survival = 1 - min(0.9, finish + self.pressure * self.draws * 0.035)
            weight = self.weight * survival * (1 - row.chance)
            draw = weight * ((1 - ready) * self.points[0] + ready * self.points[1])
            place = weight * ((1 - ready) * self.places[0] + ready * self.places[1])
            place += self._rank_risk(self.cuts[cut])
            if row.gain and self.position.scores:
                # 粗略按一次典型和牌估算跨越分差的价值。双人残局只由最后一位对手付款。
                prize = max(row.gain, 4000)
                changes = [0, 0, 0, prize]
                if self.duel and len(self.rivals) == 1:
                    changes[SEATS.index(self.rivals[0].seat)] = -prize
                place += row.gain / prize * placement(self.position.scores, changes)
            # 最后一次舍牌后不再有进张机会，避免用早巡牌形分压过收支。
            shape = row.value * self.weight if d.shanten and row.value > 0 else 0
            net = row.net + draw + place + bonus - shape
        self.details[d.index, declare] = (
            ("wall_estimate", self.wall),
            ("own_draws", self.draws),
            ("opponents", self.payers),
            ("rank", rank(self.position.scores)),
            ("ready_at_draw", round(ready, 3)),
            ("draw_ev", round(draw)),
            ("rank_bonus", round(place)),
            ("paths", len(self.paths)),
            ("path_bonus", round(bonus)),
        )
        return replace(row, net=net)

    def choose(self, candidates):
        decision = super().choose(candidates)
        key = decision.index, decision.plan.declare
        plan = replace(
            decision.plan,
            context=self.details[key],
            break_tenpai=(decision.shanten > 0 and decision.plan.waits_scored is True
                          and not self.locked and (decision.fold or self.can_rebuild)),
        )
        return replace(decision, plan=plan)
