"""魂天第二阶段。把舍牌、立直和撤退放到同一次比较中，所有收益以点数估算。"""

from dataclasses import dataclass, replace

import rust_policy
import soul_opponents as opponents
import strategy as ai
import tiles


@dataclass(frozen=True)
class Choice:
    tile: str
    action: str
    chance: float
    loss: float
    gain: float | None
    tsumo_loss: float
    lock_cost: float
    value: float
    net: float

    def summary(self):
        return (
            self.tile,
            self.action,
            round(self.chance, 4),
            round(self.loss),
            round(self.gain) if self.gain is not None else None,
            round(self.tsumo_loss),
            round(self.lock_cost),
            round(self.value),
            round(self.net),
        )


@dataclass(frozen=True)
class Plan:
    mode: str
    declare: bool
    chosen: Choice
    alternatives: tuple
    rivals: tuple
    by_seat: tuple
    reserve: int
    context: tuple = ()
    # 仅有听牌机会时记录。完整比较过所有听牌候选，才允许主动拆听。
    waits_scored: bool | None = None
    break_tenpai: bool = False

    def summary(self):
        return {
            "mode": self.mode,
            "waits_scored": self.waits_scored,
            "break_tenpai": self.break_tenpai,
            "rivals": [r.summary() for r in self.rivals],
            "chosen": self.chosen.summary(),
            "alternatives": [c.summary() for c in self.alternatives],
            "by_seat": [
                (seat, round(p, 4), round(loss)) for seat, p, loss in self.by_seat
            ],
            "safe_left": self.reserve,
            **({"endgame": dict(self.context)} if self.context else {}),
        }


def wait_income(waits, total, payers, turns, dora, factor=1., extra_throws=0):
    """未和概率、累计自摸与荣和收入、未和暴露巡数。鸣牌和出牌共用。"""
    if rust_policy.enabled():
        native = rust_policy.income(waits, total, payers, turns, dora, factor, extra_throws)
        if native is not None:
            return native
    total = max(1, total)
    tsumo_mass = sum(w[2] for w in waits if w[4])
    tsumo_points = sum(w[2] * w[4] for w in waits)
    ron_mass = ron_points = 0
    for w in waits:
        if not w[3]:
            continue
        i = tiles._IDS[w[0]]
        ease = 1.16 if i >= 27 or i % 9 in (0, 8) else 0.82
        if i in dora:
            ease *= 0.62
        ron_mass += ease * w[1]
        ron_points += ease * w[1] * w[3]
    miss = 1 - min(0.45, factor * ron_mass / total)
    ron_rate = 1 - miss ** payers
    survive, gain, exposure = 1.0, 0.0, 0.0
    for turn in range(turns):
        hit = min(1, tsumo_mass / max(1, total - turn))
        gain += survive * hit * tsumo_points / max(1, tsumo_mass)
        survive *= 1 - hit
        gain += survive * ron_rate * ron_points / max(0.01, ron_mass)
        survive *= 1 - ron_rate
        exposure += survive
    # 吃碰听牌后，最后不足一圈的他家舍牌仍然可以荣和。
    if extra_throws:
        gain += survive * (1 - miss ** extra_throws) * ron_points / max(.01, ron_mass)
        survive *= miss ** extra_throws
    return survive, gain, exposure


class Battle:
    unscored_waits = False
    can_rebuild = False

    def __init__(self, position, hand, positions, scores, left, stock, locked, *, model=opponents):
        self.position = position
        self.hand = hand
        self.positions = positions
        self.scores = scores
        self.depth = min(scores.values())
        self.ids, self.counts = tiles._parse(hand)
        self.need = (len(hand) - 2) // 3
        self.stock = stock
        self.locked = locked
        self.rivals = tuple(model.read(r, position) for r in position.active)
        seen = tuple(4 - x for x in left)
        self.risks = tuple(
            model.risk(i, self.rivals, seen, position) for i in range(34)
        )
        self.cuts = {
            i: (
                model.risk(i, self.rivals, seen, position, red=True)
                if hand[idx].startswith("0")
                else self.risks[i]
            )
            for i, idx in positions.items()
        }
        self.pressure = sum(r.ready for r in self.rivals)
        self.threat = max(r.ready for r in self.rivals)
        self.payers = (
            position.opponents if position.opponents is not None else len(self.rivals)
        )
        self.pace = max(
            len(position.own), *(len(r.river) + len(r.called) for r in position.active)
        )
        self.turns = min(5, max(1, 18 - self.pace))
        self.protection = 1.32 if position.lead >= 7500 else 1.0
        self.reserve = sum(n for i, n in enumerate(self.counts) if self.safe(i))
        self.draw_loss = sum(r.loss * n for r, n in zip(self.risks, stock)) / max(
            1, sum(stock)
        )
        # 剩余期间对手自摸时我方需要支付的份额。修罗退场后不再参与下一巡。
        self.incoming = (
            sum(
                r.ready
                * r.points
                * (
                    0.5
                    if position.dealer == "self"
                    else 1 / 3
                    if r.seat == position.dealer
                    else 0.25
                )
                for r in self.rivals
            )
            * self.turns
            * 0.048
        )

    def safe(self, tile):
        return self.risks[tile].chance < 0.012 and self.risks[tile].loss < 75

    @property
    def stressed(self):
        return self.threat >= 0.50 or self.pressure >= 0.78

    def _ready(self, d, declare):
        f = d.forecast
        gain, finish, lock = self.wait_value(f.waits, declare, self.turns)
        return gain + f.upgrade_gain, finish, lock

    def wait_value(self, waits, declare, turns):
        """每巡先自摸、再估计各家可能打出的和牌张。按未和牌的剩余概率累积。"""
        factor = 0.55 + 0.35 * self.threat if declare else 1.0
        survive, gain, exposure = wait_income(
            waits, sum(self.stock), self.payers, turns, self.position.dora, factor
        )
        lock = 0
        if declare:
            # 和牌可收回自己的立直棒。未和时只计可能损失的供托和额外强制摸切风险。
            lock = (
                survive
                * 1000
                * min(0.93, 0.18 + 0.32 * self.pressure + self.pace * 0.012)
            )
            lock += self.draw_loss * exposure * 0.28
        return gain, 1 - survive, lock

    def upgrade_value(self, original, silent, future, cut, copies, hits):
        """仅计先摸到改良张的增量。改良后可继续默听或立直，扣除改切牌的危险。"""
        risk = self.risks[cut]
        total = sum(self.stock)
        miss, extra = 1., 0.
        for turn in range(min(self.turns - 1, total)):
            remaining = self.turns - turn - 1
            baseline = self.wait_value(original.details, False, remaining)[0]
            improved = self.wait_value(silent.details, False, remaining)[0]
            if future and future.ron:
                gain, _, lock = self.wait_value(future.details, True, remaining)
                improved = max(improved, gain - lock)
            delta = (1 - risk.chance) * improved - baseline - risk.loss * self.protection
            extra += miss * copies / (total - turn) * max(0., delta)
            miss *= max(0., 1 - hits / (total - turn))
        # 未推演他家先和、追立及改良后无法自由选牌，给将来的增量保留四分之一折扣。
        return .75 * extra

    def _evaluate(self, d, declare, retreat=False):
        cut = self.ids[d.index]
        risk = self.cuts[cut]
        remaining = self.reserve - int(self.safe(cut))
        if rust_policy.enabled():
            choice = rust_policy.battle(self, d, declare, retreat, risk, remaining)
            if choice is not None:
                return choice
        action = "进张"
        gain = finish = lock = 0.0
        if retreat:
            action = "退向听"
            value = -95 * (d.shanten - self.depth) + min(60, d.copies)
        elif not d.shanten and d.forecast:
            action = (
                "立直"
                if declare
                else "副露听牌"
                if self.need < 4 and not d.forecast.closed
                else "默听"
            )
            gain, finish, lock = self._ready(d, declare)
            value = min(100, d.copies * 12) if d.copies else -80
        elif not d.shanten:
            # 听口未完成整层计分。只在保听选项间按本手听口分、风险及残局收支排序。
            action = "听牌保底"
            gain = None
            value = 17 * d.score if d.copies else -80
        else:
            f = d.forecast
            if f:
                # 预测的荣和机会根据在场人数折算，不把听口评分当作概率。
                gain = (f.gain5 + f.ron5 * 0.68 * self.payers) * (self.turns / 5) ** 2
                finish = min(0.9, f.tsumo5 * (1 + 0.68 * self.payers)) * self.turns / 5
            # 在五巡之外仍保留牌形价值。搜索分已含点数，避免再计一次。
            # 远离听牌时进张数可能超过 80 张，与一向听的进张价值不同。
            value = (d.score - d.future) * (17, 17, 9, 3, 1.25)[min(4, d.shanten)]
            value += 130 if d.shanten == 1 else 0
            if f:
                value += 110 * f.ready3 + 4 * f.quality
                if f.entry:
                    value += 120 * f.entry.bonus
            if not d.copies:
                value = -80
            if self.depth == 0:
                # 现成听牌已有直接和牌收益，不把一向听的进张分直接当成同额点数。
                action = "改良退听"
                value = -180 + 80 * f.entry.bonus
        if self.stressed:
            value += min(3, remaining) * 28
        incoming = self.incoming * (1 - 0.55 * finish)
        # 放铳后修罗小局可能仍会继续，不能把放铳当成免付后续自摸的途径。
        reward = value if gain is None else gain + value - lock
        net = (1 - risk.chance) * reward
        net -= risk.loss * self.protection + incoming
        return Choice(
            self.hand[d.index],
            action,
            risk.chance,
            risk.loss,
            gain,
            incoming,
            lock,
            value,
            net,
        )

    def _retreats(self, best):
        # 只在风险有明显改善时考虑拆牌。立直已点下后不得再拆听。
        if self.locked or not self.stressed or best.loss < 150:
            return
        for cut, idx in self.positions.items():
            depth = self.scores[cut]
            if depth <= self.depth or best.loss - self.cuts[cut].loss < 140:
                continue
            base = tiles._remove(self.counts, cut)
            outs = ai._outs(base, self.need, depth, self.stock)
            yield ai.Decision(
                idx,
                depth,
                outs,
                sum(self.stock[i] for i in outs),
                False,
                0.0,
                fold=True,
            )

    # 比较进攻与退守时保留完整计划。后续判断主动拆听需要核实该计划与当前手牌仍然匹配。
    def choose(self, candidates):
        scored = None if self.depth else all(d.forecast is not None for d, _ in candidates)
        rows = [(d, self._evaluate(d, declare)) for d, declare in candidates]
        native = rust_policy.retreats(self, rows, scored) if rust_policy.enabled() else None
        if native is not None:
            attack, retreats = native
        else:
            _, attack = max(rows, key=lambda item: item[1].net)
            retreats = self._retreats(attack) if scored is not False else ()
        for d in retreats:
            rows.append((d, self._evaluate(d, False, retreat=True)))
        ordered = rust_policy.choose(self, rows, scored) if rust_policy.enabled() else None
        if ordered is not None:
            rows, mode = ordered
        else:
            rows.sort(key=lambda item: item[1].net, reverse=True)
        d, c = rows[0]
        tile = self.ids[d.index]
        if ordered is None:
            if scored is False:
                mode = "听牌保底"
            elif self.depth == 0 and d.shanten and not d.fold:
                mode = "改良退听"
            elif d.fold:
                mode = (
                    "弃和"
                    if d.shanten >= 3 or self.pressure >= 1.5 or not d.copies
                    else "迂回防守"
                )
            elif self.stressed and c.loss < 120 and (d.shanten >= 3 or not d.copies):
                mode = "弃和"
            elif self.stressed and (c.gain > 2 * c.loss and c.gain >= 1200):
                mode = "进攻"
            elif self.threat >= 0.25 or self.pressure >= 0.45:
                mode = "攻守兼顾"
            else:
                mode = "进攻"
        alternatives = [row for _, row in rows[1:4]]
        if d.fold and attack not in alternatives:
            alternatives.append(attack)
        plan = Plan(
            mode,
            c.action == "立直",
            c,
            tuple(alternatives),
            self.rivals,
            self.cuts[tile].by_seat,
            self.reserve - int(self.safe(tile)),
            waits_scored=scored,
        )
        return replace(d, score=c.net, plan=plan, danger=c.chance)
