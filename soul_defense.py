"""魂天第二阶段。把舍牌、立直和撤退放到同一次比较中，所有收益以点数估算。"""

from dataclasses import dataclass, replace

import soul_opponents as opponents
import strategy as ai
import tiles


@dataclass(frozen=True)
class Choice:
    tile: str
    action: str
    chance: float
    loss: float
    gain: float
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
            round(self.gain),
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

    def summary(self):
        return {
            "mode": self.mode,
            "rivals": [r.summary() for r in self.rivals],
            "chosen": self.chosen.summary(),
            "alternatives": [c.summary() for c in self.alternatives],
            "by_seat": [
                (seat, round(p, 4), round(loss)) for seat, p, loss in self.by_seat
            ],
            "safe_left": self.reserve,
            **({"endgame": dict(self.context)} if self.context else {}),
        }


class Battle:
    unscored_waits = False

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
        """每巡先自摸、再估计各家可能打出的和牌张。按未和牌的剩余概率累积。"""
        f = d.forecast
        total = max(1, sum(self.stock))
        tsumo_mass = sum(w[2] for w in f.waits if w[4])
        tsumo_points = sum(w[2] * w[4] for w in f.waits)
        ron_mass = ron_points = 0
        for w in f.waits:
            if not w[3]:
                continue
            i = tiles._IDS[w[0]]
            ease = 1.16 if i >= 27 or i % 9 in (0, 8) else 0.82
            if i in self.position.dora:
                ease *= 0.62
            ron_mass += ease * w[1]
            ron_points += ease * w[1] * w[3]
        # 立直时未听牌的对手更可能防守。已在进攻的对手受影响较小。
        factor = 0.55 + 0.35 * self.threat if declare else 1.0
        ron_rate = 1 - (1 - min(0.45, factor * ron_mass / total)) ** self.payers
        survive, gain, exposure = 1.0, 0.0, 0.0
        for turn in range(self.turns):
            hit = min(1, tsumo_mass / max(1, total - turn))
            gain += survive * hit * tsumo_points / max(1, tsumo_mass)
            survive *= 1 - hit
            gain += survive * ron_rate * ron_points / max(0.01, ron_mass)
            survive *= 1 - ron_rate
            exposure += survive
        lock = 0
        if declare:
            # 和牌可收回自己的立直棒。未和时只计可能损失的供托和额外强制摸切风险。
            lock = (
                survive
                * 1000
                * min(0.93, 0.18 + 0.32 * self.pressure + self.pace * 0.012)
            )
            lock += self.draw_loss * exposure * 0.28
        elif f.upgrades:
            current = tsumo_points / max(1, tsumo_mass)
            gain += max(0, f.gain5 - f.tsumo5 * current) * self.turns / 5
        return gain, 1 - survive, lock

    def _evaluate(self, d, declare, retreat=False):
        cut = self.ids[d.index]
        risk = self.cuts[cut]
        remaining = self.reserve - int(self.safe(cut))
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
            if not d.copies:
                value = -80
        if self.stressed:
            value += min(3, remaining) * 28
        incoming = self.incoming * (1 - 0.55 * finish)
        # 放铳后修罗小局可能仍会继续，不能把放铳当成免付后续自摸的途径。
        net = (1 - risk.chance) * (gain + value - lock)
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

    def choose(self, candidates):
        rows = [(d, self._evaluate(d, declare)) for d, declare in candidates]
        _, attack = max(rows, key=lambda item: item[1].net)
        for d in self._retreats(attack):
            rows.append((d, self._evaluate(d, False, retreat=True)))
        rows.sort(key=lambda item: item[1].net, reverse=True)
        d, c = rows[0]
        tile = self.ids[d.index]
        if d.fold:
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
        )
        return replace(d, score=c.net, plan=plan, danger=c.chance)
