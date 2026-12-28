"""大果模式。沿用魂天的牌效推演和逐张计分，只为小牌未听时的一发让少量牌效。"""

from dataclasses import replace

import soul_opponents
import tiles
from daguo_reads import Reads
from daguo_shape import Development
from daguo_table import Flow, remaining
from daguo_value import DiscardValue
from daguo_wait import WaitModel
from soul import distribution
from soul_defense import Battle, Choice, Plan
from soul_score import Table
from table_state import Position


class Attack(Battle):
    # 只复用听口收入、改良和进攻计分。搜索阶段不挤掉高进张候选，不因立直缩减搜索。
    unscored_waits = True
    pressure = threat = draw_loss = incoming = 0.
    protection = 1.
    reserve = 0
    risks = (soul_opponents.Risk(0., 0., ()),) * 34

    def __init__(self, position, hand, positions, scores, left, stock, locked, *,
                 shown, melds, model, past=(), river=(), sent=()):
        self.position = p = position or Position()
        self.hand = hand
        self.ids, self.counts = tiles._parse(hand)
        self.depth = min(scores.values())
        self.positions = positions
        self.distances = scores
        self.need = (len(hand) - 2) // 3
        self.stock = stock
        self.locked = locked
        self.cuts = {i: self.risks[i] for i in positions}
        self.flow = Flow(p, remaining(p, river, melds, discarding=True))
        self.payers, self.pace, self.turns = self.flow.payers, self.flow.pace, self.flow.turns
        self.table = Table.read(p, melds)
        self.shown = tuple(shown)
        self.model = model
        self.seen = tuple(4 - n for n in left)
        self.left = left
        self.past = frozenset(past)
        value = DiscardValue(self.table, p, stock, hand, river, self.shown, sent)
        self.waits = WaitModel(self.table, self.need, self.flow, value,
                               Reads(p, river, stock, left, self.counts))
        if self.depth:
            self.development = Development(hand, self.table, stock, self.depth, p,
                                           early=self.flow.early, late=self.flow.late, value=value)

    # 优先用搜索给出的点数估计判断是否值得继续进攻。缺少完整预测时才参考已有役和奖励牌。
    def _large(self, d):
        """按最优进攻路线估算一次和牌点数，不能用含未和概率的五巡收益直接比满贯。"""
        f = d.forecast
        limit = 12000 if self.position.dealer == "self" else 8000
        if f and f.entry:
            return max(f.entry.ron, f.entry.tsumo) >= limit
        if f and f.tsumo5:
            return f.gain5 / f.tsumo5 >= limit
        # 快速估值或尚无和牌样本时，仅算可保留的宝牌、役牌刻子和可预期的门清立直。
        kept = tuple(self.hand[:d.index]) + tuple(self.hand[d.index + 1:]) + self.shown
        counts = tiles._parse(kept)[1]
        bonus = sum(counts[i] for i in self.table.dora) + sum(x.startswith("0") for x in kept)
        yaku = sum(counts[i] >= 3 for i in self.table.honors)
        if self.table.closed and self.need + len(self.table.melds) == 4:
            yaku += int(not self.position.scores or self.position.scores[-1] >= 1000)
        return yaku > 0 and yaku + bonus >= 5

    def _attack(self, d, declare):
        f = d.forecast
        if not d.shanten and f:
            cut = self.ids[d.index]
            base = tiles._remove(self.counts, cut)
            quote = self.waits.evaluate(base, self.left, self.stock, self.past | {cut},
                                        f.waits, declare)
            action = "立直" if declare else "默听" if f.closed else "副露听牌"
            return Choice(self.hand[d.index], action, 0., 0., quote.gain + f.upgrade_gain,
                          0., quote.cost, quote.speed, quote.net + f.upgrade_gain)
        if not d.shanten:
            cut = self.ids[d.index]
            bonus = self.waits.quick(tiles._remove(self.counts, cut), self.left,
                                     self.past | {cut}, d.outs)
            return self._evaluate(replace(d, score=d.score + bonus), False)
        c = self._evaluate(d, declare)
        if not f:
            return c
        # 点数期望之外单列速度，避免因为少数高番分支放弃好形。
        speed = (300 + 240 * self.flow.late) * f.ready3 + 600 * f.tsumo5
        if f.entry:
            speed += 90 * (1 - self.flow.late) * f.entry.bonus
        # 预测已按可用次数逐步截断，不再按通用的五巡比例打第二次折扣。
        gain = f.gain5 + .68 * self.payers * f.ron5
        return replace(c, gain=gain, value=c.value + speed, net=c.value + speed + gain)

    def choose(self, candidates):
        rows = [(d, self._attack(d, declare)) for d, declare in candidates]
        # 一发也不选零进张或没有可和张的候选，除非所有同向听选项都如此。
        rows = [row for row in rows if row[0].copies] or rows
        best = max(rows, key=lambda row: row[1].net)[0]
        p = self.position
        rivals = ()
        by_seat = {}
        # 一发避让只在未听、未锁定、仍有对手且牌值未达门槛时参与。听牌后走听口收益比较。
        if self.depth > 0 and not self.locked and self.payers and p.ippatsu and not self._large(best):
            rivals = tuple(self.model.read(r, p) for r in p.active
                           if r.sideways and r.seat in p.ippatsu)
        if rivals:
            adjusted = []
            for d, c in rows:
                risk = self.model.risk(self.ids[d.index], rivals, self.seen, p,
                                       red=c.tile.startswith("0"))
                by_seat[d.index] = risk.by_seat
                # 有限的一发避让，不为安全拆搭退向听，也不放弃明显更快或更贵的路线。
                penalty = min(100., 800 * risk.chance)
                adjusted.append((d, replace(c, chance=risk.chance, loss=penalty,
                                            net=c.net - penalty)))
            rows = adjusted
        if not self.depth and all(d.forecast for d, _ in candidates):
            compare = not self.locked and any(declare and any(w[3] for w in d.forecast.waits)
                                              for d, declare in candidates)

            def rank(row):
                d, c = row
                priority = (self.waits.priority(c.net, d.forecast.waits, c.action == "立直")
                            if compare else (False, c.net))
                return self.waits.rank(priority, d.copies, self.ids[d.index], c.tile.startswith("0"))
            rows.sort(key=rank, reverse=True)
        else:
            rows.sort(key=lambda row: row[1].net, reverse=True)
        d, c = rows[0]
        if not self.depth and d.forecast and self.turns < 5:
            # 共享听牌预测默认为五摸，给大果的结果改用当前真正可摸的次数。
            draw = sum(w[2] for w in d.forecast.waits if w[4])
            points = sum(w[2] * w[4] for w in d.forecast.waits)
            _, win = distribution([draw], sum(self.stock), self.turns)
            d = replace(d, forecast=replace(d.forecast, tsumo5=win,
                                             gain5=win * points / max(1, draw)))
        scored = None if self.depth else all(x.forecast is not None for x, _ in candidates)
        plan = Plan("避一发" if rivals else "大果进攻", c.action == "立直", c,
                    tuple(alt for _, alt in rows[1:4]), rivals, by_seat.get(d.index, ()), 0,
                    waits_scored=scored)
        return replace(d, score=c.net, danger=c.chance, plan=plan)
