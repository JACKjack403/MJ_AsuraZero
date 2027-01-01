"""大果模式。优先进攻，未听时保留有限的同向听避铳选择。"""

from dataclasses import replace

import rust_attack
import soul_opponents
import tiles
from daguo_reads import Reads
from daguo_shape import Development
from daguo_table import END_WALL, Flow, endgame_safe, large_hint, remaining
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
    endgame_options = ()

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
        return large_hint(self.table, self.position.scores, self.hand, d.index, self.shown)

    def _endgame(self, rows):
        best = rows[0][0]
        wall = self.flow.wall
        safe = endgame_safe(self.position, wall, self.hand[best.index])
        if not safe or (wall > 1 and self._large(best)):
            return None

        def eligible(d):
            return (d.shanten == best.shanten and self.ids[d.index] in safe
                    and (wall <= 1 or d.copies))

        mode = "末巡现物" if wall <= 1 else "防直击掉位"
        index = rust_attack.final(self, rows, safe, wall)
        if index == -1:
            return None
        if index is not None:
            # 返回值只定位到原始合法候选。改切前再核实同向听、现物和进张约束。
            if index < len(rows) and eligible(rows[index][0]):
                rows.insert(0, rows.pop(index))
                return mode
            if index >= len(rows):
                other = self.endgame_options[index - len(rows)]
                if eligible(other):
                    rows.insert(0, (other, self._attack(other, False)))
                    return mode
        for i, (d, _) in enumerate(rows):
            if eligible(d):
                rows.insert(0, rows.pop(i))
                return mode
        # 安全牌可能未入深算的候选。只从本巡合法初选中取，绝不重新搜索。
        other = next((d for d in self.endgame_options if eligible(d)), None)
        if other is not None:
            rows.insert(0, (other, self._attack(other, False)))
            return mode
        return None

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
        native = rust_attack.value(self, d)
        if native is not None:
            gain, value, net = native
            return Choice(self.hand[d.index], "进张", 0., 0., gain, 0., 0., value, net)
        c = self._evaluate(d, declare)
        if not f:
            return c
        # 点数期望之外单列速度，避免因为少数高番分支放弃好形。
        speed = (300 + 240 * self.flow.late) * f.ready3 + 600 * f.tsumo5
        if f.entry:
            speed += 90 * (1 - self.flow.late) * f.entry.bonus
        # 预测已按可用次数逐步截断，不再按通用的五巡比例打第二次折扣。
        gain = f.gain5 + .68 * self.payers * f.ron5
        value = c.value + speed
        if d.shanten >= 2:
            # 以原搜索完整细算一轮的 32 条路径为参考。样本少时向已知牌效收缩，
            # 只折算推演增量，不减手中宝牌、实际进张和已完整枚举的一向听。
            weight = f.paths / (f.paths + 32)
            base = self._evaluate(replace(d, forecast=None), False).value
            value = base + weight * (value - base)
            gain *= weight
        return replace(c, gain=gain, value=value, net=value + gain)

    @staticmethod
    def _comparable(best, other, saves_bonus):
        """只准让一张进张。保住宝牌可让两张，但仍要保留至少四分之三。"""
        if (other.shanten != best.shanten or not other.copies
                or other.copies < best.copies - (2 if saves_bonus else 1)
                or other.copies < .75 * best.copies):
            return False
        a, b = best.forecast, other.forecast
        if not a or not b:
            return True
        if b.ready3 + .04 < a.ready3:
            return False
        if not a.entry or not b.entry:
            return True
        return (b.entry.dead <= a.entry.dead and b.entry.furiten <= a.entry.furiten
                and max(b.entry.ron, b.entry.tsumo) >= .85 * max(a.entry.ron, a.entry.tsumo))

    def faster_entry(self, best, other):
        """只在进听更快、实际和牌机会和两摸打点不减时复核宽听溢价。"""
        if (self.depth != 1 or self.locked or self.turns < 2 or not self.payers
                or self.flow.declared or other.shanten != 1 or other.copies <= best.copies
                or not best.forecast or not other.forecast):
            return False
        a, b = best.forecast.entry, other.forecast.entry
        if (not a or not b or not b.draw_pairs or b.draw_pairs < a.draw_pairs
                or b.ron_pairs < a.ron_pairs or b.draw_points < a.draw_points
                or b.furiten > a.furiten or b.dead > a.dead):
            return False

        # 不以更快为由多切宝牌。
        def premium(d):
            return self.table.dora.count(self.ids[d.index]) + self.hand[d.index].startswith("0")

        return premium(other) <= premium(best)

    def _prefer_entry(self, rows):
        best, top = rows[0]
        if not best.forecast or not best.forecast.entry or not top.gain:
            return None
        margin = self.entry_margin(top.net)
        for i, (d, c) in enumerate(rows[1:], 1):
            if top.net - c.net > 2 * margin:
                break
            if not self.faster_entry(best, d) or c.gain < .85 * top.gain:
                continue
            # 五巡收益已经体现了听口。较窄路线另有好形占比加分时，
            # 允许多一份复核余量，仍不改写原始点数及进攻分。
            higher = best.forecast.entry.bonus > d.forecast.entry.bonus
            if top.net - c.net <= (2 if higher else 1) * margin:
                return i
        return None

    @staticmethod
    def entry_margin(net):
        return max(8., .04 * net)

    def _close_cut(self, rows):
        """已过一发时只在进攻近似等价的未听小牌里决胜，不引入退向听候选。"""
        best, top = rows[0]
        p = self.position
        threats = [r for r in p.active if r.sideways]
        if (not threats or not self.payers or self.locked
                or any(len(r.river) < 2 or r.declaration not in tiles._IDS
                       or r.declaration not in r.river for r in threats)):
            return None
        safe = frozenset.intersection(*(r.safe for r in threats))
        cut = self.ids[best.index]
        if cut in safe or self._large(best):
            return None
        premium = cut in self.table.dora or top.tile.startswith("0")
        margin = min(80., max(8., .04 * top.net))
        keep = rivals = None
        for i, (d, c) in enumerate(rows[1:], 1):
            gap = top.net - c.net
            if gap > margin:
                break
            saves_bonus = (premium and self.ids[d.index] not in self.table.dora
                           and not c.tile.startswith("0"))
            if not self._comparable(best, d, saves_bonus):
                continue
            if self.ids[d.index] in safe:
                return i, "现物优先"
            # 两张都非现物时，只在几乎同分且预计风险也更低时免拆宝牌。
            if saves_bonus and gap <= margin / 4 and keep is None:
                if rivals is None:
                    rivals = tuple(self.model.read(r, p) for r in threats)
                    risk = self.model.risk(cut, rivals, self.seen, p, red=top.tile.startswith("0"))
                if self.model.risk(self.ids[d.index], rivals, self.seen, p).loss < risk.loss:
                    keep = i, "保留宝牌"
        return keep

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
        ordered = rust_attack.order(self, rows, candidates, bool(rivals))
        if ordered is not None:
            rows, mode = ordered
        else:
            mode = self._rank(rows, candidates, rivals)
        # 在原生与 Python 排序后共用一次检查，不改变听牌、避让和应急路径。
        if (mode in ("大果进攻", "进张优先") and len(rows) > 1
                and self.depth in (1, 2) and 3 in self.counts):
            from daguo_search import keep_triplet

            index = keep_triplet(self, rows)
            if index is not None:
                rows.insert(0, rows.pop(index))
                mode = "保留暗刻"
        if self.depth and not self.locked and self.payers and self.flow.wall <= END_WALL:
            mode = self._endgame(rows) or mode
        d, c = rows[0]
        if not self.depth and d.forecast and self.turns < 5:
            # 共享听牌预测默认为五摸，给大果的结果改用当前真正可摸的次数。
            draw = sum(w[2] for w in d.forecast.waits if w[4])
            points = sum(w[2] * w[4] for w in d.forecast.waits)
            _, win = distribution([draw], sum(self.stock), self.turns)
            d = replace(d, forecast=replace(d.forecast, tsumo5=win,
                                             gain5=win * points / max(1, draw)))
        scored = None if self.depth else all(x.forecast is not None for x, _ in candidates)
        plan = Plan(mode, c.action == "立直", c,
                    tuple(alt for _, alt in rows[1:4]), rivals, by_seat.get(d.index, ()), 0,
                    waits_scored=scored)
        return replace(d, score=c.net, danger=c.chance, plan=plan)

    def _rank(self, rows, candidates, rivals):
        """未启用原生排序或候选超出接口范围时保留原规则。"""
        if not self.depth and all(d.forecast for d, _ in candidates):
            compare = not self.locked and any(declare and any(w[3] for w in d.forecast.waits)
                                              for d, declare in candidates)

            def rank(row):
                d, c = row
                priority = (self.waits.priority(c.net, d.forecast.waits, c.action == "立直")
                            if compare else self.waits.playable(c.net, d.forecast.waits))
                return self.waits.rank(priority, d.copies, self.ids[d.index], c.tile.startswith("0"))
            rows.sort(key=rank, reverse=True)
        else:
            # 计分超时仍保留原先已核实的振听判断。未听牌的候选均无此标记。
            rows.sort(key=lambda row: (not row[0].furiten, row[1].net), reverse=True)
        mode = "避一发" if rivals else "大果进攻"
        if self.depth and not rivals and len(rows) > 1:
            choice = self._close_cut(rows)
            if choice:
                index, mode = choice
                rows.insert(0, rows.pop(index))
            elif self.depth == 1:
                index = self._prefer_entry(rows)
                if index is not None:
                    rows.insert(0, rows.pop(index))
                    mode = "进张优先"
        return mode
