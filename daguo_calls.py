"""大果的吃碰取舍。沿用已确认的组合、食替限制、余牌核对和出牌预案。"""

from dataclasses import replace

import calls_ai
import strategy as ai
import tiles
from daguo_table import Flow
from daguo_wait import AttackSearch, WaitModel
from soul import State
from soul_calls import Comparison, Line
from soul_score import red_tiles


class CallComparison(Comparison):
    def __init__(self, t, wall, deadline):
        super().__init__(t, wall, deadline)
        source = self.p.last[0]
        self.flows = {False: Flow(self.p, wall, after=source, source=source),
                      True: Flow(self.p, wall, source=source)}
        self.pass_turns, self.call_turns = self.flows[False].turns, self.flows[True].turns
        self.searches = {}

    def _search(self, table, need, calling):
        key = table, calling
        if key not in self.searches:
            model = WaitModel(table, need, self.flows[calling])
            self.searches[key] = AttackSearch(table, need, self.deadline, self.riichi,
                                              model=model)
        return self.searches[key]

    def _ready(self, search, root, outs, calling):
        silent = search.wait(root, False)
        ron = sum(w[1] for w in silent.details if w[3])
        if calling and not ron:
            return None
        rows = ()
        if not calling and search.table.closed and self.riichi and self.pass_turns:
            declared = search.wait(root)
            if declared.ron:
                rows = declared.details
        value = search.model.ready_value(root, silent.details, rows, delayed=True)
        yaku = tuple(sorted({y for row in silent.details if row[3] for y in row[9]}))
        return Line(0, outs, silent.live, value, yaku, ron)

    def _followup(self, search, root, outs):
        """只试再吃碰一次。必须能合法打出一张，且新听口有实际荣和张。"""
        flow = search.model.flow
        if search.table.closed or search.need < 1 or flow.turns <= 1 or not flow.throws:
            return 0.
        left = sum(0 in path for path in flow.windows) / len(flow.windows)
        hand = tuple(("0" + ai.NAMES[i][1] if i in root.reds and j == 0 else ai.NAMES[i])
                     for i, count in enumerate(root.base) for j in range(count))
        benefit = 0.
        for draw in outs:
            search.check()
            options = ("chi", "pon") if left else ("pon",)
            # 假设上家打出，碰牌再按其余在场座位折算。模拟结果不能直接触发操作。
            p = replace(self.p, last=("left", ai.NAMES[draw], 0.))
            best = 0.
            for call in calls_ai.offers(hand, options, p):
                table = replace(search.table, melds=(*search.table.melds, (call.kind, call.meld)))
                after = self._search(table, search.need - 1, True)
                ids, counts = tiles._parse(call.rest)
                for cut in set(ids).difference(call.forbidden):
                    after.check()
                    base = tiles._remove(counts, cut)
                    if ai.distance(base, after.need) != 0:
                        continue
                    reds = red_tiles(call.rest)
                    child = State(base, tiles._remove(root.live, draw),
                                  tiles._remove(root.stock, draw), root.past | {cut},
                                  reds if base[cut] else reds - {cut}, 0)
                    wait = after.wait(child, False)
                    if wait.ron:
                        chance = flow.throws / flow.turns if call.kind == "pon" else left
                        # 第二次鸣牌还要等对手打出有效牌，预留一圈，不重复使用本巡。
                        quote = after.future.quote(child, wait)
                        best = max(best, chance * quote.net)
            benefit += root.live[draw] * best
        # 后续舍牌不确定，限制连续鸣牌的贡献，不让它盖过已经确认的进张。
        return min(240., .4 * benefit / max(1, sum(root.stock)))

    def assess(self, search, root, outs, *, calling):
        search.check()
        turns = self.call_turns if calling else self.pass_turns
        search = self._search(search.table, search.need, calling)
        if not root.depth:
            return self._ready(search, root, outs, calling)
        if turns < root.depth:
            return None if calling else Line(root.depth, outs, 0, 0., ())
        if root.depth > 1:
            line = super().assess(search, root, outs, calling=calling)
            if not line:
                return None
            # 远手仅在有明确役种路线时推进。高价值门清多保留一部分立直潜力。
            premium = sum(root.base[i] for i in search.table.dora) + len(root.reds)
            keep = 12 * min(3, premium) if search.table.closed and self.riichi else 0
            return replace(line, value=line.value + keep)

        f = search.project(root, 0, False)
        entry = f.entry
        if calling and not entry.yaku:
            return None
        # 和出牌共用进听分支的立直/默听估值。开放手只奖励能进有役听牌的进张。
        speed = entry.total - entry.dead if search.table.closed else entry.yaku
        income = f.gain5 + .68 * search.model.flow.payers * f.ron5
        value = income + (7 * speed + 50 * entry.bonus) * turns / 5 + 60 * f.ready3
        value += self._followup(search, root, outs) * turns / 5
        return Line(1, outs, entry.total, value, f.routes, entry.yaku)
