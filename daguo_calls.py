"""大果的吃碰取舍。沿用已确认的组合、食替限制、余牌核对和出牌预案。"""

from dataclasses import replace

import calls_ai
import rust_policy
import strategy as ai
import tiles
from daguo_reads import Reads
from daguo_table import Flow
from daguo_value import DiscardValue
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
        self.snapshot = t
        self.reads = Reads(self.p, t.river, self.stock, self.left, self.counts)

    def _search(self, table, need, calling):
        key = table, calling
        if key not in self.searches:
            t = self.snapshot
            pricing = DiscardValue(table, self.p, self.stock, t.hand, t.river, t.shown, t.sent)
            model = WaitModel(table, need, self.flows[calling], pricing, self.reads)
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
        if calling:
            # 吃碰后的好形必须两侧都能荣和。单侧有役只按实得张数奖励速度。
            kinds = sum(bool(w[1] and w[3]) for w in silent.details)
            physical = sum(w[1] for w in silent.details)
            native = (rust_policy.call_ready(value, kinds, ron, physical, search.model.flow.throws)
                      if rust_policy.enabled() else None)
            if native is not None:
                value = native
            elif kinds >= 2 and ron >= 5:
                value += min(85., 9 * ron) * min(1., search.model.flow.throws / 3)
            elif ron <= 2:
                value -= min(40., .07 * max(0., value))
            if native is None and ron < physical:
                # 片和仍按真实和牌点数进攻，只扣依赖特定一侧的灵活性。
                value -= min(120., .20 * max(0., value)) * (1 - ron / physical)
        yaku = tuple(sorted({y for row in silent.details if row[3] for y in row[9]}))
        return Line(0, outs, silent.live, value, yaku, ron)

    @staticmethod
    def _open_speed(search, root, outs):
        """复用直接进听的计分。双碰只有役牌侧能和时，按有役侧占比计速度。"""
        speed = 0.
        for draw in outs:
            search.check()
            child = search.next_state(root, draw, 0)
            if not child:
                continue
            details = search.wait(child).details
            physical = sum(w[1] for w in details)
            if physical:
                speed += root.stock[draw] * sum(w[1] for w in details if w[3]) / physical
        return speed

    # 鸣牌后首轮进张相同的候选，仍可能在下一步听口和打点上拉开差距。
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
                reds = red_tiles(call.rest)
                for cut in set(ids).difference(call.forbidden):
                    after.check()
                    base = tiles._remove(counts, cut)
                    if ai.distance(base, after.need) != 0:
                        continue
                    child = State(base, tiles._remove(root.live, draw),
                                  tiles._remove(root.stock, draw), root.past | {cut},
                                  reds if base[cut] else reds - {cut}, 0)
                    wait = after.wait(child, False)
                    if wait.ron:
                        chance = flow.throws / flow.turns if call.kind == "pon" else left
                        # 第二次鸣牌还要等对手打出有效牌，预留一圈，不重复使用本巡。
                        quote = after.future.quote(child, wait)
                        width = sum(w[1] for w in wait.details if w[3])
                        best = max(best, chance * quote.net * min(1.15, .75 + .07 * width))
            live = root.stock[draw] + (root.live[draw] - root.stock[draw]) * flow.payers / 3
            benefit += live * self.reads.ron[draw] * best
        # 后续舍牌不确定，限制连续鸣牌的贡献，不让它盖过已经确认的进张。
        return min(240., .4 * benefit / max(1, sum(root.stock)))

    def _honor(self, search, root):
        """役牌碰成后，按留下的实际宝牌奖励兑现速度，不奖励已经打掉的宝牌。"""
        table = search.table
        kind, group = table.melds[-1]
        if kind != "pon" or tiles._IDS[group[0]] not in table.honors:
            return 0.
        pricing = search.model.value
        premium = sum(root.base[i] + pricing.fixed[i] for i in table.dora) + len(root.reds)
        premium += sum(x.startswith("0") for _, g in table.melds for x in g)
        # 役牌加三宝已达满贯。第一枚放过后至多还有一枚。
        first = self.left[tiles._IDS[group[0]]] == 1
        return (12 + 11 * min(3, premium) + 25 * (premium >= 3) + 6 * first)

    # 比较时保留 calling 标记。副露改变门清条件，不能把原有立直收益带入副露路线。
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
            table = search.table
            premium = sum(root.base[i] for i in table.dora) + len(root.reds)
            speed = self._honor(search, root) if calling and line.copies else 0.
            if calling and "役牌" in line.routes:
                fixed = search.model.value.fixed
                certain = any(root.base[i] >= 3 or fixed[i] >= 3 for i in table.honors)
                if not certain:
                    remaining = sum(root.live[i] for i in table.honors if root.base[i] == 2)
                    premium += sum(fixed[i] for i in table.dora)
                    premium += sum(x.startswith("0") for _, g in table.melds for x in g)
                    # 门清两向听以上只靠最后一枚役牌后付，保留立直路线。高打点仍可抢速。
                    weak = remaining == 1 and not self.snapshot.opened and premium < 3
                    if line.routes == ("役牌",) and (not remaining or weak):
                        return None
                    # 高打点活对子还能碰进。只奖励两向听的实际有效张，不把宝牌当成役。
                    if premium >= 2 and root.depth == 2 and remaining >= 2:
                        live = sum(root.live[i] for i in outs
                                   if i in table.honors and root.base[i] == 2)
                        speed += (4 + min(3, premium)) * min(2, live) * self.payers * min(1., turns / 4)
            keep = 12 * min(3, premium) if search.table.closed and self.riichi else 0
            return replace(line, value=line.value + keep + speed)

        f = search.project(root, 0, False)
        entry = f.entry
        if calling and not entry.yaku:
            return None
        # 和出牌共用进听分支的立直/默听估值。开放手只奖励能进有役听牌的进张。
        speed = (entry.total - entry.dead if search.table.closed
                 else self._open_speed(search, root, outs))
        honor = self._honor(search, root) if calling else 0.
        followup = self._followup(search, root, outs)
        value = (rust_policy.call_entry(f, search.model.flow.payers, speed, turns, calling,
                                        honor, search.table.closed and self.riichi, followup)
                 if rust_policy.enabled() else None)
        if value is None:
            income = f.gain5 + .68 * search.model.flow.payers * f.ron5
            value = income + (7 * speed + 50 * entry.bonus) * turns / 5 + 60 * f.ready3
            if calling:
                value += honor * entry.yaku / max(1, entry.total) * turns / 5
            elif search.table.closed and self.riichi:
                # 复用已经计过番符的分支，保留门清好形立直以及平和、断幺等有役路线。
                value += min(90., 4 * entry.wide + 2 * min(entry.wide, entry.yaku)) * turns / 5
            value += followup * turns / 5
        return Line(1, outs, entry.total, value, f.routes, entry.yaku)
