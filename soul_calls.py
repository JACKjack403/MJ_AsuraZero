"""魂天吃碰判断。只评估已核实的唯一组合，跳过和鸣牌使用同一份可见库存。"""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import rust_policy
import soul_opponents
import strategy as ai
import tiles
from soul import Entry, Search, State, routes
from soul_defense import wait_income
from soul_endgame import draw_values
from soul_score import Table, red_tiles
from table_state import SEATS


@dataclass(frozen=True)
class Line:
    depth: int
    outs: tuple
    copies: int
    value: float
    routes: tuple
    live: int = 0
    waits: tuple = ()
    entry: Entry | None = None

    def summary(self):
        return (self.depth, self.copies, self.live, self.routes, round(self.value))


class Comparison:
    def __init__(self, t, wall, deadline):
        p = t.position
        self.deadline = deadline
        # 鸣牌会打断一发。大果只看鸣后实际能和的速度和点数。
        self.attack = t.level == ai.DAGUO
        self.rivals = () if self.attack else tuple(soul_opponents.read(r, p) for r in p.active)
        self.payers = p.opponents if p.opponents is not None else len(p.active)
        # 跳过后按出牌座位确定下次自摸，吃碰后要等其余在场玩家走完一圈。
        order = [seat for seat in SEATS[:3] if seat not in p.retired]
        ahead = min(self.payers, order.index(p.last[0]))
        self.pass_turns = min(5, (wall + self.payers - ahead) // (self.payers + 1))
        self.call_turns = min(5, wall // (self.payers + 1))
        self.extra_throws = wall % (self.payers + 1) if self.call_turns < 5 else 0
        self.pass_throws = min(self.payers * self.pass_turns, wall - self.pass_turns)
        self.late = not self.attack and 0 < wall <= 2 * (self.payers + 1)
        self.draw_bonus = 0.
        if self.late:
            points, places = draw_values(self.rivals, self.payers, p.scores)
            self.draw_bonus = (points[1] - points[0] + places[1] - places[0]) * (
                .8 if wall <= self.payers else .55)
        self.pressure = max((r.ready for r in self.rivals), default=0.)
        self.past = frozenset(tiles._IDS[x] for x in (*t.river, *p.own, *p.own_called)
                              if x in tiles._IDS)
        self.counts = tiles._parse(t.hand)[1]
        # 吃碰仅移动已可见的牌。不可将新副露、舍牌和手牌再扣一遍。
        self.left = ai._stock(self.counts, t.river, t.shown, p)
        self.seen = tuple(4 - n for n in self.left)
        sent = tiles._parse(t.sent)[1]
        visible = tiles._parse(x for r in p.rivals for row in (r.river, *r.groups) for x in row)[1]
        self.stock = tuple(max(0, n - max(0, s - v)) for n, s, v in zip(self.left, sent, visible))
        self.riichi = not p.scores or p.scores[-1] >= 1000
        self.p = p
        self.risks = {}

    def risk(self, tile, red=False):
        if self.attack:
            return soul_opponents.Risk(0., 0., ())
        if (tile, red) not in self.risks:
            self.risks[tile, red] = soul_opponents.risk(
                tile, self.rivals, self.seen, self.p, red=red)
        return self.risks[tile, red]

    def reserve(self, counts):
        if self.attack:
            return 0
        return min(3, sum(n for i, n in enumerate(counts) if n and self.risk(i).loss < 75))

    def assess(self, search, root, outs, *, calling):
        """听牌逐张计番符，一向听按有役进张折算。远手只给确定路线有限的速度分。"""
        search.check()
        depth, base, table = root.depth, root.base, search.table
        turns = self.call_turns if calling else self.pass_turns
        names, _ = routes(base, table, depth)
        n = sum(self.stock[i] for i in outs)
        if not depth:
            w = search.wait(root, False)
            ron = sum(r[1] for r in w.details if r[3])
            exposed = tiles._parse(x for _, group in table.melds for x in group)[1]
            formal = any(base[i] + exposed[i] < 4 for i in outs)
            if calling and not ron and not (formal and self.late):
                return None
            _, gain, _ = wait_income(w.details, sum(self.stock), self.payers, turns, self.p.dora,
                                     extra_throws=self.extra_throws if calling else 0)
            if not calling and table.closed and self.riichi and turns > 1:
                # 跳过还可在下巡立直。先保留门清的选项价值，扣除锁手代价。
                declared = search.wait(root)
                if declared.ron:
                    miss, later, _ = wait_income(declared.details, sum(self.stock), self.payers,
                                                 turns - 1, self.p.dora, .65)
                    gain = max(gain, later - 300 * miss)
            value = gain + 12 * w.live + 35 * w.wide(base, search.need)
            if formal:
                value += self.draw_bonus
            yaku = tuple(sorted({y for row in w.details if row[3] for y in row[9]}))
            copies = w.live if w.live else sum(self.left[i] for i in outs)
            return Line(0, outs, copies, value, yaku or names, ron, waits=w.details)

        if not n or not turns:
            return None if calling else Line(depth, outs, n, 0., names)
        if depth == 1:
            f = search.project(root, 0, False)
            playable = f.entry.yaku
            if calling and not playable:
                return None
            # 未来门清立直有锁手成本，荣和还受他家防守影响。
            closed = table.closed and self.riichi
            ron_factor = .45 if closed else .68
            throws = turns * self.payers if calling else self.pass_throws
            speed = n if table.closed else playable
            calls = []
            if not table.closed:
                for i in outs:
                    if base[i] >= 2:
                        child = search.next_state(root, i, 0)
                        if child and search.wait(child).ron:
                            calls.append(self.stock[i])
            value = (rust_policy.soul_entry(f, turns, throws, closed, speed, self.draw_bonus,
                                            n, sum(self.stock), calls)
                     if rust_policy.enabled() else None)
            if value is None:
                value = (f.gain5 * turns + ron_factor * throws * f.ron5) * turns / 25
                if closed:
                    value -= 140 * f.ready3 * turns / 5
                # 开放手可再鸣。只有能导向实际有役听牌的进张才计入。
                value += (7 * speed + 60 * f.ready3 + 50 * f.entry.bonus) * turns / 5
                for live in calls:
                    value += 9 * live * turns / 5
                if self.late:
                    value += self.draw_bonus * min(1., n * turns / max(1, sum(self.stock)))
            return Line(1, outs, n, value, names, playable, entry=f.entry)

        # 两向听只放行有明确手役的路线。役牌后付须有活对子，宝牌本身不算役。
        shown = [tiles._IDS[x] for _, group in table.melds for x in group]
        fixed = any(base[i] >= 3 or shown.count(i) >= 3 for i in table.honors)
        pending = any(base[i] == 2 and self.left[i] for i in table.honors)
        plan = fixed or pending or any(x in names for x in ("对对和", "断幺九", "混一色", "清一色"))
        if calling and (not plan or self.pressure >= .5 or self.late):
            return None
        bonus = sum(base[i] + shown.count(i) for i in table.dora) + len(root.reds)
        bonus += sum(x.startswith("0") for _, group in table.melds for x in group)
        value = (4 * n + 40 * fixed + 16 * pending + 22 * bonus + 25 * table.closed) / (depth - 1)
        return Line(depth, outs, n, value, names)

    def options(self, t, call, before):
        names = call.rest
        ids, counts = tiles._parse(names)
        need = (len(names) - 2) // 3
        table = Table.read(self.p, (*t.melds, (call.kind, call.meld)))
        search = Search(table, need, self.deadline, False)
        cuts = {}
        for j, tile in enumerate(ids):
            if tile in call.forbidden or tile in t.blocked:
                continue
            if tile not in cuts or names[cuts[tile]].startswith("0"):
                cuts[tile] = j
        choices = []
        for tile, j in cuts.items():
            search.check()
            base = tiles._remove(counts, tile)
            depth = ai.distance(base, need)
            if depth > min(2, before.depth):
                continue
            outs = ai._outs(base, need, depth, self.stock)
            risk = self.risk(tile, names[j].startswith("0"))
            choices.append((depth, risk.loss, -sum(self.stock[i] for i in outs), j, base, outs))
        if not choices:
            return
        # 与执行层保听一致。全算合法听口，未听牌时只推演进张较多和风险最低的候选。
        best_depth = min(row[0] for row in choices)
        choices = sorted((r for r in choices if r[0] == best_depth), key=lambda r: (r[2], r[1]))
        if best_depth and len(choices) > 4:
            safe = min(choices, key=lambda r: r[1])
            choices = choices[:3] + ([safe] if safe not in choices[:3] else [choices[3]])
        reserve = self.reserve(self.counts)
        for depth, loss, _, j, base, outs in choices:
            root = State(base, self.left, self.stock, self.past | {ids[j]},
                         red_tiles(names[:j] + names[j+1:]), depth)
            line = self.assess(search, root, outs, calling=True)
            if not line or (before.depth == 0 and not line.live):
                continue
            # 当下要打出的危险牌、失去的安全张和手牌缩短均有代价。
            remains = self.reserve(base)
            risk = self.risk(ids[j], names[j].startswith("0"))
            native = (rust_policy.call_cost(reserve, remains, self.pressure, loss, self.p.lead,
                                            risk.chance, line.value, depth, before.depth)
                      if rust_policy.enabled() else None)
            if native is not None:
                cost, score, refuse = native
                if refuse:
                    continue
            else:
                safety = max(0, reserve - remains) * (12 + 95 * self.pressure)
                cost = loss * (1.4 if self.p.lead > 0 else 1.) + safety + 18 + 60 * self.pressure
                cost += risk.chance * max(0., line.value)
                if self.pressure >= .77 and depth:
                    continue
                if depth == before.depth:
                    cost += 45
                score = line.value - cost
            d = ai.Decision(j, depth, outs, line.copies, bool(not depth and root.past.intersection(outs)),
                            score)
            yield call.with_discard(d), line, cost, d


# 把不鸣牌也作为一条路线。吃碰的收益要计入鸣牌后必须打出的一张牌及后续牌形。
def compare(t, calls, wall, deadline, *, adjust=None):
    need = (len(t.hand) - 1) // 3
    if (not wall or len(t.melds) != 4 - need
            or Counter(x for _, g in t.melds for x in g) != Counter(t.shown)):
        return None, (("reason", "缺少完整牌组或牌山已空"),)
    if t.level == ai.DAGUO:
        from daguo_calls import CallComparison

        ctx = CallComparison(t, wall, deadline)
    else:
        ctx = Comparison(t, wall, deadline)
    base = ctx.counts
    depth = ai.distance(base, need)
    if depth > 3:
        return None, (("reason", "距离听牌过远"),)
    search = Search(Table.read(t.position, t.melds), need, deadline, ctx.riichi)
    root = State(base, ctx.left, ctx.stock, ctx.past, red_tiles(t.hand), depth)
    before = ctx.assess(search, root, ai._outs(base, need, depth, ctx.stock), calling=False)
    choices = [row for c in calls for row in ctx.options(t, c, before)]
    if perf_counter() >= deadline:
        raise TimeoutError
    if not choices:
        return None, (("pass", before.summary()), ("reason", "没有合适的合法舍牌"))
    extra = ()
    if adjust is not None:
        choices, extra = adjust(t, wall, deadline, before, choices, ctx)
    result = rust_policy.call_best(before, choices) if rust_policy.enabled() else None
    if result is not None:
        (call, line, cost, d), take = result
    else:
        call, line, cost, d = max(choices, key=lambda x: (x[3].score, x[1].live, x[3].index))
        take = d.score > before.value
    report = (("pass", before.summary()), ("kind", call.kind), ("discard", call.plan.tile),
              ("after", line.summary()), ("cost", round(cost)), ("margin", round(d.score - before.value)))
    return (call if take else None), report + extra
