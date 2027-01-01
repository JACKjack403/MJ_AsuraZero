"""魂天专用。Mortal 比较动作，修罗的支付、流局和拆听限制由原残局模型处理。"""

from dataclasses import replace
from functools import partial
from math import tanh
from time import perf_counter

import mortal_model as model
import mortal_prediction
import strategy
import tiles
from soul import Modules
from soul_endgame import Endgame
from soul_exit import ExitPolicy
from soul_stage4 import StageFour, exchange, respond


def refine_exchange(t, picks, deadline):
    """推荐组合会送出成组牌或宝牌时，再和不受推荐限制的原魂天方案比较。"""
    dora = t.position.dora if t.position else ()
    ids, counts = tiles._parse(t.hand)

    def cost(indices):
        sent = sorted(ids[i] for i in indices)
        sequence = (
            sent[2] < 27
            and sent[0] // 9 == sent[2] // 9
            and sent[0] + 1 == sent[1] == sent[2] - 1
        )
        bonus = sum(dora.count(ids[i]) + t.hand[i].startswith("0") for i in indices)
        return bonus, 3 - len(set(sent)) + int(sequence)

    current = cost(picks)
    if current == (0, 0) or perf_counter() + 0.015 >= deadline:
        return picks
    try:
        alt = exchange(t, (), deadline - 0.004)
    except TimeoutError:
        return picks
    if not alt or cost(alt) >= current:
        return picks

    def depth(indices):
        return strategy.distance(tiles._remove(counts, *(ids[i] for i in indices)), 4)

    return alt if depth(alt) <= depth(picks) else picks


def aggression(p):
    # 风格系数，并非和牌概率。未识别退场座位时保留仍可能在场的威胁。
    push = {3: 1.0, 2: 0.95, 1: 0.85}.get(p.opponents, 0.85)
    # 只按与末位的差距加速。领先时仍争取快速离场，危险度另算。
    if len(p.scores) == 4 and p.scores[3] < min(p.scores[:3]):
        push += 0.10
    if sum(r.sideways for r in p.active) >= 2:
        push *= 0.55
    return push


def shortlist(request, deadline, roots, battle):
    """在推演截断之前比较所有同向听选择。首巡没有牌桌时只比较手牌。"""
    t = request.table
    if (
        request.locked
        or len(roots) < 2
        or not roots[0][0].shanten
        or perf_counter() + 0.008 >= deadline
        or (not battle and (t.position or t.river or t.melds or len(t.hand) != 14))
    ):
        return roots
    try:
        candidates = [(d, False) for d, _ in roots]
        obs = model.discard_obs(t, battle, candidates)
        codes = [model.action_id(t.hand[d.index]) for d, _ in roots]
        q = model.infer(obs, codes, deadline - 0.006)
        if not q:
            return roots
        peak = max(q.values())
        # 只改初筛顺序，避免在推演后重复加权。没有牌桌时保留牌效分作约束。
        score = {
            d.index: d.score - 7 * tanh((peak - q[code]) / 2)
            for (d, _), code in zip(roots, codes)
        }
        ranked = sorted(
            roots,
            key=lambda pair: (pair[0].copies > 0, score[pair[0].index]),
            reverse=True,
        )
        if battle:
            return ranked
        return [(replace(d, score=score[d.index]), root) for d, root in ranked]
    except (ValueError, KeyError, RuntimeError):
        return roots


def adjust_calls(t, wall, deadline, before, choices, ctx):
    """有役、食替、危险度和合法组合先筛过，模型只能与跳过比较。"""
    if perf_counter() + 0.005 >= deadline:
        return choices, ()
    try:
        offered = t.position.last[1]
        codes = [model.call_id(call, offered) for call, *_ in choices]
        a = model.call_obs(t, wall, before, codes)
        q = model.infer(a, [45, *codes], deadline - 0.002)
    except model.InconsistentTable:
        return choices, (("mortal", "conflict"),)
    except (ValueError, KeyError, RuntimeError):
        return choices, (("mortal", "error"),)
    if not q:
        return choices, (("mortal", "fallback"),)
    push = aggression(t.position)
    policy = ExitPolicy(t.position)

    def call_value(line, turns, extra=0):
        if line.depth == 0:
            _, useful = policy.waits(line.waits, sum(ctx.stock), turns, 1., extra)
            return (1000 + policy.last * policy.LAST_COST) * useful
        return 130 * min(1., line.live / 12) * policy.progress(line.entry)

    passing = call_value(before, ctx.pass_turns)
    adjusted = []
    for (call, line, cost, d), code in zip(choices, codes):
        # 仅奖励有实际和牌路线的提速。末巡形式听牌由流局收支决定。
        speed = 0
        if line.live and line.depth < before.depth:
            speed = (105 if line.depth == 0 else 45) * push
        elif line.depth == before.depth == 1 and line.live >= max(1, before.live):
            # 保持有役进张的前提下，同向听吃碰也可能显著拓宽后续进张。
            speed = min(45, 9 * max(0, line.copies - before.copies)) * push
        # 同时比较跳过后的听口，避免已有好听还为提速吃碰。
        taking = call_value(line, ctx.call_turns, ctx.extra_throws)
        speed += push * (taking - passing)
        if policy.last == 1 and line.live:
            if line.depth:
                speed -= 160 * (1 - policy.progress(line.entry))
            elif taking < 1e-6:
                speed -= 450
        risk = ctx.risk(tiles._IDS[call.rest[d.index]], call.rest[d.index].startswith("0"))
        penalty = policy.danger(risk.by_seat) * ctx.payers / max(1, len(ctx.rivals))
        preference = 55 * tanh((q[code] - q[45]) / 2)
        bonus = (speed + preference) * min(1.0, wall / 8) - penalty
        adjusted.append((call, line, cost, replace(d, score=d.score + bonus)))
    return adjusted, (
        ("mortal", tuple((k, round(v, 4)) for k, v in q.items())),
        ("push", push),
    )


class MortalBattle(Endgame):
    def __init__(self, *args, table, deadline, **kwargs):
        super().__init__(*args, table=table, deadline=deadline, **kwargs)
        self.snapshot = table
        self.deadline = deadline
        self.push = aggression(self.position)
        self.exit = ExitPolicy(self.position)
        self.draw_edge = 0.
        self.mortal_prediction = None
        self.prediction_checked = False

    def choose(self, candidates):
        self.q = {}
        status = "budget"
        if (
            self.wall
            and perf_counter() + 0.006 < self.deadline
            and (self.depth or all(d.forecast for d, _ in candidates))
        ):
            try:
                obs = model.discard_obs(self.snapshot, self, candidates)
                actions = [
                    model.action_id(self.hand[i]) for i in self.positions.values()
                ]
                if obs[879, 0]:
                    actions.append(37)
                self.q = model.infer(obs, actions, self.deadline - 0.004)
                status = "ok" if self.q else "fallback"
            except model.InconsistentTable:
                status = "conflict"
            except (ValueError, KeyError, RuntimeError):
                status = "error"
        if self.q:
            self.silent_ron = {
                d.index for d, declare in candidates
                if not declare and not d.shanten and d.forecast
                and any(w[1] and w[3] for w in d.forecast.waits)
            }
            if self.weight:
                self.draw_edge = self.exit.draw_edge(self.rivals)
            self.best = max(v for k, v in self.q.items() if k != 37)
        d = super().choose(candidates)
        info = (("mortal", status),)
        if self.q:
            code = model.action_id(self.hand[d.index])
            info += (
                ("mortal_prediction", "libriichi" if self.mortal_prediction is not None else "shura"),
                ("push", self.push),
                ("last_gap", self.exit.gap),
                ("discard_q", round(self.q[code], 4)),
                ("best_discard_q", round(self.best, 4)),
            )
            if 37 in self.q:
                info += (("riichi_q", round(self.q[37], 4)),)
            if self.mortal_prediction is not None:
                info += (("prediction_draws", min(self.draws, 17)),)
        return replace(d, plan=replace(d.plan, context=d.plan.context + info))

    def _evaluate(self, d, declare, retreat=False):
        row = super()._evaluate(d, declare, retreat)
        if not self.q:
            return row
        # Q 差只用于有上限的相对偏好，不直接与实际点数相加。
        advantage = self.q[model.action_id(self.hand[d.index])] - self.best
        preference = (180 if self.depth else 95) * tanh(advantage / 2)
        if declare and 37 in self.q:
            preference += 115 * tanh((self.q[37] - self.best) / 2)

        policy = self.exit
        danger = policy.danger(self.cuts[self.ids[d.index]].by_seat)
        speed = reach = win = 0.
        if not retreat and d.shanten == self.depth:
            if not d.shanten and d.forecast and (
                declare or d.index in self.silent_ron
            ):
                factor = 0.55 + 0.35 * self.threat if declare else 1.
                win, useful = policy.waits(d.forecast.waits, sum(self.stock), self.turns, factor)
                speed = useful * (1400 + policy.last * policy.LAST_COST)
                # 只有同一张切牌能默听荣和时才额外顾虑供托。普通锁手风险已在底层计入。
                if declare and not self.locked and d.index in self.silent_ron:
                    reach = policy.reach_cost(1 - win) * (0.15 + 0.45 * self.weight)
                elif not declare:
                    # 有役默听能直接离场，保留改切安全牌的自由。不奖励无役或振听。
                    ron = sum(w[1] for w in d.forecast.waits if w[3])
                    if ron:
                        value = sum(w[1] * w[3] for w in d.forecast.waits) / ron
                        mangan = value >= (12000 if self.position.dealer == "self" else 8000)
                        speed += policy.clears(value) * min(1., ron / 5) * (
                            250 * bool(policy.scores) + 190 * mangan + 125 * self.duel
                        )
            elif d.shanten == 1 and d.copies:
                f = d.forecast
                entry = f.entry if f else None
                speed = 115 * min(1., d.copies / 16)
                if entry:
                    speed += f.ready3 * (150 + 150 * entry.yaku / max(1, entry.total))
                speed *= policy.progress(entry)

        # 尾巡保留罚符跨越末位线的价值。剩余摸数少时降低对早和的偏好。
        ready = dict(self.details[d.index, declare])["ready_at_draw"]
        draw = self.weight * (1 - win) * (ready - 1) * self.draw_edge
        adjustment = (1 - row.chance) * (
            min(1., self.draws / 3) * self.push * speed + draw - reach
        ) - danger
        bonus = min(1., self.draws / 3) * preference + adjustment
        self.details[d.index, declare] += (
            ("exit_adjustment", round(adjustment, 2)),
            ("last_risk", round(danger, 2)),
            ("mortal_adjustment", round(bonus, 2)),
        )
        return replace(row, net=row.net + bonus)


class MortalSoul(StageFour):
    version = "mortal-shura-v2"

    @classmethod
    def create(cls, *, warm):
        if warm and model.session() is None:
            return StageFour()
        if warm:
            mortal_prediction.encoder()
        return cls()

    def discard(self, request, deadline):
        defense = partial(
            MortalBattle, table=request.table, deep=request.deep, deadline=deadline
        )
        prior = partial(shortlist, request, deadline)
        return self._discard(
            request,
            deadline,
            Modules(defense=defense, reserve_seconds=0.024, prior=prior),
        )

    def decide(self, request, deadline):
        if request.kind == "response":
            return respond(request, deadline, adjust=adjust_calls)
        action = super().decide(request, deadline)
        if request.kind == "exchange" and action.picks and request.recommended:
            picks = refine_exchange(request.table, action.picks, deadline)
            return replace(action, picks=picks)
        return action
