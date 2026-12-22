"""只在按下之前处理当前巡的目标牌复核失败。"""

from collections import Counter

import discard_priority
from play_policy import TurnPolicy
import tiles
from window import Halt


class DiscardRecovery:
    def __init__(self):
        self.misses = Counter()
        self.excluded = set()
        self.reference = None
        self.deadline = None
        self.saved = set()

    def shorten(self, deadline):
        self.deadline = deadline if self.deadline is None else min(self.deadline, deadline)

    def check(self, t):
        if self.deadline is not None and t >= self.deadline:
            raise Halt("出牌复核已到安全时限，停止尝试，请手动接管")

    def failed(self, plan, t, urgent):
        self.check(t)
        self.shorten(t + (1.1 if urgent else 1.8))
        i = plan.xs.index(plan.pick)
        self.reference = plan
        self.misses[i] += 1
        if urgent or self.misses[i] >= 2:
            self.excluded.add(i)
        if len(self.excluded) >= 3 or sum(self.misses.values()) >= 5:
            raise Halt("多个牌位连续复核失败，停止尝试，请手动接管")

    def alternate(self, plan, tactics, original, bright=None):
        """仅排除本巡失败的位置。保留红五、食替和立直限制。"""
        if not self.misses:
            return plan.pick
        previous = self.reference
        if (len(previous.xs) != len(plan.xs)
                or any(abs(x-y) > 3 for x, y in zip(previous.xs, plan.xs))
                or any(a != b and "?" not in (a, b) for a, b in zip(previous.hand, plan.hand))):
            raise Halt("备选出牌前手牌发生变化，请手动接管")
        allowed = [i for i, (x, tile) in enumerate(zip(plan.xs, plan.hand))
                   if i not in self.excluded and tile in tiles._IDS
                   and (not tactics or tiles._IDS[tile] not in tactics.blocked)
                   and (not plan.riichi or (bright and x in bright))]
        if not allowed:
            raise Halt("没有可核验的其他合法出牌位置，请手动接管")
        same = [i for i in allowed if i not in self.misses and plan.hand[i] == previous.tile]
        if same:
            self.excluded.add(previous.xs.index(previous.pick))
            return plan.xs[same[0]]
        if plan.xs.index(plan.pick) in allowed:
            return plan.pick
        if tactics:
            policy = TurnPolicy.capture(tactics)
            candidates = policy.table.allowed(allowed)
            if not candidates:
                raise Halt("没有可核验的合法备选牌，请手动接管")
            decision = policy.decide(deep=False, allowed=candidates, locked=plan.riichi)
            index = decision.index if decision else tiles.choose_discard(list(plan.hand), candidates)
        else:
            choices = discard_priority.candidates(original, plan.xs, bright=[plan.xs[i] for i in allowed])
            index = next((i for i in allowed if plan.xs[i] in choices), None)
        if index not in allowed:
            raise Halt("备选出牌未通过合法性检查，请手动接管")
        return plan.xs[index]
