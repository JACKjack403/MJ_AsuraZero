"""只在按下之前处理当前巡的目标牌复核失败。"""

from collections import Counter

import discard_priority
from fast_shape import fallback_index
import tiles


class DiscardRecovery:
    def __init__(self):
        self.misses = Counter()
        self.excluded = set()
        self.reference = None
        self.deadline = None
        self.saved = set()
        self.rejections = 0
        self.resync = False
        self.sample = None
        self.final_attempt = False
        self.reported = False

    def shorten(self, deadline):
        self.deadline = deadline if self.deadline is None else min(self.deadline, deadline)

    def check(self, t):
        return (not self.resync and not self.exhausted
                and (self.deadline is None or t < self.deadline))

    @property
    def exhausted(self):
        return self.rejections >= 5 or len(self.excluded) >= 3

    def observe(self, t, xs, hand, *, verified_at=None):
        """每次恢复都需要两帧一致的完整手牌。允许重读时仍累计本巡的按前失败次数。"""
        previous, self.sample = self.sample, None
        if (self.exhausted or (self.final_attempt and verified_at is None) or len(xs) != len(hand) or not xs
                or any(label not in tiles._IDS for label in hand) or max(tiles._parse(hand)[1]) > 4):
            return False
        self.sample = t, tuple(xs), tuple(hand)
        if not previous:
            return False
        before, old_xs, old_hand = previous
        if (not 0 < t-before <= .8 or tuple(hand) != old_hand
                or any(abs(x-y) > 3 for x, y in zip(old_xs, xs))):
            return False
        self.final_attempt = True
        self.resync = False
        self.reference = self.sample = None
        self.excluded.clear()
        self.misses.clear()
        # 帧间隔仍按取图起点核对。允许重读时，从完整读牌后开始计算按下前的复核窗口。
        self.deadline = (t if verified_at is None else verified_at) + 1.1
        return True

    # 失败按本巡计划累计。一次读不清与连续被拒的处理不同，不能每次复读都重置期限。
    def failed(self, plan, t, urgent, *, unread=True):
        # 按下前回合灯、牌桌标识或整手失败也占用移动次数，但不据此换牌。
        self.rejections += 1
        self.shorten(t + (1.1 if urgent else 1.8))
        if self.final_attempt:
            self.resync = True
        if not unread:
            return
        i = plan.xs.index(plan.pick)
        self.reference = plan
        self.misses[i] += 1
        if urgent or self.misses[i] >= 2:
            self.excluded.add(i)

    # 原位置不可用时只在已核验的备选中换位。改选后的牌还要重新经过出牌复核。
    def alternate(self, plan, tactics, original, bright=None):
        """仅排除本巡失败的位置。保留红五、食替和立直限制。"""
        if not self.misses:
            return plan.pick
        previous = self.reference
        if (len(previous.xs) != len(plan.xs)
                or any(abs(x-y) > 3 for x, y in zip(previous.xs, plan.xs))
                or any(a != b and "?" not in (a, b) for a, b in zip(previous.hand, plan.hand))):
            return None
        allowed = [i for i, (x, tile) in enumerate(zip(plan.xs, plan.hand))
                   if i not in self.excluded and tile in tiles._IDS
                   and (not tactics or tiles._IDS[tile] not in tactics.blocked)
                   and (not plan.riichi or (bright and x in bright))]
        if not allowed:
            return None
        same = [i for i in allowed if i not in self.misses and plan.hand[i] == previous.tile]
        if same:
            self.excluded.add(previous.xs.index(previous.pick))
            return plan.xs[same[0]]
        if plan.xs.index(plan.pick) in allowed:
            return plan.pick
        if tactics:
            # 此时已经用过一次移动/取图，不能在输入线程重开一次没有截止时间的决策。
            if plan.riichi:
                ready = tiles.riichi_discards(plan.hand)
                allowed = [i for i in allowed if i in ready]
            index = fallback_index(plan.hand, allowed, (), shown=tactics.shown, melds=tactics.melds,
                                   level=getattr(tactics, "level", None),
                                   river=tactics.river, position=tactics.position)
        else:
            choices = discard_priority.candidates(original, plan.xs, bright=[plan.xs[i] for i in allowed])
            index = next((i for i in allowed if plan.xs[i] in choices), None)
        if index not in allowed:
            return None
        return plan.xs[index]
