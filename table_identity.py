"""仅在本局内核对牌桌连续性。点击复核只读，不积累入桌票数。"""

from collections import Counter

import cv2

import end_text
import play_read
import strategy
import vision as v


class TableIdentity:
    def __init__(self):
        self.hand = ()
        self.center = None
        self.weak = None
        self.votes = 0
        self.strip = None
        self.labels = ()

    @staticmethod
    def _center(a):
        gray = cv2.cvtColor(a[194:259, 416:502], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA)

    def _same_center(self, a):
        if self.center is None or self.center.std() < 8:
            return False
        current = self._center(a)
        return current.std() >= 8 and cv2.matchTemplate(
            current, self.center, cv2.TM_CCOEFF_NORMED)[0, 0] > .78

    def read(self, a):
        strip = a[433:540]
        if self.strip is not None and not cv2.norm(strip, self.strip, cv2.NORM_INF):
            return self.labels
        self.strip = strip.copy()
        packed = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14)
        frame, xs = play_read.drawn_layout(a, packed=packed)
        labels = play_read.hand(frame, xs) if xs else ()
        self.labels = labels if strategy.valid(labels) else ()
        return self.labels

    def observe_title(self, a, t):
        strength, x, y = v.title_evidence(a)
        if strength == 1 and v.controls(a) and not end_text.dialog_bounds(a):
            hand = self.read(a)
            if len(hand) >= 7:
                if self.weak:
                    last, left, center, previous = self.weak
                    if (0 < t-last <= .8 and abs(x-left) <= 3 and abs(y-center) <= 3
                            and hand == previous):
                        self.votes += 1
                        self.weak = t, x, y, hand
                        return
                self.weak = t, x, y, hand
                self.votes = 1
                return
        self.weak = None
        self.votes = 0

    def consensus(self, a):
        if self.votes < 3:
            return False
        strength, x, y = v.title_evidence(a)
        _, left, center, hand = self.weak
        return (strength == 1 and abs(x-left) <= 3 and abs(y-center) <= 3
                and self.read(a) == hand)

    def remember(self, a):
        labels = self.read(a)
        if labels:
            self.hand = labels
            if self.center is None or self.center.std() < 8:
                self.center = self._center(a)

    # 仅在已有牌桌参照时判断连续性。副露后暗手越短，偶然同牌的机会越大，因此还要核对计分盘。
    def continues(self, a, session):
        if not self.hand or v.scoring_animation(a):
            return False
        fresh = self.read(a)
        if not fresh:
            return False
        if len(fresh) < 7 and not self._same_center(a):
            return False
        if fresh == self.hand:
            return True
        # 摸牌只能多出末尾一张。舍牌只能减少已发出的目标，吃碰只能留下已核验的余牌。
        if len(self.hand) % 3 == 1 and fresh[:-1] == self.hand:
            return True
        plan = session.sent_discard or session.pending_discard
        if plan and Counter(fresh) == Counter(plan.hand) - Counter([plan.tile]):
            return True
        tactics = session.tactics
        if tactics:
            call = tactics.pending_call
            if call and call.kind in ("chi", "pon") and Counter(fresh) == Counter(call.rest):
                return True
            if tuple(sorted(fresh)) in tactics.pending_pon:
                return True
        if session.exchange_submitted and len(fresh) in (13, 14) and self._same_center(a):
            return sum((Counter(fresh) & Counter(self.hand)).values()) >= 10
        return False
