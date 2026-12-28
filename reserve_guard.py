"""只处理同一提示已消耗超过五秒长考的情况。普通识别、策略和按键权限不变。"""

from dataclasses import dataclass
from time import perf_counter

import countdown
import tiles
import vision
from buttons import buttons
from play_read import drawn_layout, hand as read_hand
from turn_guard import readable


def _gold(frame):
    count = countdown._gold_digits(frame)
    if not count:
        return None
    try:
        reading = countdown.read(frame)
    except Exception:
        return None
    if (reading and reading.reserve is None and reading.seconds > 0
            and len(str(reading.seconds)) == count):
        return reading.seconds
    return None


class ReserveWatch:
    """按这次提示的实际储备计时，接入时已经消耗的时间不计入本次。"""

    def __init__(self):
        self.previous = self.start = self.initial = self.remaining = None

    def due(self, frame, t, *, reserve=None):
        if self.previous is None or t - self.previous > 2.5:
            self.start, self.initial, self.remaining = t, None, None
        self.previous = t
        seconds = _gold(frame)
        if seconds is None:
            # 常规 5 + N 只记录已有的读数，不追加文字识别。
            if self.remaining is None and reserve is not None:
                self.initial = reserve
            return None
        if self.remaining is None:
            # 只从首次见到大号金色读秒开始计时，白色常规秒数不计入长考。
            self.start = t
            if self.initial is None or not 0 <= self.initial - seconds <= 1:
                self.initial = seconds
        elif seconds > self.remaining:
            self.start, self.initial = t, seconds
        self.remaining = seconds
        if self.initial - seconds > 5 and t - self.start > 5:
            return seconds
        return None


@dataclass
class ReserveCheck:
    session: object
    kind: str
    target: tuple
    seconds: int
    own: bool
    xs: tuple = ()
    hand: tuple = ()

    def matches(self, opts):
        if "win" in opts or "skip" not in opts or ("riichi" in opts) != (self.kind == "riichi"):
            return False
        return all(abs(x-y) <= 6 for x, y in zip(self.target, opts[self.kind]))

    def __call__(self, frame):
        s = self.session
        if (not s.on_table(frame) or vision.exchange(frame) or vision.choosing_discard(frame)
                or vision.own(frame) != self.own):
            return False
        opts = buttons(frame, include_pon=True)
        if "win" in opts:
            s.prompt_win = True
        if s.prompt_win or not self.matches(opts):
            return False
        seconds = _gold(frame)
        if seconds is None or not 0 <= self.seconds - seconds <= 1:
            return False
        if self.kind == "skip":
            return True
        adjusted, xs = drawn_layout(frame)
        return (len(xs) == len(self.xs) and all(abs(x-y) <= 3 for x, y in zip(xs, self.xs))
                and read_hand(adjusted, xs, verify=True) == self.hand)


# 进入储备时间时仍要区分可和、可跳过和提示未读全。即使时间紧也要复核按下时的按钮组合。
def respond(s, frame, opts, t, xs=None):
    """仅由本次提示的临界读数授权。原动作若已发送，禁止对残影反向操作。"""
    if (not s.reserve_due or "skip" not in opts or "win" in opts or s.prompt_win
            or s.declared or s.riichi_active or s.meld_pending or s.sent_discard is not None
            or s.clicked is not None or s.tactics.call_sent_at is not None):
        return False
    if any(s.prompt_sent(key) for key in ("skip", "call", "kan", "riichi", "reserve")):
        return True
    own = vision.own(frame)
    kind = "riichi" if "riichi" in opts else "skip"
    guard = ReserveCheck(s, kind, opts[kind], s.reserve_due, own)
    if kind == "riichi":
        if not own or not xs or s.tactics.opened or s.special_started is not None:
            return True
        hand = read_hand(frame, xs, verify=True)
        if not readable(hand, len(xs)) or not any(
                i not in s.recovery.excluded and tiles._IDS[hand[i]] not in s.tactics.blocked
                for i in tiles.riichi_discards(hand)):
            return True
        guard.xs, guard.hand = tuple(xs), hand

    def perform():
        if kind == "skip":
            return s.actions.skip(guard.target, guard, False, reserve=True)
        return s.actions.act(*guard.target, verify=guard)

    # 普通复核可能已经用完探测次数，保底单独计数，成功一次即锁定。
    if not s.prompt_action("reserve", perform):
        return True
    s.prompt_probes[kind] = s.prompt_probes["reserve"]
    s.tactics.clear_prompt()
    s.log("reserve_guard", (kind, s.reserve_watch.initial, s.reserve_due))
    if kind == "skip":
        s.last_skip = perf_counter()
        if own:
            s.last_special = s.last_skip
            s.tactics.clear_read()
            s.tactics.declined = True
        s.log("skip", "本次长考已消耗超过 5 秒")
    else:
        if s.turn is None:
            s.turn = s.first = t
        s.tactics.clear_read()
        s.tactics.hand, s.tactics.xs = guard.hand, guard.xs
        s.tactics.kan = None
        s.tactics.riichi_offer = True
        s.declared = xs
        s.special_tries += 1
        s.special_started = s.last_special = perf_counter()
        s.recovery.shorten(s.last_special + 2.5)
        s.log("riichi", guard.target, True)
    return True
