"""从本轮已有的标准帧中读取右下角大号秒数和较小的黄色长考秒数。"""

from dataclasses import dataclass
import re

import cv2
import numpy as np

import end_text


@dataclass(frozen=True)
class Reading:
    seconds: int
    reserve: int | None


def read(frame):
    if not isinstance(frame, np.ndarray) or frame.shape != (562, 918, 3):
        return None
    area = frame[325:461, 634:873]
    lo = area.min(axis=2)
    white = (lo >= 142) & (area.max(axis=2) - lo < 68)
    gold = cv2.inRange(area, (0, 113, 185), (158, 255, 255)) != 0
    ink = white | gold
    stats = cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2][1:]
    digits = [(x, y, w, h) for x, y, w, h, n in stats
              if 28 <= h <= 65 and 0.17 <= w/h <= 0.98 and 0.15 < n/(w*h) < 0.86
              and 0 < y and y+h < len(area) and 26 < x < 186]
    if not digits:
        return None
    height = max(box[3] for box in digits)
    large = sorted(b for b in digits if b[3] >= height * .8)
    if len(large) > 2:
        return None
    x, y, w, h = large[-1]
    left = large[0][0]
    if x-left > h or abs(y-large[0][1]) > 5:
        return None
    right, bottom = x+w, y+h
    # 剩余时间的加号和数字必须在主数字右侧且底线接近。
    extra = [(xx, ww) for xx, yy, ww, hh, n in stats
             if right <= xx < right + 1.8*h and abs(yy+hh-bottom) < 0.35*h
             and .24*h <= hh <= .8*h and n > 20 and gold[yy:yy+hh, xx:xx+ww].any()]
    end = max((xx+ww for xx, ww in extra), default=right)
    pad = max(4, int(.22*h))
    region = np.s_[max(0, y-pad):bottom+pad, max(0, left-pad):end+pad]
    # 只在出现数字轮廓时跑文字识别，不调用全屏检测器。
    raw, mask = area[region], ink[region]
    samples = [raw, cv2.cvtColor((~mask).astype(np.uint8)*255, cv2.COLOR_GRAY2BGR)]
    candidates = set()
    for text, confidence in end_text._read(samples):
        match = re.fullmatch(r"([0-9]{1,2})(?:[+＋]([0-9]{1,2}))?", text)
        if not match or confidence < .87 or len(match[1]) != len(large):
            continue
        sec = int(match[1])
        reserve = int(match[2]) if match[2] is not None else None
        if sec <= 60 and (reserve is None or reserve <= 60) and bool(extra) == (reserve is not None):
            candidates.add(Reading(sec, reserve))
    return candidates.pop() if len(candidates) == 1 else None


def _gold_digits(frame):
    """只接受倒计时区域的大号金色数字，排除右侧的小号加时提示。"""
    if not isinstance(frame, np.ndarray) or frame.shape != (562, 918, 3):
        return False
    area = frame[363:452, 670:785]
    gold = cv2.inRange(area, (0, 113, 185), (158, 255, 255))
    if cv2.countNonZero(gold) < 110:
        return False
    digits = [box for box in cv2.connectedComponentsWithStats(gold)[2][1:]
              if 35 <= box[3] <= 65 and 8 <= box[2] <= 56 and box[4] >= 110
              and 0 < box[0] and box[0] + box[2] < area.shape[1]]
    return len(digits) if len(digits) in (1, 2) else 0


def reserve_active(frame):
    count = _gold_digits(frame)
    if not count:
        return False
    # 仅凭金色光效或读秒旁的小号 +20 不授权点击。
    try:
        value = read(frame)
    except Exception:
        # 无法核验读秒时保留常规流程，由 Session.read_clock 记录异常和退避。
        return False
    return value is not None and value.reserve is None and len(str(value.seconds)) == count


class Countdown:
    """读数只会缩短等待，读不到时仍按本地时间操作。"""

    def __init__(self):
        self.phase = None
        self.last = None
        self.deadline = None
        self.next_read = 0
        self.reserve_limit = None
        self.in_reserve = False

    def update(self, frame, t, phase):
        if phase != self.phase:
            self.__init__()
            self.phase = phase
        if not phase or t < self.next_read:
            return None
        self.next_read = t + .24
        value = read(frame)
        if value is None or value == self.last:
            return None
        # 1 + 20 变为金色 20 是进入长考。同一阶段的普通数字仍不能向上跳。
        gold = value.reserve is None and _gold_digits(frame) == len(str(value.seconds))
        transition = (gold and not self.in_reserve and self.reserve_limit is not None
                      and value.seconds <= self.reserve_limit and self.last is not None
                      and self.last.seconds <= 3)
        if self.last and value.seconds > self.last.seconds and not transition:
            return None
        if self.in_reserve and value.reserve is not None:
            return None
        if value.reserve is not None:
            self.reserve_limit = value.reserve
        if transition or (gold and self.last is None):
            self.in_reserve = True
        self.last = value
        # 同一阶段只收紧截止时刻，避免动画重读同一秒数时不断延长可用时间。
        self.deadline = min(t + value.seconds, self.deadline or float("inf"))
        return value

    def urgent(self, t):
        return self.in_reserve or (self.deadline is not None and self.deadline - t <= 2.0)
