"""对照本巡计划核验移动后的牌面和出牌后的余牌。"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

import vision
from buttons import buttons
from discard_priority import reader
from faces import crops
from handlayout import bright_tiles, layout


def align_hover(frame, x):
    """只用新帧还原悬停列。网页牌顶有灰边和白面，最下方的亮边会多裁掉约 5 行。"""
    band = frame[433:474, x-16:x+17].min(axis=2).astype(np.int16)
    delta = band[2:] - band[:-2]
    valid = ((delta > 24).mean(axis=1) > .7) & (band[2:].mean(axis=1) > 135)
    if not valid.any():
        return frame
    # 彩色牌背的顶边对比度较弱，西风等牌内的横笔会比顶边更亮。
    # 标准上移 23 像素且下方确有连续亮牌面时，优先使用这条顶边。
    raised = valid & (np.abs(np.arange(len(valid)) + 435 - 444) <= 2)
    if raised.any() and band[13:21].mean(axis=1).min() > 140:
        valid = raised
    edge = int(np.argmax(np.where(valid, delta.mean(axis=1), 0)))
    lift = 467 - (435 + edge)
    # 深色牌背顶边与桌布接近时，检测到的可能是下方的白面边缘。
    # 同时检查上方白面和下方牌底的落差，避免把字内横笔当成顶边。
    if not raised.any() and 16 <= lift <= 18:
        bottom = frame[510:518, x-15:x+16].min(axis=2)
        if (band[19:24].mean() > 185 and np.median(bottom[:2]) > 170
                and np.median(bottom[-3:]) < 105):
            lift = 23
    if not 5 <= lift <= 32:
        return frame
    aligned = frame.copy()
    aligned[461:540, x-22:x+23] = frame[461-lift:540-lift, x-22:x+23]
    return aligned


@dataclass(frozen=True)
class Discard:
    xs: tuple
    hand: tuple
    pick: int
    riichi: bool = False

    @property
    def tile(self):
        return self.hand[self.xs.index(self.pick)]

    def matches(self, frame):
        return self.mismatch(frame) is None

    def mismatch(self, frame):
        if self.tile == "?" or not vision.own(frame) or vision.exchange(frame):
            return "目标未知或回合变化"
        if not self.riichi and vision.choosing_discard(frame):
            return "已进入立直选牌界面"
        opts = buttons(frame, include_pon=True)
        if opts:
            return f"操作按钮待处理 {list(opts)}"
        a = align_hover(frame, self.pick)
        xs = layout(a) or layout(a, packed=(len(self.xs),))
        if len(xs) != len(self.xs) or any(abs(x-y) > 3 for x, y in zip(xs, self.xs)):
            return f"手牌布局不符 {len(self.xs)} → {len(xs)}，目标 x={self.pick}"
        if self.riichi and self.pick not in bright_tiles(a, list(self.xs)):
            return "立直候选未亮起"
        fresh = reader().read(crops(a, xs))
        current = fresh[self.xs.index(self.pick)]
        if current != self.tile:
            return f"目标 x={self.pick} 计划 {self.tile}，复读 {current}，悬停校正 {a is not frame}"
        if any(old != "?" and new != "?" and old != new for old, new in zip(self.hand, fresh)):
            return "手牌发生变化"
        return None

    def confirmed(self, frame):
        if frame is None or vision.own(frame) or vision.exchange(frame):
            return False
        return self.remaining_matches(frame)

    def remaining_matches(self, frame):
        """余牌相符可延后提醒。记账还需通过 confirmed 的回合灯检查。"""
        xs = layout(frame, packed=(len(self.hand) - 1,))
        if not xs:
            return False
        remaining = Counter(reader().read(crops(frame, xs)))
        expected = Counter(self.hand)
        expected[self.tile] -= 1
        # 允许其他未知牌，不允许目标牌数量不符或剩余位置有冲突。
        unknown = expected.pop("?", 0)
        return (
            remaining[self.tile] == expected[self.tile]
            and "?" not in remaining
            and not (expected - remaining)
            and sum((remaining - expected).values()) == unknown
        )
