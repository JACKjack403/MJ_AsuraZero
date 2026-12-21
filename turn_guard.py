"""对照本巡计划核验移动后的牌面和出牌后的余牌。"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

import vision
from buttons import buttons
from discard_priority import reader
from faces import crops
from handlayout import bright_tiles, layout


@dataclass(frozen=True)
class Discard:
    xs: tuple
    hand: tuple
    pick: int
    riichi: bool = False

    @property
    def tile(self):
        return self.hand[self.xs.index(self.pick)]

    def _aligned(self, frame):
        # 客户端与网页悬停时仅目标牌抬起，网页基准约 23 像素。
        # 根据真实上沿还原这一列，不能拿旧帧补牌。
        x = self.pick
        band = frame[433:474, x-16:x+17].min(axis=2).astype(np.int16)
        edge = (band[2:] - band[:-2] > 24).mean(axis=1)
        ys = np.flatnonzero((edge > 0.7) & (band[2:].mean(axis=1) > 135))
        if not len(ys):
            return frame
        lift = 467 - (435 + int(ys[-1]))
        if not 5 <= lift <= 32:
            return frame
        aligned = frame.copy()
        aligned[461:540, x-22:x+23] = frame[461-lift:540-lift, x-22:x+23]
        return aligned

    def matches(self, frame):
        if self.tile == "?" or not vision.own(frame) or vision.exchange(frame):
            return False
        opts = buttons(frame, include_pon=True)
        if "win" in opts or "uncertain" in opts or set(opts) == {"skip"}:
            return False
        a = self._aligned(frame)
        xs = layout(a) or layout(a, packed=(len(self.xs),))
        if len(xs) != len(self.xs) or any(abs(x-y) > 3 for x, y in zip(xs, self.xs)):
            return False
        if self.riichi and self.pick not in bright_tiles(a, list(self.xs)):
            return False
        current = reader().read(crops(a, [xs[self.xs.index(self.pick)]]))[0]
        return current == self.tile

    def confirmed(self, frame):
        if frame is None or vision.own(frame) or vision.exchange(frame):
            return False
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
