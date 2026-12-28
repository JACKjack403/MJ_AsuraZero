"""用操作栏和计分盘校准网页内的牌桌。浏览器视口及 CSS 坐标仍由 web_session 核验。"""

from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

import river
import vision as v
from window import SIZE


@dataclass(frozen=True)
class Mapping:
    scale: float = 1.
    dx: float = 0.
    dy: float = 0.

    # source 将标准牌桌点投到来源画面，inverse 做反向换算。两者必须取自同一次校准。
    def source(self, x, y):
        return self.scale*x + self.dx, self.scale*y + self.dy

    def inverse(self, x, y):
        return round((x-self.dx)/self.scale), round((y-self.dy)/self.scale)

    def fits(self, points):
        for i, x, y in points:
            cx, cy = self.source(19.5, 283 + 31*i)
            if abs(x-cx) > 3 or abs(y-cy) > 3:
                return False
        return True

    def apply(self, frame):
        if self == DEFAULT:
            return frame
        matrix = np.float32([[self.scale, 0, self.dx], [0, self.scale, self.dy]])
        return cv2.warpAffine(frame, matrix, SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


DEFAULT = Mapping()


def calibrate(frame, points):
    """两处独立坐标求等比变换，再核实盘宽、盘高、字距、标题与颜色。"""
    if len(points) < 3:
        return None
    board = river.locate(frame)
    if not board:
        return None
    left = median(x for _, x, _ in points)
    k = (board.x-left) / (459-19.5)
    dx, dy = board.x-459*k, board.y-225.5*k
    if (not .92 <= k <= 1.081 or abs(dx) > 5 or abs(dy+281*(k-1)) > 5
            or max(abs(board.sx-.717*k), abs(board.sy-.717*k)) > .031):
        return None
    mapping = Mapping(k, dx, dy)
    if not mapping.fits(points):
        return None
    if abs(k-1) < .006 and abs(dx) < 1.5 and abs(dy) < 2:
        return DEFAULT
    aligned = mapping.apply(frame)
    if not v.match_name(aligned) or not v.controls(aligned):
        return None
    return mapping


class TableLayout:
    def __init__(self):
        self.mapping = DEFAULT
        self.uncertain = False
        self.reference = ()

    # 标记位置改变后旧映射不再可靠。识别使用的标准化画面和点击时的坐标变换要同步更新。
    def align(self, frame):
        points = v.toolbar(frame)
        if points:
            if points != self.reference:
                # 仅在字形位置改变时定位计分盘。开关颜色变化通常无需重新标定。
                mapping = calibrate(frame, points)
                if mapping is None and self.mapping.fits(points):
                    mapping = self.mapping
                if mapping is None and DEFAULT.fits(points):
                    mapping = DEFAULT
                if mapping is None:
                    self.uncertain = True
                    return frame
                self.mapping = mapping
                self.reference = points
            self.uncertain = False
        # 演出、弹窗和结算时操作栏会消失，沿用最近核实的变换。
        return self.mapping.apply(frame)
