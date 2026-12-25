"""繁体书法按钮的局部笔画方向。两侧笔画独立核验，忽略头像、牌桌与倒计时。"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


# 918 × 562 标准画面中的文字范围，不包含左侧倒计时。
SLOTS = {
    "selected": (580, 395, 654, 431),
    "round": (825, 503, 869, 525),
    "skip": (586, 393, 658, 428),
    "riichi": (451, 395, 519, 428),
    "single": (460, 392, 502, 431),
    "second": (323, 392, 365, 431),
}


def directions(frame, name):
    x, y, right, bottom = SLOTS[name]
    gray = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
    glyphs = []
    for glyph in np.hsplit(gray, 2):
        dx, dy = cv2.spatialGradient(glyph)
        dx, dy = dx.astype(np.float32), dy.astype(np.float32)
        bins = [np.abs(g) for g in (dx, dy, (dx+dy)*.707, (dx-dy)*.707)]
        hist = cv2.resize(cv2.merge(bins), (7, 7), interpolation=cv2.INTER_AREA)
        hist -= hist.mean()
        glyphs.append(cv2.normalize(hist, None).ravel())
    return np.array(glyphs)


@lru_cache(maxsize=1)
def _refs():
    with np.load(Path(__file__).with_name("models") / "brush_text.npz") as data:
        return dict(data)


def matches(frame, name):
    glyphs = directions(frame, name)
    scores = (_refs()[name] * glyphs).sum(axis=1)
    return bool(scores.min() >= .86)


def single(frame):
    # 必须左右两半同时通过。不用「横」之类的 OCR 近似字推断动作。
    glyph = directions(frame, "single")
    refs = _refs()
    names = [key for key in ("chi", "pon", "kan", "win")
             if (refs[key] * glyph).sum(axis=1).min() >= .86]
    return names[0] if len(names) == 1 else None


def moving_action(frame, *, warm):
    """只有跳过和首个动作在同一动画偏移下都清晰时，才采用固定按钮位置。"""
    refs = _refs()
    found = set()
    # 入场动画由右下向左上收拢。只挪采样框，不移动头像或其他按钮。
    for dy in (1, 0, 2):
        for dx in range(11):
            if not dx and not dy:
                continue
            shifted = frame[dy:, dx:]
            skip = directions(shifted, "skip")
            if (refs["skip"] * skip).sum(axis=1).min() < .93:
                continue
            glyph = directions(shifted, "single")
            for key in ("chi", "pon", "kan", "win"):
                if (refs[key] * glyph).sum(axis=1).min() >= .93:
                    found.add(key)
            if warm and (refs["riichi"] * directions(shifted, "riichi")).sum(axis=1).min() >= .93:
                found.add("riichi")
    return found.pop() if len(found) == 1 else None


def kan_beside_riichi(frame):
    """第二格书法「槓」须和已读清的「跳過」「立直」在同一偏移下同时通过。"""
    refs = _refs()
    found = False
    for dy in (1, 0, 2):
        for dx in range(11):
            shifted = frame[dy:, dx:]
            if any((refs[key] * directions(shifted, key)).sum(axis=1).min() < .93
                   for key in ("skip", "riichi")):
                continue
            glyph = directions(shifted, "second")
            if any((refs[key] * glyph).sum(axis=1).min() >= .86 for key in ("chi", "pon", "win")):
                return False
            if (refs["kan"] * glyph).sum(axis=1).min() >= .93:
                found = True
    return found
