"""核验修罗之战四人东的固定续局询问。只看前景文字和可见的确认按钮。"""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent
_FEATURES = _ROOT / "models" / "rematch.npz"
_REGIONS = {
    "title": (407, 112, 511, 144),
    "mode": (350, 250, 550, 281),
    "east": (519, 251, 549, 280),
    "question": (396, 288, 527, 315),
    "ok": (340, 400, 393, 426),
}


def _gray(image):
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0.8)


@lru_cache(maxsize=1)
def _features():
    with np.load(_FEATURES, allow_pickle=False) as data:
        return {key: data[key] for key in _REGIONS}


def _locate(frame, key, dx=16, dy=19):
    (left, top, right, bottom) = _REGIONS[key]
    region = _gray(frame[top - dy : bottom + dy, left - dx : right + dx])
    ref = _features()[key]
    scores = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
    (_, value, _, (x, y)) = cv2.minMaxLoc(scores)
    if key != "east" and value < 0.85:
        for factor in (0.96, 1.04):
            scaled = cv2.resize(ref, None, fx=factor, fy=factor)
            scores = cv2.matchTemplate(region, scaled, cv2.TM_CCOEFF_NORMED)
            (_, score, _, (sx, sy)) = cv2.minMaxLoc(scores)
            if score > value:
                value = score
                x = sx + (scaled.shape[1] - ref.shape[1]) // 2
                y = sy + (scaled.shape[0] - ref.shape[0]) // 2
    return (value, x - dx, y - dy)


class Check(NamedTuple):
    point: tuple[int, int] | None
    detail: str
    foreground: bool


class ConfirmCheck:
    """一次按下前共用同一帧的续局识别结果。下一帧必须重新认弹窗。"""

    def __init__(self, target):
        self.stale = False
        self.target = target
        self.frame = None

    def __call__(self, frame):
        if frame is not self.frame:
            self.result = inspect(frame)
            self.frame = frame
        point = self.result.point
        return (self.result.foreground and point is not None
                and max(abs(x-y) for x, y in zip(point, self.target)) <= 6)


def _active_button(frame, x, y, question):
    """用同一帧内的面板、白字和按钮两侧校准亮度，允许黄色高光被截白。"""
    panel = float(np.median(frame[y - 34 : y - 26, x - 45 : x + 46, 1]))
    white = float(np.percentile(question[:, :, 1], 98))
    span = white - panel
    button = frame[y - 12 : y + 13, x - 52 : x + 53].astype(np.int16)
    (blue, green, red) = cv2.split(button)
    fill = float(np.median(green))
    bright = (
        (red >= max(185, panel + 0.82 * span))
        & (green >= max(145, panel + 0.74 * span))
        & (red + 8 >= green)
        & (green + 8 >= blue)
    )
    sides = min(bright[:, :24].mean(), bright[:, -24:].mean())
    ink = (green < fill - max(20, 0.25 * (fill - panel))) & (red > green + 18)
    strokes = int(ink[:, 31:74].sum())
    active = white >= 160 and span >= 40 and (sides >= 0.75) and (strokes >= 65)
    detail = f"panel={panel:.0f} white={white:.0f} fill={fill:.0f} sides={sides:.2f} ink={strokes}"
    return (active, detail)


def _text_check(frame, fallback):
    """传统字形与样本不同时，要求完整的四人东续局询问和可用的黄色确认。"""
    import end_text

    bounds = end_text.dialog_bounds(frame)
    if not bounds:
        return fallback
    result = end_text.dialog_button(frame, bounds, rematch_only=True)
    if not result or result[0] != end_text.POPUP_OK:
        return fallback
    x, y = result[1]
    l, t, r, b = _REGIONS["question"]
    active, detail = _active_button(frame, x, y, frame[t:b, l:r])
    return Check((x, y) if active else None, f"text {detail}", True)


# Check 同时保存位置和未通过的原因。排查卡在匹配询问时，可先看哪个局部模板没有通过。
def inspect(frame):
    """先核验前景。已认出续局标题时，禁止回退到被遮住的结算按钮。"""
    for key, minimum in (("title", 0.82), ("mode", 0.83), ("east", 0.82), ("question", 0.8)):
        (score, dx, dy) = _locate(frame, key)
        if score < minimum:
            check = Check(None, f"{key}={score:.3f}", key != "title")
            return _text_check(frame, check) if key != "title" or score > .50 else check
        if key == "mode":
            mode_shift = (dx, dy)
        if key == "east" and (abs(dx - mode_shift[0]) > 4 or abs(dy - mode_shift[1]) > 3):
            return Check(None, "east_shift", True)
        if key == "question":
            (l, t, r, b) = _REGIONS[key]
            question = frame[t + dy : b + dy, l + dx : r + dx]
    strip = frame[365:460, 232:686]
    match = cv2.matchTemplate(_gray(strip), _features()["ok"], cv2.TM_CCOEFF_NORMED)
    (_, best, _, (left, top)) = cv2.minMaxLoc(match)
    if best < 0.8:
        return _text_check(frame, Check(None, f"ok={best:.3f}", True))
    match[:, max(0, left - 32) : left + 33] = 0
    if match.max() >= 0.8:
        return Check(None, "multiple_ok", True)
    (x, y) = (232 + left + 26, 365 + top + 13)
    (active, detail) = _active_button(frame, x, y, question)
    return Check((x, y) if active else None, f"ok={best:.3f} {detail}", True)


def confirm(frame):
    return inspect(frame).point


if __name__ == "__main__":
    raw = np.fromfile(_ROOT / "testdata" / "rematch_dialog.png", np.uint8)
    source = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    np.savez_compressed(
        _FEATURES, **{key: _gray(source[y:b, x:r]) for (key, (x, y, r, b)) in _REGIONS.items()}
    )
