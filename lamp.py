"""对手回合灯的弱光复核。仅供同一鸣牌提示保留已核实的对手座位。"""

import numpy as np

import vision
from play_read import lit_opponent


def _strips(frame):
    # 灯槽统一旋成纵向。长轴两端各留十像素，短轴两侧用来排除大面积光效。
    return {
        "left": frame[201:249, 397:410],
        "top": frame[180:193, 429:489].transpose(1, 0, 2),
        "right": frame[201:249, 508:521],
        "self": frame[259:272, 429:489].transpose(1, 0, 2),
    }


def _warm(strip):
    # 灯光衰减后绿色分量常低于强灯阈值，但红绿通道仍明显亮于蓝灰底。
    b, g, r = strip.astype(np.int16).transpose(2, 0, 1)
    return (r >= 140) & (g >= 105) & (r - b >= 30) & (g - b >= 8) & (r >= g)


def _coverage(mask):
    return (mask[10:-10, 3:10].sum(axis=1) >= 3).mean()


# 弱灯用于延续已有提示中的同一座位，不能单凭微弱颜色变化认定来自另一家的新舍牌。
def same_pulse(frame, seat) -> bool:
    """调用方须已在本提示看见该座位的唯一强灯。余光不能推断新座位或单独授权点击。"""
    if (seat not in ("left", "top", "right") or not isinstance(frame, np.ndarray)
            or frame.shape != (562, 918, 3) or frame.dtype != np.uint8
            or vision.own(frame) or lit_opponent(frame) is not None
            or not vision.controls(frame) or vision.exchange(frame)):
        return False
    strips = _strips(frame)
    mask = _warm(strips.pop(seat))
    # 目标灯需覆盖灯槽主体，不能贯穿两端或溢出侧边。其他座位的疑似亮条也否决。
    if (_coverage(mask) < .8 or mask[:4].sum() > 3 or mask[-4:].sum() > 3
            or mask[10:-10, (0, -1)].mean() > .1):
        return False
    return all(_coverage(_warm(strip)) < .5 for strip in strips.values())
