"""从 918 × 562 BGR 画面读取自己落下的手牌。调用方另行判断回合和弹窗。"""

import cv2
import numpy as np


def _edge_layout(gray, delta):
    active = delta > np.maximum(6, 0.06 * gray[2:])
    coords = np.nonzero(np.diff(active, axis=1, prepend=False, append=False))[1]
    (starts, ends) = (coords[0::2], coords[1::2])
    widths = ends - starts
    centers = (starts + ends - 1) // 2
    xs = np.sort(centers[(widths >= 34) & (widths <= 45) & (centers >= 70) & (centers < 825)])
    if len(xs) < 2:
        return xs
    groups = np.r_[0, np.flatnonzero(np.diff(xs) > 5) + 1]
    counts = np.diff(np.r_[groups, len(xs)])
    return np.rint(np.add.reduceat(xs, groups) / counts).astype(int)


def _centers(edge, contrast):
    local = cv2.dilate(edge[None, :], np.ones((1, 11), np.uint8))[0]
    active = edge > np.maximum(30, contrast * local)
    transitions = np.flatnonzero(np.diff(active, prepend=False, append=False))
    (starts, ends) = (transitions[0::2], transitions[1::2])
    spans = ends - starts
    centers = (starts + ends - 1) // 2
    return centers[(spans >= 34) & (spans <= 45) & (centers > 45) & (centers < 824)]


def _spacing(xs, packed=()):
    if len(xs) not in (packed or (14, 11, 8, 5, 2)) or not 80 <= xs[0] <= 440:
        return False
    intervals = np.diff(xs)
    if packed:
        return np.all((intervals >= 42) & (intervals <= 49))
    return 53 <= intervals[-1] <= 70 and np.all((intervals[:-1] >= 42) & (intervals[:-1] <= 49))


def _levels(a, xs):
    cols = np.asarray(xs)[:, None] + np.arange(-15, 16)
    rows = np.array([474, 475, 476, 533, 534, 535])
    pixels = a[rows[:, None, None], cols].min(axis=-1)
    return np.median(pixels, axis=(0, 2))


def _without_decoration(a, xs, packed):
    # 桌布或右侧副露也可能形成一条牌宽的亮边。只排除与手牌明显分离、
    # 且上下两端没有白色牌面的边缘，不按预期张数截取长手牌。
    if len(xs) < 3:
        return xs
    gaps = np.flatnonzero(np.diff(xs) > 76)
    if not len(gaps):
        return xs
    cut = gaps[0] + 1
    group, extra = xs[:cut], xs[cut:]
    if (len(group) >= 2 and abs(group[0]-128) <= 5 and _spacing(group, packed)
            and _levels(a, extra).max() < 125):
        return group
    return xs


def hover_center(a, x):
    """从正常牌顶上方独立测量悬停牌的两条侧边。不能只靠预定间距补牌。"""
    band = a[453:461, x-26:x+27].min(axis=2)
    columns = np.median(band, axis=0)
    if (columns[10:-10] > 165).sum() < 27:
        return None
    edges = []
    for side in (columns, columns[::-1]):
        steps = side[3:11] - side[1:9]
        k = int(steps.argmax())
        if steps[k] < 35 or side[k+3] < 155:
            return None
        edges.append(k+2)
    left, right = edges
    if 39 <= 52-left-right <= 46 and abs(left-right) <= 5:
        return x + round((left-right)/2)
    return None


def layout(a: np.ndarray, *, packed=(), hover=None) -> list[int]:
    """默认要求独立摸牌。换牌、碰牌时可指定连续手牌的合法张数。"""
    if a.shape != (562, 918, 3) or a.dtype != np.uint8:
        return []
    gray = cv2.cvtColor(a[461:476], cv2.COLOR_BGR2GRAY)
    delta = cv2.subtract(gray[2:], gray[:-2])
    xs = _without_decoration(a, _edge_layout(gray, delta), packed)
    if hover is not None and not np.any(abs(xs-hover) <= 10):
        # 只允许加入已从原图测得的单张悬停牌，仍须满足整手间距及上下亮度要求。
        xs = np.sort(np.append(xs, hover))
    if _spacing(xs, packed) and _levels(a, xs).min() >= 55:
        return xs.tolist()
    best = []
    rows = delta.sum(axis=1).argsort()[-4:][::-1]
    for contrast in (0.54, 0.8):
        for y in rows:
            xs = _without_decoration(a, _centers(delta[y], contrast), packed)
            if len(xs) > len(best) and _spacing(xs, packed) and (_levels(a, xs).min() >= 70):
                best = xs.tolist()
                if len(best) == 14:
                    return best
    if not best:
        # 深色悬停牌校正后，可能仅白面边缘比相邻牌低两行。
        # 必须实际检测到缺口处的单独边缘，不按间距猜测缺失的牌。
        lower = _centers(delta[-2], .54)
        if len(lower) == 1:
            for y in rows:
                centers = _centers(delta[y], .54)
                xs = np.sort(np.append(centers, lower))
                if _spacing(xs, packed) and _levels(a, xs).min() >= 150:
                    return xs.tolist()
    return best


def bright_tiles(a: np.ndarray, xs: list[int]) -> list[int]:
    """仅在立直候选有明确明暗分组时，返回高亮牌的横坐标。"""
    if (
        a.shape != (562, 918, 3)
        or a.dtype != np.uint8
        or len(xs) < 2
        or (min(xs) < 22)
        or (max(xs) > 895)
    ):
        return []
    from room import score

    if score(a, "bright_return", 663, 405) > 0.73:
        cols = np.asarray(xs)[:, None] + np.arange(-14, 15)
        light = np.median(a[470:474, cols].min(axis=-1), axis=(0, 2))
        valid = _bright_group(xs, light)
        if valid:
            return valid
    return _bright_group(xs, _levels(a, xs))


def _bright_group(xs, levels):
    ordered = np.sort(levels)
    gaps = np.diff(ordered)
    cut = int(gaps.argmax()) + 1
    if (
        gaps[cut - 1] < max(21, 0.125 * ordered[-1])
        or ordered[cut] < 125
        or ordered[-1] - ordered[cut] > 24
        or (ordered[cut - 1] - ordered[0] > 30)
    ):
        return []
    return [int(x) for (x, light) in zip(xs, levels) if light >= ordered[cut]]
