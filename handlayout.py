"""从 918 × 562 BGR 画面读取自己落下的手牌。调用方另行判断回合和弹窗。"""

import cv2
import numpy as np


HAND = [round(128.5 + i * 45.3) for i in range(13)]
DRAWS = [round(732 - 135.9*i) for i in range(5)]


def _side_positions(a, xs):
    """逐列实测两条纵向牌缝。0 表示没测到完整牌宽，-1 表示高度不明。"""
    start = min(xs) - 28
    gray = cv2.cvtColor(a[453:533, start:max(xs)+29], cv2.COLOR_BGR2GRAY).astype(np.int16)
    delta = gray[:, 2:] - gray[:, :-2]
    columns = np.asarray(xs) - start - 1

    def seam(step, inside, side):
        # 先在抬起和落下共有的牌身找两侧，再独立核对上下延伸部分。
        edge = (step >= 26) & (inside >= 100)
        middle = edge[23:54].sum(axis=0)
        upper = ((step[:10] >= 18) & (inside[:10] >= 150)).sum(axis=0)
        lower = edge[-12:].sum(axis=0)
        score = (middle >= 21) * (middle + np.maximum(upper, lower))
        search = columns[:, None] + 22*side + np.arange(-3, 4)
        best = search[np.arange(len(xs)), np.argmax(score[search], axis=1)]
        near = best[:, None] + np.arange(-2, 3)
        # 白桌布可能和一侧亮边等亮。另一侧必须实际延伸到上方、并在底部消失。
        ends = ((upper[near] >= 8) & (middle[near] >= 26) & (lower[near] <= 2)).any(axis=1)
        return (best - columns, score[best] > 0,
                upper[near].max(axis=1) >= 6, lower[near].max(axis=1) >= 8, ends)

    left, lmid, lup, ldown, lend = seam(delta, gray[:, 2:], -1)
    right, rmid, rup, rdown, rend = seam(-delta, gray[:, :-2], 1)
    width = right - left
    pair = lmid & rmid & (width >= 41) & (width <= 46)
    centers = np.asarray(xs) + np.rint((left + right)/2).astype(int)
    # 亮桌布会延续相邻牌的阴影，必须在相应高度另见完整的白色牌面。
    cols = np.asarray(xs)[:, None] + np.arange(-14, 15)
    top = (a[451:455, cols].min(axis=-1) > 165).sum(axis=(0, 2)) >= 85
    bottom = (a[532:535, cols].min(axis=-1) > 100).sum(axis=(0, 2)) >= 58
    raised = lup & rup & top
    down = ldown & rdown & bottom & ~raised
    # 桌布几乎与白面等亮时，一个竖边也可能属于邻牌。只有一个高度的
    # 完整牌面可读时才认定该高度，不能单靠邻牌阴影把两张同时算作抬起。
    ambiguous = pair & top & (lend | rend) & ~raised
    if ambiguous.any():
        from discard_priority import reader

        for i in np.flatnonzero(ambiguous):
            x = xs[i]
            up, normal = reader().read([a[y:y+71, x-22:x+23] for y in (446, 469)])
            raised[i] = up != "?" and normal == "?"
            down[i] = normal != "?" and up == "?" and bottom[i]
    return np.where(pair, centers, 0), np.where(pair & (raised | down), np.where(raised, 23, 0), -1)


def tile_height(a, x):
    """从白面侧边独立区分悬停、落下与不确定。"""
    if not 28 <= x < a.shape[1]-28:
        return None
    _, heights = _side_positions(a, [x])
    return int(heights[0]) if heights[0] >= 0 else None


def _side_layout(a, packed):
    # 只在牌背、桌布或称号遮住顶边时复核。不能按预定间距凭空补牌。
    centers, heights = _side_positions(a, HAND + DRAWS)
    n = int(np.count_nonzero(centers[:13]))
    if not n or not centers[:n].all() or np.any(heights[:n] != 0):
        return []
    # 只考虑与已测连牌分离的摸牌位，避免把索子内部竖纹当成副露后摸牌。
    visible = (centers > centers[n-1] + 35)
    visible[:13] = True
    present = visible & (centers > 0)
    xs = np.sort(centers[present])
    if (np.all(heights[present] == 0) and _spacing(xs, packed)
            and _levels(a, xs).min() >= 95 and not _raised_tail(a, xs)):
        return xs.tolist()
    return []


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
    # 打出动画和悬停可能只留下右半手，恰好也是合法张数。副露不会移动左端。
    if len(xs) not in (packed or (14, 11, 8, 5, 2)) or abs(xs[0] - HAND[0]) > 5:
        return False
    intervals = np.diff(xs)
    if packed:
        return np.all((intervals >= 42) & (intervals <= 49))
    draw = DRAWS[(14-len(xs))//3]
    return (abs(xs[-1] - draw) <= 5 and 55 <= intervals[-1] <= 65
            and np.all((intervals[:-1] >= 42) & (intervals[:-1] <= 49)))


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


def _raised_tail(a, xs):
    # 指针特效可能正好抹掉末张牌身的一侧，独立检查仍可见的上方两条侧边。
    return any(hover_center(a, x) is not None for x in HAND + DRAWS if 35 < x-xs[-1] < 72)


# 输出手牌中心的横坐标，顺序与后续切图一致。packed 用来约束紧排手牌可能的长度。
def layout(a: np.ndarray, *, packed=(), hover=None) -> list[int]:
    """默认要求独立摸牌。换牌、碰牌时可指定连续手牌的合法张数。"""
    if a is None or a.shape != (562, 918, 3) or a.dtype != np.uint8:
        return []
    xs = _top_layout(a, packed, hover)
    if xs:
        # 末张悬停、或动画使部分牌顶消失时，不能把左侧几张直接当作余牌。
        tail = [x for x in HAND + DRAWS if x > xs[-1]+35]
        if not tail or (not _side_positions(a, tail)[0].any() and not _raised_tail(a, xs)):
            return xs
    return _side_layout(a, packed)


def _top_layout(a, packed, hover):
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


# 立直选牌按当前画面的亮度筛选位置。牌面能认出和该位置能打出是两项独立检查。
def bright_tiles(a: np.ndarray, xs: list[int], *, hover=None) -> list[int]:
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
        if hover in xs:
            # 悬停还原后牌顶可能落在暗边。只改目标列，上下白边须同时明亮。
            face = a[:, hover-15:hover+16].min(axis=-1)
            light[xs.index(hover)] = min(np.median(face[474:477]), np.median(face[533:536]))
            return _bright_group(xs, light)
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
