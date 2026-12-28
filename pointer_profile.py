"""客户端按实录插值，网页按浏览器事件预算生成。时间单位为秒。"""

from math import hypot
import random


# 60 fps 录屏隔帧定位指针尖端。沿起终点连线的进度、垂直偏移均为距离的百分比。
# 只保留归一化轨迹，不保存用户的指针图案、桌面坐标或影像。
_SHORT = (
    (.27, (0, 16, 31, 47, 62, 77, 90, 97, 100), (0, -4, -5, -5, -4, -3, -1, 0, 0)),
    (.33, (0, 4, 13, 25, 35, 47, 61, 72, 82, 93, 100), (0, 2, 2, 3, 2, 1, 0, 0, 1, 0, 0)),
    (.43, (0, 9, 18, 27, 38, 50, 61, 71, 78, 83, 89, 94, 98, 100),
     (0, 2, 6, 8, 11, 14, 16, 17, 15, 13, 9, 5, 3, 0)),
)
_MEDIUM = (
    (.40, (0, 7, 15, 22, 35, 49, 58, 66, 78, 87, 93, 98, 100),
     (0, -2, -2, -1, 4, 8, 10, 12, 11, 8, 5, 2, 0)),
    (.40, (0, 2, 8, 21, 39, 53, 64, 75, 84, 91, 96, 99, 100),
     (0, -2, -6, -12, -18, -20, -19, -16, -12, -8, -4, -1, 0)),
    (.37, (0, 11, 33, 61, 82, 90, 94, 96, 97, 97, 98, 100),
     (0, 2, 2, 2, 1, -1, -2, -2, -2, -2, -2, 0)),
)
# 31.77 秒的横移先快速扫过手牌，接近目标后再小幅修正。
_SWEEP = (.57, (0, 10, 31, 57, 75, 81, 82, 83, 84, 84, 85, 87, 89, 91, 93, 95, 98, 100),
          (0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0))
_RETURN = (
    (.26, (0, 12, 41, 70, 89, 100, 101, 101, 100), (0, -13, -27, -27, -17, -7, -3, -2, 0)),
    (.23, (0, 53, 74, 88, 99, 100, 101, 100), (0, -31, -32, -27, -18, -16, -9, 0)),
)


# 轨迹只描述如何接近已选目标。实际落点和按键许可由窗口层核对，不能用轨迹终点替代复核。
def desktop_path(start, end, bounds, rng, *, returning=False, quick=False):
    left, top, width, height = bounds
    dx, dy = end.x - start.x, end.y - start.y
    distance = hypot(dx, dy) * 918 / width
    if distance < 3:
        return
    if returning:
        trace = rng.choice(_RETURN)
    elif distance > 280:
        trace = _SWEEP
    else:
        trace = rng.choice(_SHORT if distance < 105 else _MEDIUM)
    duration, along, across = trace
    duration *= rng.uniform(.91, 1.07) * min(1, .42 + distance / 90)
    if quick:
        duration = min(duration, .15)
    bend = rng.choice((-1, 1)) * rng.uniform(.85, 1.08)
    steps = max(3, round(duration * 60))
    for step in range(1, steps):
        index = step * (len(along) - 1) / steps
        i = int(index)
        weight = index - i
        u = (along[i] + weight * (along[i+1] - along[i])) / 100
        v = (across[i] + weight * (across[i+1] - across[i])) * bend / 100
        x = round(start.x + dx*u - dy*v)
        y = round(start.y + dy*u + dx*v)
        yield (min(left+width-1, max(left, x)), min(top+height-1, max(top, y)),
               duration / steps)


def retreat(pick, *, web):
    if web:
        return random.randint(648, 752), random.randint(304, 350)
    # 出牌后收回到手牌上方的空白带，避免长期悬停在下一张牌上。
    x = min(688, max(448, pick + random.randint(-72, 112)))
    return x, random.randint(353, 383)


def think_delay(*, web, rng=random):
    # 从回合开始计，包含识别耗时。回放中的超长停留受倒计时约束，不原样重播。
    if web:
        return rng.triangular(.28, .74, .40)
    return rng.choice((.22, .26, .29, .31, .34, .38, .44, .52, .72, .96, 1.34))


def desktop_click(discard, rng):
    # 画面能量出悬停和移开。物理按键的按住时间只能估计。
    if discard:
        return (rng.triangular(.08, .39, .16), rng.uniform(.051, .098), rng.uniform(.04, .12))
    return rng.uniform(.045, .10), rng.uniform(.05, .09), rng.uniform(.035, .09)
