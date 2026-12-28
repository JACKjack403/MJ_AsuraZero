"""一次画面读取。识别结果不携带图像，复核必须从下一张图重新取得。"""

from dataclasses import dataclass

import cv2
import numpy as np
import vision
from buttons import buttons
from turn_guard import align_hover, reread_blocked
from discard_priority import reader
from faces import crops
from hand_model import click_effect, initial_read, supports_obscured
from handlayout import DRAWS, hover_center, layout
from position_ai import same_discard
from river import Reader


def hand(frame, xs, *, indicators=(), verify=False, forbidden=()):
    pieces = crops(frame, xs)
    legacy = reader()
    labels = legacy.read(pieces) if verify else initial_read(frame, pieces, legacy, indicators)
    return reread_blocked(frame, xs, tuple(labels), forbidden)


def _same_ink(previous, current):
    """只在留有足够真实笔画的位置比较原图。遮住的部分不给分。"""
    a = previous[5:-5, 4:-4]
    b = current[5:-5, 4:-4]
    ink = a.min(axis=2) < 163
    visible = cv2.dilate(b.min(axis=2), np.ones((5, 5), np.uint8)) < 240
    if (visible.mean() < .60 or ink.sum() < 60
            or (visible & ink).sum() < .60 * ink.sum()):
        return False
    x, y = a[visible], b[visible]
    if x.std() < 20 or (cv2.absdiff(x, y) > 38).mean() > .06:
        return False
    score = cv2.matchTemplate(x, y, cv2.TM_CCOEFF_NORMED)[0, 0]
    return np.isfinite(score) and score >= .96


def _under_click(previous, current, name):
    """蓝白点击光效下仍须有足够原始笔画。万字还要单独核对上半部数字。"""
    a = previous[5:-5, 4:-4]
    b = current[5:-5, 4:-4]
    unchanged = cv2.absdiff(a, b).max(axis=2) < 38
    ink = a.min(axis=2) < 163
    if (unchanged.mean() < .78 or ink.sum() < 60
            or (ink & unchanged).sum() < .60 * ink.sum()):
        return False
    if name.endswith("m"):
        number = a[:27].max(axis=2) < 120
        dark = b[:27].max(axis=2) < 155
        if number.sum() < 30 or (number & dark).sum() < .45 * number.sum():
            return False
    return supports_obscured(current, name)


@dataclass(frozen=True, eq=False)
class RestImage:
    """只保留本巡经确认的余牌和同位置按下前裁片。按下前仍须重读新图。"""

    xs: tuple
    labels: tuple
    patches: tuple
    before: tuple = ()

    @classmethod
    def capture(cls, frame, xs, labels, *, before=()):
        patches = tuple(piece.copy() for piece in crops(frame, xs))
        # 理牌可能移动摸入牌。前缀第一次不一致的位置及其后面全部丢弃。
        stable = []
        for (x, name, piece), pos, label, patch in zip(before, xs, labels, patches):
            if abs(x-pos) > 3 or name != label:
                break
            stable.append(piece if not click_effect(piece) and _same_ink(piece, patch) else None)
        return cls(tuple(xs), tuple(labels), patches, tuple(stable))

    # draw 表示当前手牌是否比余牌多出一张。只对齐历史覆盖的前缀，已知牌冲突会使整份参考失效。
    def aligned(self, xs, labels, *, draw):
        return (len(labels) == len(xs) == len(self.xs) + int(draw)
                and all(abs(x-y) <= 3 for x, y in zip(xs, self.xs))
                and all(now == "?" or now == old for old, now in zip(self.labels, labels)))

    # 位置一致只是第一道检查，补回未知牌还要当前图像的笔画证据。新摸的一张没有历史参照。
    def restore(self, frame, xs, labels, *, draw=False):
        if not self.aligned(xs, labels, draw=draw) or not 1 <= labels.count("?") <= 2:
            return labels
        result = list(labels)
        for i, name in enumerate(self.labels):
            # 五的赤色标记和白板容易被遮住。独立摸牌位永远不在余牌范围内。
            if labels[i] != "?" or name[0] in "05":
                continue
            current = crops(frame, [xs[i]])[0]
            if click_effect(current):
                if (labels.count("?") == 1 and i < len(self.before) and self.before[i] is not None
                        and _under_click(self.before[i], current, name)):
                    result[i] = name
            elif _same_ink(self.patches[i], current):
                result[i] = name
        return tuple(result)


def drawn_frame(frame, *, packed=()):
    return drawn_layout(frame, packed=packed)[0]


def drawn_layout(frame, *, packed=()):
    """只复原一张悬停牌。吃碰后没有独立摸牌，必须恢复预期张数的连牌。"""
    if frame is None:
        return frame, []
    normal = layout(frame)
    if normal:
        return frame, normal
    # 允许多种张数时，末张悬停会让前缀也恰好形成另一种合法张数。
    normal = layout(frame, packed=packed) if packed else []
    if len(packed) == 1 and normal:
        return frame, normal
    raised = []
    # 副露后独立摸牌位按每组缩短三格。
    for x in (*vision.HAND, *DRAWS):
        strip = frame[449:537, x-14:x+15]
        if (np.median(strip[3:8].min(axis=2)) > 165
                and np.median(strip[60:64].min(axis=2)) > 165):
            raised.append(x)
    for x in raised:
        adjusted = align_hover(frame, x)
        if adjusted is frame:
            continue
        center = hover_center(frame, x)
        xs = layout(adjusted, hover=center) or (packed and layout(adjusted, packed=packed, hover=center))
        if xs and any(abs(x-center) <= 3 for center in xs):
            return adjusted, xs
    return frame, normal


# 鸣牌提示可能抬高参与组合的手牌。调用方应同时使用返回的图像与坐标，避免在原图上错切牌面。
def offer_layout(frame):
    """鸣牌提示期间也可能悬停。只恢复一张，不能把悬停右侧的连续几张当作整手。"""
    packed = (13, 10, 7, 4)
    xs = layout(frame, packed=packed)
    if frame is None or len(xs) == 13:
        return frame, tuple(xs)
    lifted = []
    for x in vision.HAND:
        adjusted = align_hover(frame, x)
        if adjusted is not frame:
            lifted.append((x, adjusted))
    if len(lifted) == 1:
        x, adjusted = lifted[0]
        centers = layout(adjusted, packed=packed, hover=hover_center(frame, x))
        if (centers and len(centers) >= len(xs) and abs(centers[0] - vision.HAND[0]) <= 5
                and any(abs(x - center) <= 3 for center in centers)):
            return adjusted, tuple(centers)
    if lifted or (xs and abs(xs[0] - vision.HAND[0]) > 5):
        return frame, ()
    return frame, tuple(xs)


def lit_opponent(frame):
    """只返回唯一亮灯的对手。自己亮灯、指示灯闪烁和大面积金光均不推断。"""
    if frame is None or vision.own(frame):
        return None

    def lit(bar, length):
        b, g, r = bar.transpose(2, 0, 1)
        gold = (r > 220) & (g > 184) & (b < 148)
        return np.count_nonzero(gold.sum(axis=1) >= 4) >= length

    lamps = {
        "left": lit(frame[211:239, 398:411], 21),
        "right": lit(frame[211:239, 507:521], 21),
        "top": lit(frame[180:193, 439:479].transpose(1, 0, 2), 30),
    }
    seats = [seat for seat, on in lamps.items() if on]
    return seats[0] if len(seats) == 1 else None


def prompt_reader(feed, number, elapsed):
    return feed.prompt_reader(number, elapsed) if feed is not None else Reader()


@dataclass(frozen=True)
class Offer:
    options: tuple
    xs: tuple
    labels: tuple

    @classmethod
    def read(cls, frame, options, *, rest=None, indicators=()):
        frame, xs = offer_layout(frame)
        labels = hand(frame, xs, indicators=indicators) if xs else ()
        if rest and xs:
            labels = rest.restore(frame, xs, labels)
        return cls(tuple(options.items()), xs, labels)

    def matches(self, frame, options, position, *, confirmed=False, reader=None):
        expected = dict(self.options)
        return (expected.keys() == options.keys()
                and all(max(abs(x-y) for x, y in zip(options[key], point)) <= 6
                        for key, point in expected.items())
                and (position is None or same_discard(frame, position, confirmed_call=confirmed, reader=reader))
                and self.same_hand(frame))

    def same_hand(self, frame):
        adjusted, xs = offer_layout(frame)
        return (len(xs) == len(self.xs) and all(abs(x-y) <= 3 for x, y in zip(xs, self.xs))
                and hand(adjusted, xs, verify=True) == self.labels)

    def verify(self, frame, position, *, confirmed=False, reader=None):
        return self.matches(frame, buttons(frame, include_pon=True), position,
                            confirmed=confirmed, reader=reader)
