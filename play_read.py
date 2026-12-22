"""一次画面读取。识别结果不携带图像，复核必须从下一张图重新取得。"""

from dataclasses import dataclass

import numpy as np
import vision
from buttons import buttons
from turn_guard import align_hover
from discard_priority import reader
from faces import crops
from handlayout import layout
from position_ai import same_discard
from river import Reader


def hand(frame, xs):
    return tuple(reader().read(crops(frame, xs)))


def drawn_frame(frame):
    """接手时指针可能已在手牌上。只允许复原一张抬牌，且须恢复完整摸牌布局。"""
    if frame is None or layout(frame):
        return frame
    raised = []
    # 副露后独立摸牌位按每组缩短三格。
    for x in (*vision.HAND, *(round(732 - 135.9*i) for i in range(5))):
        strip = frame[449:537, x-14:x+15]
        if (np.median(strip[:6].min(axis=2)) > 175
                and np.median(strip[-6:].min(axis=2)) < 135
                and np.median(strip[58:64].min(axis=2)) > 165):
            raised.append(x)
    for x in raised:
        adjusted = align_hover(frame, x)
        if adjusted is frame:
            continue
        xs = layout(adjusted)
        if xs and any(abs(x-center) <= 3 for center in xs):
            return adjusted
    return frame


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
        centers = layout(adjusted, packed=packed)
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
    def read(cls, frame, options):
        frame, xs = offer_layout(frame)
        return cls(tuple(options.items()), xs, hand(frame, xs) if xs else ())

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
                and hand(adjusted, xs) == self.labels)

    def verify(self, frame, position, *, confirmed=False, reader=None):
        return self.matches(frame, buttons(frame, include_pon=True), position,
                            confirmed=confirmed, reader=reader)
