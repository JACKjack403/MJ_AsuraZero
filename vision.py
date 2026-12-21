"""用标准客户区坐标识别牌桌与操作选项。"""

from functools import lru_cache
import cv2
import numpy as np
from room import score, sample
from window import BASE

HAND = [round(128.5 + i * 45.3) for i in range(13)]
DRAW = 732
SLOTS = HAND + [DRAW]


def table(a):
    return (
        score(a, "table", 17, 92) > 0.72
        and sum(
            score(a, *s) > 0.69 for s in (("left", 28, 191), ("top", 653, 90), ("right", 815, 192))
        )
        >= 2
    )


def all_cpu(a):
    return table(a) and all(
        score(a, *s) > 0.7 for s in (("left", 28, 191), ("top", 653, 90), ("right", 815, 192))
    )


@lru_cache(None)
def _titles():
    suffix = sample("table")[:, 62:]
    return [cv2.resize(suffix, None, fx=k, fy=k) for k in (1.0, 0.92, 1.08, 0.85, 1.15)]


@lru_cache(maxsize=2)
def _web_strokes(key):
    # 两个标识只保留字形亮度。OCR 字表没有繁体「戰」。
    with np.load(BASE / "models" / "web_title.npz") as data:
        mask = data[key]
    sizes = ((58, 17), (59, 18), (58, 18)) if key == "strokes" else ((69, 21), (68, 20))
    return [cv2.resize(mask, size) for size in sizes]


def _matches_strokes(area, key):
    return any(
        cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED).max() > 0.76
        for ref in _web_strokes(key)
    )


def match_name(a):
    """只识别玩法名称，忽略入口前缀、头像和玩家昵称。"""
    header = cv2.cvtColor(a[65:141, :235], cv2.COLOR_BGR2GRAY)
    return any(cv2.matchTemplate(header, b, cv2.TM_CCOEFF_NORMED).max() > 0.71 for b in _titles()) or (
        _matches_strokes(a[100:141, 6:111, 2], "strokes")
    )


def controls(a):
    return sum(val is not None for val in switches(a)) >= 3 and (
        score(a, "toggle", 7, 271) > 0.56 or exchange(a)
    )


def _white_strokes(gray):
    return cv2.GaussianBlur(cv2.inRange(gray, 175, 255), (3, 3), 0.9)


@lru_cache(maxsize=1)
def _finish_strokes():
    return _white_strokes(sample("finish"))


def ending(a):
    if score(a, "finish", 419, 31, 10) > 0.76:
        return True
    header = cv2.cvtColor(a[13:83, 400:497], cv2.COLOR_BGR2GRAY)
    if cv2.countNonZero(cv2.inRange(header, 175, 255)) < 180:
        return False
    return (
        cv2.matchTemplate(_white_strokes(header), _finish_strokes(), cv2.TM_CCOEFF_NORMED).max()
        > 0.78
    )


def yellow_confirm(a):
    area = a[483:510, 781:888]
    return (
        cv2.countNonZero(cv2.inRange(area, (0, 156, 193), (186, 255, 255))) > 1250
        and score(a, "end_ok", 811, 484, 16) > 0.74
    )


def _standings(a):
    if not yellow_confirm(a):
        return False
    badges = ((710, 169), (708, 264), (755, 353), (799, 436))
    return (
        sum(
            cv2.countNonZero(
                cv2.inRange(a[y - 15 : y + 16, x - 20 : x + 21], (191, 102, 0), (255, 217, 122))
            )
            > 115
            for (x, y) in badges
        )
        >= 3
    )


def result_page(a):
    return (
        ending(a)
        or _standings(a)
        or (score(a, "view_record", 840, 76, 16) > 0.77 and (not controls(a)))
    )


def switches(a):
    result = []
    for y in (284, 315, 345, 376):
        b = a[y - 11 : y + 12, 7:31]
        if cv2.countNonZero(cv2.inRange(b, (0, 160, 0), (255, 255, 105))) > 65:
            result.append(True)
            continue
        if cv2.countNonZero(cv2.inRange(b, (145, 115, 93), (255, 255, 255))) > 63:
            result.append(False)
            continue
        result.append(None)
    return result


def exchange(a):
    return score(a, "exchange", 373, 336) > 0.72


def exchange_waiting(a):
    """在换牌画面上区分已提交的「等待中」与仍可操作的选择框。"""
    return _matches_strokes(a[349:389, 406:512, 2], "waiting")


def recommended(a):
    if not exchange(a) or score(a, "zero", 425, 357) < 0.8:
        return []
    tags = [x for x in SLOTS if tagged(a, x)]
    if len(tags) == 3:
        return tags
    return []


def tagged(a, x):
    mask = cv2.inRange(a[453:466, x - 15 : x + 15], (169, 169, 0), (255, 255, 101))
    return (
        cv2.countNonZero(mask) > 76
        and max(score(a, k, x - 15, 451, 4) for k in ("tag", "tag2")) > 0.51
    )


def round_ok(a):
    crop = cv2.cvtColor(a[458:548, 717:905], cv2.COLOR_BGR2GRAY)
    for name in ("round_ok", "win_ok"):
        pattern = sample(name)
        (_, conf, _, (x, y)) = cv2.minMaxLoc(cv2.matchTemplate(crop, pattern, cv2.TM_CCOEFF_NORMED))
        if conf > 0.79:
            return (x + 717 + pattern.shape[1] // 2, y + 458 + pattern.shape[0] // 2)


def action_ok(a):
    return score(a, "exchange_ok", 578, 391) > 0.78 and (not exchange(a))


def final_ok(a):
    if score(a, "finish", 419, 31) > 0.76 and score(a, "end_ok", 811, 484) > 0.77:
        return True
    return yellow_confirm(a) and ending(a)


def selected(a):
    return (
        exchange(a)
        and score(a, "chosen", 425, 357) > score(a, "zero", 425, 357)
        and (score(a, "exchange_ok", 578, 391) > 0.71)
        and (
            cv2.countNonZero(cv2.inRange(a[403:438, 575:674], (0, 50, 175), (160, 240, 255))) > 120
        )
    )


def own(a):
    bottom = a[263:273, 439:478]
    return cv2.countNonZero(cv2.inRange(bottom, (0, 183, 215), (223, 255, 255))) > 98


def has_draw(a, x=DRAW):
    return score(a, "draw", x - 22, 464, 3) > 0.65 and a[475:529, x - 18 : x + 18].mean() > 148
