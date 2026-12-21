"""用标准客户区坐标识别牌桌与操作选项。"""

from functools import lru_cache
import re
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


@lru_cache(maxsize=32)
def _caption(shape, pixels):
    from end_text import _read

    crop = np.frombuffer(pixels, np.uint8).reshape(shape)
    word, confidence = next(iter(_read([crop])))
    # 零张还须同时读到三枚推荐标记，不能单凭这个弱读数确认提交。
    return word if confidence >= (.65 if word == "已选0张" else .76) else ""


def _text(crop):
    return _caption(crop.shape, crop.tobytes())


def exchange(a):
    if score(a, "exchange", 373, 336) > .72:
        return True
    line = a[332:356, 367:551]
    ink = cv2.inRange(line, (55, 158, 175), (255, 255, 255))
    if not 230 <= cv2.countNonZero(ink) <= 2400 or cv2.boundingRect(ink)[2] < 118:
        return False
    # OCR 字表缺少「擇」，仅在完整的换牌提示行允许一个字不同。
    return bool(re.fullmatch(r"请选.?[三3]张手牌进行交换", _text(line)))


def exchange_waiting(a):
    """在换牌画面上区分已提交的「等待中」与仍可操作的选择框。"""
    if _matches_strokes(a[349:389, 406:512, 2], "waiting"):
        return True
    return "等待中" in _text(a[354:380, 412:501])


def exchange_count(a):
    zero = score(a, "zero", 425, 357)
    three = score(a, "chosen", 425, 357)
    if max(three, zero) > .86 and abs(three-zero) > .04:
        return 3 if three > zero else 0
    crop = a[354:379, 421:487]
    match = re.fullmatch(r"已选([0-3])张", _text(crop) or _text(crop[1:-1, 1:-1]))
    return int(match[1]) if match else None


def recommended(a):
    if not exchange(a) or exchange_count(a) != 0:
        return []
    tags = [x for x in SLOTS if tagged(a, x)]
    if len(tags) == 3:
        return tags
    return []


def tagged(a, x):
    mask = cv2.inRange(a[453:466, x - 15 : x + 15], (169, 169, 0), (255, 255, 101))
    return cv2.countNonZero(mask) > 76 and (
        max(score(a, k, x - 15, 451, 4) for k in ("tag", "tag2")) > .51
        or _text(a[449:468, x-18:x+18]) == "推荐"
    )


def round_ok(a):
    crop = cv2.cvtColor(a[458:548, 717:905], cv2.COLOR_BGR2GRAY)
    for name in ("round_ok", "win_ok"):
        pattern = sample(name)
        (_, conf, _, (x, y)) = cv2.minMaxLoc(cv2.matchTemplate(crop, pattern, cv2.TM_CCOEFF_NORMED))
        if conf > 0.79:
            return (x + 717 + pattern.shape[1] // 2, y + 458 + pattern.shape[0] // 2)


def _confirm(a, minimum):
    if score(a, "exchange_ok", 578, 391) > minimum:
        return True
    from buttons import _read

    return _read(a[387:437, 573:673]) == "confirm"


def action_ok(a):
    return _confirm(a, .78) and not exchange(a)


def final_ok(a):
    if score(a, "finish", 419, 31) > 0.76 and score(a, "end_ok", 811, 484) > 0.77:
        return True
    return yellow_confirm(a) and ending(a)


def selected(a):
    return (
        exchange(a)
        and exchange_count(a) == 3
        and _confirm(a, .71)
        and (
            cv2.countNonZero(cv2.inRange(a[403:438, 575:674], (0, 50, 175), (160, 240, 255))) > 120
        )
    )


def own(a):
    # 自家回合标志位于计分盘下缘。滤掉贯穿左右两侧的金色棒体或整片闪光。
    band = cv2.inRange(a[263:273, 420:497], (0, 183, 215), (223, 255, 255))
    middle = band[:, 19:58]
    if cv2.countNonZero(middle) <= 98:
        return False
    crossing = (band[:, :12].mean(axis=1) > 160) & (band[:, -12:].mean(axis=1) > 160)
    return cv2.countNonZero(middle[~crossing]) > 98


def scene_sample(frame):
    # 不含操作栏、手牌和头像，单张弃牌或摸牌不应触发全屏转场。
    return cv2.resize(frame[90:446, 170:748], (64, 40), interpolation=cv2.INTER_AREA)


def scene_moved(previous, current):
    return previous is not None and (cv2.absdiff(previous, current).max(axis=2) > 48).mean() > 0.24


def has_draw(a, x=DRAW):
    return score(a, "draw", x - 22, 464, 3) > 0.65 and a[475:529, x - 18 : x + 18].mean() > 148
