"""用标准客户区坐标识别牌桌与操作选项。"""

from functools import lru_cache
import re
import cv2
import numpy as np
import brush_text
from frame_reuse import once
from handlayout import HAND, DRAWS, tile_height
from room import score, sample
from window import BASE

DRAW = DRAWS[0]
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


@lru_cache(maxsize=4)
def _title_evidence(raw):
    """返回强度、左边界和行中心。弱证据必须另做跨帧和牌桌核验。"""
    header = np.frombuffer(raw, np.uint8).reshape(76, 235, 3)
    gray = cv2.cvtColor(header, cv2.COLOR_BGR2GRAY)
    blue, green, red = cv2.split(header)
    weak = (0, 0, 0)
    # 简体来自客户端字样，繁体来自网页版笔画。分字时保持同一个位置和缩放。
    for refs, channels, cuts, threshold, top, left, right in (
        (_titles(), (gray, green, red, blue), (0, 16, 30, 46, 61), .71, 0, 0, 235),
        (_web_strokes("strokes"), (green, red, blue, gray), (0, 12, 27, 42, 59), .76, 31, 6, 155),
    ):
        for ref in refs:
            h, w = ref.shape
            anchors = set()
            for plane in channels:
                area = plane[top:, left:right]
                _, value, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED))
                x, y = x + left, y + top
                center = 65 + y + (h+1)//2
                if value < .48 or (value <= threshold and (
                        (x, y) in anchors or not (5 <= x <= 35 or 65 <= x <= 105))):
                    continue
                anchors.add((x, y))
                edges = [round(c*w/cuts[-1]) for c in cuts]
                scores = [
                    max(float(cv2.matchTemplate(p[y:y+h, x+i:x+j], ref[:, i:j],
                                                cv2.TM_CCOEFF_NORMED)[0, 0]) for p in channels)
                    for i, j in zip(edges, edges[1:])
                ]
                if ((value > threshold and min(scores) >= .32)
                        or (min(scores) >= .66 and sum(scores) >= 3.12)):
                    return 2, x, center
                if sum(s >= .72 for s in scores) >= 3:
                    weak = (1, x, center)
    return weak


@once
def title_evidence(a):
    return _title_evidence(a[65:141, :235].tobytes())


def match_name(a):
    """只识别玩法名称，忽略入口前缀、头像和玩家昵称。"""
    return title_evidence(a)[0] == 2


FRIEND_ROOM = "友人场"
MATCH_ROOM = "比赛场"


# 房间类型供任务展示与流程判断使用。先识别牌桌身份，不能只凭一组通用操作按钮认定房间。
def room_kind(a):
    """只看玩法标题及其前后缀。缺失、遮挡或三人、南场等其他规则均返回未知。"""
    from end_text import _read

    if not controls(a):
        return None
    gray = cv2.cvtColor(a[65:141, :180], cv2.COLOR_BGR2GRAY)
    if cv2.matchTemplate(gray, sample("table"), cv2.TM_CCOEFF_NORMED).max() > .82:
        return FRIEND_ROOM
    # 用玩法名锚定行高。简繁标题、客户端和网页的标题高度不同。
    regions = ((gray, _titles(), .71), (a[65:141, :180, 2], _web_strokes("strokes"), .76))
    candidates = []
    for region, refs, threshold in regions:
        for ref in refs:
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED))
            if score > threshold:
                candidates.append((score, x, 65+y+(ref.shape[0]+1)//2))
    if candidates:
        _, x, center = max(candidates)
    else:
        strength, x, center = title_evidence(a)
        if strength != 2:
            return None
    row = a[center-12:center+13]
    if 65 <= x <= 105:
        expected, kind = "友人场", FRIEND_ROOM
        parts = [row[:, 15:68], row[:, 14:70]]
    elif 5 <= x <= 35:
        expected, kind = "四人东", MATCH_ROOM
        parts = [row[:, 94:145], a[center-11:center+14, 94:145], row[:, 92:146]]
    else:
        return None
    return kind if any(word == expected and conf >= .82 for word, conf in _read(parts)) else None


@lru_cache(maxsize=8)
def _toolbar(raw):
    # 只比对各行字形。绿色通道对已开启的绿字和未开启的蓝灰字都有对比度。
    strip = np.frombuffer(raw, np.uint8).reshape(162, 46)
    ref = sample("toggle")
    points = []
    for i in range(4):
        top = i * 31
        area = strip[top:top+69]
        _, value, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(
            area, ref[top:top+24], cv2.TM_CCOEFF_NORMED))
        if value >= .66:
            points.append((i, x + 12, 248 + top + y + 12))
    if len(points) < 3:
        return ()
    (first, _, y0), (last, _, y1) = points[0], points[-1]
    step = (y1 - y0) / (last - first)
    if (not 28 <= step <= 35 or max(x for _, x, _ in points) - min(x for _, x, _ in points) > 2
            or any(abs(y-y0-(i-first)*step) > 2 for i, _, y in points)):
        return ()
    return tuple(points)


@once
def toolbar(a):
    return _toolbar(a[248:410, :46, 1].tobytes())


@once
def controls(a):
    status = switches(a)
    if sum(val is not None for val in status) < 3:
        return False
    if score(a, "toggle", 7, 271) > .56 or exchange(a):
        return True
    # 单行遮挡或背景干扰时要求至少三行同时读清字形、位置和状态。
    return sum(status[i] is not None and abs(x-19) <= 4 and abs(y-283-i*31) <= 5
               for i, x, y in toolbar(a)) >= 3


def dimmed_table(a):
    """计分遮罩会保留字形，同时压暗四个开关。只用于暂停计时，不能授权点击。"""
    return (not own(a) and not any(x is not None for x in switches(a))
            and len(toolbar(a)) >= 3 and title_evidence(a)[0] > 0)


def _white_strokes(gray):
    return cv2.GaussianBlur(cv2.inRange(gray, 175, 255), (3, 3), 0.9)


@lru_cache(maxsize=1)
def _finish_strokes():
    return _white_strokes(sample("finish"))


@once
def ending(a):
    if score(a, "finish", 419, 31, 10) > 0.76:
        return True
    header = cv2.cvtColor(a[13:83, 400:497], cv2.COLOR_BGR2GRAY)
    if cv2.countNonZero(cv2.inRange(header, 175, 255)) < 110:
        return False
    if cv2.matchTemplate(_white_strokes(header), _finish_strokes(), cv2.TM_CCOEFF_NORMED).max() > .78:
        return True
    if controls(a):
        return False
    from buttons import result_glyph

    for cy in (47, 64):
        crop = a[cy-19:cy+19, 416:498]
        if result_glyph(crop) == "终局" and _text(crop) == "终局":
            return True
    return False


@lru_cache(maxsize=1)
def _end_ok():
    return cv2.GaussianBlur(sample("end_ok"), (3, 3), .85)


def _bright_confirm(a):
    """3.4 的过曝确认补判。字形和本帧两侧底色必须吻合。"""
    region = cv2.cvtColor(a[458:536, 752:914], cv2.COLOR_BGR2GRAY)
    ref = _end_ok()
    scores = cv2.matchTemplate(cv2.GaussianBlur(region, (3, 3), .85), ref, cv2.TM_CCOEFF_NORMED)
    _, best, _, (left, top) = cv2.minMaxLoc(scores)
    if best < .82:
        return False
    x = 752 + left + ref.shape[1] // 2
    y = 458 + top + ref.shape[0] // 2
    if abs(x - 834) > 32 or abs(y - 496) > 24:
        return False
    blue, green, red = cv2.split(a[y-11:y+12, x-48:x+49].astype(np.int16))
    bright = (red >= 185) & (green >= 145) & (red + 8 >= green) & (green + 8 >= blue)
    if min(bright[:, :22].mean(), bright[:, -22:].mean()) < .75:
        return False
    fill = min(np.median(green[:, :22]), np.median(green[:, -22:]))
    ink = (green < fill * .86) & (red > green + 18)
    return cv2.countNonZero(ink[:, 27:70].astype(np.uint8)) >= 55


@once
def yellow_confirm(a):
    area = a[483:510, 781:888]
    if cv2.countNonZero(cv2.inRange(area, (0, 156, 193), (186, 255, 255))) <= 1250:
        # 先排除普通暗色牌桌，避免每帧都做模板匹配。
        return (cv2.countNonZero(cv2.inRange(a[459:533, 753:915], (0, 145, 185), (255, 255, 255)))
                >= 720 and _bright_confirm(a))
    if score(a, "end_ok", 811, 484, 16) > .74 or _bright_confirm(a):
        return True
    from end_text import _button_word, _read

    crop = a[480:514, 786:880]
    return _button_word(crop, next(iter(_read([crop])))) in ("确定", "确认")


def _pt_badge(a, x, y):
    """过曝可能让绿色通道饱和，用色差、圆形和内部白字共同核实 PT。"""
    patch = a[y-29:y+30, x-32:x+33]
    blue, green, red = cv2.split(patch.astype(np.int16))
    cyan = (blue >= 145) & (green >= 72) & (green - red > 39) & (blue - red > 98)
    for left, top, w, h, area in cv2.connectedComponentsWithStats(cyan.astype(np.uint8))[2][1:]:
        if not (14 <= w <= 27 and 14 <= h <= 27 and abs(w - h) <= 4 and .43*w*h < area < .85*w*h):
            continue
        # 亮青色底本身也能通过亮度门槛，不能再把底色算作白字。
        core = np.s_[top+h//4:top+h-h//4, left+w//4:left+w-w//4]
        bright = cv2.inRange(patch[core], (145, 135, 120), (255, 255, 255))
        if np.count_nonzero((bright != 0) & ~cyan[core]) >= 5:
            return True
    return False


def _standings(a):
    if not yellow_confirm(a):
        return False
    badges = ((710, 169), (708, 264), (755, 353), (799, 436))
    return sum(_pt_badge(a, x, y) for x, y in badges) >= 3


@once
def result_page(a):
    if ending(a) or _standings(a):
        return True
    if controls(a):
        return False
    if score(a, "view_record", 840, 76, 16) > .77:
        return True
    crop = a[71:101, 832:913]
    if cv2.countNonZero(cv2.inRange(crop, (60, 145, 175), (255, 255, 255))) < 90:
        return False
    from buttons import result_glyph

    return result_glyph(crop) == "查看详情" and _text(crop).startswith("查看")


@once
def switches(a):
    result = []
    for y in (284, 315, 345, 376):
        b = a[y - 11 : y + 12, 7:31]
        if 65 < cv2.countNonZero(cv2.inRange(b, (0, 160, 0), (255, 255, 105))) < 460:
            result.append(True)
            continue
        if 63 < cv2.countNonZero(cv2.inRange(b, (145, 115, 93), (255, 255, 255))) < 460:
            result.append(False)
            continue
        result.append(None)
    return result


@lru_cache(maxsize=32)
def _caption(shape, pixels):
    from end_text import _read

    crop = np.frombuffer(pixels, np.uint8).reshape(shape)
    word, confidence = next(iter(_read([crop])))
    # 零张还须同时读到三枚推荐标记或完整手牌，不能单凭这个弱读数确认提交。
    return word if confidence >= (.65 if word == "已选0张" else .76) else ""


def _text(crop):
    return _caption(crop.shape, crop.tobytes())


@once
def exchange(a):
    if score(a, "exchange", 373, 336) > .72:
        return True
    line = a[332:356, 367:551]
    ink = cv2.inRange(line, (55, 158, 175), (255, 255, 255))
    if not 230 <= cv2.countNonZero(ink) <= 2400 or cv2.boundingRect(ink)[2] < 118:
        return False
    # OCR 字表缺少「擇」，仅在完整的换牌提示行允许一个字不同。
    return bool(re.fullmatch(r"请选.?[三3]张手牌进行交换", _text(line)))


@once
def exchange_waiting(a):
    """在换牌画面上区分已提交的「等待中」与仍可操作的选择框。"""
    if _matches_strokes(a[349:389, 406:512, 2], "waiting"):
        return True
    return "等待中" in _text(a[354:380, 412:501])


# 比对换牌前后的选中数量时，悬停抬起的牌可能还未选中。读数不清不能当作零张。
@once
def exchange_count(a, *, hover=None):
    zero = score(a, "zero", 425, 357)
    three = score(a, "chosen", 425, 357)
    if max(three, zero) > .86 and abs(three-zero) > .04:
        return 3 if three > zero else 0
    crop = a[354:379, 421:487]
    # 首次 OCR 可能读出置信度高但格式不符的词，仍需换边界再读。
    for part in (crop, crop[1:-1, 1:-1], a[353:381, 416:501]):
        match = re.fullmatch(r"已选([0-3])张", _text(part))
        if match:
            return int(match[1])
    # 网页书法体「選」会误读为「遥」或「送」。只在换牌页用已有样本的
    # 「已选」定位，避开该字，从两种裁剪独立复读后半句。
    if not exchange(a) or exchange_waiting(a):
        return None
    area = cv2.cvtColor(a[352:381, 419:463], cv2.COLOR_BGR2GRAY)
    prefix = sample("zero")[:, :30]
    _, confidence, _, (dx, dy) = cv2.minMaxLoc(
        cv2.matchTemplate(area, prefix, cv2.TM_CCOEFF_NORMED)
    )
    if confidence < .76:
        return None
    x, y = 419 + dx + prefix.shape[1], 352 + dy
    suffix = a[y-2:y+20, x:x+28]
    text = _text(suffix)
    if re.fullmatch(r"[0-3]张", text):
        second = _text(suffix[1:, 1:])
        if second == text:
            return int(text[0])
        if re.fullmatch(r"[0-3]张", second):
            return None
    # 「1張」连读会变成「限」。定位右侧「張」，单独复读夹在两字之间的数字。
    end = cv2.cvtColor(a[y-2:y+20, x+5:x+31], cv2.COLOR_BGR2GRAY)
    _, right_score, _, (rx, ry) = cv2.minMaxLoc(
        cv2.matchTemplate(end, sample("zero")[:, 42:], cv2.TM_CCOEFF_NORMED)
    )
    gap = 5 + rx
    if right_score < .76 or abs(ry-2) > 1 or not 8 <= gap <= 13:
        return None
    mid = x + gap//2 + 1
    digit = a[y:y+18, mid-4:mid+5]
    number = _counter_digit(digit.tobytes())
    if number is not None:
        return number if not re.fullmatch(r"[0-3]张", text) or int(text[0]) == number else None
    # 两端文字均定位且中间确有数字时，用完整手牌的上下边缘补读。
    # 按下前的目标可能因鼠标悬停临时上浮，不计入已选。
    _, _, w, h = cv2.boundingRect(cv2.inRange(digit, (150,)*3, (255,)*3))
    if 3 <= w <= 9 and 10 <= h <= 16:
        raised = exchange_raised(a)
        if raised is not None:
            count = len([x for x in raised if hover is None or abs(x-hover) > 4])
            if 1 <= count <= 3 and (not re.fullmatch(r"[0-3]张", text) or int(text[0]) == count):
                return count
    return None


def exchange_raised(a):
    """要求每一列都能明确区分抬起和落下。末张摸牌位允许为空。"""
    raised = []
    for x in SLOTS:
        strip = a[449:537, x-14:x+15].min(axis=2)
        top, bottom = np.median(strip[:6]), np.median(strip[-6:])
        if top > 175 and bottom < 135 and np.median(strip[58:64]) > 165:
            raised.append(x)
        elif bottom > 165 and top < 155 and np.median(strip[22:26]) > 165:
            continue
        elif x != DRAW or max(top, bottom) >= 135:
            # 亮桌布下看牌身两侧和上下延伸。没有独立摸牌时只允许末列为空。
            height = tile_height(a, x)
            if height == 23 and top > 165 and np.median(strip[58:64]) > 165:
                raised.append(x)
            elif height == 0 and bottom > 165 and np.median(strip[25:28]) > 165:
                continue
            elif x != DRAW or height is not None:
                return None
            else:
                # 仅有十三张时末列可见花纹桌布。缺少成对牌缝时，任何一侧
                # 仍有连续、中性的白面都视为未读清，不能漏计刚抬起的摸牌。
                ends = a[np.array([451, 452, 453, 532, 533, 534]), x-14:x+15]
                white = (ends.min(axis=2) > 165) & (np.ptp(ends, axis=2) < 24)
                if np.ptp(strip[18:56]) > 60 and (white.sum(axis=1) >= 22).any():
                    return None
    return raised


@lru_cache(maxsize=32)
def _counter_digit(pixels):
    from end_text import _read

    crop = np.frombuffer(pixels, np.uint8).reshape(18, 9, 3)
    ink = cv2.inRange(crop, (150,)*3, (255,)*3)
    _, _, w, h = cv2.boundingRect(ink)
    if not (3 <= w <= 9 and 10 <= h <= 16):
        return None
    (first, c1), (second, c2) = _read([crop, crop[1:-1, 1:-1]])
    if first == second and min(c1, c2) >= .85 and first in ("0", "1", "2", "3"):
        return int(first)
    return None


def recommended(a):
    if not exchange(a) or exchange_count(a) != 0:
        return []
    tags = [x for x in SLOTS if tagged(a, x)]
    if len(tags) == 3:
        return tags
    return []


def tagged(a, x, *, hover=False):
    for y in (451, 428) if hover else (451,):
        mask = cv2.inRange(a[y+2:y+15, x - 15 : x + 15], (169, 169, 0), (255, 255, 101))
        if cv2.countNonZero(mask) > 76 and (
            max(score(a, k, x - 15, y, 4) for k in ("tag", "tag2")) > .51
            or _text(a[y-2:y+17, x-18:x+18]) == "推荐"
        ):
            return True
    return False


@once
def round_ok(a):
    crop = cv2.cvtColor(a[458:548, 717:905], cv2.COLOR_BGR2GRAY)
    for name in ("round_ok", "win_ok"):
        pattern = sample(name)
        (_, conf, _, (x, y)) = cv2.minMaxLoc(cv2.matchTemplate(crop, pattern, cv2.TM_CCOEFF_NORMED))
        if conf > 0.79:
            return (x + 717 + pattern.shape[1] // 2, y + 458 + pattern.shape[0] // 2)
    # 只在右下角蓝底白字的结算按钮上补识别，避开普通手牌和黄色终局按钮。
    area = a[458:548, 717:905]
    blue = cv2.inRange(area, (112, 45, 0), (255, 202, 135))
    if cv2.countNonZero(blue) < 900 or controls(a):
        return None
    from end_text import _button_boxes, _button_word, _read, dialog_bounds

    if dialog_bounds(a):
        return None
    # 客户端流局页有倒计时和金色「確認」，框线被特效截断时无法靠轮廓找到。
    if (cv2.countNonZero(blue[39:70, 73:161]) > 760 and match_name(a)
            and brush_text.matches(a, "round")):
        return (834, 513)
    targets = []
    for (x, y), button in _button_boxes(a, 450):
        if not (755 <= x <= 867 and 473 <= y <= 529):
            continue
        cx, cy = x - 717, y - 458
        if cv2.countNonZero(blue[cy-12:cy+12, cx-32:cx+32]) < 700:
            continue
        if _button_word(button, next(iter(_read([button])))) in ("确定", "确认"):
            targets.append((x, y))
    return targets[0] if len(targets) == 1 else None


def _confirm(a, minimum):
    if score(a, "exchange_ok", 578, 391) > minimum:
        return True
    from buttons import _read

    return _read(a[387:437, 573:673]) == "confirm"


@once
def choosing_discard(a):
    """立直选牌界面会压暗普通手牌，右侧显示返回箭头。"""
    return a is not None and score(a, "bright_return", 663, 405) > .8


@once
def action_ok(a):
    if exchange(a):
        return False
    if _confirm(a, .78):
        return True
    return _lit_confirm(a)


def _lit_confirm(a):
    crop = a[387:437, 573:673]
    if cv2.countNonZero(cv2.inRange(crop, (0, 50, 175), (160, 240, 255))) <= 120:
        return False
    ink = cv2.inRange(crop, (150,) * 3, (255,) * 3)
    return _text(cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)) in ("确认", "确定")


@once
def final_ok(a):
    if score(a, "finish", 419, 31) > 0.76 and score(a, "end_ok", 811, 484) > 0.77:
        return True
    return yellow_confirm(a) and ending(a)


@once
def selected(a):
    if not exchange(a) or exchange_count(a) != 3:
        return False
    gold = cv2.inRange(a[403:438, 575:674], (0, 50, 175), (160, 240, 255))
    if cv2.countNonZero(gold) <= 120:
        return False
    return brush_text.matches(a, "selected") or _confirm(a, .71) or _lit_confirm(a)


@once
def own(a):
    # 自家回合标志位于计分盘下缘。滤掉贯穿左右两侧的金色棒体或整片闪光。
    band = cv2.inRange(a[263:273, 420:497], (0, 183, 215), (223, 255, 255))
    middle = band[:, 19:58]
    if cv2.countNonZero(middle) <= 98:
        return False
    crossing = (band[:, :12].mean(axis=1) > 160) & (band[:, -12:].mean(axis=1) > 160)
    if cv2.countNonZero(middle[~crossing]) <= 98:
        return False
    # 手臂或和牌演出也能盖满灯槽。立直棒会遮掉部分金色，只有偏白且
    # 上下槽外又溢出至少一整行等量的亮色时才否决，保留真实的窄灯带。
    gold = cv2.inRange(a[263:273, 439:478], (0, 183, 215), (170, 255, 255))
    if cv2.countNonZero(gold[~crossing]) >= 60:
        return True
    spill = cv2.inRange(a[257:279, 439:478], (0, 183, 215), (223, 255, 255))
    return cv2.countNonZero(spill[:5]) + cv2.countNonZero(spill[-5:]) < middle.shape[1]


@once
def scoring_animation(frame):
    """和牌演出中可能连续结算多家。核对蓝色计分区及下缘的橙色斜边。"""
    panel = frame[203:380:5, 390:879:5].astype(np.int16)
    blue, _, red = cv2.split(panel)
    if ((blue - red > 55) & (blue > 93) & (red < 88)).mean() < .55:
        return False
    x = np.arange(733, 904)
    y = 476 - np.rint(x * .105).astype(int)
    b, g, r = frame[y, x].astype(np.int16).T
    return ((r - b > 65) & (r > 135) & (g > b)).mean() > .65


def scene_sample(frame):
    # 不含操作栏、手牌和头像，单张弃牌或摸牌不应触发全屏转场。
    return cv2.resize(frame[90:446, 170:748], (64, 40), interpolation=cv2.INTER_AREA)


def scene_moved(previous, current):
    return previous is not None and (cv2.absdiff(previous, current).max(axis=2) > 48).mean() > 0.24


def has_draw(a, x=DRAW):
    return score(a, "draw", x - 22, 464, 3) > 0.65 and a[475:529, x - 18 : x + 18].mean() > 148
