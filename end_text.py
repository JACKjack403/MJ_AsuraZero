"""离线读取结算页的按钮。只接受完整、明确的目标词。"""

import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from frame_reuse import once
import background_options
import room
import vision as v

DATA = Path(__file__).resolve().parent / "models"
REPLAY = "再来一局"
POPUP_OK = "弹窗确认"
RECONNECT = "恢复对局"
REWARD = "对局礼物"
REWARD_BLANK = (459, 426)
PROGRESS_OK = "任务进度确认"
PROGRESS_BLANK = "任务进度空白"
NEXT = {"确认", "继续", "下一步", "确定"}
_REPLAY_TEXT = re.compile("再[来來][一1][局场場](?:[（(]?\\d{1,3}[秒sS]?[）)]?)?")


@lru_cache(maxsize=2)
def _model(kind):
    import onnxruntime as ort

    flags = ort.SessionOptions()
    flags.intra_op_num_threads = 2
    flags.inter_op_num_threads = 1
    flags.log_severity_level = 3
    path = DATA / f"ch_PP-OCRv4_{kind}_infer.onnx"
    return ort.InferenceSession(
        path.read_bytes(), sess_options=flags, providers=["CPUExecutionProvider"]
    )


@lru_cache(maxsize=1)
def _alphabet():
    return (
        [""] + _model("rec").get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    )


def _tensor(image):
    if background_options.ENABLED:
        # 只在独立的连续输出上运算，保留原来的除法顺序和 float32 舍入。
        x = image.transpose(2, 0, 1).astype(np.float32, order="C", copy=True)
        x /= 127.5
        x -= 1
        return x
    return np.ascontiguousarray((image.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1))


def _run(kind, inputs):
    model = _model(kind)
    return model.run(None, {model.get_inputs()[0].name: inputs})[0]


def _boxes(region, wide=False):
    (h, w) = region.shape[:2]
    size = tuple(32 * max(1, round(n * 1.35 / 32)) for n in (w, h))
    image = cv2.resize(region, size, interpolation=cv2.INTER_CUBIC)
    prob = _run("det", _tensor(image)[None])[0, 0]
    binary = (prob > 0.27).astype(np.uint8)
    (contours, _) = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        (left, top, bw, bh) = cv2.boundingRect(contour)
        if bh < 7 or not 1.0 < bw / bh < (19 if wide else 9.5):
            continue
        if prob[top : top + bh, left : left + bw].mean() < 0.28:
            continue
        pad = 0.58 * bh
        start = max(0, round((left - pad) * w / size[0]))
        end = min(w, round((left + bw + pad) * w / size[0]))
        y1 = max(0, round((top - pad) * h / size[1]))
        y2 = min(h, round((top + bh + pad) * h / size[1]))
        if 16 <= end - start <= (420 if wide else 204) and 10 <= y2 - y1 <= 77:
            yield (start, y1, end, y2)


_CHINESE = str.maketrans(dict(pair for pair in (
    "來来 確确 認认 繼继 續续 請请 選选 擇择 張张 進进 換换 薦荐 過过 榮荣 槓杠 "
    "網网 絡络 連连 線线 斷断 開开 異异 時时 穩稳 錯错 誤误 敗败 對对 結结 試试 "
    "遊游 戲戏 關关 閉闭 後后 獲获 禮礼 獎奖 勵励 寶宝 點点 擊击 輕轻 觸触 區区 處处 畫画 "
    "購购 買买 費费 離离 棄弃 廳厅 刪删 兌兑 錄录 帳账 賬账 號号 贈赠 領领 羅罗 戰战 東东 "
    "場场 終终 詳详 譜谱 嗎吗 計计 銅铜 幣币 級级 達达 務务 額额"
).split()))


def _read(parts):
    letters = _alphabet()
    batch = np.zeros((len(parts), 3, 48, 320), np.float32)
    for i, part in enumerate(parts):
        width = min(320, max(1, round(48 * part.shape[1] / part.shape[0])))
        batch[i, :, :, :width] = _tensor(
            cv2.resize(part, (width, 48), interpolation=cv2.INTER_CUBIC)
        )
    for scores in _run("rec", batch):
        idx = scores.argmax(axis=1)
        keep = (idx != 0) & (idx != np.r_[0, idx[:-1]])
        text = "".join("".join(letters[c] for c in idx[keep]).split())
        confidence = float(scores.max(axis=1)[keep].mean()) if keep.any() else 0.0
        yield (text.translate(_CHINESE), confidence)


def labels(region, wide=False):
    boxes = list(_boxes(region, wide))[:36]
    for offset in range(0, len(boxes), 8):
        group = boxes[offset : offset + 8]
        parts = [region[y:t, x:r] for (x, y, r, t) in group]
        for (x, y, r, t), (text, conf) in zip(group, _read(parts)):
            if text:
                yield (text, conf, ((x + r) // 2, (y + t) // 2))


def _button_boxes(frame, top=390, *, include_wide=False):
    """从轮廓独立找按钮。即使文字检测漏框，也能单读确认旁边的按钮。"""
    band = frame[top:560]
    edges = cv2.Canny(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), 38, 110)
    kernel = np.ones((3, 3), np.uint8)
    outlines = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    bright = cv2.inRange(cv2.max(band[:, :, 0], band[:, :, 2]), 202, 255)
    blue = cv2.inRange(cv2.cvtColor(band, cv2.COLOR_BGR2HSV), (96, 90, 95), (123, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, kernel)
    centers = []
    for mask in (outlines, bright, blue):
        (contours, _) = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            (x, y, w, h) = cv2.boundingRect(contour)
            # 宽按钮只用于否决点击，不放宽可点击目标。
            wide = include_wide and 216 < w <= 400 and 2.15 <= w / h <= 10
            if not (23 <= h <= 62 and (wide or (76 <= w <= 216 and 2.15 <= w / h <= 5.9))):
                continue
            if cv2.contourArea(contour) < 0.83 * w * h:
                continue
            (cx, cy) = (x + w // 2, y + top + h // 2)
            if any(abs(cx - i) < 14 and abs(cy - j) < 12 for (i, j) in centers):
                continue
            centers.append((cx, cy))
            (dx, dy) = (w // 14, h // 8)
            yield ((cx, cy), band[y + dy : y + h - dy, x + dx : x + w - dx])


def lit(frame, pos):
    (x, y) = pos
    patch = frame[max(0, y - 12) : y + 13, max(0, x - 43) : x + 44]
    return bool(patch.size and (patch.max(axis=2) > 152).mean() > 0.12)


def _dialog_outline(frame):
    """按前景框定位，正文、按钮数量和左右次序均可变化。"""
    gold = cv2.inRange(frame, (55, 120, 175), (174, 215, 255))
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    (contours, _) = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        if not (
            260 <= w <= 838
            and 118 <= h <= 510
            and (abs(x + w // 2 - 459) < 80)
            and (abs(y + h // 2 - 281) < 100)
        ):
            continue
        if cv2.contourArea(contour) > 0.79 * w * h:
            return (x, y, w, h)


@once
def dialog_bounds(frame):
    bounds = _dialog_outline(frame)
    if bounds:
        return bounds
    middle = frame[189:360, 306:612]
    if cv2.inRange(middle, (46, 25, 15), (118, 85, 72)).mean() > 212:
        return (170, 96, 578, 372)


def _dialog_lines(frame, bounds, button_y):
    (x, y, w, _) = bounds
    body = frame[y + 9 : button_y - 25, x + w // 9 : x + w - w // 9]
    mask = body.max(axis=2) > 157
    yy = np.flatnonzero(mask.sum(axis=1) > 5)
    for group in np.split(yy, np.where(np.diff(yy) > 4)[0] + 1):
        if len(group) < 7 or len(group) > 45:
            continue
        (top, bottom) = (group[0], group[-1] + 1)
        xx = np.where(mask[top:bottom])[1]
        yield body[max(top - 5, 0) : bottom + 5, max(xx.min() - 7, 0) : xx.max() + 8]


def _button_word(crop, reading):
    """缺字的 OCR 结果须由完整按钮字形独立核验，不能把单个「确」当确认。"""
    from buttons import result_glyph

    word, confidence = reading
    if confidence >= .82 and (word in NEXT or _REPLAY_TEXT.fullmatch(word)):
        return word
    hint = {"确": "确认", "续": "继续", "关": "关闭"}.get(word) if confidence >= .82 else None
    if hint or confidence < .82:
        label = result_glyph(crop, hint=hint)
        if label in ("确认", "继续", "关闭", REPLAY) and (not hint or label == hint):
            return label
    return word if confidence >= .82 and not hint else None


def progress_panel(frame):
    """任务条旁的分数与绿色填充须同一行出现，排除牌桌、弹窗和普通积分。"""
    if dialog_bounds(frame) or v.controls(frame) or not v.result_page(frame):
        return False
    area = frame[126:435, 335:520]
    green = cv2.inRange(area, (35, 150, 20), (185, 255, 160))
    for x, y, w, h, n in cv2.connectedComponentsWithStats(green)[2][1:]:
        if not (12 <= x <= 45 and 5 <= w <= 145 and 7 <= h <= 16 and n >= w*h*.8):
            continue
        cy = 126 + y + h//2
        parts = [frame[cy-14:cy+14, 490:535], frame[cy-13:cy+13, 480:544]]
        for word, conf in _read(parts):
            match = re.fullmatch(r"(\d{1,6})[/／](\d{1,6})", word)
            if match and conf >= .72 and 0 < int(match[1]) <= int(match[2]):
                return True
    return False


def progress_confirm(frame):
    return _progress_ok(frame) if progress_panel(frame) else None


def _progress_ok(frame):
    targets = []
    for (x, y), crop in _button_boxes(frame, 452):
        if abs(x-838) > 28 or abs(y-497) > 20:
            continue
        gold = cv2.inRange(crop, (0, 150, 185), (190, 255, 255))
        if gold.mean() < 130:
            continue
        if _button_word(crop, next(iter(_read([crop])))) in ("确认", "确定"):
            targets.append((x, y))
    return targets[0] if len(targets) == 1 else None


# 前景弹窗有独立的查找边界。只在边界内读按钮，防止把下层结算页仍露出的确认按钮当成目标。
def dialog_button(frame, bounds, *, rematch_only=False):
    (x, y, w, h) = bounds
    top = y + h // 2
    boxes = [
        (pos, crop)
        for (pos, crop) in _button_boxes(frame, top - 26)
        if x < pos[0] < x + w and top < pos[1] < y + h and lit(frame, pos)
    ]
    if not boxes:
        return None
    row = max(pos[1] for (pos, _) in boxes)
    boxes = [(pos, crop) for (pos, crop) in boxes if abs(pos[1] - row) < 24]
    parts = [crop for (_, crop) in boxes]
    lines = list(_dialog_lines(frame, bounds, row))[:10]
    decoded = list(_read(parts + lines))
    body = "".join(word for (word, c) in decoded[len(parts) :] if c > 0.72)
    possible = "".join(word for word, _ in decoded[len(parts):])
    if any(
        s in possible
        for s in (
            "购买",
            "充值",
            "支付",
            "消耗",
            "花费",
            "扣除",
            "退出",
            "解散",
            "离开",
            "放弃",
            "取消匹配",
            "返回大",
            "删除",
            "兑换",
            "允换",
            "登录",
            "登入",
            "账号",
            "帐号",
            "切换",
            "赠送",
            "选",
        )
    ):
        return None
    # 字表没有「戰」「嗎」，只有标题、玩法、四人东和匹配问题共同成立才容许缺字。
    rematch = any(token in possible for token in ("匹配", "修罗", "四人", "再来一"))
    if rematch_only or rematch:
        lines = [word for word, confidence in decoded[len(parts):] if confidence >= .80]
        if not (any(_REPLAY_TEXT.fullmatch(line) for line in lines)
                and any(re.fullmatch(r"修罗之战?[·•・.﹒]?四人东", line) for line in lines)
                and any(re.fullmatch(r"的匹配对局吗?[？?]?", line) for line in lines)
                and not any(s in possible for s in ("三人", "四人南"))):
            return None
    actions = [(word, pos) for (pos, crop), reading in zip(boxes, decoded)
               if (word := _button_word(crop, reading))]
    retry = {"重试", "重连", "重新连接", "重新连线", "重新连接游戏", "返回对局", "继续对局", "重新进入对局"}
    lost = re.search(
        r"网[络路].{0,6}(异常|超时|中断|断开|不稳定|错误|失败)|连[接线].{0,5}(断开|失败|中断|超时)"
        r"|断开.{0,4}连[接线]|重新连[接线]|对局尚未结束|未结束的对局|正在进行的对局",
        body,
    )
    # 模型字表不含「斷」。仅允许固定断线句省略该字。
    lost = lost or re.fullmatch(r"网[络路]连[线接]已(?:中|开)[！!。]?", body)
    if lost or any(word in retry for word, _ in actions):
        targets = [
            pos for word, pos in actions if word in retry or (lost and word in {"确认", "确定"})
        ]
        if (
            len(targets) == 1
            and len(actions) == len(boxes)
            and all(pos == targets[0] or word in ("取消", "稍后", "关闭") for word, pos in actions)
            and (lost or any(word in retry - {"重试"} for word, _ in actions))
        ):
            return (RECONNECT, targets[0])
        return None
    replay = [pos for (word, pos) in actions if _REPLAY_TEXT.fullmatch(word)]
    if replay and not (rematch_only or rematch):
        if len(replay) == 1:
            return (REPLAY, replay[0])
        return None
    # 字表缺字会把「是否放棄」截成「是否放」。普通弹窗还要有明确结算语境。
    if not rematch and (
        "是否" in possible or not re.search(
            r"终局|结算|对局结束|对局完成|任务(?:进度|完成|达成)|获得|奖励|宝箱|礼物|升级", body
        )
    ):
        return None
    advances = {"确认", "确定"} if rematch else NEXT
    confirms = [pos for (word, pos) in actions if word in advances]
    if (
        len(confirms) == 1
        and len(actions) == len(boxes)
        and all(
            word in advances or word in ("取消", "关闭", "返回", "稍后")
            for (word, _) in actions
        )
    ):
        return (POPUP_OK, confirms[0])
    return None


_GIFT = re.compile(
    r"(?:恭喜(?:你|您)?)?(?:已|成功)?获得(?:了)?(?:以下|如下)?(?:的)?(?:物品|道具|奖励|礼物|对局奖励|对局礼物)"
    r"|恭喜(?:你|您)?获得|一姬的礼物盒|对局礼物|礼物奖励|对局奖励|宝匣奖励|宝箱奖励|奖励获得|物品获得"
)
_TAP = re.compile(
    r"(?:请)?(?:点击|轻触|点按)(?:屏幕)?(?:任意|空白)(?:位置|区域|地方|处|画面|屏幕)?(?:以)?(?:继续|关闭|返回|确认|跳过)?"
)


@lru_cache(maxsize=1)
def _reward_titles():
    # 3.4 的标题模板只保留蓝通道，金色字的红绿通道更容易饱和。
    ref = room.sample("reward_title")
    return tuple(cv2.GaussianBlur(cv2.resize(ref, None, fx=k, fy=k), (5, 5), 1)
                 for k in (1., .98, 1.02, .96, 1.04))


def _reward_border(frame, center):
    # 只在提示区与浮层的交界附近找线，排除更下方大块高亮区域的上沿。
    radius = 16
    band = frame[center-radius-3:center+radius+4, 28:-28]
    band = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.int16)
    contrast = band[3:-3] - np.minimum(band[:-6], band[6:])
    fraction = (contrast > 25).mean(axis=1)
    row = int(fraction.argmax())
    if fraction[row] > .46:
        return center - radius + row


def _reward_title(frame, top, *, electron_result=False):
    area = frame[top-78:top-3, 354:572]
    blue = cv2.GaussianBlur(area[:, :, 0], (5, 5), 1)
    if any(cv2.matchTemplate(blue, ref, cv2.TM_CCOEFF_NORMED).max() > .70
           for ref in _reward_titles()):
        return True
    label = area[18:66, 28:190]
    titles = ("获得奖励", "获得物品", "获得道具", "获得礼物", "獲得獎勵")
    if any(conf >= .88 and word in titles
           for word, conf in _read([label, cv2.cvtColor(label[:, :, 0], cv2.COLOR_GRAY2BGR)])):
        return True
    # 网页繁体「獲」与整行模板差异大，OCR 字表又缺「獎勵」。仅在双横线
    # 已确认时，分别核对标题右半字形和左半文字。左半留 4 像素缩放余量。
    suffix = blue[14:70, 98:196]
    if not any(cv2.matchTemplate(suffix, ref[:, ref.shape[1] // 2:], cv2.TM_CCOEFF_NORMED).max() > .75
               for ref in _reward_titles()):
        if not electron_result:
            return False
        # 蓝白特效会淹没蓝通道中的「獎勵」。仅补读右半金字，仍须通过左半文字复核。
        b, g, r = cv2.split(area.astype(np.float32))
        gold = cv2.GaussianBlur(np.minimum(g, r) - .5 * b, (5, 5), 1)[14:70, 98:196]
        def suffix_score(channel):
            return max(cv2.matchTemplate(channel, ref[:, ref.shape[1] // 2:].astype(np.float32),
                                         cv2.TM_CCOEFF_NORMED).max() for ref in _reward_titles())

        score = suffix_score(gold)
        if score <= .75:
            # 仅补验金字接近门槛的右半标题。增强亮部以抑制半透明层的中亮背景。
            if score <= .70 or suffix_score(cv2.GaussianBlur(g * g, (5, 5), 1)[14:70, 98:196]) <= .75:
                return False
    prefix = label[:, :85]
    return any(word == "获得" and conf >= .90
               for word, conf in _read([prefix, cv2.cvtColor(prefix[:, :, 0], cv2.COLOR_GRAY2BGR)]))


def _reward_landing_blocked(frame):
    # 按钮与背景粘连时轮廓可能不完整，落点被蓝色或金色按钮主体覆盖也不点。
    hue, saturation, value = cv2.split(cv2.cvtColor(frame[414:439, 416:503], cv2.COLOR_BGR2HSV))
    button = ((96 <= hue) & (hue <= 123)) | ((12 <= hue) & (hue <= 36))
    return (button & (saturation >= 90) & (value > 152)).mean() > .6


def _same_reward_items(before, latest, top, bottom):
    # 物品框是不透明的正方形。按横线间距换算尺寸，不把框外透出的角色当作物品。
    scale = (bottom - top) / 193
    y = top + round(63 * scale)
    half = round(33 * scale)
    rows = slice(y - half + 5, y + half - 5)

    def cards(frame):
        edges = cv2.Canny(frame, 32, 83)

        def square(x):
            cols = slice(x - half + 5, x + half - 5)
            for dx in (-half, half):
                if edges[rows, x+dx-3:x+dx+4].any(axis=1).mean() < .85:
                    return False
                if edges[y+dx-3:y+dx+4, cols].any(axis=0).mean() < .85:
                    return False
            return True

        # 奖励从中间向两边成对排布，不能将单侧立绘的边缘算作额外物品。
        xs = [459] if square(459) else []
        for i in range(2 if xs else 1, 6, 2):
            step = round(i * 51.5 * scale)
            if not (square(459-step) and square(459+step)):
                break
            xs.extend((459-step, 459+step))
        return xs

    xs = cards(before)
    if xs != cards(latest):
        return False
    if not xs:
        # 无标准物品框的旧样式仍要求中部及落点稳定，不能按动效放行。
        panel = np.s_[top + 3:455, 306:612]
        return cv2.blur(cv2.absdiff(before[panel], latest[panel]), (10, 8)).max() <= 24
    for x in xs:
        area = np.s_[rows, x-half+4:x+half-4]
        if cv2.blur(cv2.absdiff(before[area], latest[area]), (10, 8)).max() > 24:
            return False
    return True


def same_reward_banner(before, latest, target):
    """只复核已完整识字的全宽奖励浮层，不能用来单独识别或选择落点。"""
    if target != REWARD_BLANK or room.score(latest, "friend", 566, 353, 16) > .54:
        return False
    if v.controls(latest) or v.exchange(latest) or _reward_landing_blocked(latest):
        return False
    if dialog_bounds(latest) != dialog_bounds(before):
        return False
    top, bottom = (_reward_border(latest, y) for y in (180, 373))
    if top is None or bottom is None or not 165 <= bottom - top <= 225:
        return False
    for y, line in ((180, top), (373, bottom)):
        old = _reward_border(before, y)
        if old is None or abs(old - line) > 1:
            return False
    if any(lit(latest, p) for p, _ in _button_boxes(latest, top + 12, include_wide=True)):
        return False
    # 用刚完成识字的标题作参照。逐半核对，末帧不再运行耗时的整页 OCR。
    for x in (382, 460):
        area = np.s_[top-60:top-14, x:x+78]
        if cv2.matchTemplate(latest[area], before[area], cv2.TM_CCOEFF_NORMED)[0, 0] < .85:
            return False
    return _same_reward_items(before, latest, top, bottom)


# 奖励页需要多处证据同时匹配。亮度变化会影响标题和物品区域，单个高亮按钮不足以授权点击。
def reward(frame, *, electron_result=False, diagnose=None):
    """仅对居中的中文获得通知或明确的轻触提示返回一个空白落点。"""
    top = _reward_border(frame, 180)
    bottom = _reward_border(frame, 373) if top is not None else None
    banner = (bottom is not None and 165 <= bottom - top <= 225
              and _reward_title(frame, top, electron_result=electron_result))
    # 全宽浮层从上边线下方检查完整按钮轮廓。从 y=325 截断过曝立绘会造出矩形。
    start = top + 12 if banner else 325
    if any(lit(frame, p) for p, _ in _button_boxes(frame, start, include_wide=True)):
        if diagnose:
            diagnose("foreground_button")
        return None
    rows = labels(frame[36:550, 130:788], wide=True)
    heading = hint = False
    for word, confidence, (x, y) in rows:
        if confidence < 0.65:
            continue
        if (
            re.search(
                "选择|自选|赠送|购买|消耗|使用|支付|充值|兑换|领取|前往|登录|登入|匹配|返回大厅|再来一局|取消|网[络路]|连[接线]",
                word,
            )
            or word in NEXT
        ):
            if diagnose:
                diagnose("action_label")
            return None
        if confidence < 0.84 or abs(x - 329) > 107:
            continue
        word = word.strip("！!~。·-【】<>《》")
        heading |= y < 260 and bool(_GIFT.fullmatch(word))
        hint |= y > 280 and bool(_TAP.fullmatch(word))
    # 全宽奖励浮层可能完全没有平整的暗区。核对标题、两条横线及前景按钮后，
    # 使用底部提示区的共同中心，避免边缘亮度造成一像素抖动而复核失败。
    if banner:
        if _dialog_outline(frame) or _reward_landing_blocked(frame):
            if diagnose:
                diagnose("overlay_or_landing")
            return None
        return (REWARD, REWARD_BLANK)
    if not (heading or hint):
        if diagnose:
            diagnose("title" if bottom is not None and 165 <= bottom - top <= 225 else "borders_or_text")
        return None
    # 避开手牌、物品图标、右下角的结算按钮以及两侧的开关。
    for x, y in ((269, 405), (649, 405), (459, 438)):
        patch = frame[y - 10 : y + 11, x - 22 : x + 23]
        if patch.mean() < 120 and patch.std(axis=(0, 1)).max() < 17:
            return (REWARD, (x, y))
    if diagnose:
        diagnose("no_clear_point")
    return None


def notice(frame, *, electron_result=False, diagnose=None):
    if room.score(frame, "friend", 566, 353, 16) > 0.54:
        if diagnose:
            diagnose("room")
        return None
    bounds = dialog_bounds(frame)
    if bounds:
        target = dialog_button(frame, bounds)
        if target and target[0] == RECONNECT:
            return target
        if target or next(_button_boxes(frame, bounds[1] + bounds[3] // 2 - 26), None):
            if diagnose:
                diagnose("dialog")
            return None
    if not v.controls(frame) and not v.exchange(frame):
        return reward(frame, electron_result=electron_result, diagnose=diagnose)
    if diagnose:
        diagnose("table_controls")


def _progress_target(frame, rows):
    # 续局文字已优先检查过。按钮缺字、变暗或出现其他选择时，不能当作空白页。
    if room.score(frame, "friend", 566, 353, 16) > .54:
        return None
    point = _progress_ok(frame)
    for (x, y), _ in _button_boxes(frame, 390, include_wide=True):
        if point and abs(x-point[0]) < 15 and abs(y-point[1]) < 12:
            continue
        if lit(frame, (x, y)):
            return None
    for word, conf, (x, y) in rows:
        if point and abs(x-point[0]) < 55 and abs(y-point[1]) < 20:
            continue
        if y >= 450 and (conf >= .75 or word in NEXT or word in ("确", "取消", "返回")):
            return None
    if point:
        return PROGRESS_OK, point
    # 任务条下方、右下按钮左上方。即使按钮此时才淡入也不会落在按钮上。
    patch = frame[445:466, 528:573]
    if patch.max() < 110 and patch.std(axis=(0, 1)).max() < 12:
        return PROGRESS_BLANK, (550, 455)


def rank_effect_only(before, latest, target):
    """仅在 Electron 标准结算底行区分左侧特效与选项变化。"""
    word, (x, y) = target
    if abs(y - 496) > 16 or not (
        (word in NEXT and abs(x - 834) <= 16) or (word == REPLAY and abs(x - 699) <= 16)
    ):
        return False

    def changed(left, right):
        row = np.s_[y-28:y+29, left:right]
        return cv2.blur(cv2.absdiff(before[row], latest[row]), (12, 8)).max() > 24

    # 两个按钮约宽 120，左边的续局按钮即使尚未出现也必须保护。
    if changed(620, None):
        return False
    for (cx, cy), _ in _button_boxes(latest, include_wide=True):
        if x-375 <= cx < 620 and abs(cy-y) < 28 and lit(latest, (cx, cy)):
            if changed(cx-46, cx+47):
                return False

    # 新选项与亮色特效粘连时，轮廓可能不闭合。按按钮高度找同时新增的上下长边。
    def horizontal_edges(frame):
        band = frame[y-47:y+49, x-375:620]
        edge = cv2.absdiff(band[:-3], band[3:]).max(axis=2) > 32
        return cv2.boxFilter(edge.astype(np.uint8), -1, (65, 1), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)

    added = cv2.subtract(horizontal_edges(latest), horizontal_edges(before)) >= 48
    return not any((added[:-h] & added[h:]).any() for h in range(23, 63))


def _same_progress_confirm(before, latest, point):
    """只复核已识别的任务确认。角色动画可穿过任务条背景。"""
    if not rank_effect_only(before, latest, ("确认", point)):
        return False
    # 与 progress_panel 对齐，检查所有任务条的位置与填充长度。
    def bars(frame):
        green = cv2.inRange(frame[126:435, 335:520], (35, 150, 20), (185, 255, 160))
        return sorted((x, y, w, h) for x, y, w, h, n in cv2.connectedComponentsWithStats(green)[2][1:]
                      if 12 <= x <= 45 and 5 <= w <= 145 and 7 <= h <= 16 and n >= w*h*.8)

    rows = bars(before)
    if not rows or rows != bars(latest):
        return False
    for _, y, _, h in rows:
        cy = 126 + y + h//2
        score = np.s_[cy-14:cy+14, 480:544]
        if cv2.blur(cv2.absdiff(before[score], latest[score]), (4, 4)).max() > 48:
            return False
    # 新帧仍须独立通过原有整页识别，包括排除续局、其他选项与缺字。
    return button(latest, allow_progress=True) == (PROGRESS_OK, point)


class ResultCheck:
    """只在一次点击的两道复核之间共用同一帧的结算识字结果。"""

    def __init__(self, verify):
        self.verify = verify
        self.frame = None

    def read(self, frame):
        if frame is not self.frame:
            self.result = button(frame, allow_progress=True)
            self.frame = frame
        return self.result

    def __call__(self, frame):
        return self.verify(frame, self.read(frame))

    # 点击前对照最新页面，区分仍是原结算目标和同位置已经换成下一层弹窗。
    def unchanged(self, latest):
        """整页识字后再取一帧。只核对同次结算动作，不为新帧缓存旧字。"""
        if self.frame is None or not self.result or latest.shape != self.frame.shape:
            return False
        word, (x, y) = self.result
        bounds = dialog_bounds(self.frame)
        if dialog_bounds(latest) != bounds:
            return False
        if bounds:
            # 同一位置也可能换成另一条询问，弹窗正文必须保持一致。
            l, t, w, h = bounds
            area = np.s_[t:t+h, l:l+w]
            if not np.array_equal(latest[area], self.frame[area]):
                return False
        elif word in (PROGRESS_OK, PROGRESS_BLANK):
            if not np.array_equal(latest[126:560, 335:], self.frame[126:560, 335:]):
                if word != PROGRESS_OK or not _same_progress_confirm(self.frame, latest, (x, y)):
                    return False
        else:
            # 只忽略远离按钮的角色动画。同排新出现的续局按钮必须交还完整识别。
            row = np.s_[y-28:y+29, max(0, x-375):x+376]
            if cv2.blur(cv2.absdiff(self.frame[row], latest[row]), (12, 8)).max() > 24:
                if not rank_effect_only(self.frame, latest, self.result):
                    return False
            if not lit(latest, (x, y)):
                return False
        glyph = np.s_[y-13:y+14, x-46:x+47]
        if cv2.blur(cv2.absdiff(self.frame[glyph], latest[glyph]), (4, 4)).max() > 16:
            return False
        return self.verify(latest, self.result)


def button(frame, *, allow_progress=False):
    """结算只选唯一的续局目标。旁边还有未读清的按钮时不能点确认。"""
    bounds = dialog_bounds(frame)
    if bounds:
        return dialog_button(frame, bounds)
    rows = [
        (word, conf, (x + 20, y + 310)) for (word, conf, (x, y)) in labels(frame[310:555, 20:904])
    ]
    replay = [pos for (word, conf, pos) in rows if _REPLAY_TEXT.fullmatch(word) and conf >= 0.82]
    if replay:
        if len(replay) == 1 and lit(frame, replay[0]):
            return (REPLAY, replay[0])
        return None
    advance = [(word, pos) for (word, conf, pos) in rows if word in NEXT and conf >= 0.82]
    target = advance[0] if len(advance) == 1 else None
    hints = [
        pos
        for (word, _, pos) in rows
        if any(s in word for s in ("再来", "再來", "一局", "一场", "一場"))
    ]
    extra = []
    for (cx, cy), crop in _button_boxes(frame):
        if not lit(frame, (cx, cy)):
            continue
        if target:
            (x, y) = target[1]
            if abs(cy - y) < 22 and abs(cx - x) < 46:
                continue
        extra.append(((cx, cy), crop))
    if extra:
        local_next = []
        for (pos, crop), reading in zip(extra, _read([crop for (_, crop) in extra])):
            word = _button_word(crop, reading)
            if not word:
                continue
            if _REPLAY_TEXT.fullmatch(word):
                if hints and (
                    not any(abs(x - pos[0]) < 65 and abs(y - pos[1]) < 24 for (x, y) in hints)
                ):
                    return None
                replay.append(pos)
                continue
            if word in NEXT:
                local_next.append((word, pos))
        if replay:
            if len(replay) == 1:
                return (REPLAY, replay[0])
            return None
        if not advance and len(local_next) == 1:
            target = local_next[0]
    if hints:
        return None
    if (target or allow_progress) and progress_panel(frame):
        return _progress_target(frame, rows) if allow_progress else None
    if not target or not lit(frame, target[1]):
        return None
    (x, y) = target[1]
    if any(abs(cy - y) < 28 and 46 <= abs(cx - x) < 360 for ((cx, cy), _) in extra):
        return None
    return target


def title(frame):
    return any(
        "修罗之战" in word.replace("羅", "罗").replace("戰", "战") and conf > 0.76
        for (word, conf, _) in labels(frame[53:150, :251])
    )
