"""离线读取结算页的按钮。只接受完整、明确的目标词。"""

import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import room
import vision as v

DATA = Path(__file__).resolve().parent / "models"
REPLAY = "再来一局"
POPUP_OK = "弹窗确认"
RECONNECT = "恢复对局"
REWARD = "对局礼物"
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
    "購购 買买 費费 離离 棄弃 廳厅 刪删 兌兑 錄录 帳账 賬账 號号 贈赠 領领 羅罗 戰战 東东"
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
        text = "".join(letters[c] for c in idx[keep]).replace(" ", "")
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


def _button_boxes(frame, top=390):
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
            if not (76 <= w <= 216 and 23 <= h <= 62 and (2.15 <= w / h <= 5.9)):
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


def dialog_bounds(frame):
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


def dialog_button(frame, bounds):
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
    if any(
        s in body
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
            "返回大厅",
            "删除",
            "兑换",
            "登录",
            "登入",
            "账号",
            "帐号",
            "切换",
            "赠送",
            "选择奖励",
        )
    ):
        return None
    mode = body.replace("羅", "罗").replace("戰", "战").replace("東", "东")
    if "匹配对局" in mode and "修罗之战" not in mode:
        return None
    if "修罗之战" in mode and any(s in mode for s in ("三人", "四人南")):
        return None
    actions = [(word, pos) for ((pos, _), (word, c)) in zip(boxes, decoded) if c >= 0.82]
    retry = {"重试", "重连", "重新连接", "重新连线", "重新连接游戏", "返回对局", "继续对局", "重新进入对局"}
    lost = re.search(
        r"网[络路].{0,6}(异常|超时|中断|断开|不稳定|错误|失败)|连[接线].{0,5}(断开|失败|中断|超时)"
        r"|断开.{0,4}连[接线]|重新连[接线]|对局尚未结束|未结束的对局|正在进行的对局",
        body,
    )
    # 模型字表不含「斷」「認」。仅允许固定断线句省略该字，确认还需按钮字形独立通过。
    lost = lost or re.fullmatch(r"网[络路]连[线接]已(?:中|开)[！!。]?", body)
    if lost:
        from buttons import _read as glyph

        actions = [
            ("确认" if word == "确" and confidence >= .85 and glyph(255 - crop) == "confirm"
             else word, pos)
            for (pos, crop), (word, confidence) in zip(boxes, decoded) if confidence >= .82
        ]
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
    if replay:
        if len(replay) == 1:
            return (REPLAY, replay[0])
        return None
    confirms = [pos for (word, pos) in actions if word in NEXT]
    if (
        len(confirms) == 1
        and len(actions) == len(boxes)
        and all(
            word in NEXT or word in ("取消", "关闭", "關閉", "返回", "稍后")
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


def reward(frame):
    """仅对居中的中文获得通知或明确的轻触提示返回一个空白落点。"""
    if any(lit(frame, p) for p, _ in _button_boxes(frame, 325)):
        return None
    rows = labels(frame[36:550, 130:788], wide=True)
    heading = hint = False
    for word, confidence, (x, y) in rows:
        if confidence < 0.65:
            continue
        if (
            re.search(
                "选择|自选|赠送|购买|消耗|使用|支付|充值|兑换|领取|登录|登入|匹配|返回大厅|再来一局|取消|网[络路]|连[接线]",
                word,
            )
            or word in NEXT
        ):
            return None
        if confidence < 0.84 or abs(x - 329) > 107:
            continue
        word = word.strip("！!~。·-【】<>《》")
        heading |= y < 260 and bool(_GIFT.fullmatch(word))
        hint |= y > 280 and bool(_TAP.fullmatch(word))
    if not (heading or hint):
        return None
    # 避开手牌、物品图标、右下角的结算按钮以及两侧的开关。
    for x, y in ((269, 405), (649, 405), (459, 438)):
        patch = frame[y - 10 : y + 11, x - 22 : x + 23]
        if patch.mean() < 120 and patch.std(axis=(0, 1)).max() < 17:
            return (REWARD, (x, y))
    return None


def notice(frame):
    if room.score(frame, "friend", 566, 353, 16) > 0.54:
        return None
    bounds = dialog_bounds(frame)
    if bounds:
        target = dialog_button(frame, bounds)
        if target and target[0] == RECONNECT:
            return target
        if target or next(_button_boxes(frame, bounds[1] + bounds[3] // 2 - 26), None):
            return None
    if not v.controls(frame) and not v.exchange(frame):
        return reward(frame)


def button(frame):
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
        for (pos, _), (word, conf) in zip(extra, _read([crop for (_, crop) in extra])):
            if _REPLAY_TEXT.fullmatch(word) and conf >= 0.82:
                if hints and (
                    not any(abs(x - pos[0]) < 65 and abs(y - pos[1]) < 24 for (x, y) in hints)
                ):
                    return None
                replay.append(pos)
                continue
            if word in NEXT and conf >= 0.82:
                local_next.append((word, pos))
        if replay:
            if len(replay) == 1:
                return (REPLAY, replay[0])
            return None
        if not advance and len(local_next) == 1:
            target = local_next[0]
    if hints or not target or (not lit(frame, target[1])):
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
