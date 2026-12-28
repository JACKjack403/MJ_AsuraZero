"""在已核对的牌桌截图中找操作按钮，不负责判断轮次和点击。

坐标使用 918×562 的客户区。先找“跳过”字样，再看左侧同一排的选项。
实拍文字模板优先。未采到模板时，尝试以系统字体识别，低置信度不返回。
"""

from contextvars import ContextVar
from functools import lru_cache
import os
from pathlib import Path
import cv2
import numpy as np

import brush_text

_DIR = Path(__file__).with_name("samples")
_WORDS = {
    "kan": ("杠", "槓", "暗杠", "暗槓"),
    "riichi": ("立直",),
    "win": ("和", "自摸", "荣和", "榮和", "和牌"),
    "skip": ("跳过", "跳過"),
    "confirm": ("确认", "確認", "确定", "確定"),
    "chi": ("吃",),
    "pon": ("碰",),
    "open_kan": ("明杠", "加杠", "明槓", "加槓"),
    "other": ("取消", "拔北", "返回"),
}

# 结算与对局操作分库，避免一个页面的候选影响另一页面的分类。
_RESULT = {
    "确认": ("确认", "確認", "确定", "確定"),
    "继续": ("继续", "繼續"),
    "关闭": ("关闭", "關閉"),
    "终局": ("终局", "終局"),
    "查看详情": ("查看详情", "查看詳情", "查看牌谱", "查看牌譜"),
    "再来一局": ("再来一局", "再來一局", "再来一场", "再來一場"),
    "other": ("取消", "退出", "购买", "購買", "返回", "稍后", "稍後", "跳過", "跳过",
              "離開", "离开", "返回大厅", "返回大廳", "取消匹配", "结束对局", "結束對局"),
}


@lru_cache(None)
def _sample(key):
    path = _DIR / (key + ".png")
    if path.is_file():
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)


def _match(gray, key):
    template = _sample(key)
    if template is None or any(t > s for (t, s) in zip(template.shape, gray.shape)):
        return (0, (0, 0))
    (_, score, _, (x, y)) = cv2.minMaxLoc(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED))
    (h, w) = template.shape
    return (score, (x + w // 2, y + h // 2))


def _vector(mask, n):
    (x, y, w, h) = cv2.boundingRect(mask)
    block = cv2.resize(mask[y : y + h, x : x + w], (n * 24, 24), interpolation=cv2.INTER_AREA)
    block = cv2.GaussianBlur(block.astype(np.float32), (5, 5), 1.2)
    block -= block.mean()
    return cv2.normalize(block, None, norm_type=cv2.NORM_L2, dtype=cv2.CV_32F).ravel()


@lru_cache(maxsize=2)
def _fonts(result_page=False):
    from PIL import ImageFont

    words_by_key = _RESULT if result_page else _WORDS
    groups = {}
    for name in (
        "STXINGKA.TTF",
        "STXINWEI.TTF",
        "simkai.ttf",
        "STKAITI.TTF",
        "msyhbd.ttc",
        "msyh.ttc",
        "simsun.ttc",
        "STZHONGS.TTF",
    ):
        try:
            font = ImageFont.truetype(
                str(Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / name), 64
            )
        except OSError:
            continue
        # 缺字时 Pillow 有时返回空白或方框，不能把半个词存为完整按钮。
        missing = bytes(font.getmask("\uffff"))
        chars = set("".join(word for words in words_by_key.values() for word in words))
        unsupported = {ch for ch in chars if bytes(font.getmask(ch)) == missing}
        for key, words in words_by_key.items():
            for word in words:
                if unsupported.intersection(word):
                    continue
                for stroke in (0, 1, 3):
                    glyph = font.getmask(word, mode="L", stroke_width=stroke)
                    if 0 in glyph.size:
                        continue
                    pixels = np.asarray(glyph, np.uint8).reshape(glyph.size[::-1])
                    (x, y, w, h) = cv2.boundingRect(pixels)
                    if not (w and h):
                        continue
                    pad = cv2.copyMakeBorder(
                        pixels[y : y + h, x : x + w], 10, 10, 10, 10, cv2.BORDER_CONSTANT
                    )
                    (ph, pw) = pad.shape
                    for angle in (0, -5, 5):
                        mat = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, 1)
                        rotated = cv2.warpAffine(pad, mat, (pw, ph)) if angle else pad
                        mask = cv2.compare(rotated, 100, cv2.CMP_GE)
                        if not cv2.countNonZero(mask):
                            continue
                        groups.setdefault(len(word), []).append((key, _vector(mask, len(word))))
    result = {}
    for n, items in groups.items():
        if items:
            (keys, rows) = zip(*items)
            labels = np.asarray(keys)
            result[n] = ({k: labels == k for k in set(keys)}, np.vstack(rows))
    return result


def warmup():
    """在发牌之前可选调用，把系统字体渲染开销移到第一轮之前。"""
    _fonts(False)
    for key in ("skip", "pon", "kan", "riichi", "win", "ron", "tsumo"):
        _sample(key)


def _ink(crop, cutoff):
    mask = cv2.inRange(crop, (cutoff,) * 3, (255, 255, 255))
    (_, labels, stats, _) = cv2.connectedComponentsWithStats(mask)
    (h, w) = mask.shape
    (x, y, cw, ch, size) = stats.T
    keep = (x > 0) & (x + cw < w) & (y > 0) & (y + ch < h) & (size >= 5) & (ch <= 38)
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def _read(crop, *, calls=False, result_page=False, hint=None):
    best = {}
    for cutoff in (90, 121, 154, 192):
        ink = _ink(crop, cutoff)
        (x, y, w, h) = cv2.boundingRect(ink)
        if (
            not (13 <= h <= 39 and 12 <= w <= 160)
            or abs(x + w / 2 - crop.shape[1] / 2) > 8
            or abs(y + h / 2 - crop.shape[0] / 2) > 8
            or (not 0.12 < cv2.countNonZero(ink) / (w * h) < 0.78)
        ):
            continue
        if result_page:
            n = 4 if w >= 3.2*h else 2
            if not 0.76*n <= w/h <= 1.4*n:
                continue
        else:
            if h < 16 or w < 14 or w > 86:
                continue
            n = 1 if w < 1.48 * h else 2
        group = _fonts(result_page).get(n)
        if not group:
            continue
        (masks, matrix) = group
        scores = np.einsum("ij,j->i", matrix, _vector(ink, n))
        for key, indices in masks.items():
            if key in ("chi", "pon", "open_kan") and not calls:
                key = "other"
            if key == "open_kan":
                key = "kan"
            best[key] = max(best.get(key, 0), float(scores[indices].max()))
    if len(best) < 2:
        return None
    (top, runner) = sorted(best, key=best.get, reverse=True)[:2]
    if result_page and top == hint and best[top] >= .74 and best[top] - best[runner] > .015:
        return top
    if best[top] >= .72 and best[top] - best[runner] > 0.08:
        return top


def result_glyph(crop, *, hint=None):
    """黄底深字按绿色通道反相，蓝底白字直接提取。只用于已定位的结算文字。"""
    if np.median(crop[:, :, 1]) > 145:
        crop = cv2.cvtColor(255 - crop[:, :, 1], cv2.COLOR_GRAY2BGR)
    return _read(crop, result_page=True, hint=hint)


def _glyphs(crop, cutoff=178):
    ink = _ink(crop, cutoff)
    x, y, w, h = cv2.boundingRect(ink)
    # 最左候选区与头像、昵称重叠。上下两处零碎亮点的外框可能和按钮一样大，
    # 但文字中段没有笔画。保留带真实笔画的未知按钮，仍然禁止跳过。
    center = len(ink)//2
    if cv2.countNonZero(ink[center-7:center+8]) < 12:
        return False
    return (h >= 13 and w >= 12 and abs(x + w/2 - crop.shape[1]/2) <= 19
            and abs(y + h/2 - crop.shape[0]/2) <= 11 and cv2.countNonZero(ink) >= 55)


def _word(crop, *, beside_pon=False):
    from end_text import _read as recognize

    text, confidence = next(iter(recognize([crop])))
    # 指针可能被读成冒号。书法体「碰」左侧的「吃」还可能带上右边装饰，
    # 两个内框都重新读清单字才采用，不能直接截掉识别结果的尾字。
    if text in ("吃：", "吃:", "碰：", "碰:") or (
            beside_pon and len(text) == 2 and text.startswith("吃")):
        reads = list(recognize([crop[:, 14:-14], crop[2:-2, 18:-18]]))
        if len(reads) == 2 and all(word == text[0] and conf >= .92 for word, conf in reads):
            return "chi" if text[0] == "吃" else "pon"
    # 网页蓝底「碰」在彩色图中对比度偏低。须有字形匹配，且红通道两次读数一致。
    if text == "碰" and confidence < .83:
        if _match(crop[:, :, 2], "pon")[0] >= .60:
            red = cv2.cvtColor(crop[:, :, 2], cv2.COLOR_GRAY2BGR)
            reads = list(recognize([red, red[:, 18:-18]]))
            if len(reads) == 2 and all(word == "碰" and conf >= .85 for word, conf in reads):
                return "pon"
    # 书法体的阴影在缩放后会粘连。限定候选词、底色和位置，再换两种边界核实。
    if text == "跳过" and .70 <= confidence < .83:
        reads = list(recognize([crop[1:-1, 8:-8], crop[3:-3, 10:-10]]))
        if len(reads) == 2 and all(word == "跳过" and conf >= .70 for word, conf in reads):
            return "skip"
    if text == "立直" and .60 <= confidence < .83 and _warm_button(crop):
        reads = list(recognize([crop[4:-4, 6:-6], crop[1:-1, 8:-8]]))
        if len(reads) == 2 and all(word == "立直" and conf >= .60 for word, conf in reads):
            return "riichi"
    if confidence >= .83:
        return {"自摸": "win", "和": "win", "和牌": "win", "荣和": "win", "立直": "riichi",
                "吃": "chi", "碰": "pon", "杠": "kan", "暗杠": "kan",
                "明杠": "kan", "加杠": "kan", "跳过": "skip"}.get(text)


def _warm_button(crop):
    return cv2.countNonZero(cv2.inRange(crop, (0, 0, 130), (120, 130, 255))) >= 500


def _win_without_skip(frame):
    # 跳过被遮挡时只准识别和牌，不能由此推断其他动作或补出跳过。
    for x in (483, 346, 209):
        crop = frame[389:439, x-50:x+50]
        if not _warm_button(crop) or not _glyphs(crop, 121):
            continue
        if _word(crop) == "win" and _word(crop[:, 8:-8]) == "win":
            return {"win": (x, 414)}
    return {}


def safe_to_skip(opts):
    # “跳过”独自可见时，不能由缺字推断没有和牌。
    return ("skip" in opts and not {"win", "uncertain"}.intersection(opts)
            and bool({"chi", "pon", "kan", "riichi"}.intersection(opts)))


# 初读、策略复核及按下前复核均经过 buttons。参考图只在本桌的执行上下文中共享。
avatar_check = ContextVar("avatar_check", default=None)


class AvatarCheck:
    def __init__(self, *, recover_draw=False):
        self.recover_draw = recover_draw
        self.reference = self.candidate = self.candidate_seat = None
        self.candidate_exchange = False

    def observe(self, frame, *, exchanging=False, seat=None):
        # 已有参照只允许在换牌阶段更新，避免把先于「跳过」出现的按钮学成头像。
        previous, self.candidate = self.candidate, None
        last_seat, self.candidate_seat = self.candidate_seat, None
        last_exchange, self.candidate_exchange = self.candidate_exchange, False
        if self.reference is not None and (not exchanging or self.unchanged(frame)):
            return
        if exchanging and self._covered_by_exchange(frame):
            return
        # 真实动作（包括无跳过的和牌）不参与背景学习。只看绝对颜色
        # 会把红头像当和牌、把偏亮的桌布纹理当成文字。
        if buttons(frame, include_pon=True):
            return
        current = self._gray(frame)
        same = last_exchange == exchanging and previous is not None and self._same(previous, current)
        # 已核实换牌计数时，右侧「确定」和亮纹不阻止两帧核验。
        # 中途接入时，任何可疑亮点或暖色块都必须跨不同座位亮灯保持不变。
        if not exchanging and self._needs_turn_change(frame):
            if same and last_seat is not None:
                # 灯闪烁时保留原帧，不让连续淡入的小变化逐帧累积。
                self.candidate, self.candidate_seat = previous, last_seat
                if seat is not None and seat != last_seat:
                    self.reference = current
            else:
                self.candidate, self.candidate_seat = current, seat
            return
        self.candidate, self.candidate_exchange = current, exchanging
        if same:
            self.reference = current

    @staticmethod
    def _covered_by_exchange(frame):
        # 头像取自 x=159..258。悬停和选牌都会把推荐标签抬到 y≈428，
        # 即便连续多帧一致也不能当成头像。优先看牌的高度，不依赖标签颜色。
        from handlayout import HAND, tile_height
        from room import score

        for x in HAND:
            if x + 15 <= 159 or x - 15 >= 259:
                continue
            height = tile_height(frame, x)
            if height == 23:
                return True
            # 过渡帧的牌缝可能还看不清，单独核对高位标签。
            if height is None and any(score(frame, key, x-15, 428, 4) > .51 for key in ("tag", "tag2")):
                return True
        return False

    # 先检查提示各槽位是否还有文字和按钮痕迹。这里检查的是占位证据，不能凭它确定具体按钮名称。
    @staticmethod
    def _needs_turn_change(frame):
        if cv2.countNonZero(cv2.inRange(frame[383:447, 550:688], (150,) * 3, (255,) * 3)) >= 55:
            return True
        for x in (483, 346):
            slot = frame[389:439, x-50:x+50]
            if _glyphs(slot, 121) or _glyphs(slot):
                return True
        slot = frame[389:439, 159:259]
        if _warm_button(slot):
            return True
        for cutoff in (121, 178):
            stats = cv2.connectedComponentsWithStats(_ink(slot, cutoff))[2][1:]
            if len(stats) > 4 or any(h > 8 for h in stats[:, cv2.CC_STAT_HEIGHT]):
                return True
        return False

    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame[389:439, 159:259], cv2.COLOR_BGR2GRAY)

    def unchanged(self, frame):
        return self.reference is not None and self._same(self.reference, self._gray(frame))

    @staticmethod
    def _same(before, current):
        diff = cv2.absdiff(before, current)
        # 允许压缩噪声，局部新增笔画也必须否决，避免吞掉淡入的和牌按钮。
        return cv2.mean(diff)[0] <= 3 and cv2.norm(diff, cv2.NORM_INF) <= 16


# 这里收集当前同时可见的操作，按钮之间可能紧挨或被遮住。调用方还需区分未读全和确实没有操作。
def buttons(a: np.ndarray, *, include_pon=False) -> dict[str, tuple[int, int]]:
    if not isinstance(a, np.ndarray) or a.shape != (562, 918, 3) or a.dtype != np.uint8:
        return {}
    (value, (x, y)) = _match(cv2.cvtColor(a[383:447, 550:688], cv2.COLOR_BGR2GRAY), "skip")
    # 书法体的阴影会拉偏文字外框。整词两个字都命中时用固定槽位。
    brush = value < .73 and _glyphs(a[389:439, 570:670], 121) and brush_text.matches(a, "skip")
    if brush:
        x, y = 620, 414
    elif value < 0.73:
        region = a[385:441, 551:675]
        for cutoff in (178, 121):
            if not _glyphs(region, cutoff):
                continue
            ix, iy, w, h = cv2.boundingRect(_ink(region, cutoff))
            if not (30 <= w <= 90 and 16 <= h <= 41):
                continue
            x, y = 551 + ix + w//2, 385 + iy + h//2
            crop = a[y-24:y+26, x-50:x+50]
            if _read(crop) == "skip" or _word(crop) == "skip":
                break
        else:
            return _win_without_skip(a)
    else:
        x += 550
        y += 383
    first = brush_text.single(a) if brush else None
    if brush and not first and _warm_button(a[390:440, 433:533]) and brush_text.matches(a, "riichi"):
        first = "riichi"
    if not first and value < .73 and include_pon and avatar_check.get() is not None:
        first = brush_text.moving_action(a, warm=_warm_button(a[390:440, 433:533]))
        if first:
            brush = True
            x, y = 620, 414
    result = {"skip": (x, y)}
    for index in range(1, 4):
        cx = x - 137 * index
        crop = a[y - 24 : y + 26, cx - 50 : cx + 50]
        if index == 1 and first:
            if include_pon or first not in ("chi", "pon"):
                result[first] = (cx, y)
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        pon_score = _match(gray, "pon")[0]
        if pon_score >= 0.82:
            if include_pon:
                result["pon"] = (cx, y)
            continue
        scores = {key: _match(gray, key)[0] for key in ("kan", "riichi", "win", "ron", "tsumo")}
        scores["win"] = max(scores["win"], scores.pop("ron"), scores.pop("tsumo"))
        (name, second) = sorted(scores, key=scores.get, reverse=True)[:2]
        if scores[name] < 0.76:
            name = _read(crop, calls=include_pon)
        elif scores[name] - scores[second] < 0.05:
            name = None
        if name not in ("kan", "riichi", "win", "chi", "pon") and (
            _glyphs(crop) or _glyphs(crop, 121)
        ):
            # 繁体固定槽位按文字中心重取一遍，避免竖直方向少一行。
            if brush:
                crop = a[389:439, cx-50:cx+50]
            beside_pon = (brush and index == 2 and "pon" in result and avatar_check.get() is not None)
            name = _word(crop, beside_pon=beside_pon) or "uncertain"
            if (name == "uncertain" and index == 1 and brush and include_pon
                    and getattr(avatar_check.get(), "recover_draw", False) is True
                    and avatar_check.get().unchanged(a)):
                other = a[389:439, 296:396]
                if not (_glyphs(other) or _glyphs(other, 121)):
                    name = brush_text.draw_over_river(a, warm=_warm_button(crop)) or name
            if (name == "uncertain" and index == 2 and brush and first == "riichi"
                    and include_pon and getattr(avatar_check.get(), "recover_draw", False) is True
                    and brush_text.kan_beside_riichi(a)):
                name = "kan"
            if (include_pon and index == 3 and name == "uncertain"
                    and abs(cx-209) <= 5 and abs(y-414) <= 5
                    and len(result) > 1 and result.keys() <= {"skip", "chi", "pon", "kan", "riichi"}):
                check = avatar_check.get()
                if check is not None and check.unchanged(a):
                    continue
            # 最左格与头像重叠。中间格为空、两种阈值下都只有昵称的小碎笔时排除。
            if (index == 3 and name == "uncertain" and not _glyphs(crop, 121)
                    and not any(abs(px - (cx + 137)) <= 6 for px, _ in result.values())):
                stats = cv2.connectedComponentsWithStats(_ink(crop, 178))[2][1:]
                if len(stats) <= 4 and all(h <= 8 for h in stats[:, cv2.CC_STAT_HEIGHT]):
                    continue
        if name in ("kan", "riichi", "win", "uncertain") or (include_pon and name in ("chi", "pon")):
            result[name] = (cx, y)
    return result
