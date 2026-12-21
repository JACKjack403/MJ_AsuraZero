"""在已核对的牌桌截图中找操作按钮，不负责判断轮次和点击。

坐标使用 918×562 的客户区。先找“跳过”字样，再看左侧同一排的选项。
实拍文字模板优先。未采到模板时，尝试以系统字体识别，低置信度不返回。
"""

from functools import lru_cache
import os
from pathlib import Path
import cv2
import numpy as np

_DIR = Path(__file__).with_name("samples")
_WORDS = {
    "kan": ("杠", "槓", "暗杠", "暗槓"),
    "riichi": ("立直",),
    "win": ("和", "自摸", "荣和", "榮和"),
    "skip": ("跳过", "跳過"),
    "confirm": ("确认", "確認", "确定", "確定"),
    "other": ("吃", "碰", "取消", "明杠", "加杠", "明槓", "加槓", "拔北"),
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


@lru_cache(maxsize=1)
def _fonts():
    from PIL import ImageFont

    groups = {1: [], 2: []}
    for name in (
        "STXINGKA.TTF",
        "STXINWEI.TTF",
        "simkai.ttf",
        "STKAITI.TTF",
        "msyhbd.ttc",
        "STZHONGS.TTF",
    ):
        try:
            font = ImageFont.truetype(
                str(Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / name), 64
            )
        except OSError:
            continue
        for key, words in _WORDS.items():
            for word in words:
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
                        # 只在混天和魂天鸣牌提示中细分，默认仍归入原先的 other。
                        label = {"吃": "chi", "明杠": "open_kan", "加杠": "open_kan"}.get(
                            word.replace("槓", "杠"), key
                        )
                        groups[len(word)].append((label, _vector(mask, len(word))))
    result = {}
    for n, items in groups.items():
        if items:
            (keys, rows) = zip(*items)
            labels = np.asarray(keys)
            result[n] = ({k: labels == k for k in set(keys)}, np.vstack(rows))
    return result


def warmup():
    """在发牌之前可选调用，把系统字体渲染开销移到第一轮之前。"""
    _fonts()
    for key in ("skip", "pon", "kan", "riichi", "win", "ron", "tsumo"):
        _sample(key)


def _ink(crop, cutoff):
    mask = cv2.inRange(crop, (cutoff,) * 3, (255, 255, 255))
    (_, labels, stats, _) = cv2.connectedComponentsWithStats(mask)
    (h, w) = mask.shape
    (x, y, cw, ch, size) = stats.T
    keep = (x > 0) & (x + cw < w) & (y > 0) & (y + ch < h) & (size >= 5) & (ch <= 38)
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def _read(crop, *, calls=False):
    best = {}
    for cutoff in (121, 154, 192):
        ink = _ink(crop, cutoff)
        (x, y, w, h) = cv2.boundingRect(ink)
        if (
            not (20 <= h <= 39 and 20 <= w <= 86)
            or abs(x + w / 2 - crop.shape[1] / 2) > 8
            or abs(y + h / 2 - crop.shape[0] / 2) > 8
            or (not 0.12 < cv2.countNonZero(ink) / (w * h) < 0.78)
        ):
            continue
        n = 1 if w < 1.48 * h else 2
        group = _fonts().get(n)
        if not group:
            continue
        (masks, matrix) = group
        scores = np.einsum("ij,j->i", matrix, _vector(ink, n))
        for key, indices in masks.items():
            if key in ("chi", "open_kan") and not calls:
                key = "other"
            if key == "open_kan":
                key = "kan"
            best[key] = max(best.get(key, 0), float(scores[indices].max()))
    if len(best) < 2:
        return None
    (top, runner) = sorted(best, key=best.get, reverse=True)[:2]
    if best[top] >= 0.57 and best[top] - best[runner] > 0.08:
        return top


def _glyphs(crop):
    ink = _ink(crop, 178)
    x, y, w, h = cv2.boundingRect(ink)
    return (h >= 13 and w >= 12 and abs(x + w/2 - crop.shape[1]/2) <= 19
            and abs(y + h/2 - crop.shape[0]/2) <= 11 and cv2.countNonZero(ink) >= 55)


def _word(crop):
    from end_text import _read as recognize

    text, confidence = next(iter(recognize([crop])))
    if confidence >= .83:
        return {"自摸": "win", "和": "win", "荣和": "win", "立直": "riichi",
                "吃": "chi", "碰": "pon", "杠": "kan", "暗杠": "kan",
                "明杠": "kan", "加杠": "kan", "跳过": "skip"}.get(text)


def safe_to_skip(opts):
    # “跳过”独自可见时，不能由缺字推断没有和牌。
    return ("skip" in opts and not {"win", "uncertain"}.intersection(opts)
            and bool({"chi", "pon", "kan", "riichi"}.intersection(opts)))


def buttons(a: np.ndarray, *, include_pon=False) -> dict[str, tuple[int, int]]:
    if not isinstance(a, np.ndarray) or a.shape != (562, 918, 3) or a.dtype != np.uint8:
        return {}
    (value, (x, y)) = _match(cv2.cvtColor(a[383:447, 550:688], cv2.COLOR_BGR2GRAY), "skip")
    if value < 0.73:
        region = a[385:441, 551:675]
        if not _glyphs(region):
            return {}
        ix, iy, w, h = cv2.boundingRect(_ink(region, 178))
        if not (33 <= w <= 90 and 18 <= h <= 41):
            return {}
        x, y = 551 + ix + w//2, 385 + iy + h//2
        crop = a[y-24:y+26, x-50:x+50]
        if _read(crop) != "skip" and _word(crop) != "skip":
            return {}
    else:
        x += 550
        y += 383
    result = {"skip": (x, y)}
    for index in range(1, 4):
        cx = x - 137 * index
        crop = a[y - 24 : y + 26, cx - 50 : cx + 50]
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
        if name not in ("kan", "riichi", "win", "chi", "pon") and _glyphs(crop):
            name = _word(crop) or "uncertain"
        if name in ("kan", "riichi", "win", "uncertain") or (include_pon and name in ("chi", "pon")):
            result[name] = (cx, y)
    return result
