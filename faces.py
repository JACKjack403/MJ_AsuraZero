"""只读取裁好的 BGR 手牌图片。字牌顺序为东南西北白发中，未知牌用 ?。"""

from functools import lru_cache
import logging
import os
from pathlib import Path
import re
from threading import Lock
import cv2
import numpy as np

_NAME = "(?:[0-9][mps]|[1-7]z)"
_FILES = re.compile(f"({_NAME})(?:_[\\w-]+)?")
_INK_WEIGHTS = np.array([[1, -1, -1], [0, 0.8, 0], [0, 0, 0.8]], np.float32)


def crops(a: np.ndarray, xs: list[int]) -> list[np.ndarray]:
    """从 918 × 562 的画面取落下的手牌。只裁牌面，排除牌顶的换牌提示。"""
    if a.shape != (562, 918, 3) or a.dtype != np.uint8:
        raise ValueError("需要 918 × 562 BGR 画面")
    if any(x < 22 or x > 895 for x in xs):
        raise ValueError("牌面中心超出画面")
    return [a[469:540, x - 22 : x + 23] for x in xs]


def _vector(image):
    size = (20, 34) if image.ndim == 3 else (24, 24)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if image.ndim == 3:
        smooth = cv2.transform(cv2.blur(small, (3, 3)), _INK_WEIGHTS)
        smooth[18:, :, 1] //= 2
    else:
        smooth = cv2.GaussianBlur(small, (5, 5), 0.95)
    return cv2.normalize(smooth, None, norm_type=cv2.NORM_L2, dtype=cv2.CV_32F).ravel()


class _Templates:
    """按名称分组，一次计算所有样本的相似度。"""

    def __init__(self, samples):
        self.names = list(samples)
        groups = list(samples.values())
        self.starts = np.cumsum([0] + [len(rows) for rows in groups[:-1]])
        self.vectors = np.vstack(groups)

    def choose(self, sample, minimum, margin):
        scores = np.einsum("ij,j->i", self.vectors, sample)
        best = np.maximum.reduceat(scores, self.starts)
        i = best.argmax()
        score = best[i]
        if score < minimum:
            return "?"
        best[i] = -1
        if score - best.max() < margin:
            return None
        return self.names[i]


def _extract(crop):
    if not isinstance(crop, np.ndarray) or crop.shape != (71, 45, 3) or crop.dtype != np.uint8:
        return None
    face = crop[5:-5, 3:-3]
    (b, g, r) = cv2.split(face)
    ink = cv2.compare(cv2.min(cv2.min(b, g), r), 170, cv2.CMP_LT)
    neighbors = cv2.boxFilter(ink, cv2.CV_16S, (3, 3), normalize=False)
    ink[neighbors < 765] = 0
    n = cv2.countNonZero(ink)
    if n == 0:
        # 高亮袖口、特效或整片过曝也没有深色笔画。白板的牌心应基本中性、均匀。
        means, deviations = cv2.meanStdDev(face)
        if means.min() >= 200 and np.ptp(means) <= 10 and deviations.max() <= 9 and crop.min() < 245:
            return "5z"
        return None
    (x, y, w, h) = cv2.boundingRect(ink)
    if n < 40 or n > 0.72 * ink.size or w < 5 or (h < 10):
        return None
    red = cv2.compare(cv2.subtract(r, cv2.max(g, b)), 36, cv2.CMP_GT)
    green = cv2.compare(cv2.subtract(g, r), 22, cv2.CMP_GT)
    red = cv2.bitwise_and(ink, red)
    green = cv2.bitwise_and(ink, green)
    rect = np.s_[y : y + h, x : x + w]
    return cv2.merge([ink[rect], red[rect], green[rect]])


@lru_cache(maxsize=1)
def _fonts():
    """只在本机有 Pillow 及相应字体时生成参考字形，不下载字体。"""
    try:
        from PIL import ImageFont
    except ImportError:
        return {}
    samples = {}
    for file in ("simkai.ttf", "STKAITI.TTF", "simsun.ttc", "msyh.ttc", "simfang.ttf"):
        try:
            font = ImageFont.truetype(
                str(Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / file), 36
            )
        except OSError:
            continue
        for name, chars in (
            ("1z", "東东"),
            ("2z", "南"),
            ("3z", "西"),
            ("4z", "北"),
            ("6z", "發发"),
            ("7z", "中"),
        ):
            for ch in chars:
                for stroke in (0, 1):
                    bitmap = font.getmask(ch, mode="L", stroke_width=stroke)
                    pixels = np.asarray(bitmap, np.uint8).reshape(bitmap.size[::-1])
                    mask = cv2.compare(pixels, 90, cv2.CMP_GE)
                    (x, y, w, h) = cv2.boundingRect(mask)
                    if w and h:
                        samples.setdefault(name, []).append(_vector(mask[y : y + h, x : x + w]))
    banks = {}
    for color, names in (("black", ("1z", "2z", "3z", "4z")), ("green", ("6z",)), ("red", ("7z",))):
        group = {name: samples[name] for name in names if name in samples}
        if group:
            banks[color] = _Templates(group)
    return banks


def _zhong(ink):
    (h, w) = ink.shape
    stems = np.count_nonzero(ink[:, w * 2 // 5 : w * 3 // 5 + 1], axis=0)
    if max(stems) < 0.85 * h:
        return False
    (contours, tree) = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    sides = set()
    for contour, node in zip(contours, tree[0]):
        if node[3] < 0 or cv2.contourArea(contour) < 0.025 * w * h:
            continue
        (x, y, a, b) = cv2.boundingRect(contour)
        if 0.25 * h < y + b / 2 < 0.7 * h:
            sides.add(x + a / 2 < w / 2)
    return len(sides) == 2


def _honor(symbol, fonts):
    (ink, red, green) = cv2.split(symbol)
    (h, w) = ink.shape
    n = cv2.countNonZero(ink)
    if w < 16 or h < 18 or (not 0.6 <= w / h <= 1.5) or (not 0.1 < n / (w * h) < 0.74):
        return "?"
    if cv2.countNonZero(red) > 0.78 * n:
        if _zhong(ink):
            return "7z"
        color = "red"
    elif cv2.countNonZero(green) > 0.72 * n:
        color = "green"
    elif cv2.countNonZero(red) + cv2.countNonZero(green) < 0.08 * n:
        color = "black"
    else:
        return "?"
    if color not in fonts:
        return "?"
    return fonts[color].choose(_vector(ink), 0.91, 0.035) or "?"


class FaceReader:
    """目录中可放 1m.png、1m_a.png 等 45 × 71 像素的牌面样本。"""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.fonts = _fonts()
        self.samples = {}
        self.patches = {}
        self._check_lock = Lock()
        self._check_disabled = False
        red_bamboo = []
        for path in sorted(self.directory.glob("*.png")):
            match = _FILES.fullmatch(path.stem)
            if not match:
                continue
            try:
                image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                continue
            symbol = _extract(image)
            if isinstance(symbol, np.ndarray):
                self.samples.setdefault(match[1], []).append(_vector(symbol))
                self._add_patch(match[1], image)
                if match[1] == "5s":
                    ink = symbol[:, :, 0]
                    red_bamboo.append(_vector(cv2.merge([ink, ink, np.zeros_like(ink)])))
                    (b, g, r) = cv2.split(image)
                    shaded = _extract(cv2.merge([b, cv2.min(g, r), cv2.max(g, r)]))
                    if isinstance(shaded, np.ndarray):
                        red_bamboo.append(_vector(shaded))
        if red_bamboo:
            self.samples.setdefault("0s", red_bamboo)
        if self.samples:
            self.templates = _Templates(self.samples)
            return
        self.templates = None

    def _add_patch(self, name, image):
        center = cv2.blur(image, (3, 3))[9:-9, 6:-6].copy()
        self.patches.setdefault(name, []).append(center)

    # 宝牌提示只能缩小强光下的复读范围。指示牌本身不能证明手中一定存在某张牌。
    def _glare(self, crop, symbol, label, best, runner_up):
        # 反光会抹掉深色笔画，但红色相对绿色的色差通常仍在。
        face = crop[5:-5, 3:-3]
        if np.count_nonzero(face.min(axis=2) >= 240) < 35:
            return "?"
        red = cv2.inRange(cv2.subtract(face[:, :, 2], face[:, :, 1]), 26, 255)
        if cv2.countNonZero(red) > 350:
            x, y, w, h = cv2.boundingRect(red)
            ink = red[y:y+h, x:x+w]
            if (self.templates.choose(_vector(symbol), .87, .10) == "0s"
                    and self.templates.choose(_vector(cv2.merge([ink, ink, np.zeros_like(ink)])),
                                              .93, .12) == "0s"):
                return "0s"
        # 必须由原彩色图、轮廓独立选出同一张牌。反光可能正好挡住赤五的标记，
        # 不能靠掩掉过曝区后的相似度在普通五与赤五之间作选择。
        margin = .05 if best - runner_up >= .14 else .08
        if (best < .76 or best - runner_up < .075 or label not in self.patches
                or self.templates.choose(_vector(symbol), .88, margin) != label):
            return "?"
        area = cv2.blur(crop, (3, 3))[6:-6, 3:-3]
        # 先在完整图上定位，再将反光遮罩与该位置一起裁取，不能固定在原点。
        light = cv2.dilate(crop.min(axis=2), np.ones((5, 5), np.uint8))[6:-6, 3:-3]
        for ref in self.patches[label]:
            scores = cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            if peak < best - .01:
                continue
            h, w = ref.shape[:2]
            # 反光会把完整图的匹配峰移动一像素，只对同一牌面检查近邻。
            for dy, dx in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                if not (0 <= y+dy <= area.shape[0]-h and 0 <= x+dx <= area.shape[1]-w):
                    continue
                region = np.s_[y+dy:y+dy+h, x+dx:x+dx+w]
                mask = (light[region] < 240).astype(np.uint8)
                if mask.mean() < .60:
                    continue
                score = cv2.matchTemplate(area[region], ref, cv2.TM_CCOEFF_NORMED, mask=mask)[0, 0]
                if np.isfinite(score) and score >= .94:
                    return label
        return "?"

    def _aligned(self, crop, symbol):
        # 网页缩放会改变二值笔画的连通性。只对未确定的牌在原彩色图上
        # 搜索 ±3 像素，保留赤五颜色，并要求第一名明显优于其他牌种。
        area = cv2.blur(crop, (3, 3))[6:-6, 3:-3]
        best, runner_up, label = 0.0, 0.0, "?"
        for name, refs in self.patches.items():
            score = max(
                float(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED).max()) for ref in refs
            )
            if score > best:
                best, runner_up, label = score, best, name
            else:
                runner_up = max(runner_up, score)
        if best >= .91 and best - runner_up >= .045:
            return label
        # 网页个别牌位的圆纹、索子被压扁。要求彩色图和轮廓都明显优于次选。
        if (label in ("1p", "4s", "6s") and best >= .90 and best - runner_up >= .25 and self.templates
                and self.templates.choose(_vector(symbol), .92, .08) == label):
            return label
        if not self.templates:
            return "?"
        result = self._glare(crop, symbol, label, best, runner_up)
        if result == "?" and self._confirmed(crop, symbol, label, best, runner_up):
            return label
        return result

    # 第一名的分值和它与第二名的差距反映不同问题。相似牌面即使分值都高，也需要额外证据。
    def _confirmed(self, crop, symbol, label, best, runner_up):
        """仅复核原图与笔画都指向同一张的疑难牌。小图分类器无权改牌名。"""
        if (self._check_disabled or label == "?" or label[0] in "05"
                or label[1] == "z" or best - runner_up < .12):
            return False
        core = crop[5:-5, 3:-3]
        light = core.min(axis=2) >= 240
        if best >= .89 and light.mean() < .02:
            # 普通万字的数字要有足够黑色笔画，不能从下半部的红色萬字推断。
            if label[1] == "m" and np.count_nonzero(core[:27].max(axis=2) < 120) < 30:
                return False
            if self.templates.choose(_vector(symbol), .91, .06) != label:
                return False
            views = (crop[4:68], crop[6:70])
        else:
            # 连续斜光会冲淡筒、索的部分图案。指针、袖口和整片压暗不走此分支。
            if (label[1] not in "ps" or best < .65 or best - runner_up < .14
                    or not .06 <= light.mean() <= .35
                    or np.count_nonzero(cv2.subtract(core[:, :, 0], core[:, :, 1]) > 20) > 20
                    or self.templates.choose(_vector(symbol), .80, .07) != label):
                return False
            y, x = np.nonzero(light)
            if np.ptp(x) < 15 or np.ptp(y) < 18 or abs(np.corrcoef(x, y)[0, 1]) < .70:
                return False
            # 以邻域最亮的中性像素估计纸面，只增强反光区仍看得见的局部色差。
            paper = cv2.dilate(crop.min(axis=2), np.ones((3, 3), np.uint8)).astype(np.float32)
            gain = np.clip((paper - 225) / 28, 0, 1)[:, :, None]
            delta = crop - np.maximum(220, paper[:, :, None])
            views = [np.clip(220 + delta * (1 + scale*gain), 0, 235).astype(np.uint8)[6:70]
                     for scale in (1, 2)]
        small = [cv2.resize(v, (24, 32), interpolation=cv2.INTER_AREA) for v in views]
        with self._check_lock:
            if self._check_disabled:
                return False
            try:
                from river import classify_many

                votes = classify_many(small)
                return len(votes) == 2 and all(name == label and score >= .97 for name, score in votes)
            except Exception as exc:  # 可选模型故障时保留模板识别，运行期间不重复加载。
                self._check_disabled = True
                logging.getLogger(__name__).warning("手牌复核模型不可用，保留模板识别 (%s)", type(exc).__name__)
                return False

    def read(self, crops: list[np.ndarray]) -> list[str]:
        result = []
        for crop in crops:
            symbol = _extract(crop)
            if not isinstance(symbol, np.ndarray):
                result.append(symbol or "?")
                continue
            guess = self.templates.choose(_vector(symbol), 0.955, 0.023) if self.templates else "?"
            if guess in (None, "?"):
                fallback = self._aligned(crop, symbol)
                if fallback == "?" and guess == "?":
                    fallback = _honor(symbol, self.fonts)
                guess = fallback
            result.append(guess or "?")
        return result

    def label(self, crop: np.ndarray, name: str) -> Path:
        """保存并立即启用样本。以独占方式创建文件，不覆盖已有标注。"""
        if not (isinstance(name, str) and re.fullmatch(_NAME, name)):
            raise ValueError("牌名应为 0m–9m、0p–9p、0s–9s 或 1z–7z")
        symbol = _extract(crop)
        if symbol is None or (isinstance(symbol, str) and symbol != name):
            raise ValueError("需要清晰的 45 × 71 BGR 牌面，空白牌只能标为 5z")
        (ok, png) = cv2.imencode(".png", crop)
        if not ok:
            raise ValueError("PNG 编码失败")
        self.directory.mkdir(parents=True, exist_ok=True)
        index = 0
        while True:
            path = self.directory / (f"{name}_{index}.png" if index else f"{name}.png")
            try:
                with path.open("xb") as stream:
                    stream.write(png)
                break
            except FileExistsError:
                index += 1
        if isinstance(symbol, np.ndarray):
            self.samples.setdefault(name, []).append(_vector(symbol))
            self._add_patch(name, crop)
            self.templates = _Templates(self.samples)
        return path
