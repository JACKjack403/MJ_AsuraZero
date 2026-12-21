"""从已有 BGR 帧读取四家可见弃牌，不依赖游戏输入和策略。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
SEATS = ("left", "top", "right", "self")
W, H = 24, 32
ROWS = 5


@dataclass(frozen=True)
class Board:
    x: float
    y: float
    sx: float
    sy: float


@lru_cache(maxsize=1)
def _anchor():
    with np.load(BASE / "models" / "river_anchor.npz") as data:
        return data["gray"]


def locate(frame, *, inner=False):
    h, w = frame.shape[:2]
    if h < 240 or w < 400:
        return None
    x0, y0 = int(w * 0.32), int(h * 0.20)
    gray = cv2.cvtColor(frame[y0 : int(0.60 * h), x0 : int(0.68 * w)], cv2.COLOR_BGR2GRAY)
    anchor = _anchor()
    scale = min(w / 1280, h / 720)

    def match(sx, sy):
        width, height = round(224 * sx), round(148 * sy)
        if width > gray.shape[1] or height > gray.shape[0]:
            return (0, 0, 0, sx, sy)
        ref = cv2.resize(anchor, (width, height), interpolation=cv2.INTER_AREA)
        # 立直棒常贴着计分盘的四条外沿，完整模板失配时仅用内圈定位。
        ix, iy = (round(width * .16), round(height * .14)) if inner else (0, 0)
        ref = ref[iy:height-iy, ix:width-ix]
        _, quality, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED))
        return (quality, x + x0 + width / 2 - ix, y + y0 + height / 2 - iy, width / 224, height / 148)

    candidates = [(scale * f, scale * f) for f in (0.90, 0.95, 1.0, 1.05, 1.10)]
    if 0.8 < (w / h) / (1280 / 720) < 1.2:
        candidates.append((w / 1280, h / 720))
    best = max(match(*dims) for dims in candidates)
    if best[0] < 0.24:
        return None if inner or gray.max() == gray.min() else locate(frame, inner=True)
    # 精调时只在初始位置附近搜索，避免在每种缩放比例上重扫桌面。
    _, cx, cy, sx, sy = best
    rx, ry = round(122 * sx), round(85 * sy)
    x0, y0 = max(0, round(cx) - rx), max(0, round(cy) - ry)
    gray = cv2.cvtColor(frame[y0 : y0 + 2 * ry, x0 : x0 + 2 * rx], cv2.COLOR_BGR2GRAY)
    quality, x, y, sx, sy = max(
        match(sx + scale * i, sy + scale * j)
        for i in (-0.022, -0.01, 0, 0.01, 0.022)
        for j in (-0.042, -0.02, 0, 0.02, 0.042)
    )
    if quality < (.56 if inner else .39):
        return None if inner else locate(frame, inner=True)
    return Board(x, y, sx, sy)


@lru_cache(maxsize=4)
def _grid(seat):
    """以计分盘为原点，沿各家舍牌顺序反投影到标准 1280×720 桌面。"""
    row, col = np.indices((ROWS * H, W * 6 + 10), dtype=np.float32)
    along = (col + 0.5) / W
    out = (row + 0.5) / H * 1.32
    if seat == "left":
        u, v = -3.39 - out, along - 3.01
    elif seat == "right":
        u, v = 3.32 + out, 3.01 - along
    elif seat == "top":
        u, v = 3.05 - along, -3.08 - out
    else:
        u, v = along - 3.09, 3.29 + out
    perspective = 1 / (1 - 0.017 * v)
    return 38.2 * u * perspective, 26.55 * v * perspective - 13.5


def strip(frame, board, seat):
    x, y = _grid(seat)
    return cv2.remap(
        frame, x * board.sx + board.x - 0.5, y * board.sy + board.y - 0.5, cv2.INTER_LINEAR
    )


LABELS = tuple(f"{n}{s}" for s in "mpsz" for n in range(1, 8 if s == "z" else 10)) + (
    "0m",
    "0p",
    "0s",
)


@lru_cache(maxsize=1)
def _net():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(BASE / "models" / "river.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def classify_many(crops):
    x = (220 - np.asarray(crops, dtype=np.float32)) / 150
    x[:, :2] = x[:, -2:] = 0
    x[:, :, :2] = x[:, :, -2:] = 0
    logits = _net().run(None, {"tiles": np.ascontiguousarray(x.transpose(0, 3, 1, 2))})[0]
    prob = np.exp((logits - logits.max(axis=1, keepdims=True)) / 1.65)
    prob /= prob.sum(axis=1, keepdims=True)
    return [(LABELS[i], round(float(row[i]), 3)) for i, row in zip(prob.argmax(axis=1), prob)]


def detail(image):
    """只看小尺度笔画，渐变、阴影和缓慢变化的底纹不算牌面。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1.2))


def cloth_bounds(sample):
    """从牌区尾部学习纯色或双色底纹。分布不集中时不做颜色排除。"""
    mean, std = cv2.meanStdDev(sample)
    if std.max() < 8:
        low = high = mean.ravel().round().astype(int)
        margin = 6
    else:
        # 格纹经透视矫正后会产生两种原色之间的过渡色。
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        peaks = np.flatnonzero(hist > gray.size * .15)
        if len(peaks) != 2 or peaks[1] - peaks[0] < 24:
            return None
        a, b = [sample[gray == p].mean(axis=0).round().astype(int) for p in peaks]
        low, high = np.minimum(a, b), np.maximum(a, b)
        if (high - low).max() > 195:
            return None
        margin = 3
    return tuple(map(int, low - margin)), tuple(map(int, high + margin))


def is_cloth(patch, bounds):
    if bounds is None or not patch.size:
        return False
    return cv2.countNonZero(cv2.inRange(patch, *bounds)) >= patch.shape[0] * patch.shape[1] * .995


def _layout(row, seat, cloth=None):
    # 旋转并矫正后的每行六张。横置牌占 32 格，后续牌须整行偏移 8 格。
    lo = row.min(axis=2)
    # 亮蓝桌布也会被网络高分判成六索。先找连续的白色牌底或蓝色高亮，
    # 不能只靠分类分数推断这里有牌。
    blue, green, red = cv2.split(row)
    mask = ((lo > 170) & ((row.max(axis=2) - lo) < 60)) | (
        (blue > 210) & (green > 170) & (red > 95) & (blue > green) & (green > red)
    )
    if cloth is not None and min(cloth[1]) < 252:
        # 浅桌布也能满足白牌阈值，需要排除与本家实际底色相同的像素。
        mask &= cv2.inRange(row, *cloth) == 0
    coverage = mask[5:26].mean(axis=0)
    lit = np.flatnonzero(coverage > 0.36)
    if len(lit) < 9:
        return 0, None
    end = lit[-1] + 1
    # 左侧在这个方向还会露出牌的灰色侧面。
    extra = {"left": 5, "right": -1, "top": 0, "self": 0}[seat]
    count = min(6, max(0, round((end - extra) / W)))
    if not count or mask[4:28, : count * W].mean() < 0.31:
        return 0, None
    if end - extra - count * W < (3 if seat == "left" else 4):
        return count, None
    # 比较每个可能的横牌位置，寻找与六个牌缝最吻合的一种排列。
    line = lo[5:27].mean(axis=0)

    def seam(x):
        return (line[x - 5 : x + 5].mean() - line[x - 3 : x + 2].min()) / 75

    def score(j):
        total = sum(seam(i * W + (8 if i > j else 0)) for i in range(1, count))
        patch = lo[:, j * W + 4 : j * W + 24]
        return total + (patch[6:25].mean() - (patch[:4].mean() + patch[28:].mean()) / 2) / 65

    return count, max(range(count), key=score)


def _occupied(row, start, width, patch):
    # 牌心需要有笔画。白板没有笔画，另查白底及边缘牌缝，排除纯色空位。
    core = patch[3:-3, 3:-3]
    mean, deviation = cv2.meanStdDev(core)
    if deviation.max() >= 15:
        return cv2.countNonZero((detail(patch)[3:-3, 3:-3] > 9).astype(np.uint8)) >= 12
    if mean.min() < 185 or mean.max() - mean.min() > 35 or deviation.max() > 9:
        return False
    # 只看到前一张的尾部阴影时，不能把后面的纯白桌布当成白板。
    line = patch[5:27].mean(axis=(0, 2))
    if line.min() < mean.min() - 20 and np.abs(np.diff(line)).max() > 12:
        return True
    if start < 2 or start + width + 2 > row.shape[1]:
        return False
    edges = row[6:26, start - 2:start + width + 2].mean(axis=(0, 2))
    return max(edges[:2].min(), edges[-2:].min()) < mean.min() - 24


@dataclass(frozen=True)
class Tile:
    name: str
    confidence: float
    sideways: bool = False


def _identify(cells):
    if not cells:
        return []
    predictions = classify_many([tile for tile, side in cells])
    result = []
    for (tile, side), (name, confidence) in zip(cells, predictions):
        core = tile[3:-3, 3:-3]
        lo = core.min(axis=2)
        neutral = (lo > 118) & ((core.max(axis=2) - lo) < 86)
        if confidence < 0.92 and neutral.mean() >= 0.38:
            # 仅对不确定的小图复核。如果轻微平移让候选冲突，则留空。
            shifts = [
                np.roll(tile, (dy, dx), axis=(0, 1))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0))
            ]
            votes = classify_many(shifts)
            agree = [v for k, v in votes if k == name]
            if len(agree) >= 4:
                confidence = round((sum(agree) + confidence) / (len(agree) + 1), 3)
            else:
                name = "?"
        visible = neutral.mean() >= 0.38
        if not visible and confidence >= 0.98 and name not in ("?", "5z"):
            # 同牌提示会把白底染成蓝色，尤其容易遮住索子的底色。
            blue, green, red = cv2.split(tile[2:-2, 2:-2])
            tinted = (red > 95) & (green > 130) & (blue > 145) & (blue > green) & (green > red)
            visible = tinted.mean() >= 0.38
        if not visible or confidence < 0.76:
            name = "?"
        if name == "5z" and (lo < 110).mean() > 0.04:
            name = "?"
        result.append(Tile(name, confidence, side))
    return result


class Reader:
    def __init__(self):
        self.cache = {}
        self.board = None
        self.shape = None

    def resolve(self, frame, board=None):
        if board is None and self.board and frame.shape == self.shape:
            b = self.board
            x, y = round(b.x - 112 * b.sx), round(b.y - 74 * b.sy)
            section = frame[y : y + round(148 * b.sy), x : x + round(224 * b.sx)]
            ref = cv2.resize(
                _anchor(), (section.shape[1], section.shape[0]), interpolation=cv2.INTER_AREA
            )
            gray = cv2.cvtColor(section, cv2.COLOR_BGR2GRAY)
            # 仅当完整计分盘被部分覆盖才尝试内圈，绝不沿用无法核实的定位。
            for margin, threshold in ((0, .37), (.16, .56)):
                h, w = gray.shape
                dy, dx = round(h * margin), round(w * margin)
                roi = np.s_[dy:h-dy, dx:w-dx]
                if cv2.matchTemplate(gray[roi], ref[roi], cv2.TM_CCOEFF_NORMED)[0, 0] >= threshold:
                    board = b
                    break
        board = board or locate(frame)
        if board is None:
            return None
        if board != self.board:
            self.cache.clear()
        self.board, self.shape = board, frame.shape
        return board

    def read(self, frame, board=None):
        board = self.resolve(frame, board)
        return self.read_rivers(frame, board) if board is not None else None

    def read_rivers(self, frame, board, blocked=None):
        rivers = {}
        for seat in SEATS:
            region = strip(frame, board, seat)
            if blocked and blocked(seat, region):
                rivers[seat] = []
                continue
            cloth = cloth_bounds(region[-20:])
            tiles = []
            for i in range(ROWS):
                row = region[i * H : (i + 1) * H]
                key = seat, i
                stamp = cv2.resize(row, (77, 16), interpolation=cv2.INTER_AREA)
                prev = self.cache.get(key)
                if prev is not None and cv2.absdiff(stamp, prev[0]).mean() < 1.1:
                    current = prev[1]
                else:
                    n, side = _layout(row, seat, cloth)
                    cells = []
                    for index in range(n):
                        start = index * W + (8 if side is not None and index > side else 0)
                        patch = row[:, start : start + W]
                        if index == side:
                            rotation = (
                                cv2.ROTATE_90_COUNTERCLOCKWISE
                                if seat == "self"
                                else cv2.ROTATE_90_CLOCKWISE
                            )
                            patch = cv2.rotate(row[4:28, start : start + H], rotation)
                        if is_cloth(patch, cloth) or not _occupied(row, start, H if index == side else W, patch):
                            break
                        cells.append((patch, index == side))
                    current = _identify(cells)
                    if seat == "left" and side == n - 1 and len(current) == n and current[-1].name == "?":
                        # 上家行尾有时能看到厚侧面，宽度接近横牌。仅在横读失败时复核。
                        upright = _identify([(row[:, side * W : (side + 1) * W], False)])[0]
                        if upright.name != "?" and upright.confidence >= 0.98:
                            current[-1] = upright
                    self.cache[key] = (stamp, current)
                tiles.extend(current)
                if len(current) < 6:
                    break
            rivers[seat] = tiles
        return rivers
