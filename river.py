"""从已有 BGR 帧读取四家可见弃牌，不依赖游戏输入和策略。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import river_reference
import vision_native
from river_geometry import H, W, align_row, cells_in, cloth_bounds, detail, face_at, is_cloth, top_offset
from table_state import SEATS

BASE = Path(__file__).resolve().parent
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


# 以计分盘定位牌桌。内圈与外缘的可见性不同，找到的坐标和缩放必须配套传给各个区域。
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
    if vision_native.ENABLED:
        batch = vision_native.tile_tensor(crops, 2)
    else:
        x = (220 - np.asarray(crops, dtype=np.float32)) / 150
        x[:, :2] = x[:, -2:] = 0
        x[:, :, :2] = x[:, :, -2:] = 0
        batch = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
    logits = _net().run(None, {"tiles": batch})[0]
    prob = np.exp((logits - logits.max(axis=1, keepdims=True)) / 1.65)
    prob /= prob.sum(axis=1, keepdims=True)
    return [(LABELS[i], round(float(row[i]), 3)) for i, row in zip(prob.argmax(axis=1), prob)]


@dataclass(frozen=True)
class Tile:
    name: str
    confidence: float
    sideways: bool = False


def _red_bamboo(tile):
    # 同牌高亮会冲淡赤五索。仅在多数笔画为红色、几乎没有绿色时去除亮度再复核。
    bgr = tile.astype(np.int16)
    delta = bgr[:, :, 2:] - bgr[:, :, :2]
    ink = delta[3:-3, 3:-3, 1]
    if (ink > 30).mean() < .25 or (ink < -25).mean() > .03:
        return None
    normalized = np.full_like(tile, 220)
    normalized[:, :, :2] = np.clip(220 - delta, 0, 255)
    votes = classify_many([normalized, np.roll(normalized, 1, 0), np.roll(normalized, -1, 0)])
    if all(label == "0s" and score >= .95 for label, score in votes):
        return "0s", min(score for _, score in votes)


def _recheck_face(tile):
    """牌底变灰、染色或透视偏移时，按可见边界校正后再独立投票。"""
    paper = np.percentile(tile, 90, axis=(0, 1))
    # 对局特效会盖掉笔画，把南染成三索。过曝区域不能再做色彩补偿。
    if paper.min() < 150 or paper.max() - paper.min() > 70 or (tile.min(axis=2) > 240).mean() > .04:
        return None
    gray = tile.min(axis=2)
    # 远端第三行可能整体上移，底部已露出数行桌面。仅在能看到截边时补偿。
    dy = 2 if gray[-4:, 3:-3].mean() < 80 and gray[0, 3:-3].mean() > 178 else 0
    if gray[:3].mean() < gray[-3:].mean() - 22 and gray[-3:].mean() > 145:
        dy = -2
    dx = int(gray[3:-3, :2].mean() - gray[3:-3, -2:].mean() > 18)
    if not dy and not dx and paper.min() >= 200:
        return None
    face = np.clip(tile + (220 - paper), 0, 255).astype(np.uint8)
    shifts = ((0, 0), (0, 1), (0, -1), (1, 0)) if dy else ((0, 0), (1, 0), (0, 1), (1, 1))
    if dy < 0:
        shifts = ((0, 0), (-1, 0), (0, 1), (-1, 1))
    votes = classify_many([np.roll(face, (dy+y, dx+x), axis=(0, 1)) for y, x in shifts])
    name = votes[0][0]
    if any(k != name or score < .93 for k, score in votes):
        return None
    if name == "5z" and face[4:-4, 4:-4].std() > 9:
        return None
    return name, min(score for _, score in votes)


def _crossing_glare(lo):
    """一条过曝斜线会擦掉整列圆纹，哪怕模型高分也不能据此把六筒改记为四筒。"""
    clipped = lo >= 245
    if not .10 <= clipped.mean() <= .45:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clipped.astype(np.uint8))
    for k, (_, _, w, h, area) in enumerate(stats[1:], 1):
        if w < 10 or h < 16 or area < 40:
            continue
        ys, xs = np.nonzero(labels == k)
        # 普通白底也能连通上下边缘，但不会集中在一条斜线上。
        if abs(np.corrcoef(xs, ys)[0, 1]) >= .8:
            return True
    return False


def _highlighted_blank(tile):
    # 白板高亮时整体偏亮。要求牌心平坦、两侧有实体边界且未全白截断，
    # 只在原始模型已读作白板时验证，不能靠消除亮度把未知牌补成白板。
    face = tile[4:-4, 4:-4]
    paper, spread = cv2.meanStdDev(face)
    line = tile[4:-4].min(axis=2).mean(axis=0)
    if (not 225 <= paper.min() < 248 or spread.max() > 9 or np.ptp(paper) > 20
            or max(line[:3].min(), line[-3:].min()) > paper.min()-18):
        return None
    corrected = np.clip(tile * (220 / paper.ravel()), 0, 255).astype(np.uint8)
    votes = classify_many([corrected, np.roll(corrected, 1, 0), np.roll(corrected, -1, 0)])
    if all(k == "5z" and v >= .93 for k, v in votes):
        return min(v for _, v in votes)
    return None


def _centered_ink(tile, name):
    # 实际笔画偏在一侧时，沿该轴移回牌心。偏移前后必须同名，
    # 上下各错开一个像素复核，不在多个牌名之间挑最高分。
    ink = cv2.subtract(220, tile[4:-4, 2:-2].min(axis=2))
    if (ink > 60).sum() < 25:
        return None
    offset = (W-1)/2 - np.average(np.arange(2, W-2), weights=ink.sum(axis=0))
    if not 1.5 <= abs(offset) <= 2.75:
        return None
    sign = 1 if offset > 0 else -1
    votes = classify_many([np.roll(tile, (dy, dx*sign), axis=(0, 1))
                           for dy, dx in ((0, 1), (0, 2), (-1, 2), (1, 2))])
    if all(k == name and v >= .88 for k, v in votes):
        return min(v for _, v in votes)
    return None


def _check_reference(tile, name, confidence, lo, spread):
    # 弱闪光、手部遮挡等可能保留局部笔画，让分类器高分误读。
    # 受影响的牌只允许否决，不靠另一种方法猜被挡住的牌。
    glare = (lo >= 245).mean() >= .05
    tinted = ((lo > 135) & (spread > 16)).mean()
    if not glare and tinted <= .30 and confidence >= .98:
        return name, confidence
    ref = river_reference.match(tile)
    if ref is None:
        return name, confidence
    if glare or tinted > .30:
        if ref.name != name or (tinted > .50 and ref.score < .60):
            return "?", 0.
        return name, confidence
    if confidence >= .88:
        # 半透明演出可能只盖住部分笔画，牌底仍正常。字形明显指向另一张就留空。
        if ref.name != name and ref.score >= .70 and ref.margin >= .10:
            return "?", 0.
        return name, confidence

    # 普通牌偏离网格时，要求独立模板同名、领先且有明显偏移。
    # 仍须由分类器在校正位置和上下左右五处给出一致的明确读数。
    if (ref.name == name and ref.score >= .75 and ref.margin >= .05
            and max(abs(ref.dx), abs(ref.dy)) >= 2):
        patches = [cv2.warpAffine(tile, np.float32([[1, 0, ref.dx+x], [0, 1, ref.dy+y]]),
                                  (W, H), borderMode=cv2.BORDER_REPLICATE)
                   for x, y in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))]
        votes = classify_many(patches)
        if all(k == name and v >= .88 for k, v in votes):
            confidence = min(v for _, v in votes)
    return name, confidence


def _identify(cells):
    if not cells:
        return []
    predictions = classify_many([tile for tile, side in cells])
    result = []
    for (tile, side), (name, confidence) in zip(cells, predictions):
        core = tile[3:-3, 3:-3]
        lo = vision_native.min_channel(core)
        if _crossing_glare(lo):
            result.append(Tile("?", 0., side))
            continue
        spread = core.max(axis=2) - lo
        neutral = (lo > 118) & (spread < 86)
        visible = neutral.mean() >= .38
        verified = None
        if confidence < .92 and visible:
            if name in ("5s", "0s"):
                name, confidence = _red_bamboo(tile) or (name, confidence)
            elif not side and confidence >= .70 and (lo >= 225).mean() >= .20:
                verified = (_highlighted_blank(tile) if name == "5z"
                            else _centered_ink(tile, name))
        # 原始读数尚未达到普通牌的 .76 时，要求校正后全部达到 .93。
        if verified is not None and (confidence >= .76 or verified >= .93):
            confidence = verified
        elif confidence < .92 and visible:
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
        if not visible and confidence >= 0.98 and name not in ("?", "5z"):
            # 同牌提示会把白底染成蓝色，尤其容易遮住索子的底色。
            blue, green, red = cv2.split(tile[2:-2, 2:-2])
            tinted = (red > 95) & (green > 130) & (blue > 145) & (blue > green) & (green > red)
            visible = tinted.mean() >= 0.38
        if not visible or confidence < 0.76:
            name = "?"
        if name == "5z" and (lo < 110).mean() > 0.04:
            name = "?"
        if name == "?" and not side:
            name, confidence = _recheck_face(tile) or (name, confidence)
        if name not in ("?", "5z") and not side:
            name, confidence = _check_reference(tile, name, confidence, lo, spread)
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
        if board != self.board or frame.shape != self.shape:
            self.cache.clear()
        self.board, self.shape = board, frame.shape
        return board

    # 前台鸣牌复核使用独立读取器，避免强制复读目标牌时改写后台正在复用的行缓存。
    def fork(self):
        """行缓存只替换不修改，前台取独立字典，复核不写回观察线程。"""
        other = Reader()
        other.board, other.shape = self.board, self.shape
        other.cache = self.cache.copy()
        return other

    def read(self, frame, board=None, *, verify=None):
        board = self.resolve(frame, board)
        if board is None:
            self.cache.clear()
            return None
        return self.read_rivers(frame, board, verify=verify)

    def read_rivers(self, frame, board, blocked=None, *, verify=None):
        rivers = {}
        updated = {}
        for seat in SEATS:
            region = strip(frame, board, seat)
            if blocked and blocked(seat, region):
                rivers[seat] = []
                continue
            cloth = cloth_bounds(region[-20:])
            tiles = []
            for i in range(ROWS):
                key = seat, i
                force = verify[1] - i*6 if verify and verify[0] == seat else -1
                row = _read_row(region, i, seat, cloth, self.cache.get(key), force)
                updated[key] = row
                tiles.extend(row.tiles)
                if len(row.tiles) < 6:
                    break
            rivers[seat] = tiles
        # 牌河变短、被遮挡时，未访问的行不再有效。
        self.cache = updated
        return rivers


@dataclass(frozen=True)
class _Row:
    stamp: np.ndarray
    faces: tuple
    tiles: tuple

    def unchanged(self, stamp, force):
        if 0 <= force < 6 or any(t.name == "?" for t in self.tiles):
            return False
        diff = cv2.absdiff(stamp, self.stamp)
        peak = diff.max()
        if not peak:
            return True
        return peak < 32 and diff.mean() < 1.6 and all(_clear(t) for t in self.tiles)


def _clear(tile):
    return tile.name != "?" and tile.confidence >= .88


# 先按占位和方向确定每格，再决定哪些牌心可以复用。位置改变和未知格需要重新分类。
def _read_row(region, i, seat, cloth, previous, force):
    row = region[i*H:(i+1)*H]
    stamp = cv2.resize(row, (77, 16), interpolation=cv2.INTER_AREA)
    if previous and previous.unchanged(stamp, force):
        return previous
    cells, side = cells_in(row, seat, cloth)
    n = len(cells)
    current = [None] * n
    faces, changed = [], []
    for j, (patch, horizontal) in enumerate(cells):
        face = patch[2:-2, 2:-2]
        if previous and j != force and j < len(previous.tiles):
            old = previous.tiles[j]
            if old.sideways == horizontal and _clear(old):
                diff = cv2.absdiff(face, previous.faces[j])
                if diff.max() < 36 and diff.mean() < 2.4:
                    current[j] = old
                    # 始终与最后实际分类的像素比较，避免小变化逐帧累积。
                    faces.append(previous.faces[j])
                    continue
        faces.append(face.copy())
        changed.append(j)
    if changed:
        for j, tile in zip(changed, _identify([cells[j] for j in changed])):
            current[j] = tile
        _recheck_edges(region, i, seat, current, side)
        if side is None and len(current) >= 2 and current[-1].name == "?":
            _recover_sideways(row, seat, current, faces)
    return _Row(stamp, tuple(faces), tuple(current))


def _recover_sideways(row, seat, current, faces):
    """行宽因低分辨率缩短时，查证缺字前一张是否为漏检的横牌。"""
    row = align_row(row, seat, len(current))
    for index in range(len(current)-1):
        if current[index+1].name != "?":
            continue
        # 横牌必须上下缩短。整个后缀重新对齐，至少两张均须模板和分类器一致。
        band = row[:, index*W+4:index*W+24].min(axis=2).mean(axis=1)
        if band[6:25].mean() - max(band[:6].min(), band[25:].min()) < 24:
            continue
        crops, names = [], []
        for j in range(index, len(current)):
            _, patch = face_at(row, seat, j, index)
            ref = river_reference.match(patch)
            if not ref or ref.name == "5z" or ref.score < .80 or ref.margin < .10:
                break
            crops.append((patch, j == index))
            names.append(ref.name)
        else:
            tiles = _identify(crops)
            if all(t.name == name and t.confidence >= .95 for t, name in zip(tiles, names)):
                current[index:] = tiles
                faces[index:] = [patch[2:-2, 2:-2].copy() for patch, _ in crops]
                return


def _recheck_edges(region, i, seat, current, side):
    n = len(current)
    row = region[i*H:(i+1)*H]
    if seat == "top" and 0 < i < ROWS - 1 and any(t.name == "?" for t in current):
        dy = top_offset(row, n)
        if dy:
            shifted = region[i*H+dy:(i+1)*H+dy]
            for j, tile in enumerate(current):
                if tile.name == "?":
                    _, patch = face_at(shifted, seat, j, side)
                    alt = _identify([(patch, j == side)])[0]
                    if alt.confidence >= .92 and alt.name != "?":
                        current[j] = alt
    if (seat == "left" and side is not None and side + 1 < n
            and current[side].name == current[side+1].name == "?"):
        # 末张高亮会把行宽撑大，误认为前面有横置牌。
        # 只在横牌及紧随的一张都失败、整段直读都清晰时更改排列。
        upright = _identify([(row[:, j*W:(j+1)*W], False) for j in range(side, n)])
        if all(tile.name != "?" and tile.confidence >= .98 for tile in upright):
            current[side:] = upright
    if seat == "left" and n and side == n - 1 and current[-1].name == "?":
        # 上家行尾有时能看到厚侧面，宽度接近横牌。仅在横读失败时复核。
        upright = _identify([(row[:, side * W : (side + 1) * W], False)])[0]
        if upright.name != "?" and upright.confidence >= 0.98:
            current[-1] = upright
