"""四人牌桌的公开牌区。只分析已捕获的画面。"""

from functools import lru_cache

import cv2
import numpy as np

import river
import vision_native
from river import SEATS
from table_effects import Effects, central_flash, crosses_digits


@lru_cache(None)
def _coords(seat):
    # 从各家的右手端沿外沿展开。图中每 24 像素为一张直立牌的宽度。
    y, x = np.indices((52, 424), np.float32)
    t = (x + 0.5) / 24
    depth = (y + 0.5) / 24
    x0, y0 = {"top": (-372, -260), "left": (-597, 347), "right": (406, -256)}[seat]
    dx, dy = {"top": (t, depth), "left": (depth, -t), "right": (-depth, t * 0.98)}[seat]
    scale = 1 + 0.00064 * (y0 + 14)
    q = 1 / (1 - 0.017 * dy * scale)
    return (x0 + 37.35 * scale * dx) * q, y0 + 26.25 * scale * scale * dy * q


def rect(a, b, seat):
    x, y = _coords(seat)
    return cv2.remap(a, x * b.sx + b.x - 0.5, y * b.sy + b.y - 0.5, cv2.INTER_LINEAR)


def normal(code):
    return "5" + code[1] if code.startswith("0") else code


def dora_for(code):
    if code == "?":
        return "?"
    n, s = normal(code)
    n = int(n)
    if s != "z":
        return str(n % 9 + 1) + s
    return str(n % 4 + 1 if n <= 4 else (n - 4) % 3 + 5) + "z"


@lru_cache(None)
def _hud():
    with np.load(river.BASE / "models" / "river_anchor.npz") as data:
        return data["hud"]


def panel(a, b):
    """找宝牌框下的供托与本场栏，避开随时会变的五个牌面。"""
    h, w = a.shape[:2]
    x0 = max(0, round(b.x - 660 * b.sx))
    if x0 < w * 0.16:
        x0 = 0
    y0 = max(0, round(b.y - 232 * b.sy))
    roi = a[y0 : min(h, round(b.y - 127 * b.sy)), x0 : round(b.x - 355 * b.sx)]
    if not roi.size:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    best = 0.48
    result = None
    for f in (1, 0.965, 1.035, 1.08, 0.92):
        width, height = round(205 * b.sx * f), round(39 * b.sy * f)
        if width > gray.shape[1] or height > gray.shape[0] or height < 5:
            continue
        ref = cv2.resize(_hud(), (width, height), interpolation=cv2.INTER_AREA)
        _, q, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED))
        if q > best:
            best = q
            result = x + x0, y + y0, width / 205, b.sy * f
    return result


def indicator_strip(frame, b, found=None):
    found = found or panel(frame, b)
    if found is None:
        return None
    x, y, sx, sy = found
    x, y = x + 10 * sx, y - 56 * sy
    if y < -1:
        return None
    matrix = np.float32([[185 * sx / 120, 0, x], [0, 53 * sy / 32, y]])
    return cv2.warpAffine(frame, matrix, (120, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def indicators(strip):
    if strip is None:
        return None
    cells = []
    for tile in np.hsplit(strip, 5):
        core = tile[3:29, 3:21]
        # 浅色花纹牌背也可能被分类为发或白，先核对正面的中性白底。
        paper = (np.ptp(core, axis=2) < 16) & (core.min(axis=2) > 168)
        if _face_ratio(core) < 0.29 or paper.mean() < 0.21:
            break
        cells.append((tile, False))
    if not cells:
        return None
    return [t.name for t in river._identify(cells)]


def _face_ratio(crop):
    if vision_native.ENABLED and vision_native.COUNTER is not None:
        value = vision_native.face_ratio(crop)
        if value is not None:
            return value
    lo = crop.min(axis=2)
    return float(((lo > 116) & (crop.max(axis=2) - lo < 85)).mean())


def _source(seat, side, n):
    # 图中从右往左，第一张横牌来自下家，末张来自上家。
    delta = -1 if side == 0 else 1 if side == n - 1 else 2
    return SEATS[(SEATS.index(seat) + delta) % 4]


# 宽度决定下一组的切图起点。横牌会改变占宽，加杠的第四张则叠在横牌上，不能再向后平移一格。
def _group(img, seat, cloth=None, *, confidence=.73):
    # 三张副露占约 79 像素。明杠与暗杠分别占 103 和 96 像素。
    if img.shape[1] < 103:
        return None
    if not _has_faces(img):
        return None

    # 多个候选组会重复核对同一位置，结果只在本次分组内有效。
    ratios = {} if vision_native.ENABLED else None

    def face(x, w=24):
        if ratios is None:
            return _face_ratio(img[3:22, x + 3 : x + w - 3])
        if (x, w) not in ratios:
            ratios[x, w] = _face_ratio(img[3:22, x + 3 : x + w - 3])
        return ratios[x, w]

    if max(face(0), face(25), face(51)) < 0.24:
        return None
    if face(0) < 0.18 and face(72) < 0.18 and min(face(24), face(48)) > 0.3:
        tiles = river._identify(
            [(cv2.rotate(img[:32, x : x + 24], cv2.ROTATE_180), False) for x in (24, 48)]
        )
        codes = [t.name for t in tiles]
        if "?" not in codes and normal(codes[0]) == normal(codes[1]):
            return 96, {
                "kind": "ankan",
                "tiles": ["?", *reversed(codes), "?"],
                "base": normal(codes[0]),
                "source": None,
                "called_index": None,
            }
    # 横牌长边紧贴桌沿，其内侧会露出桌面或牌的侧面。加杠则有第二张横牌。
    candidates = []
    crops = {}
    for side in range(4):
        x = side * 24
        ratio = face(x, 31)
        if ratio < 0.23:
            continue
        # 亮色桌布也会满足白牌条件。先检查横牌外侧是否与空桌一致。
        exposed = river.is_cloth(img[33:47, x + 1:x + 30], cloth)
        if exposed and min(cloth[1]) >= 252:
            # 纯白桌布与白板同色。加杠的第二张横牌应有横贯牌宽的接缝。
            seam = img[23:27, x + 3:x + 28].mean(axis=(1, 2))
            exposed = seam.min() > 235
        band = 0 if exposed else img[26:31, x + 5 : x + 26].min(axis=2).mean()
        stacked = (
            not exposed and _face_ratio(img[34:46, x + 4 : x + 27]) > 0.34
            and _face_ratio(img[42:46, x + 4 : x + 27]) > 0.27
        )
        if not stacked and band > (210 if seat == "top" else 162):
            continue
        for n in [3] if stacked else [3, 4]:
            if side >= n:
                continue
            if n == 4 and river.is_cloth(img[:24, 79:103], cloth):
                continue
            keys = [(24 * i + 7 * (i > side), i == side, 0) for i in range(n)]
            if stacked:
                keys.append((x, True, 24))
            if any(face(k) < 0.21 for k, h, _ in keys if not h):
                continue
            for k, h, dy in keys:
                if (k, h, dy) not in crops:
                    patch = img[dy : dy + 24, k : k + 32] if h else img[:32, k : k + 24]
                    crops[k, h, dy] = cv2.rotate(
                        patch, cv2.ROTATE_90_COUNTERCLOCKWISE if h else cv2.ROTATE_180
                    )
            candidates.append((side, n, stacked, keys, band))
    if not crops:
        return None
    pred = dict(zip(crops, river.classify_many(list(crops.values()))))
    for key, tile in crops.items():
        core = tile[5:-5, 4:-4]
        if _face_ratio(core) > 0.97 and core.std() < 18:
            pred[key] = ("5z", 0.99)
    best = None
    for side, n, stacked, keys, band in candidates:
        labels = [pred[k] for k in keys]
        codes = [code if q >= confidence else "?" for code, q in labels]
        known = [normal(c) for c in codes if c != "?"]
        kind = None
        if len(known) >= 2 and len(set(known)) == 1:
            kind = "kakan" if stacked else "daiminkan" if n == 4 else "pon"
            if len(known) < len(codes) - 1 or (n == 4 and codes[-1] == "?"):
                continue
        elif n == 3 and not stacked and side == 2 and len(known) == 3:
            a, b, c = sorted(known)
            if a[1] == b[1] == c[1] != "z" and int(a[0]) + 1 == int(b[0]) == int(c[0]) - 1:
                kind = "chi"
        if not kind:
            continue
        value = sum(q for _, q in labels) - 0.6 * codes.count("?") - band / 500
        if best is None or value > best[0]:
            out = {
                "kind": kind,
                "tiles": codes[:n][::-1] + codes[n:],
                "source": _source(seat, side, n),
                "called_index": n - side,
            }
            if kind != "chi":
                out["base"] = known[0]
            if "?" in out["tiles"] and known[0] not in ("5m", "5p", "5s"):
                out["inferred"] = [out["tiles"].index("?") + 1]
                out["tiles"][out["inferred"][0] - 1] = known[0]
            best = value, 24 * n + 7, out
    if best:
        return best[1:]
    if seat == "top":
        return _light_back_ankan(img)
    return None


def _light_back_ankan(img):
    """常规分组失败时，单独核对浅绿勾边、粉色图案的同款牌背。"""
    ends = np.stack([img[3:24, x+3:x+21] for x in (0, 72)]).astype(np.int16)
    if np.abs(ends[0] - ends[1]).mean() > 14:
        return None
    green, red = ends[:, :, :, 1], ends[:, :, :, 2]
    # 两端均须有上下绿边及中央粉色图案，排除白板、同色牌面和桌布。
    border = (green - red > 18)
    pink = (red - green > 12)
    if (border[:, :3].mean((1, 2)).min() < .65
            or border[:, -3:].mean((1, 2)).min() < .65
            or pink[:, 6:12, 4:14].mean((1, 2)).min() < .70):
        return None
    faces = river._identify([(cv2.rotate(img[:32, x:x+24], cv2.ROTATE_180), False)
                             for x in (24, 48)])
    a, b = faces
    if (a.name == "?" or normal(a.name) != normal(b.name)
            or min(a.confidence, b.confidence) < .95):
        return None
    return 96, {"kind": "ankan", "tiles": ["?", b.name, a.name, "?"],
                "base": normal(a.name), "source": None, "called_index": None}


def _has_faces(img):
    # 连续白板也应有牌缝。空白浅色桌布不能仅凭亮度被组合成碰或加杠。
    detail = river.detail(img[:32, :76])[3:29, 2:-2]
    return cv2.countNonZero(cv2.inRange(detail, 10, 255)) >= 20


def melds(img, seat, *, confidence=.73):
    groups = []
    start = 0
    cloth = river.cloth_bounds(img[:, -80:])
    for _ in range(4):
        if river.is_cloth(img[:32, start:start + 76], cloth):
            break
        group = _group(img[:, start:], seat, cloth, confidence=confidence)
        if not group:
            # 有牌形却无法成组时，明确该区域没有读完。
            if _has_faces(img[:, start:]) and (
                _face_ratio(img[4:21, start + 4 : start + 67]) > 0.24
                or _face_ratio(img[4:21, start + 4 : start + 22]) > 0.3
            ):
                return {"groups": groups, "complete": False}
            break
        width, info = group
        groups.append(info)
        start += width
    return {"groups": groups, "complete": True}


def _read_melds(frame, board, seat, region):
    result = melds(region, seat)
    groups = result["groups"]
    if seat == "top" and result["complete"] and any(g.get("inferred") for g in groups):
        # 桌沿的微小偏移可能把一副顺子错切成两张同牌，再推断出假的碰。
        # 仅在两种微调都完整读出且保留所有非推断组时采纳。
        for sign in (-1, 1):
            shifted = river.Board(board.x + sign * 2, board.y, board.sx, board.sy)
            candidate = melds(rect(frame, shifted, seat), seat)
            fresh = candidate["groups"]
            if (not candidate["complete"] or len(fresh) != len(groups)
                    or any(g.get("inferred") for g in fresh)
                    or any(not old.get("inferred") and old != new for old, new in zip(groups, fresh))):
                continue
            scaled = river.Board(board.x, board.y, board.sx * (1 - sign * .01), board.sy)
            if melds(rect(frame, scaled, seat), seat) == candidate:
                return candidate
    if not result["complete"]:
        # 中央定位误差会在桌沿放大，只有遇到断组才沿水平方向复核。
        for factor in (0.99, 1.01):
            adjusted = river.Board(board.x, board.y, board.sx * factor, board.sy)
            candidate = melds(rect(frame, adjusted, seat), seat)
            groups = candidate["groups"]
            if (
                candidate["complete"]
                and len(groups) > len(result["groups"])
                and groups[: len(result["groups"])] == result["groups"]
            ):
                return candidate
    return result


# 只在同一家多组之间检查重复。赤五归并到五，暗杠的两张牌背按已确认的牌种计数。
def meld_excess(groups):
    if len(groups) < 2:
        return None
    counts = {}
    for g in groups:
        for tile in g["tiles"]:
            name = normal(tile if tile != "?" else g.get("base", "?"))
            if name != "?":
                counts[name] = counts.get(name, 0) + 1
    return next(((name, n) for name, n in counts.items() if n > 4), None)


def _single_chi(frame, board, result):
    """对家桌沿略向下偏时，横牌会被截断。两次微调必须独立读全同一组顺子。"""
    for dx in (0, -4):
        first = None
        for dy in (-2, -1):
            b = river.Board(board.x + dx * board.sx, board.y + dy * board.sy, board.sx, board.sy)
            candidate = melds(rect(frame, b, "top"), "top", confidence=.92)
            groups = candidate["groups"]
            if not candidate["complete"] or len(groups) != 1 or groups[0]["kind"] != "chi":
                break
            if first == candidate:
                return candidate
            first = candidate
    return result


def _recheck_top(frame, board, seat, region, result):
    groups = result["groups"]
    excess = meld_excess(groups)
    if seat != "top" or (result["complete"] and not excess):
        return result
    # 只有第一组未读出时单独核对横牌。已有明确牌组或有第二组时不能覆盖它们。
    if not excess and (not _has_faces(region[:, 96:]) or _face_ratio(region[4:21, 100:146]) < .3):
        if not groups and not result["complete"]:
            return _single_chi(frame, board, result)
        return result
    # 多组断读或组间超限时，两个相邻裁切必须一致，且不能覆盖已读清的组。
    first = None
    for dx in (-4, -6):
        b = river.Board(board.x + dx * board.sx, board.y - 3 * board.sy, board.sx, board.sy)
        candidate = melds(rect(frame, b, seat), seat)
        fresh = candidate["groups"]
        if (not candidate["complete"] or len(fresh) < max(2, len(groups))
                or meld_excess(fresh) or any("?" in g["tiles"] or g.get("inferred") for g in fresh)
                or any(not a.get("inferred") and a != b for a, b in zip(groups, fresh))):
            break
        if candidate == first:
            return candidate
        first = candidate
    return result


# 对家暗杠曾在三索和四索间跳变。两张明牌各取两个相邻裁切，四次读数一致才有更正依据。
def _aligned_ankan(strip, start, group):
    # 由两张明牌的白底边缘对齐。上方特意多取了几个像素，避免截断牌头。
    patch = strip[:, start:start + 96]
    light = patch[:, 32:64].min(axis=2).mean(axis=1)
    edges = np.flatnonzero(light[:16] >= 120)
    if not len(edges) or edges[0] < 1:
        return group
    y = int(edges[0])
    band = patch[y + 2:y + 24]
    paper = (band.min(axis=2) > 116) & (np.ptp(band, axis=2) < 85)
    columns = np.flatnonzero(paper[:, 14:82].sum(axis=0) >= 15) + 14
    if not len(columns) or not 46 <= columns[-1] - columns[0] + 1 <= 50:
        return group
    x = round((int(columns[0]) + int(columns[-1]) + 1) / 2) - 24
    cells = [(cv2.rotate(patch[j:j+32, i:i+24], cv2.ROTATE_180), False)
             for j in (y - 1, y) for i in (x, x + 24)]
    votes = river._identify(cells)
    name = votes[0].name
    if (name == "?" or name.startswith("0") or normal(name) == group["base"]
            or any(v.name != name or v.confidence < .95 for v in votes)):
        return group
    return dict(group, base=normal(name), tiles=["?", name, name, "?"])


def read_melds(frame, board, seat, region, notes=None):
    original = _read_melds(frame, board, seat, region)
    result = _recheck_top(frame, board, seat, region, original)
    if notes is not None and result is not original:
        notes.append("meld_recheck")
    groups = result["groups"]
    if seat != "top" or not any(g["kind"] == "ankan" for g in groups):
        return result
    b = river.Board(board.x, board.y - 5 * board.sy, board.sx, board.sy)
    strip = rect(frame, b, seat)
    checked = []
    start = 0
    for g in groups:
        kind = g["kind"]
        checked.append(_aligned_ankan(strip, start, g) if kind == "ankan" else g)
        start += {"ankan": 96, "daiminkan": 103}.get(kind, 79)
    if checked != groups and not meld_excess(checked):
        if notes is not None:
            notes.append("ankan_recheck")
        return dict(result, groups=checked)
    return result


def view(frame, b):
    mat = np.float32([[2 * b.sx, 0, b.x - 525 * b.sx], [0, 2 * b.sy, b.y - 224 * b.sy]])
    return cv2.warpAffine(frame, mat, (525, 258), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def animation(img):
    return central_flash(img)


def markers(view):
    """红色和牌标记可能在放铳者的牌河里。位置不能用于判定赢家。"""
    blue, green, red = cv2.split(view)
    mask = cv2.inRange(view, (111, 111, 166), (207, 210, 255))
    mask &= cv2.inRange(cv2.subtract(red, green), 23, 80)
    mask &= cv2.inRange(cv2.absdiff(green, blue), 0, 22)
    # 全零掩码做闭运算仍全零，没有可检查的连通分量。
    if vision_native.ENABLED and not cv2.countNonZero(mask):
        return []
    _, _, stats, _cent = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    )
    out = []
    for x, y, w, h, area in stats[1:]:
        if w < 8 or h < 7 or area < 63:
            continue
        x, y = x - 1, y - 1
        cx, cy = round((x + w / 2) * 2) - 525, round((y + h / 2) * 2) - 224
        if abs(cx) <= 119 and abs(cy) <= 74:
            continue  # 计分盘上的棒头和装饰不属于牌河和牌标记。
        fill = cv2.countNonZero(mask[max(0, y) : y + h, max(0, x) : x + w])
        river_zone = (abs(cx) < 150 and -219 < cy < 262) or (abs(cx) < 365 and -110 < cy < 90)
        outer = abs(cx) > 320 and abs(cx) < 502 and 100 < abs(cy) < 180
        if not (river_zone or outer) or not (12 <= w <= 42 and 10 <= h <= 27):
            continue
        # 赤五和红色筒子仍有白底，和牌标记会令整张牌底色变粉。
        px, py = (cx + 525) // 2, (cy + 224) // 2
        core = view[max(py - 6, 0) : py + 7, max(px - 8, 0) : px + 9]
        if fill >= 128 and fill >= 0.36 * w * h and (core.min(axis=2) > 190).mean() < 0.18:
            out.append([cx, cy])
    return out if len(out) <= 3 else None


def score_inputs(a, b):
    x, y = b.x, b.y
    for dx, dy, w, h, rotation in [
        (-56, -1, 21, 45, 1),
        (-1, -40, 58, 16, 2),
        (59, -3, 21, 45, 3),
        (0, 39, 58, 16, 0),
    ]:
        crop = a[
            round(y + (dy - h / 2) * b.sy) : round(y + (dy + h / 2) * b.sy),
            round(x + (dx - w / 2) * b.sx) : round(x + (dx + w / 2) * b.sx),
        ]
        yield cv2.resize(np.rot90(crop, rotation), (128, 40), interpolation=cv2.INTER_CUBIC)


def read_scores(crops):
    from end_text import _read

    result = {}
    for seat, (text, q) in zip(SEATS, _read(crops)):
        if q < 0.92 or not text.isdecimal() or len(text) > 6 or int(text) % 100:
            return None
        result[seat] = int(text)
    total = sum(result.values())
    if len(result) != 4 or not 90000 <= total <= 100000 or total % 1000:
        return None
    return result


def _shura(frame, hud):
    import vision

    if frame.shape[:2] == (562, 918) and vision.match_name(frame):
        return True
    if hud is None:
        return None
    from end_text import _read

    x, y, sx, sy = hud
    title = frame[y + round(39 * sy) : y + round(74 * sy), x : x + round(212 * sx)]
    if title.size == 0:
        return None
    text, q = next(_read([title]))
    if q < 0.58:
        return None
    if "修罗" in text or "修羅" in text or ("修" in text and "の" in text):
        return True
    if any(t in text for t in ("之间", "之間", "の间", "の間")):
        return False
    return None


def retirement(count=None, seats=(), source="unknown"):
    return {
        "retired_count": count,
        "remaining_count": 4 - count if count is not None else None,
        "retired_seats": list(seats),
        "source": source,
    }


def _obscured_fifth(frame, board, rows):
    """只检查恰好多出一张的同名牌。不能用剩余张数反推被遮住的牌。"""
    counts = {}
    for row in rows.values():
        for tile in row:
            if tile.name != "?":
                name = normal(tile.name)
                counts[name] = counts.get(name, 0) + 1
    excess = [name for name, n in counts.items() if n > 4]
    if len(excess) != 1 or counts[excess[0]] != 5:
        return None
    name = excess[0]
    suspect = []
    for seat, row in rows.items():
        region = None
        for i, tile in enumerate(row):
            if normal(tile.name) != name:
                continue
            if region is None:
                region = river.strip(frame, board, seat)
            y = i // 6 * river.H
            cells, _ = river.cells_in(region[y:y+river.H], seat, river.cloth_bounds(region[-20:]))
            if i % 6 >= len(cells):
                return None
            patch, side = cells[i % 6]
            if side != tile.sideways:
                return None
            core = patch[3:-3, 3:-3]
            low = core.min(axis=2)
            tint = (low > 135) & (core.max(axis=2) - low > 16)
            if (low >= 245).mean() >= .10 or tint.mean() >= .25:
                ref = river.river_reference.match(patch)
                if ref and ref.score < .80:
                    suspect.append((seat, i))
    return (name, *suspect[0]) if len(suspect) == 1 else None


class TableReader(river.Reader):
    """与牌河共用定位，未变化的分区不重复推理。"""

    def __init__(self, shura=None):
        super().__init__()
        self.shura = shura
        self.extra = None
        self.memo = {}
        self.hud = None
        self.status = "unavailable"
        self.geometry = None
        self.effects = Effects()
        self.rechecking = False

    def recalibrate(self):
        """保留日志已确认的牌，废弃转场前的所有像素、位置和识别缓存。"""
        self.board = self.geometry = self.hud = None
        self.memo.clear()
        self.cache.clear()
        self.effects = Effects()
        self.rechecking = True

    # 缓存仅省去图像分类。即使复用同一结果，后续仍按实际观察帧更新时间和区域确认状态。
    def _cached(self, name, image, func, threshold=1.1):
        old = self.memo.get(name)
        if old is not None:
            change = cv2.absdiff(old[0], image)
            # 一个位上的数字变化占比很小，不能被其他三家相同点数稀释。
            if name == "points":
                if change.max() < 24:
                    return old[1]
            elif change.mean() < threshold:
                return old[1]
        value = func()
        self.memo[name] = image.copy(), value
        return value

    def read(self, frame, board=None):
        self.extra = None
        self.frame_notes = []
        self.status = "unavailable"
        before = self.geometry
        b = self.resolve(frame, board)
        if b is None:
            if before is not None:
                self.recalibrate()
            return None
        if (b, frame.shape) != before:
            self.geometry = b, frame.shape
            self.memo.clear()
            self.cache.clear()
            self.hud = None
            self.effects = Effects()
            self.rechecking |= before is not None
        center = view(frame, b)
        if self.effects.global_change(center):
            self.status = "effect"
            self.recalibrate()
            return None
        if self.rechecking:
            self.status = "rechecking"
            self.rechecking = False
            return None
        previous = self.effects.clean.copy()
        rivers = self.read_rivers(frame, b, self.effects.blocked)
        suspect = _obscured_fifth(frame, b, rivers)
        if suspect:
            name, seat, i = suspect
            rivers[seat][i] = river.Tile("?", 0., rivers[seat][i].sideways)
            # 清除受影响行的分类缓存，下一帧必须重读，不能让遮挡成为干净底图。
            self.cache.pop((seat, i // 6), None)
        for seat, row in rivers.items():
            self.effects.confirm_river(seat, row, previous.get(seat), river.H // 2)

        if self.hud is None:
            self.hud = panel(frame, b)
        hud = self.hud
        mode = self.shura
        if mode is None and hud is not None:
            x, y, sx, sy = hud
            title = frame[y + round(39 * sy) : y + round(74 * sy), x : x + round(212 * sx)]
            if title.size:
                mode = self._cached(
                    "mode", cv2.resize(title, (72, 14)), lambda: _shura(frame, hud), 5
                )
        strip = indicator_strip(frame, b, hud) if hud else None
        dora = (
            self._cached("dora", strip, lambda: indicators(strip), 0.75)
            if strip is not None and not self.effects.blocked("dora_indicators", strip)
            else None
        )
        groups = {}
        for seat in SEATS[:3]:
            region = rect(frame, b, seat)
            if self.effects.blocked("melds." + seat, region):
                groups[seat] = {"complete": False, "groups": []}
                continue
            stamp = cv2.resize(region, (212, 26), interpolation=cv2.INTER_AREA)
            groups[seat] = self._cached(
                seat,
                stamp,
                lambda region=region, seat=seat: read_melds(frame, b, seat, region, self.frame_notes),
                0.48,
            )
        scores = None
        marked = None
        status = retirement()
        if mode is True:
            crops = list(score_inputs(frame, b))
            stamp = cv2.resize(np.vstack(crops), (64, 60), interpolation=cv2.INTER_AREA)
            if any(crosses_digits(crop) for crop in crops):
                self.effects.hidden.add("scores")
            else:
                scores = self._cached("points", stamp, lambda: read_scores(crops))
            found = None if self.effects.hidden.intersection(SEATS) else markers(center)
            marked = len(found) if found is not None else None
            if marked:
                status = retirement(marked, source="markers")
            elif (
                marked == 0
                and all(len(row) <= 1 for row in rivers.values())
                and all(g["complete"] and not g["groups"] for g in groups.values())
                and (dora or all(not row for row in rivers.values()))
            ):
                status = retirement(0, source="opening")
        self.extra = {
            "obscured": sorted(self.effects.hidden),
            "melds": groups,
            "dora_indicators": dora,
            "dora": [dora_for(code) for code in dora] if dora else None,
            "scores": scores,
            "shura": mode,
            "win_markers": marked,
            "retirement": status,
        }
        self.status = "visible"
        if suspect:
            self.extra["obscured_fifth"] = suspect
        return rivers
