"""标准化牌河中的牌底、牌缝和占位检测。这里不推断牌名。"""

import cv2
import numpy as np

import river_reference
import vision_native

W, H = 24, 32


def detail(image):
    """只看小尺度笔画，渐变、阴影和缓慢变化的底纹不算牌面。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1.2))


# 从当前画面的桌布估计底色范围，后续占位判断才能区分浅色桌布、牌底和真实牌缝。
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
        if (len(peaks) != 2 or peaks[1] - peaks[0] < 24
                or int(gray.min()) + 5 < peaks[0] or int(gray.max()) > peaks[1] + 5):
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


def _surface(row, lo, cloth):
    # 摸切牌会变灰，放铳牌会染红。浅蓝云纹虽亮，饱和度通常高于白牌。
    blue, green, red = cv2.split(row)
    if vision_native.ENABLED and row.dtype == np.uint8:
        spread = cv2.max(blue, cv2.max(green, red)) - lo
        base = ((lo > 134) & (spread < 14)) | ((lo > 170) & (spread < 40) & (blue < 247))
    else:
        base = ((lo > 134) & ((row.max(axis=2) - lo) < 14)) | (
            (lo > 170) & ((row.max(axis=2) - lo) < 40) & (blue < 247)
        )
    base |= (red > 205) & (green > 135) & (blue > 135) & (red.astype(np.int16) - green > 32) & (blue < 205)
    tint = (blue > 210) & (green > 170) & (red > 95) & (blue > green) & (green > red)
    if cloth is not None and min(cloth[1]) < 252:
        foreground = cv2.inRange(row, *cloth) == 0
        base &= foreground
        tint &= foreground
    if not tint.any():
        return base
    # 连续的蓝色高亮要同时跨过牌的上下两边，并且附近有笔画。
    # 只沿一个角伸入的闪电和整片无笔画的浅色桌布均不能改变行宽。
    mask = base | tint

    def band(values):
        return cv2.blur(values.astype(np.float32), (9, 1)).mean(axis=0)

    ink = band(detail(row)[4:28] > 9)
    # 万字等密集笔画会把蓝底分成两条窄带，仍要求牌顶和牌底都有支撑。
    coverage = band(tint)
    supported = ((band(mask[3:10]) > .16) & (band(mask[22:29]) > .16) & (ink > .19)
                 & ((coverage > .4) | ((ink > .45) & (coverage > .32))))
    # 真正的同牌提示会覆盖整张牌，不能只在牌缝外多出几列。
    columns = np.flatnonzero(base[5:26].mean(axis=0) > .36)
    if len(columns):
        end = columns[-1] + 1
        if supported[end:].sum() < W // 2:
            supported[end:] = False
    return base | (tint & supported)


def _layout(row, seat, cloth=None):
    # 旋转并矫正后的每行六张。横置牌占 32 格，后续牌须整行偏移 8 格。
    lo = vision_native.min_channel(row)
    mask = _surface(row, lo, cloth)

    def covered(cell):
        return (cell[5:27].mean() >= .15 and min(cell[5:13].mean(), cell[19:27].mean()) >= .08
                and cell[5:27, 7:21].mean() >= .09)

    # 牌河从首格连续增长。跳过空位去寻找最远亮点，会把立绘、桌纹算进来。
    for x in range(0, 6 * W, W):
        cell = mask[:, x:x+W]
        if not covered(cell):
            # 高亮覆盖牌心时，仅在下一格已有完整牌底、本格有真实字形时
            # 补查本格的染色像素。不能跨过空格或凭光效在行尾增牌。
            if x < 5 * W and mask[5:27, x+W:x+2*W].mean() > .35:
                patch = row[:, x:x+W]
                b, g, r = cv2.split(patch)
                tint = (b > 210) & (g > 170) & (r > 95) & (b > g) & (g > r)
                if tint.mean() > .20 and covered(cell | tint) and (detail(patch) > 9).mean() > .30:
                    ref = river_reference.match(patch)
                    if ref and ref.name != "5z" and ref.score >= .80 and ref.margin >= .08:
                        cell |= tint
                        continue
            mask[:, x+8:] = False
            break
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
    if seat == "left":
        # 上家牌的侧面随牌背皮肤、光圈而变宽。横置必须同时看到上下缩短，
        # 不能仅凭总宽度；某些牌背甚至比横置多出的 8 像素还厚。
        def inset(j):
            band = lo[:, j * W + 4:j * W + 24].mean(axis=1)
            middle = band[6:25].mean()
            return min(middle - max(band[:6].min(), band[25:].min()),
                       middle - (band[:4].mean() + band[28:].mean()) / 2)
        index = max(range(count), key=inset)
        if inset(index) > 42:
            return max(index + 1, round((end - extra - 8) / W)), index
        if count > 1:
            # 厚侧面和发光圈叠在一起时，可能在行尾多出一格。只有近端为
            # 平整亮条、远端既无连续牌底也无笔画时，才排除这一格。
            x = (count - 1) * W
            near = lo[4:27, x:x+6]
            far = lo[4:27, x+10:x+22]
            if (near.std() < 12 and near.mean() - far.mean() > 32
                    and mask[4:27, x+10:x+22].mean() < .18
                    and (detail(row)[4:27, x+7:x+22] > 20).mean() < .025):
                count -= 1
        return count, None
    if end - extra - count * W < 4:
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


def align_row(row, seat, count):
    """低分辨率取整会让边缘截断一到三像素。以整行的牌缝为准作小幅平移。"""
    if seat not in ("left", "right") or not count:
        return row
    light = vision_native.min_channel(row[:, :count * W]).mean(axis=1)
    if light[0] < 150:
        return row
    edges = np.flatnonzero((light[26:30] < light[:3].mean() - 23) & (np.diff(light[25:30]) < -20))
    if not len(edges):
        return row
    shift = 3 if edges[0] < 2 else 2
    return cv2.copyMakeBorder(row[:-shift], shift, 0, 0, 0, cv2.BORDER_REPLICATE)


def top_offset(row, count):
    """对家远端牌缝若落在行内，沿缝向外重取未知牌。"""
    light = vision_native.min_channel(row[:, :count * W]).mean(axis=1)
    seam = light[:4].argmin()
    if seam and light[seam] < light[0] and light[seam] + 30 < light[4:9].max():
        return int(seam + 2)
    return 0


def sideways_face(row, start, seat):
    tile = row[:, start:start + H]
    offset = 4
    # 横牌的短边按真实上下边界居中。直接从第 4 行截取会丢失靠边的笔画。
    line = tile[:, 3:-3].min(axis=2).mean(axis=1)
    lit = np.flatnonzero(line > 125)
    if len(lit) and 20 <= lit[-1] - lit[0] <= 25 and line[0] < 100 and line[-1] < 100:
        offset = min(7, max(1, round((int(lit[0]) + int(lit[-1]) - W + 1) / 2)))
    rotation = cv2.ROTATE_90_COUNTERCLOCKWISE if seat == "self" else cv2.ROTATE_90_CLOCKWISE
    return cv2.rotate(tile[offset:offset + W], rotation)


def _occupied(row, start, width, patch):
    # 牌心需要有笔画。白板没有笔画，另查白底及边缘牌缝，排除纯色空位。
    core = patch[5:-5, 4:-4]
    mean, deviation = cv2.meanStdDev(core)
    if deviation.max() >= 15:
        return cv2.countNonZero((detail(patch)[3:-3, 3:-3] > 9).astype(np.uint8)) >= 12
    if mean.min() < 150 or mean.max() - mean.min() > 24 or deviation.max() > 9:
        return False
    # 只看到前一张的尾部阴影时，不能把后面的纯白桌布当成白板。
    line = patch[5:27].mean(axis=(0, 2))
    if line.min() < mean.min() - 20 and np.abs(np.diff(line)).max() > 12:
        return True
    if start >= 3 and start + width + 3 <= row.shape[1]:
        edges = row[6:26, start - 3:start + width + 3].mean(axis=(0, 2))
        return max(edges[:6].min(), edges[-6:].min()) < mean.min() - 18
    return False


def face_at(row, seat, index, side):
    start = index * W + (8 if side is not None and index > side else 0)
    patch = sideways_face(row, start, seat) if index == side else row[:, start:start + W]
    return start, patch


# 分行定位只回答哪一格有牌、是否横置。牌名交由分类器判断，不能用猜出的牌名倒推格数。
def cells_in(row, seat, cloth):
    count, side = _layout(row, seat, cloth)
    row = align_row(row, seat, count)
    cells = []
    for index in range(count):
        start, patch = face_at(row, seat, index, side)
        if is_cloth(patch, cloth) or not _occupied(row, start, H if index == side else W, patch):
            break
        cells.append((patch, index == side))
    return cells, side
