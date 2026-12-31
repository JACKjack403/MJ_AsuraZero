"""在计分盘坐标系里判断遮挡。只处理采集线程已取得的图像。"""

import cv2
import numpy as np

import vision_native


def _glow(image):
    blue, green, red = cv2.split(image)
    warm = cv2.inRange(red, 166, 255) & cv2.inRange(cv2.subtract(red, blue), 84, 255)
    peak = cv2.max(green, blue)
    low = cv2.min(red, cv2.min(green, blue))
    vivid = cv2.inRange(cv2.subtract(peak, low), 108, 255) & cv2.inRange(peak, 180, 255)
    return warm | vivid


def central_flash(center):
    # view() 中计分盘中心为 (262,112)。只有内圈本来就不应出现大面积强光。
    # 外圈四条立直棒、风位和任意颜色的桌布均不参与此绝对亮度判断。
    core = center[85:139, 222:303]
    light = _glow(core) | cv2.inRange(core, (244, 244, 244), (255, 255, 255))
    solid = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((8, 8), np.uint8))
    return cv2.countNonZero(solid) > core.shape[0] * core.shape[1] * .25


def crosses_digits(crop):
    """四家点数已分别旋正。连续横跨数字的棒体不应当作数字笔画。"""
    bright = cv2.inRange(crop, (195, 195, 195), (255, 255, 255)) | _glow(crop)
    band = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 54), np.uint8))
    return cv2.countNonZero(band[5:-5]) >= 100


class Effects:
    def __init__(self):
        self.last = None
        self.clean = {}
        self.hidden = set()
        self.pending = {}
        self.river_extent = {}
        self.river_candidates = {}
        self.river_images = {}

    def global_change(self, center):
        self.hidden.clear()
        patch = cv2.resize(center[16:242, 74:450], (94, 57), interpolation=cv2.INTER_AREA)
        before, self.last = self.last, patch
        if central_flash(center):
            return True
        if before is None:
            return False
        moving = vision_native.changed(before, patch)
        # 计分盘、棒体及其发光边缘不参与桌布变化统计。
        moving[12:37, 29:65] = False
        if moving.mean() <= .125:
            return False
        zones = (moving[:, :29], moving[:, 65:], moving[:12, 29:65], moving[37:, 29:65])
        return sum(zone.mean() > .12 for zone in zones) >= 3

    # 区域被特效遮住时暂停该区更新，不能把遮挡造成的空白解释成牌河缩短或副露消失。
    def blocked(self, name, image):
        # 以该分区最后一次无遮挡的画面为基准。相同的桌布颜色无需固定白名单。
        h, w = image.shape[:2]
        current = cv2.resize(image, (w//2, h//2), interpolation=cv2.INTER_AREA)
        clean = self.clean.get(name)
        if clean is not None:
            if vision_native.ENABLED:
                changed = vision_native.changed(current, clean).view(np.uint8)
            else:
                diff = cv2.absdiff(current, clean).max(axis=2)
                changed = (diff > 50).astype(np.uint8)
            if name in self.river_extent:
                # 对手收手时可能只有远端空桌布发生变化。只检查已有牌及下一落牌行。
                changed[self.river_extent[name]:] = 0
            if cv2.countNonZero(changed) >= 24:
                # 高饱和桌布在末张被鸣走后重新露出，不应判作新的强光。
                mean, spread = cv2.meanStdDev(clean[-8:])
                if spread.max() < 8:
                    color = tuple(int(round(x)) for x in mean.ravel())
                    cloth = cv2.inRange(current, tuple(x-7 for x in color), tuple(x+7 for x in color))
                    changed[cloth != 0] = 0
                if self._overlay(current, changed, name):
                    last = self.pending.get(name)
                    self.pending[name] = current
                    # 遮挡期间可能新增了多张牌，连续两帧都有清晰笔画方可恢复。
                    if (last is None or cv2.absdiff(last, current).mean() > 1.5
                            or not self._clear_faces(current, changed)):
                        self.hidden.add(name)
                        return True
        # 遮挡刚消退时还需要下一帧确认新基准。保留这次读数，避免每隔一帧
        # 又从首次遮挡开始等待，导致牌河一直无法连续确认。
        if name not in self.river_extent:
            self.pending.pop(name, None)
        self.clean[name] = current
        return False

    # 建立后续差分用的干净画面。牌面变化需要稳定证据，否则光效可能被误存为长期比较基准。
    def confirm_river(self, seat, row, previous, row_height):
        # 动画可能被读成有牌名的横牌。先让观察器读到本帧，但牌面变化需连续
        # 两次一致才替换遮挡检测的基准，否则动画消失后会一直把桌布判成特效。
        if seat in self.hidden:
            self.river_candidates.pop(seat, None)
            self.river_images.pop(seat, None)
            return
        signature = tuple((tile.name, tile.sideways) for tile in row)
        before = self.river_candidates.get(seat)
        current = self.clean[seat]
        if any(tile.name == "?" or tile.confidence < .88 for tile in row):
            self.river_candidates.pop(seat, None)
            self.river_images.pop(seat, None)
        else:
            # 手指可能只伸入下一格，旧牌名完全不变。也要核对牌区像素。
            extent = (len(row) // 6 + 1) * row_height
            last = self.river_images.get(seat)
            self.river_images[seat] = current
            self.river_candidates[seat] = signature
            if previous is None or (before == signature and last is not None and
                    np.count_nonzero(vision_native.changed(last[:extent], current[:extent])) < 90):
                self.river_extent[seat] = extent
                self.pending.pop(seat, None)
                return
        if previous is None:
            self.clean.pop(seat, None)
        else:
            self.clean[seat] = previous

    @staticmethod
    def _clear_faces(current, changed):
        gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        strokes = cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1))
        white = cv2.inRange(current, (175, 175, 175), (255, 255, 255))
        return (cv2.countNonZero(_glow(current) & changed) < 55
                and cv2.countNonZero(white & changed) >= 90
                and cv2.countNonZero(cv2.inRange(strokes, 15, 255) & changed) >= 65)

    @staticmethod
    def _overlay(current, changed, name):
        # 标准牌缩小后约为 12×16。新落下的白牌不能仅因颜色变化被当成闪光。
        colored = _glow(current) & changed
        white = cv2.inRange(current, (244, 244, 244), (255, 255, 255)) & changed
        solid = cv2.morphologyEx(colored, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if cv2.countNonZero(solid) > 55:
            return True
        if cv2.countNonZero(white) >= 24:
            # 饱和白光盖过原来的字时，变化点未必连成一片。
            bright = cv2.inRange(current, (252, 252, 252), (255, 255, 255))
            blank = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((15, 12), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if cv2.countNonZero(blank & changed) >= 24:
                return True
        if cv2.countNonZero(white) > 245 and not name.startswith("melds."):
            return True
        # 大片半透明暗幕没有强光。副露可能一次新增四张，需放宽面积限制。
        limit = 920 if name.startswith("melds.") else 350
        if cv2.countNonZero(changed) <= limit:
            return False
        regions = cv2.connectedComponentsWithStats(changed)[2][1:]
        return any(area > limit for area in regions[:, 4])
