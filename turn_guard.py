"""对照本巡计划核验移动后的牌面和出牌后的余牌。"""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

import vision
import tiles
from buttons import buttons
from discard_priority import reader
from faces import crops
from handlayout import bright_tiles, hover_center, layout, tile_height


def reread_blocked(frame, xs, labels, forbidden):
    """只重读吃碰后被食替规则压暗的未知牌，不能凭计划补牌。"""
    if not forbidden or "?" not in labels or len(xs) != len(labels):
        return labels
    result = list(labels)
    for i, (x, label) in enumerate(zip(xs, labels)):
        if label != "?":
            continue
        piece, = crops(frame, [x])
        white = np.percentile(piece[5:-5, 3:-3].min(axis=2), 80)
        if 95 <= white <= 165:
            name, = reader().read([cv2.convertScaleAbs(piece, alpha=220/white)])
            if tiles._IDS.get(name) in forbidden:
                result[i] = name
    return tuple(result)


def readable(hand, size, *, unknown=0):
    """赤五和普通五共用四张上限。缺少一整列时不能用 zip 截断比较。"""
    return (len(hand) == size and size > 0 and hand.count("?") <= unknown
            and all(t == "?" or t in tiles._IDS for t in hand)
            and max(tiles._parse(hand)[1]) <= 4)


def hover_lifts(frame, x):
    """优先使用可靠顶边。称号可能遮掉顶边，桌布亮度不能作为悬停条件。"""
    band = frame[433:474, x-16:x+17].min(axis=2).astype(np.int16)
    delta = band[2:] - band[:-2]
    valid = ((delta > 24).mean(axis=1) > .7) & (band[2:].mean(axis=1) > 135)
    top = valid & (np.abs(np.arange(len(valid)) + 435 - 444) <= 2)
    if top.any() and band[13:21].mean(axis=1).min() > 140:
        lift = 32 - int(np.argmax(np.where(top, delta.mean(axis=1), 0)))
        if lift == 23:
            return (23, 22, 24)
    # 正常牌面不会在 y=513 附近整行结束。用同列上下的落差抵消背景颜色，
    # 同时要求上方确有白面，防止把牌内笔画、称号边框或桌布反光当成牌底。
    if np.count_nonzero(band[19:24] > 165) >= 115:
        bottom = frame[508:520, x-15:x+16].min(axis=2).astype(np.int16)
        for offset in (0, -1, 1, -2, 2):
            y = 5 + offset
            above = np.median(bottom[y-3:y], axis=0)
            below = np.median(bottom[y+1:y+5], axis=0)
            if np.count_nonzero((above > 165) & (above - below > 30)) >= 25:
                lift = 23 - offset
                return tuple(dict.fromkeys((lift, 23, lift-1, lift+1)))
        if hover_center(frame, x) is not None and np.median(frame[510:513, x-15:x+16].min(2)) > 165:
            return (23, 22, 24)
    if tile_height(frame, x) == 23:
        return (23, 22, 24)
    if not valid.any():
        return ()
    lift = 32 - int(np.argmax(np.where(valid, delta.mean(axis=1), 0)))
    if 16 <= lift <= 18 and np.median(band[19:24]) > 180:
        # 亮桌布和牌底几乎等亮时仍可用白面边界提出候选，最终需要完整牌面复核。
        return (23, 22, 24, lift)
    return (lift,) if 5 <= lift <= 32 else ()


def _aligned(frame, x, lift):
    if not lift:
        return frame
    aligned = frame.copy()
    aligned[449:461, x-22:x+23] = 0
    aligned[461:540, x-22:x+23] = frame[461-lift:540-lift, x-22:x+23]
    return aligned


def align_hover(frame, x):
    lifts = hover_lifts(frame, x)
    return _aligned(frame, x, lifts[0]) if lifts else frame


@dataclass(frozen=True)
class Discard:
    xs: tuple
    hand: tuple
    pick: int
    riichi: bool = False
    forbidden: tuple = ()

    @property
    def tile(self):
        return self.hand[self.xs.index(self.pick)]

    def matches(self, frame, *, strict=False):
        return self.mismatch(frame, strict=strict) is None

    # 先排除回合变化、按钮抢占和未知目标，再尝试各个悬停高度。几何对齐只能处理抬牌，不能消除牌名冲突。
    def mismatch(self, frame, detail=None, *, strict=False):
        if (not readable(self.hand, len(self.xs), unknown=2) or self.tile == "?"
                or not vision.own(frame) or vision.exchange(frame)):
            return "目标未知或回合变化"
        selecting = vision.choosing_discard(frame)
        if self.riichi and (not selecting or vision.action_ok(frame)):
            return "立直选牌界面已变化"
        if not self.riichi and selecting:
            return "已进入立直选牌界面"
        opts = buttons(frame, include_pon=True)
        if opts:
            return f"操作按钮待处理 {list(opts)}"
        lifts = hover_lifts(frame, self.pick) or (0,)
        if detail is not None:
            detail["lifts"] = lifts
        first_error = None
        for lift in lifts:
            error, retry = self._check_height(frame, lift, detail, strict)
            if not retry:
                return error
            first_error = first_error or error
        if detail is not None:
            # 只有在目标列看到了悬停，才把布局完全消失归入该位置的复核失败。
            detail["target_unread"] = ("?" in detail["reads"].values()
                                       or (lifts[0] != 0 and not detail.get("layout_seen")))
        return first_error

    def _check_height(self, frame, lift, detail, strict):
        a = _aligned(frame, self.pick, lift)
        xs = layout(a) or layout(a, packed=(len(self.xs),))
        if not xs and 21 <= lift <= 25:
            center = hover_center(frame, self.pick)
            if center is not None:
                xs = layout(a, hover=center) or layout(a, packed=(len(self.xs),), hover=center)
                if detail is not None:
                    detail["side_center"] = center
        if detail is not None:
            detail.setdefault("reads", {})[lift] = f"布局 {len(xs)} 张"
            if xs:
                detail["layout_seen"] = True
        if len(xs) != len(self.xs) or any(abs(x-y) > 3 for x, y in zip(xs, self.xs)):
            return f"手牌布局不符 {len(self.xs)} → {len(xs)}，目标 x={self.pick}", True
        hover = self.pick if 21 <= lift <= 25 else None
        if self.riichi and self.pick not in bright_tiles(a, list(self.xs), hover=hover):
            return "立直候选未亮起", False
        fresh = reader().read(crops(a, xs))
        if len(fresh) != len(xs):
            return "手牌张数与牌位不符", False
        if self.forbidden:
            if tiles._IDS.get(self.tile) in self.forbidden:
                return "目标为食替禁打牌", False
            fresh = reread_blocked(a, xs, fresh, self.forbidden)
        current = fresh[self.xs.index(self.pick)]
        if detail is not None:
            detail["reads"][lift] = current
        if any(old != "?" and new != "?" and old != new
               for x, old, new in zip(self.xs, self.hand, fresh) if x != self.pick):
            return "手牌发生变化", False
        if current != self.tile:
            # 只对读不清的牌尝试邻近高度，明确读到不同牌时禁止继续搜索。
            return f"目标 x={self.pick} 计划 {self.tile}，复读 {current}，悬停校正 {a is not frame}", current == "?"
        # 立直选牌界面会主动压暗整手，仅在目标亮起且其余已读牌均无冲突时例外。
        allowance = len(xs)-1 if self.riichi and vision.choosing_discard(frame) else 2
        if not readable(fresh, len(xs), unknown=0 if strict else allowance):
            return "整手复核未通过", False
        combined = self.hand
        if "?" in self.hand:
            combined = tuple(new if old == "?" else old for old, new in zip(self.hand, fresh))
            if not readable(combined, len(xs), unknown=2):
                return "两次读数合并后牌数冲突", False
        if not self.riichi and tiles.closed_win(combined) and vision.switches(frame)[1] is True:
            return "复核发现门清自摸，等待自动和牌", False
        if strict and tuple(fresh) != self.hand:
            return "重试时未能逐张确认同一手牌", False
        if detail is not None and not self.riichi and "?" not in fresh and tuple(fresh) == self.hand:
            # 仅保存打出位置之前的实测牌面。目标、右侧重排区和独立摸牌都不复用。
            prefix = xs[:self.xs.index(self.pick)]
            detail["before"] = tuple((x, name, piece.copy()) for x, name, piece in
                                     zip(prefix, fresh, crops(a, prefix)))
        return None, False

    def confirmed(self, frame, *, remember=None):
        if (frame is None or vision.own(frame) or vision.exchange(frame)
                or vision.choosing_discard(frame) or buttons(frame, include_pon=True)):
            return False
        return self.remaining_matches(frame, remember=remember)

    # 按下后核对实际余牌。移除一张牌后其右侧位置会重排，不能继续把旧下标视为同一张牌。
    def remaining_matches(self, frame, *, remember=None):
        """余牌相符可延后提醒。记账还需通过 confirmed 的回合灯检查。"""
        xs = layout(frame, packed=(len(self.hand) - 1,))
        if not xs:
            return False
        labels = reader().read(crops(frame, xs))
        if not readable(labels, len(self.hand)-1) or not self.rest_matches(labels):
            return False
        if remember and "?" not in self.hand:
            remember(frame, xs, labels)
        return True

    def rest_matches(self, labels):
        remaining = Counter(labels)
        expected = Counter(self.hand)
        expected[self.tile] -= 1
        # 允许其他未知牌，不允许目标牌数量不符或剩余位置有冲突。
        unknown = expected.pop("?", 0)
        return (
            remaining[self.tile] == expected[self.tile]
            and "?" not in remaining
            and not (expected - remaining)
            and sum((remaining - expected).values()) == unknown
        )
