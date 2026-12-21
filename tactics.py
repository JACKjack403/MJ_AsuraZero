"""新档位的单局状态。识别和搜索只在需要作决定时运行。"""

from time import perf_counter

import strategy
import tiles
from buttons import buttons
from discard_priority import reader
from faces import crops
from handlayout import layout
from window import Halt


def _read(frame, xs):
    return tuple(reader().read(crops(frame, xs)))


class Tactics:
    def __init__(self, level):
        self.level = level
        self.new_round()
        self.reset_turn()

    def new_round(self):
        self.river = []
        self.shown = []
        self.custom_swap = {}
        self.pending_pon = {}
        self.last_prompt = -10
        self.after_pon = 0
        self.kan = None

    def reset_turn(self):
        self.hand = ()
        self.xs = ()
        self.decision = None
        self.last_read = -10
        self.declined = False

    def swap(self, frame, recommended):
        if self.level != strategy.EXPERT:
            return recommended
        xs = layout(frame, packed=(13, 14)) or layout(frame)
        if len(xs) not in (13, 14) or any(min(abs(x - r) for x in xs) > 4 for r in recommended):
            return recommended
        hand = _read(frame, xs)
        picks = strategy.exchange(hand)
        if not picks:
            return recommended
        self.custom_swap = {xs[i]: hand[i] for i in picks}
        return list(self.custom_swap)

    def pending(self, frame, xs):
        labels = _read(frame, xs)
        return [x for x, label in zip(xs, labels) if self.custom_swap.get(x) == label]

    def response(self, s, frame, t, status):
        if self.level != strategy.EXPERT or status[2] is not False or t - self.last_prompt < 0.4:
            return
        # 先用跳过按钮定位提示，只有碰牌提示才读取手牌。
        opts = buttons(frame, include_pon=True)
        if "skip" not in opts:
            return
        if self.pending_pon:
            if t - self.last_prompt < 1.2:
                return
            self.pending_pon = {}
        if s.turn is not None:
            s.finish_turn()
        self.last_prompt = t
        if "win" in opts:
            s.act(*opts["win"])
            s.log("win")
            return
        if "pon" in opts and not s.riichi_active:
            xs = layout(frame, packed=(13, 10, 7, 4))
            if xs:
                possible = strategy.pon_options(_read(frame, xs), self.river, self.shown)
                if possible:
                    self.pending_pon = possible
                    s.act(*opts["pon"])
                    s.log("pon", list(possible.values()))
                    return
        # 左键只点已识别的跳过，避免右键在提示消失后摸切。
        s.w.click(*opts["skip"])
        s.log("skip")

    def layout(self, frame):
        if self.pending_pon:
            size = len(next(iter(self.pending_pon)))
            xs = layout(frame, packed=(size,)) or layout(frame)
            if len(xs) == size:
                hand = _read(frame, xs)
                meld = self.pending_pon.get(tuple(sorted(hand)))
                if not meld:
                    return []
                self.shown.extend(meld)
                self.after_pon = size
                self.pending_pon = {}
                self.reset_turn()
                return xs
            if xs:
                self.pending_pon = {}
            return xs
        if self.after_pon:
            return layout(frame, packed=(self.after_pon,)) or layout(frame)
        return layout(frame)

    def commit_kan(self):
        if self.kan:
            self.shown.extend([self.kan] * 4)
            self.kan = None

    def matches(self, xs):
        return len(self.xs) == len(xs) and all(abs(x - y) <= 3 for x, y in zip(self.xs, xs))

    def prepare(self, s, frame, t, xs, opts):
        """返回 True 表示等待下一帧，不执行本帧剩余动作。"""
        if "win" in opts:
            return False
        if s.riichi_active and "kan" not in opts:
            # 修罗宣言牌放铳后可能没有足够点数立直。正常立直会自动摸切。
            if t - s.turn < 1.2:
                return True
            s.riichi_active = False
            s.log("riichi_recheck", "仍需手动出牌")
        if t - s.turn < 0.12:
            return True
        if not self.matches(xs):
            if t - self.last_read < 0.12:
                return True
            self.last_read = t
            hand = _read(frame, xs)
            if not strategy.valid(hand):
                if t - s.turn < 1.5:
                    return True
                if hand.count("?") > 2 or "?" not in hand:
                    raise Halt("无法确认手牌，已停止以免误打")
                s.log("partial_read", hand)
            self.hand, self.xs = hand, tuple(xs)
            self.decision = None
        if self.declined:
            opts.pop("kan", None)
            opts.pop("riichi", None)
            return False
        if "kan" in opts:
            self.kan = strategy.concealed_kan(self.hand, self.river, self.shown)
            if not self.kan:
                opts.pop("kan")
                if "riichi" not in opts:
                    return self._pass(s, opts)
        if "riichi" in opts and "kan" not in opts:
            d = self._decision()
            if (
                not d
                or d.shanten != 0
                or not d.copies
                or (self.level == strategy.EXPERT and d.furiten)
            ):
                opts.pop("riichi")
                return self._pass(s, opts)
        return False

    def _pass(self, s, opts):
        self.declined = True
        if "skip" in opts:
            s.act(*opts["skip"])
            s.last_special = perf_counter()
            self.reset_turn()
            self.declined = True
            return True
        return False

    def _decision(self):
        if self.decision is None:
            self.decision = strategy.decide(
                self.hand, self.level, self.river, self.shown, sent=self.custom_swap.values()
            )
        return self.decision

    def choose(self, s, xs, bright=None):
        if not self.matches(xs):
            raise Halt("手牌位置发生变化")
        allowed = [i for i, x in enumerate(xs) if bright is None or x in bright]
        if not allowed:
            raise Halt("没有可选的出牌位置")
        d = self._decision()
        if d and d.index not in allowed:
            d = strategy.decide(
                self.hand,
                self.level,
                self.river,
                self.shown,
                allowed,
                sent=self.custom_swap.values(),
            )
        if d:
            s.log(
                "decision",
                (
                    self.level,
                    self.hand[d.index],
                    d.shanten,
                    d.copies,
                    d.furiten,
                    round(d.future, 2),
                ),
            )
            return xs[d.index]
        known = [i for i in allowed if self.hand[i] != "?"]
        if not known:
            raise Halt("无法确认可打的牌")
        return xs[tiles.choose_discard(list(self.hand), known)]

    def record(self, xs, pick):
        self.river.append(self.hand[xs.index(pick)])
