"""新档位的单局状态。识别和搜索只在需要作决定时运行。"""

from dataclasses import replace
from time import perf_counter

import calls_ai
import strategy
import tiles
from buttons import buttons
from discard_priority import _merge_reads, reader
from faces import crops
from handlayout import layout
from window import Halt


def _read(frame, xs):
    return tuple(reader().read(crops(frame, xs)))


class Tactics:
    def __init__(self, level):
        self.level = level
        self.feed = None
        self.new_round()
        self.reset_turn()

    def new_round(self):
        self.river = []
        self.shown = []
        self.melds = []
        self.custom_swap = {}
        self.pending_pon = {}
        self.position = None
        self.pons = set()
        self.opened = False
        self.blocked = ()
        self.prompt_since = None
        self.pending_call = None
        self.claimed = None
        self.pending_claim = None
        self.last_prompt = -10
        self.after_pon = 0
        self.kan = None

    def refresh(self, s, t):
        if self.feed is None:
            return
        current = self.feed.read(s.index, t - s.zero)
        if current and self.claimed:
            # 牌河末张要连续四帧变短才从日志删除，自家实际鸣牌已由余牌核实。
            # 这段时间内移除那一张，避免副露和牌河重复扣减。
            seat, old, move = self.claimed
            row = next((r.river for r in current.rivals if r.seat == seat), ())
            if row == old and t - s.zero - move[2] < 2.5:
                current = replace(current, last=move).without_last()
            else:
                self.claimed = None
        if self.position != current:
            self.position = current
            if s.clicked is None and not s.declared:
                self.decision = None

    def reset_turn(self):
        self.hand = ()
        self.partial = ()
        self.partial_xs = ()
        self.xs = ()
        self.decision = None
        self.last_read = -10
        self.declined = False
        self.riichi_offer = None

    def end_call_turn(self):
        # 食替限制仅适用于鸣牌后的第一次出牌，与是否成功读取余牌无关。
        self.after_pon = 0
        self.blocked = ()

    def swap(self, frame, recommended):
        if self.level not in strategy.CALL_LEVELS:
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
        if self.level not in strategy.CALL_LEVELS or status[2] is not False or t - self.last_prompt < 0.4:
            return
        # 跳过按钮定位提示，优先和牌。等后台确认最新单张舍牌，不阻塞截图循环。
        opts = buttons(frame, include_pon=True)
        if "skip" not in opts:
            self.prompt_since = None
            s.read_clock(frame, t, None)
            return
        if self.pending_pon or self.pending_call:
            if t - self.last_prompt < 1.2:
                return
            self.pending_pon = {}
            self.pending_call = None
        if s.turn is not None:
            s.finish_turn(frame)
        if "win" in opts:
            self.last_prompt = t
            self.prompt_since = None
            s.win(opts["win"])
            return
        s.read_clock(frame, t, "call")
        if "uncertain" in opts or set(opts) == {"skip"}:
            return
        if self.prompt_since is None:
            self.prompt_since = t
        if not s.riichi_active and {"chi", "pon", "kan"}.intersection(opts):
            p = self.position
            fresh = p and p.last and self.prompt_since - s.zero - 0.48 <= p.last[2] <= t - s.zero
            if (self.feed is not None and not fresh and s.urgent is not True
                    and t - self.prompt_since < 0.85):
                return
            xs = layout(frame, packed=(13, 10, 7, 4))
            if xs and fresh:
                plan = calls_ai.response(_read(frame, xs), opts, p, self.river, self.shown)
                if plan:
                    self.pending_call = plan
                    row = next((r.river for r in p.rivals if r.seat == p.last[0]), ())
                    self.pending_claim = p.last[0], row, p.last
                    self.last_prompt = t
                    self.prompt_since = None
                    s.act(*opts[plan.kind])
                    s.log("call", (plan.kind, p.last[:2], plan.meld))
                    return
            elif xs and self.feed is None and "pon" in opts:
                # 独立调用且没有安装观察器时保留原有的确定役牌判断。
                possible = strategy.pon_options(_read(frame, xs), self.river, self.shown)
                if possible:
                    self.pending_pon = possible
                    self.last_prompt = t
                    self.prompt_since = None
                    s.act(*opts["pon"])
                    s.log("pon", list(possible.values()))
                    return
        # 左键只点已识别的跳过，避免右键在提示消失后摸切。
        self.last_prompt = t
        self.prompt_since = None
        if s.skip(opts["skip"]):
            s.log("skip")
        else:
            self.last_prompt = -10

    def layout(self, frame):
        if self.pending_call:
            call = self.pending_call
            replacement = call.kind == "kan"
            size = len(call.rest) + int(replacement)
            xs = layout(frame) if replacement else layout(frame, packed=(size,)) or layout(frame)
            if len(xs) != size:
                if len(xs) == size + 3:
                    # 鸣牌未成立，已正常摸入下一张。
                    self.pending_call = None
                    return xs
                return []
            hand = _read(frame, xs)
            if sorted(hand[: len(call.rest)]) != sorted(call.rest):
                return []
            self.opened = True
            self.claimed = self.pending_claim
            self.pending_claim = None
            self.shown.extend(call.meld)
            self.melds.append((call.kind, call.meld))
            if call.kind == "pon":
                self.pons.add(tiles._IDS[call.meld[0]])
            self.blocked = call.forbidden
            self.after_pon = 0 if replacement else size
            self.pending_call = None
            self.reset_turn()
            return xs
        if self.pending_pon:
            size = len(next(iter(self.pending_pon)))
            xs = layout(frame, packed=(size,)) or layout(frame)
            if len(xs) == size:
                hand = _read(frame, xs)
                meld = self.pending_pon.get(tuple(sorted(hand)))
                if not meld:
                    return []
                self.shown.extend(meld)
                self.melds.append(("pon", meld))
                self.pons.add(tiles._IDS[meld[0]])
                self.opened = True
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

    def commit_kan(self, frame, xs):
        if not self.kan or len(xs) != len(self.kan.rest) + 1:
            return False
        # 加杠补牌后手牌数不变，须核对余牌，不能仅凭长度入账。
        if self.kan.kind == "kakan":
            hand = _read(frame, xs)
            tile = tiles._IDS[self.kan.meld[0]]
            if (
                not strategy.valid(hand)
                or any(tiles._IDS[x] == tile for x in hand)
                or sorted(hand[:-1]) != sorted(self.kan.rest)
            ):
                return False
            self.pons.discard(tile)
            for i, (kind, group) in enumerate(self.melds):
                if kind == "pon" and tiles._IDS[group[0]] == tile:
                    self.melds[i] = ("kakan", group + self.kan.meld)
                    break
        else:
            self.melds.append((self.kan.kind, self.kan.meld))
        self.shown.extend(self.kan.meld)
        self.kan = None
        return True

    def matches(self, xs):
        return len(self.xs) == len(xs) and all(abs(x - y) <= 3 for x, y in zip(self.xs, xs))

    def prepare(self, s, frame, t, xs, opts):
        """返回 True 表示等待下一帧，不执行本帧剩余动作。"""
        if "win" in opts:
            return False
        if s.riichi_active and "kan" not in opts:
            # 修罗宣言牌放铳后可能没有足够点数立直。正常立直会自动摸切。
            if t - s.turn < 0.9:
                return True
            s.riichi_active = False
            s.log("riichi_recheck", "仍需手动出牌")
        if t - s.turn < 0.12 and s.urgent is not True:
            return True
        if not self.matches(xs):
            if t - self.last_read < 0.12:
                return True
            self.last_read = t
            hand = _read(frame, xs)
            if self.partial and len(xs) == len(self.partial_xs) and all(
                abs(x - y) <= 3 for x, y in zip(xs, self.partial_xs)
            ):
                hand = _merge_reads(self.partial, hand)
            if not strategy.valid(hand):
                self.partial, self.partial_xs = hand, tuple(xs)
                if t - s.turn < (0.24 if s.urgent is True else 0.65):
                    return True
                if hand.count("?") > 2 or "?" not in hand or max(tiles._parse(hand)[1]) > 4:
                    raise Halt("无法确认手牌，已停止以免误打")
                s.log("partial_read", hand)
            self.partial = self.partial_xs = ()
            self.hand, self.xs = hand, tuple(xs)
            self.decision = None
        if self.level == strategy.SOUL:
            offer = "riichi" in opts and not self.declined
            if offer != self.riichi_offer:
                self.riichi_offer = offer
                self.decision = None
        if self.declined:
            opts.pop("kan", None)
            opts.pop("riichi", None)
            return False
        if "kan" in opts:
            self.kan = calls_ai.own_kan(
                self.hand,
                self.river,
                self.shown,
                self.pons,
                self.position,
                self.level in strategy.CALL_LEVELS,
            )
            if not self.kan:
                opts.pop("kan")
                if "riichi" not in opts:
                    return self._pass(s, opts)
        if "riichi" in opts and "kan" not in opts:
            d = self._decision(deep=s.urgent is not True and t - s.turn < 0.85)
            if (
                not d
                or d.shanten != 0
                or not d.copies
                or (self.level in strategy.CALL_LEVELS and d.furiten)
                or self._stay_silent(d)
            ):
                if d and d.plan:
                    s.log("soul_riichi", d.plan.summary())
                opts.pop("riichi")
                return self._pass(s, opts)
        return False

    def _stay_silent(self, d):
        if self.level == strategy.SOUL and d.plan:
            return not d.plan.declare
        p = self.position
        if not p:
            return False
        if p.scores and p.scores[-1] < 1000:
            return True
        if self.level not in strategy.CALL_LEVELS:
            return False
        if p.threat >= 0.95 and d.danger > 0.7 and d.copies < 4:
            return True
        # 有确定役且领先时，特别是只剩一家时，保留改变听口或撤退的余地。
        rest = self.hand[: d.index] + self.hand[d.index + 1 :]
        return (
            calls_ai.yaku(tiles._parse(rest)[1], self.shown, p.honors, d.outs)
            and p.lead > 4500
            and (p.opponents == 1 or p.threat >= 0.77)
        )

    def _pass(self, s, opts):
        self.declined = True
        if "skip" in opts:
            if not s.skip(opts["skip"]):
                self.declined = False
                return True
            s.last_special = perf_counter()
            self.reset_turn()
            self.declined = True
            return True
        return False

    def _decision(self, *, deep=True):
        if self.decision is None:
            allowed = self._allowed(range(len(self.hand)))
            self.decision = strategy.decide(
                self.hand,
                self.level,
                self.river,
                self.shown,
                allowed,
                sent=self.custom_swap.values(),
                melds=tuple(self.melds),
                riichi=self.riichi_offer,
                position=self.position,
                deep=deep,
            )
        return self.decision

    def _allowed(self, indices):
        if not self.opened:
            return indices
        honors = self.position.honors if self.position else strategy.VALUE_HONORS
        return calls_ai.candidates(self.hand, self.shown, honors, self.blocked, indices)

    def choose(self, s, xs, bright=None):
        if not self.matches(xs):
            raise Halt("手牌位置发生变化")
        allowed = [i for i, x in enumerate(xs) if bright is None or x in bright]
        if bright is not None:
            allowed = self._allowed(allowed)
        else:
            allowed = [i for i in allowed if tiles._IDS.get(self.hand[i]) not in self.blocked]
        if not allowed:
            raise Halt("没有可选的出牌位置")
        deep = s.urgent is not True and perf_counter() - s.first < 1.0
        d = self._decision(deep=deep)
        if d and (d.index not in allowed or (
            bright is not None and d.plan and not d.plan.declare
        )):
            d = strategy.decide(
                self.hand,
                self.level,
                self.river,
                self.shown,
                allowed,
                sent=self.custom_swap.values(),
                melds=tuple(self.melds),
                riichi=True if bright is not None else self.riichi_offer,
                locked=bright is not None,
                position=self.position,
                deep=deep,
            )
        if d:
            if d.plan:
                s.log("soul_defense", d.plan.summary())
            s.log(
                "decision",
                (
                    self.level,
                    self.hand[d.index],
                    d.shanten,
                    d.copies,
                    d.furiten,
                    round(d.future, 2),
                    round(d.danger, 2),
                    d.fold,
                    self.position.opponents if self.position else None,
                ),
            )
            if d.forecast is not None:
                s.log("soul", d.forecast.summary())
            return xs[d.index]
        known = [i for i in allowed if self.hand[i] != "?"]
        if not known:
            raise Halt("无法确认可打的牌")
        dora = self.position.dora if self.position else ()
        ordinary = [
            i for i in known if self.hand[i][0] != "0" and tiles._IDS[self.hand[i]] not in dora
        ]
        return xs[tiles.choose_discard(list(self.hand), ordinary or known)]

    def record(self, tile):
        self.river.append(tile)
