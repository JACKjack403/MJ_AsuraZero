"""新档位的单局状态。识别和搜索只在需要作决定时运行。"""

from time import perf_counter

from decision_core import engine_for
from play_policy import NoCandidate, TurnPolicy
from play_state import CallPrompt, RoundState
import strategy
import tiles
import play_read as view
from buttons import safe_to_skip
from discard_priority import _merge_reads
from turn_guard import readable


class Tactics(RoundState):
    def __init__(self, level, *, engine=None):
        super().__init__(level)
        self.engine = engine if engine is not None else engine_for(level)

    def refresh(self, s, t):
        if self.feed is not None:
            elapsed = t - s.zero
            self.update_position(self.feed.read(s.index, elapsed), elapsed,
                                 locked=s.clicked is not None or bool(s.declared))

    def swap(self, frame, recommended):
        if self.level not in strategy.CALL_LEVELS:
            return recommended
        xs = view.layout(frame, packed=(13, 14)) or view.layout(frame)
        if len(xs) not in (13, 14) or any(min(abs(x - r) for x in xs) > 4 for r in recommended):
            return recommended
        hand = view.hand(frame, xs)
        official = tuple(min(range(len(xs)), key=lambda i: abs(xs[i] - x)) for x in recommended)
        picks = TurnPolicy.capture(self, hand=hand).exchange(official)
        if not picks:
            return recommended
        self.custom_swap = {xs[i]: hand[i] for i in picks}
        return list(self.custom_swap)

    def pending(self, frame, xs):
        labels = view.hand(frame, xs)
        return [x for x, label in zip(xs, labels) if self.custom_swap.get(x) == label]

    def response(self, s, frame, t, status):
        if t - self.last_prompt < 0.4:
            return
        # 能决定的提示不等倒计时，也不等后台下一帧。
        opts = view.buttons(frame, include_pon=True)
        s.report_options(opts, frame)
        if "win" in opts:
            self.last_prompt = t
            self.clear_prompt()
            s.win(opts["win"])
            return
        if self.call_sent_at is not None:
            # 已发出吃碰后，旧按钮可能在动画中残留，不能再碰或跳过。
            return
        if frame is not None and "skip" in opts and s.reserve_skip(frame, opts) is True:
            self.last_prompt = t
            return
        if self.level not in strategy.CALL_LEVELS:
            self.clear_prompt()
            if (safe_to_skip(opts) and {"chi", "pon"}.intersection(opts)
                    and s.skip(opts["skip"])):
                self.last_prompt = t
                s.log("skip", "保持门清")
            return
        if "skip" not in opts:
            self.clear_prompt()
            s.read_clock(frame, t, None)
            return
        signature = frozenset(opts)
        if self.prompt is None or signature != self.prompt.keys:
            self.prompt = CallPrompt(t - s.zero, signature, self.position)
            self.call_reader = view.prompt_reader(self.feed, s.index, t - s.zero)
        if self.pending_pon or self.pending_call:
            if t - self.last_prompt < 1.2:
                return
            self.pending_pon = {}
            self.pending_call = None
        if s.turn is not None:
            s.finish_turn(frame)
        if not safe_to_skip(opts):
            s.read_clock(frame, t, "call")
            return
        if not {"chi", "pon", "kan"}.intersection(opts):
            return
        if s.prompt_available("call"):
            self._respond_call(s, frame, t, opts)

    def _pending(self, s, reason):
        if self.prompt.issue != reason:
            s.log("call_pending", reason)
            self.prompt.issue = reason

    def _respond_call(self, s, frame, t, opts):
        rows = None

        def read_rows():
            nonlocal rows
            verify = None
            if self.prompt.retry:
                previous = self.prompt.retry
                seat = previous.last[0]
                rival = next(r for r in previous.rivals if r.seat == seat)
                verify = (seat, len(rival.river) - 1)
            rows = self.call_reader.read(frame, verify=verify)
            return rows

        elapsed = t - s.zero
        p, confirmed = self.prompt.resolve(self.position, elapsed, read_rows)
        recovered = False
        if not p and self.prompt.keys in ({"chi", "skip"}, {"pon", "skip"}):
            p = self.prompt.recover_call(self.position, elapsed, rows, view.lit_opponent(frame))
            recovered = p is not None
        else:
            self.prompt.retry = None
        fallback = self.feed is None and "pon" in opts
        if not p and not fallback:
            return self._pending(s, "对手最新舍牌尚未确认")
        offer = view.Offer.read(frame, opts)
        if not offer.xs:
            return self._pending(s, "手牌布局未读清")
        hand = offer.labels
        if len(hand) != len(offer.xs) or not strategy.valid(hand):
            return self._pending(s, "手牌未读清")
        if not p:
            # 独立运行无观察器时保留原有役牌碰判断，不能据此推断应跳过。
            possible = strategy.pon_options(hand, self.river, self.shown)
            if not possible:
                return self._pending(s, "对手最新舍牌尚未确认")
            self.pending_pon = possible
            self.last_prompt = t
            self.clear_prompt()

            def verify_pon(current):
                return s.on_table(current) and offer.verify(current, None)

            if s.act(*opts["pon"], verify=verify_pon):
                self.call_sent_at = perf_counter()
                self.call_read = None
                s.log("pon", list(possible.values()))
            else:
                self.pending_pon.clear()
            return
        policy = TurnPolicy.capture(self, hand=hand, position=p)
        valid, plan = policy.response(frozenset(opts))
        if not valid:
            return self._pending(s, "舍牌与可选操作不符")

        def unchanged(current, current_opts):
            return (not recovered or view.lit_opponent(current) == p.last[0]) and offer.matches(
                current, current_opts, p, reader=self.call_reader)

        if not plan:
            if s.skip(opts["skip"], check_offer=unchanged):
                self.last_prompt = t
                self.clear_prompt()
                s.log("skip", "策略不鸣牌")
            return

        def verify(current):
            return (s.on_table(current) and (not recovered or view.lit_opponent(current) == p.last[0])
                    and offer.verify(current, p, confirmed=confirmed, reader=self.call_reader))

        self.pending_call = plan
        if not s.act(*opts[plan.kind], verify=verify):
            self.pending_call = None
            s.log("call_cancelled", "按钮或舍牌复核未通过")
            return
        row = next(r.river for r in p.rivals if r.seat == p.last[0])
        self.pending_claim = p.last[0], row, p.last
        if plan.kind in ("chi", "pon"):
            self.call_sent_at = perf_counter()
            self.call_read = None
        self.last_prompt = t
        self.clear_prompt()
        s.log("call", (plan.kind, p.last[:2], plan.meld))

    def _confirm_rest(self, frame, xs, call):
        # 两帧只互补缺字。不能用计划里的牌替换识别结果，也不能跨鸣牌、跨位置拼接。
        fresh = view.hand(frame, xs)
        labels = fresh
        if self.call_read:
            previous, centers, old = self.call_read
            if previous is call and len(xs) == len(centers) and all(
                    abs(x-y) <= 3 for x, y in zip(xs, centers)):
                labels = _merge_reads(old, fresh)
        accepted = self.accept_call(labels) if self.pending_call else self.accept_pon(labels)
        if not accepted:
            self.call_read = call, tuple(xs), fresh
            return []
        self.call_read = None
        self.hand, self.xs = labels, tuple(xs)
        return xs

    def layout(self, frame, *, restored=None):
        if self.pending_call:
            call = self.pending_call
            replacement = call.kind == "kan"
            size = len(call.rest) + int(replacement)
            xs = restored or (view.layout(frame) if replacement else
                              view.layout(frame, packed=(size,)) or view.layout(frame))
            if len(xs) != size:
                self.call_read = None
                if len(xs) == size + 3:
                    # 鸣牌未成立，已正常摸入下一张。
                    self.pending_call = self.pending_claim = None
                    self.call_sent_at = None
                    return xs
                return []
            if not replacement:
                return self._confirm_rest(frame, xs, call)
            return xs if self.accept_call(view.hand(frame, xs)) else []
        if self.pending_pon:
            size = len(next(iter(self.pending_pon)))
            xs = restored or view.layout(frame, packed=(size,)) or view.layout(frame)
            if len(xs) == size:
                return self._confirm_rest(frame, xs, self.pending_pon)
            self.call_read = None
            if xs:
                self.pending_pon = {}
                self.call_sent_at = None
            return xs
        if restored:
            return restored
        if self.after_pon:
            return view.layout(frame, packed=(self.after_pon,)) or view.layout(frame)
        return view.layout(frame)

    def commit_kan(self, frame, xs):
        hand = view.hand(frame, xs) if self.kan and self.kan.kind == "kakan" else ()
        return self.accept_kan(len(xs), hand)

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
            hand = view.hand(frame, xs)
            if self.partial and len(xs) == len(self.partial_xs) and all(
                abs(x - y) <= 3 for x, y in zip(xs, self.partial_xs)
            ):
                hand = _merge_reads(self.partial, hand)
            if len(hand) != len(xs) or not strategy.valid(hand):
                self.partial, self.partial_xs = hand, tuple(xs)
                if t - s.turn < (0.24 if s.urgent is True else 0.65):
                    return True
                if not readable(hand, len(xs), unknown=2) or "?" not in hand or opts:
                    if not self.read_wait:
                        s.log("hand_unread", (len(xs), hand.count("?")))
                        self.read_wait = True
                    return True
                s.log("partial_read", hand)
            if self.read_wait:
                s.log("hand_recovered", len(xs))
                self.read_wait = False
            self.partial = self.partial_xs = ()
            self.hand, self.xs = hand, tuple(xs)
            self.decision = None
        if self.level == strategy.SOUL:
            offer = "riichi" in opts and not self.declined
            if offer != self.riichi_offer:
                self.riichi_offer = offer
                self.decision = None
        if self.declined:
            if safe_to_skip(opts) and ("kan" in opts or "riichi" in opts):
                return self._pass(s, opts)
            opts.pop("kan", None)
            opts.pop("riichi", None)
            return False
        if "kan" in opts:
            self.kan = TurnPolicy.capture(self).own_kan()
            if not self.kan:
                opts.pop("kan")
                if "riichi" not in opts:
                    return self._pass(s, opts)
        if "riichi" in opts and "kan" not in opts:
            d = self._decision(deep=s.urgent is not True and t - s.turn < 0.85)
            if not TurnPolicy.capture(self).declare(d):
                if d and d.plan:
                    s.log("soul_riichi", d.plan.summary())
                opts.pop("riichi")
                return self._pass(s, opts)
        return False

    def _pass(self, s, opts):
        self.declined = True
        if "skip" in opts:
            if not s.skip(opts["skip"]):
                self.declined = False
                return True
            s.log("skip", "本巡不选立直或杠")
            s.last_special = perf_counter()
            self.clear_read()
            self.declined = True
            return True
        return False

    def _decision(self, *, deep=True):
        if self.decision is None:
            if self.search_deadline is None:
                self.search_deadline = perf_counter() + strategy.search_seconds(self.level)
            self.decision = TurnPolicy.capture(self).decide(deep=deep)
        return self.decision

    def choose(self, s, xs, bright=None):
        if not self.matches(xs):
            return None
        indices = None if bright is None else [i for i, x in enumerate(xs) if x in bright]
        deep = s.urgent is not True and perf_counter() - s.first < 1.0
        try:
            cached = self._decision(deep=deep)
            index, d = TurnPolicy.capture(self).choose(cached, indices, deep=deep)
        except NoCandidate:
            if not bright:
                self.clear_read()
            return None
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
        return xs[index]
