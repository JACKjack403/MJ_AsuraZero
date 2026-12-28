"""新档位的单局状态。识别和搜索只在需要作决定时运行。"""

from dataclasses import replace
from time import perf_counter

from decision_core import engine_for
import decision_wait
from play_policy import NoCandidate, TurnPolicy
from play_state import CallPrompt, RoundState
import lamp
import strategy
import tiles
import vision
import play_read as view
from buttons import safe_to_skip
from discard_priority import _merge_reads
from turn_guard import readable, reread_blocked


class Tactics(RoundState):
    def __init__(self, level, *, engine=None):
        super().__init__(level)
        self.engine = engine if engine is not None else engine_for(level)

    def reset_turn(self):
        super().reset_turn()
        self._riichi_retry = None
        if self.level in strategy.SOUL_LEVELS:
            self._soul_cache = None

    def cancelled_riichi(self, turn):
        """首笔立直在按下前取消。只记复算条件，不继承点击许可。"""
        d = self.decision
        if (self.level == strategy.DAGUO and self._riichi_retry is None and turn is not None and self._soul_cache
                and d is self._soul_cache[1] and d.plan and d.plan.declare
                and d.plan.waits_scored and self.search_deadline is not None):
            self._riichi_retry = turn, self.xs, self._soul_cache[0]

    # 大果模式的补算针对立直按下前撤销后补录的舍牌。复用旧巡需要验证仍是同一手牌和同一提示。
    def _retry_after_river_update(self, s, opts):
        # None 表示本巡尚未取消，空元组表示机会已用完。
        retry, self._riichi_retry = self._riichi_retry, ()
        turn, centers, previous = retry
        if (s.turn != turn or opts.keys() != {"riichi", "skip"} or s.declared
                or s.prompt_probes.get("riichi", ())[:2] != (1, 0) or s.prompt_sent("skip")
                or s.prompt_win or s.riichi_active or s.special_started is not None
                or self.xs != centers or not previous.position or not self.position):
            return False
        current = TurnPolicy.capture(self).table
        old, new = previous.position.rivals, current.position.rivals
        if (replace(current, position=previous.position) != previous or len(old) != len(new)
                or replace(current.position, rivals=old) != previous.position):
            return False
        # 只接受一家的牌河末尾补记一张，立直、副露、宝牌及其他事实必须不变。
        changed = [(a, b) for a, b in zip(old, new) if a != b]
        if len(changed) != 1:
            return False
        a, b = changed[0]
        return (bool(b.river) and b.river[-1] in tiles._IDS
                and replace(b, river=b.river[:-1]) == a)

    def _remember_soul(self, table):
        """只在主线程收到及时的完整结果后调用。缓存不含牌位坐标和点击许可。"""
        d = self.decision
        # 退向听的候选本身没有摸打预测，保留已完成的攻守比较。
        if d and (d.forecast is not None or (d.fold and d.plan and d.plan.waits_scored is not False)):
            self._soul_cache = (table, d)

    def _restore_soul(self):
        if not self._soul_cache:
            return
        previous, d = self._soul_cache
        if self.decision is not None and self.decision is not d:
            self._soul_cache = None
            return
        current = TurnPolicy.capture(self).table
        # 主动跳过立直后按钮消失，沿用同手已选的默听或撤退。不得继承宣言。
        if (self.declined and previous.riichi_offer and current.riichi_offer is False
                and d.plan and not d.plan.declare):
            previous = replace(previous, riichi_offer=False)
        if current != previous:
            self._soul_cache = None
            self.decision = None
            return
        self._soul_cache = (current, d)
        self.decision = d

    def intentional_fold(self, hand, index):
        """完整的魂天残局比较选中了这张牌。快速估值和回退版本不能授权拆听。"""
        d = self.decision
        if (self.level != strategy.SOUL or not self._soul_cache or not d
                or not d.plan or not d.plan.break_tenpai
                or d.plan.declare or d.index != index or tuple(hand) != self.hand
                or self.call_plan or self.kan or self.pending_call or self.pending_pon):
            return False
        table, saved = self._soul_cache
        return saved is d and table == TurnPolicy.capture(self).table

    def count_error(self, number):
        error = getattr(self.feed, "count_error", None)
        if self.level in strategy.CALL_LEVELS and isinstance(error, tuple) and error[0] == number:
            return error

    # 牌数保护只暂停鸣牌。用同一条异常记录配对解除信号，避免旧帧解开其他来源的禁鸣。
    def refresh(self, s, t):
        if self.feed is not None:
            elapsed = t - s.zero
            current = self.feed.read(s.index, elapsed)
            error = self.count_error(s.index)
            if error and (not self.skip_calls or self._count_lock is not None):
                if self._count_lock is not error:
                    s.log("tile_count_anomaly",
                          f"第 {s.index} 小局公开牌 {error[1]} 共 {error[2]} 张，复核期间跳过吃碰杠，继续出牌。")
                self._count_lock = error
                self.skip_calls = True
            elif (self._count_lock is not None and current is not None
                  and self._count_lock is getattr(self.feed, "count_recovered", None)):
                self.skip_calls = False
                self._count_lock = None
                s.log("tile_count_recovered", f"第 {s.index} 小局公开牌已连续复核，解除牌数保护。")
            self.update_position(current, elapsed,
                                 locked=s.clicked is not None or bool(s.declared))

    def remember_rest(self, frame, xs, labels, *, before=()):
        self.rest_image = view.RestImage.capture(frame, xs, labels, before=before)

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
        labels = view.hand(frame, xs, verify=True)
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
        # 明杠和跳过后的残影即使已显示长考也不能再点。和牌始终优先。
        if "skip" in opts and (s.prompt_sent("skip") is True or s.prompt_sent("call") is True):
            self.clear_prompt()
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
            if self.prompt and s.prompt_empty == 1:
                # 提示消失立即解除提醒。与按钮发送次数一致，单帧缺字不重开时限。
                self.prompt_gap = self.prompt.reset_evidence(t - s.zero)
                self.prompt = None
                return
            self.clear_prompt()
            s.read_clock(frame, t, None)
            return
        signature = frozenset(opts)
        if self.prompt is None or signature != self.prompt.keys:
            prior, self.prompt_gap = self.prompt or self.prompt_gap, None
            self.prompt = (prior.reset_evidence(t - s.zero, signature, self.position)
                           if prior else CallPrompt(t - s.zero, signature, self.position))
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
        until, short = None, False
        if frame is not None:
            # 大字读秒向上取整，还要留移动和按下前复核的时间。读不到仍用本地时限。
            if s.timer.phase == "call" and s.timer.deadline is not None:
                remaining = s.timer.deadline - t - 1.5
                until, short = perf_counter() + remaining, remaining <= 0
            poll = self.prompt.poll(t - s.zero, opts, view.lit_opponent(frame), short=short)
            if poll == "changed":
                self.prompt = self.prompt.reset_evidence(t - s.zero)
                return
            if self.skip_calls:
                # 跳过只复核对手提示和新画面，不再等待有冲突的牌河。
                self.prompt.issue = "本小局牌数异常"
                self._end_unresolved(s, frame, opts, t)
                return
            if poll == "wait":
                return
            if poll == "expired":
                self._end_unresolved(s, frame, opts, t)
                return
        if not self.skip_calls and s.prompt_available("call"):
            self._respond_call(s, frame, t, opts, until=until)
        if frame is not None and self.prompt is not None:
            # 只有识别、决策或移动后复核未完成时才读秒，不拖慢正常首帧。
            s.read_clock(frame, t, "call")
            late = (self.prompt.reads == 1 and s.timer.phase == "call"
                    and s.timer.deadline is not None and s.timer.deadline - t <= 1.5)
            if self.prompt.issue and (late or self.prompt.policy_left <= 0):
                # 策略超时或临近长考才第一次读全按钮，本帧直接核对能否安全跳过。
                self._end_unresolved(s, frame, opts, t)

    def _end_unresolved(self, s, frame, opts, t):
        """只对已稳定读清的对手鸣牌提示保守放弃。未知按钮和和牌始终否决。"""
        prompt = self.prompt
        keys = prompt.keys
        if (t - s.zero < prompt.next_skip or not keys.intersection(("chi", "pon", "kan"))
                or keys - {"chi", "pon", "kan", "skip"}
                or ("chi" in keys and prompt.lamp not in (None, "left"))
                or vision.own(frame) or not s.prompt_available("skip")):
            return
        if not prompt.lamp:
            if keys == {"kan", "skip"}:
                return  # 无对手灯位时不能排除自己的杠。
            s.read_clock(frame, t, "call")
            if s.timer.phase != "call" or s.timer.last is None:
                return

        def same_prompt(fresh, buttons):
            seat = view.lit_opponent(fresh)
            return (not vision.own(fresh) and safe_to_skip(buttons)
                    and ("chi" not in keys or seat in (None, "left"))
                    and prompt.matches(buttons, seat))

        prompt.next_skip = t - s.zero + .2
        if s.skip(opts["skip"], check_offer=same_prompt):
            reason = self.prompt.issue or "移动后复核未通过"
            self.last_prompt = t
            self.clear_prompt()
            s.log("skip", f"{reason}，已复核按钮并保守跳过")

    def _pending(self, s, reason):
        if self.prompt.issue != reason:
            s.log("call_pending", reason)
            self.prompt.issue = reason

    # 识别提示、匹配来源舍牌、制订鸣牌计划、按下前复核依次进行。来源未确认时应保留等待状态。
    def _respond_call(self, s, frame, t, opts, *, until=None):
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
        if not p:
            seat = view.lit_opponent(frame)
            # 强灯与牌河已共同给出一次候选。弱灯只能用于复读同一家的末张，
            # 不能建立新候选或代替按下前的新图强灯复核。
            if (seat is None and self.prompt.retry and self.prompt.lamp
                    and self.prompt.retry.last[0] == self.prompt.lamp
                    and lamp.same_pulse(frame, self.prompt.lamp)):
                seat = self.prompt.lamp
            p = self.prompt.recover_call(self.position, elapsed, rows, seat)
            recovered = p is not None
        else:
            self.prompt.retry = None
        fallback = self.feed is None and "pon" in opts
        if not p and not fallback:
            return self._pending(s, "对手最新舍牌尚未确认")
        if p and self.prompt.lamp and self.prompt.lamp != p.last[0]:
            return self._pending(s, "对手灯位与最新舍牌冲突")
        offer = view.Offer.read(frame, opts, rest=self.rest_image,
                                indicators=self.position.indicators if self.position else ())
        if not offer.xs:
            return self._pending(s, "手牌布局未读清")
        hand = offer.labels
        if self.rest_image and not self.rest_image.aligned(offer.xs, hand, draw=False):
            self.rest_image = None
            return self._pending(s, "手牌与上次实测余牌不符")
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
        if frame is None:
            valid, plan = policy.response(frozenset(opts))
        else:
            start = perf_counter()
            limit = start + self.prompt.policy_left
            if until is not None:
                limit = min(limit, until)
            try:
                valid, plan = decision_wait.evaluate(policy, "response", limit, options=frozenset(opts))
            except decision_wait.DecisionTimeout as exc:
                self.prompt.policy_left = 0
                self.prompt.issue = "鸣牌策略未及时完成"
                s.log("decision_timeout", ("response", str(exc)))
                return
            self.prompt.policy_left -= perf_counter() - start
        if not valid:
            return self._pending(s, "舍牌与可选操作不符")
        self.prompt.issue = None

        def same_source(current):
            if current is not None and vision.own(current):
                return False
            seat = view.lit_opponent(current)
            return seat == p.last[0] or (not recovered and seat is None)

        def unchanged(current, current_opts):
            return same_source(current) and offer.matches(current, current_opts, p, reader=self.call_reader)

        if not plan:
            if s.skip(opts["skip"], check_offer=unchanged):
                self.last_prompt = t
                self.clear_prompt()
                s.log("skip", "策略不鸣牌")
            else:
                self.prompt.rejected_skips += 1
            return

        def verify(current):
            # 决策期间后台也可能刚确认异常，尚未按下的鸣牌留到下一帧跳过。
            if self.count_error(s.index):
                return False
            return s.on_table(current) and same_source(current) and offer.verify(
                current, p, confirmed=confirmed, reader=self.call_reader)

        self.pending_call = plan
        if not s.act(*opts[plan.kind], verify=verify):
            self.pending_call = None
            s.log("call_cancelled", "按钮或舍牌复核未通过")
            return
        row = next(r.river for r in p.rivals if r.seat == p.last[0])
        self.pending_claim = p.last[0], row, p.last
        self.call_sent_at = perf_counter()
        self.call_read = None
        self.last_prompt = t
        self.clear_prompt()
        s.log("call", (plan.kind, p.last[:2], plan.meld))

    @property
    def discard_forbidden(self):
        """只在魂天和大果已确认吃碰后的本巡复读暗牌。"""
        return self.blocked if self.level in strategy.SOUL_LEVELS and self.after_pon else ()

    def _meld_hand(self, frame, xs):
        labels = view.hand(frame, xs, verify=True)
        if "?" in labels and self.position is not None:
            second = view.hand(frame, xs, indicators=self.position.indicators)
            if len(second) == len(labels) and all(a == b or "?" in (a, b)
                                                   for a, b in zip(labels, second)):
                labels = _merge_reads(labels, second)
        return labels

    # 选择组合时可能有同名牌或赤五。用实际剩余手牌验证组合，再提交本地副露。
    def _confirm_rest(self, frame, xs, call):
        # 两帧只互补缺字。不能用计划里的牌替换识别结果，也不能跨鸣牌、跨位置拼接。
        fresh = self._meld_hand(frame, xs)
        if self.level in strategy.SOUL_LEVELS and self.pending_call:
            fresh = reread_blocked(frame, xs, fresh, call.forbidden)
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

    def _replacement(self, frame, xs, call):
        # 加杠前后张数相同。仅凭张数或画面亮灯，无法区分旧手牌和岭上摸牌。
        if len(xs) != len(call.rest) + 1:
            return ()
        labels = self._meld_hand(frame, xs)
        if (not readable(labels, len(xs)) or sorted(labels[:-1]) != sorted(call.rest)
                or max(tiles._parse((*labels, *self.shown, *call.meld))[1]) > 4):
            return ()
        return labels

    def layout(self, frame, *, restored=None):
        if self.pending_call:
            call = self.pending_call
            replacement = call.kind == "kan"
            size = len(call.rest) + int(replacement)
            xs = restored or (view.layout(frame) if replacement else
                              view.layout(frame, packed=(size,)) or view.layout(frame))
            if len(xs) != size:
                self.call_read = None
                if not replacement and len(xs) == size + 3:
                    # 鸣牌未成立，已正常摸入下一张。
                    self.pending_call = self.pending_claim = None
                    self.call_sent_at = None
                    return xs
                return []
            if not replacement:
                return self._confirm_rest(frame, xs, call)
            hand = self._replacement(frame, xs, call)
            if not hand or not self.accept_call(hand):
                return []
            self.hand, self.xs = hand, tuple(xs)
            return xs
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
        hand = self._replacement(frame, xs, self.kan) if self.kan else ()
        if not hand or not self.accept_kan(len(xs), hand):
            return False
        self.reset_turn()
        self.hand, self.xs = hand, tuple(xs)
        return True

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
        if (t - s.turn < 0.12 and s.urgent is not True and "kan" not in opts
                and not (self.hand and self.matches(xs) and "?" not in self.hand)):
            return True
        if not self.matches(xs) or ("?" in self.hand and t-self.last_read >= .12):
            if t - self.last_read < 0.12:
                return True
            self.last_read = t
            if self.matches(xs) and "?" in self.hand:
                self.partial, self.partial_xs = self.hand, self.xs
                self.hand = self.xs = ()
                self.decision = None
            hand = view.hand(frame, xs, indicators=self.position.indicators if self.position else (),
                             forbidden=self.discard_forbidden)
            if self.rest_image:
                if self.rest_image.aligned(xs, hand, draw=True):
                    hand = self.rest_image.restore(frame, xs, hand, draw=True)
                else:
                    # 明确冲突时丢弃参考，等一张新图，不能拼接旧巡牌面。
                    self.rest_image = None
                    self.partial = self.partial_xs = ()
                    return True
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
        if self.level in strategy.SOUL_LEVELS:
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
        if "kan" not in opts and "riichi" not in opts:
            return False
        until = self._decision_limit(s)
        original = opts.copy()
        try:
            if "kan" in opts:
                if self.skip_calls:
                    self.kan = None
                else:
                    self.kan = (TurnPolicy.capture(self).own_kan() if until is None
                                else self._bounded(s, "kan", until))
                if not self.kan:
                    opts.pop("kan")
                    if "riichi" not in opts:
                        return self._pass(s, opts)
            if "riichi" in opts and "kan" not in opts:
                deep = s.urgent is not True and t - s.turn < 0.85
                if until is None:
                    d = self._decision(deep=deep)
                    declare = TurnPolicy.capture(self).declare(d)
                else:
                    retry = bool(self._riichi_retry) and self._retry_after_river_update(s, original)
                    declare = self._bounded(s, "riichi", until, deep=deep, retry=retry)
                    d = self.decision
                if not declare:
                    if d and d.plan:
                        s.log("soul_riichi", d.plan.summary())
                    opts.pop("riichi")
                    return self._pass(s, opts)
        except decision_wait.DecisionTimeout:
            self.kan = None
            if safe_to_skip(original) and not original.keys() - {"kan", "riichi", "skip"}:
                return self._pass(s, original)
            return True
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
        if self.level in strategy.SOUL_LEVELS:
            self._restore_soul()
        if self.decision is None:
            if self.search_deadline is None:
                self.search_deadline = perf_counter() + strategy.search_seconds(self.level)
            policy = TurnPolicy.capture(self)
            self.decision = policy.decide(deep=deep)
            if self.level in strategy.SOUL_LEVELS:
                self._remember_soul(policy.table)
        return self.decision

    @staticmethod
    def _decision_limit(s):
        seconds = getattr(s, "decision_seconds", None)
        return perf_counter() + seconds if isinstance(seconds, float) else None

    # 调用者提供本次操作的截止时刻。工作线程忙和结果迟到都不能成为延长本巡的理由。
    def _bounded(self, s, kind, until, *, deep=False, bright=None, retry=False):
        if self.search_deadline is None:
            # reset_turn 会清掉 search_deadline。同巡 clear_read 不得重开耗时搜索。
            self._decision_late = False
        elif getattr(self, "_decision_late", False):
            s.urgent = s.w.urgent = True
            raise decision_wait.DecisionTimeout("same_turn")
        if kind != "kan":
            if self.search_deadline is None:
                self.search_deadline = perf_counter() + strategy.search_seconds(self.level)
            self.search_deadline = min(self.search_deadline, until)
        normal_soul = self.level in strategy.SOUL_LEVELS and kind != "kan" and bright is None
        if normal_soul:
            self._restore_soul()
        policy = TurnPolicy.capture(self)
        if retry and kind == "riichi" and self.decision is None:
            # 同巡搜索时限保持不变。只在操作时限有余量时用新桌面做一次浅算。
            now = perf_counter()
            if policy.deadline <= now and until - now >= .10:
                policy = replace(policy, deadline=now + .04)
                deep = False
                until = now + .065
        try:
            self.decision, result = decision_wait.evaluate(
                policy, kind, until, cached=self.decision, deep=deep, bright=bright)
        except decision_wait.DecisionTimeout as exc:
            self._decision_late = True
            self.search_deadline = min(self.search_deadline or until, until, perf_counter())
            s.urgent = s.w.urgent = True
            s.log("decision_timeout", (kind, str(exc)))
            raise
        if normal_soul:
            self._remember_soul(policy.table)
        return result

    def _timed_choice(self, s, until, deep, indices):
        if self.level in strategy.SOUL_LEVELS and indices is None:
            self._restore_soul()
        excluded = getattr(getattr(s, "recovery", None), "excluded", ())
        if not isinstance(excluded, (set, frozenset)):
            excluded = ()
        if indices is not None:
            # 亮牌仍须能打出后听牌。误亮、暗牌和本巡排除的位置一律不可用。
            legal = tiles.riichi_discards(self.hand)
            indices = [i for i in indices if i in legal and i not in excluded
                       and tiles._IDS[self.hand[i]] not in self.blocked]
            if self.opened or not indices:
                raise NoCandidate("没有合法的立直亮牌")
        d = self.decision
        if d is not None and d.index in excluded:
            return decision_wait.fallback(TurnPolicy.capture(self), indices, excluded), None
        if (d is not None and 0 <= d.index < len(self.hand)
                and self.hand[d.index] in tiles._IDS and tiles._IDS[self.hand[d.index]] not in self.blocked
                and (indices is None or (d.index in indices and (not d.plan or d.plan.declare)))):
            # 已作出的合法选择无需再次搜索。尤其避免宣言动画后改选另一张同名牌。
            return d.index, d
        try:
            choice = self._bounded(s, "discard", until, deep=deep, bright=indices)
            if choice[0] not in excluded:
                return choice
        except decision_wait.DecisionTimeout:
            pass
        return decision_wait.fallback(TurnPolicy.capture(self), indices, excluded), None

    def choose(self, s, xs, bright=None):
        if not self.matches(xs):
            return None
        if bright is None:
            index = self.planned_index(self.hand)
            if index is not None:
                s.log("meld_plan", self.call_plan.summary())
                return xs[index]
        indices = None if bright is None else [i for i, x in enumerate(xs) if x in bright]
        deep = s.urgent is not True and perf_counter() - s.first < 1.0
        try:
            until = self._decision_limit(s)
            if until is None:
                cached = self._decision(deep=deep)
                index, d = TurnPolicy.capture(self).choose(cached, indices, deep=deep)
            else:
                index, d = self._timed_choice(s, until, deep, indices)
        except NoCandidate:
            if bright is None:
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
