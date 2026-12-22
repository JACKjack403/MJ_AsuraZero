"""AsuraZero 的牌桌操作。"""

import argparse
import csv
import os
import random
from datetime import datetime
from time import perf_counter as now, sleep
from window import OUT, Window, Halt, save
import room
import vision as v
from handlayout import layout, bright_tiles
from buttons import buttons, safe_to_skip, warmup
from action_recovery import recover_special, remaining_tags
import discard_priority
from strategy import LEVELS, ORIGINAL, CALL_LEVELS
from tactics import Tactics
from decision_core import engine_for
from decision_log import DecisionLog
from play_input import GameInput
from pointer_profile import think_delay
from play_read import drawn_layout
from turn_guard import Discard, align_hover
from discard_recovery import DiscardRecovery
from countdown import Countdown, reserve_active
from diagnostics import background_error

# 从上次观察起预留移动、网页复核、按键和网络时间，不依赖长考时间。
_DISCARD_BUDGET = 1.15
_EARLIEST_CLICK = 0.50
_ACTIONS = {"chi": "吃", "pon": "碰", "kan": "杠", "riichi": "立直", "win": "和牌",
            "skip": "跳过", "uncertain": "未识别按钮"}


class Session:
    def __init__(self, w, record=False, emit=None, level=ORIGINAL):
        if level not in LEVELS:
            raise ValueError("未知策略")
        self.level = level
        self.w = w
        self.actions = GameInput(w)
        self.emit = emit or (lambda *args: None)
        self.record = record
        self.folder = OUT / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True)
        self.zero = now()
        self.tactics = None
        if level != ORIGINAL:
            log = None
            if os.getenv("ASURAZERO_DECISION_LOG") != "0":
                log = DecisionLog(self.folder / "decisions.jsonl", zero=self.zero)
            self.tactics = Tactics(level, engine=engine_for(level, log))
        self.shot_at = -10
        self.probe_count = 0
        self.prev = self.zero
        self.last_switch = -10
        self.last_confirm = -10
        self.last_exchange = -10
        self.tags = []
        self.select_at = -10
        self.selection_tries = 0
        self.selection_progress = None
        self.selection_retry_at = 0
        self.exchange_active = False
        self.exchange_issue = None
        self.shown_count = None
        self.exchange_submitted = False
        self.reset_feedback()
        self.round_closed = False
        self.grab = 0
        self.timer_retry_at = 0
        self.timer_errors = 0
        self.last_event = None
        self.seen = False
        self.finished = False
        self.finished_clicks = 0
        self.index = 0
        self.playing = False
        self.riichi_active = False
        self.settled_at = -10
        self.frozen_until = -1
        self.switch_count = 0
        self.missing_switches = None
        self.switched = False
        self.last_skip = -10
        self.prompt_options = ()
        self.forecast = None
        self.discarded = frozenset()
        self.reset()
        print(self.folder, flush=True)
        with open(self.folder / "events.csv", "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(
                ["elapsed_s", "event", "info", "capture_ms", "action_s", "upper_s"]
            )

    def reset(self):
        self.recovery = DiscardRecovery()
        self.timer = Countdown()
        self.urgent = self.w.urgent = False
        self.special_started = self.ordinary_layout = None
        self.verify_since = None
        if self.tactics:
            self.tactics.reset_turn()
        self.turn = None
        self.first = None
        self.clicked = None
        self.pending_discard = None
        self.attempts = 0
        self.pick = None
        self.discard_plan = None
        self.retry_plan = None
        self.declared = []
        self.last_special = -10
        self.gone = 0
        self.holding_riichi = self.holding_light = False
        self.last_light = None
        self.move_after = None
        self.kan_size = 0
        self.prompt_misses = 0
        self.riichi_choice = None
        self.riichi_confirmed = False
        self.riichi_attempts = 0
        self.special_tries = 0

    def clear_forecast(self, new_round=False):
        if self.forecast is not None:
            self.forecast.cancel()
            self.forecast = None
        if new_round:
            if self.tactics:
                self.tactics.new_round()
            self.discarded = frozenset()
            return

    def read_clock(self, frame, t, phase):
        if phase and t < self.timer_retry_at:
            self.urgent = self.w.urgent = self.timer.urgent(t) and self.timer.phase == phase
            return
        try:
            reading = self.timer.update(frame, t, phase)
        except Exception as exc:
            self.timer_errors += 1
            self.timer_retry_at = t + min(12, 2 ** min(4, self.timer_errors))
            self.urgent = self.w.urgent = self.timer.urgent(t)
            background_error(self.folder, "countdown", exc)
            self.log("countdown_error", type(exc).__name__)
            return
        self.urgent = self.w.urgent = self.timer.urgent(t)
        if reading is not None:
            if (phase == "discard" and getattr(self.w, "web_mode", False) is True
                    and not self.clicked and (self.timer.in_reserve
                    or (reading.reserve in (0, None) and reading.seconds <= 2))):
                # 重新接入金色长考时不再从头等待四秒。新读数只能缩短当前期限。
                self.recovery.shorten(t + min(1.8, max(.4, reading.seconds - .5)))
            if self.timer_errors:
                self.log("countdown_recovered", self.timer_errors)
                self.timer_errors = 0
                self.timer_retry_at = 0
            self.log("countdown", (phase, reading.seconds, reading.reserve, self.urgent))
            if getattr(self.w, "web_mode", False) is True:
                self.emit("clock", (phase, reading.seconds, reading.reserve, self.urgent,
                                    self.timer.in_reserve))

    def begin_exchange(self, t):
        if self.exchange_active:
            return
        self.clear_forecast(new_round=True)
        self.reset()
        self.exchange_active = True
        self.prompt_options = ()
        self.shown_count = None
        self.exchange_issue = None
        self.exchange_submitted = False
        self.reset_feedback()
        self.round_closed = False
        self.playing = self.riichi_active = False
        self.tags = []
        self.last_confirm = self.select_at = self.last_skip = -10
        self.switch_count = 0
        self.missing_switches = None
        self.selection_tries = 0
        self.selection_progress = None
        self.selection_retry_at = self.timer_retry_at = 0
        self.frozen_until = -1
        self.last_exchange = t
        self.index += 1
        self.log("round_start", self.index)

    def report_count(self, count):
        if count is not None and count != self.shown_count:
            self.shown_count = count
            self.exchange_issue = None
            self.log("exchange_count", count)

    def reset_feedback(self):
        self.clear_discard_feedback()
        self.confirm_attempts = 0
        self.pending_confirm = None
        self.confirm_transition = False
        self.switch_attempts = [0, 0, 0]
        self.switch_seen = None

    def clear_discard_feedback(self):
        # 生命周期独立于 reset()。回合灯闪烁和重新识别不能重置重试预算。
        self.sent_discard = None
        self.discard_limit = None
        self.discard_sends = 0

    def confirm(self):
        if getattr(self.w, "web_mode", False) is True:
            if self.exchange_submitted or self.confirm_attempts >= 2:
                return
            # 网页在移动到确认按钮后取新帧。未选满或已经提交时不点击。
            submitted = self.actions.press(618, 414, exchange=True)
            self.actions.rest()
            if not submitted:
                self.exchange_blocked(None, "尚未复核到选满三张和可用的确认按钮")
                return
        elif not self.act(618, 414, verify=lambda a: self.on_table(a) and v.selected(a)
                          and not v.exchange_waiting(a)):
            self.exchange_blocked(None, "换牌确认条件已变化")
            return
        self.report_count(3)
        self.exchange_issue = None
        self.last_confirm = now()
        if getattr(self.w, "web_mode", False) is True:
            self.confirm_attempts += 1
            if self.pending_confirm is None:
                self.pending_confirm = self.last_confirm
            self.log("confirm_sent", self.confirm_attempts)
            self.emit("log", "已点击换牌确认，等待画面响应" if self.confirm_attempts == 1
                      else "仍显示已选三张，已复核并重试一次")
            return
        self.log("confirm", round(now() - self.last_exchange, 3))
        self.playing = True
        self.frozen_until = now() + 0.55

    def confirm_response(self, reason):
        if self.pending_confirm is not None:
            self.log("confirm_feedback", reason)
            self.log("confirm", round(now() - self.last_exchange, 3))
            self.pending_confirm = None
        self.exchange_submitted = True

    def exchange_blocked(self, a, reason):
        if self.exchange_issue != reason:
            self.log("exchange_blocked", reason)
            if self.exchange_issue is None and a is not None:
                self.snapshot(a, "exchange_blocked")
            self.exchange_issue = reason

    def check_confirm_timeout(self, t, *, transitioning=False):
        if self.pending_confirm is None:
            return
        if transitioning and not self.confirm_transition:
            self.confirm_transition = True
            self.log("confirm_transition", "确认按钮或换牌界面已消失，等待发牌或等待提示")
            self.emit("status", "等待换牌动画结束，暂不重复点击")
        if t - self.pending_confirm >= (8 if transitioning else 2.4):
            self.log("confirm_unanswered", self.confirm_attempts)
            raise Halt("换牌确认后未见等待或阶段切换，已停止重复点击，请手动检查")

    def swap(self, a, t):
        if self.exchange_submitted:
            return
        if self.pending_confirm is not None:
            enabled = v.selected(a)
            self.check_confirm_timeout(t, transitioning=not enabled)
            if (not self.confirm_transition and t - self.last_confirm >= .85
                    and self.confirm_attempts < 2 and enabled):
                self.confirm()
            return
        if t - self.last_confirm <= .65:
            return
        if v.selected(a):
            self.confirm()
            return
        if t - self.select_at < (0.14 if self.urgent else 0.23):
            return
        count = v.exchange_count(a)
        if count is None:
            self.exchange_blocked(a, "未读清已选张数")
            return
        self.report_count(count)
        if count == 3:
            self.exchange_blocked(a, "已选三张，未识别到可用的确认按钮")
            return
        if count == 0 and len(self.tags) < 3:
            tags = v.recommended(a)
            # 混天、魂天能独立读全手牌时，不必等齐三个推荐标记。
            if self.tactics and (not self.urgent or not tags):
                tags = self.tactics.swap(a, tags)
            if not tags:
                self.exchange_blocked(a, "推荐标记不足，未能确定换牌方案")
                return
            self.tags = tags
            self.selection_tries = 0
            self.snapshot(a, "exchange")
        if not self.tags:
            self.tags = remaining_tags(a, ())
            if not self.tags and count and self.level in CALL_LEVELS:
                # 中途接手时，已选的未必是推荐牌。保留抬起的牌，只补足余数。
                raised = v.exchange_raised(a)
                if raised is not None and len(raised) == count:
                    remaining = [x for x in v.SLOTS if x not in raised and v.tagged(a, x)]
                    if 3 - count <= len(remaining) <= 3:
                        self.tags = remaining[:3-count]
            if not self.tags:
                self.exchange_blocked(a, f"已选 {count} 张，剩余推荐标记不符")
                return
            self.log("exchange_resume", self.tags)
        if self.tactics and self.tactics.custom_swap:
            # 选中后牌会上移。只重试仍在原位置且牌面未变的牌。
            pending = self.tactics.pending(a, self.tags)
            if count:
                raised = v.exchange_raised(a)
                if raised is not None and len(raised) == count:
                    pending = [x for x in pending if all(abs(x-y) > 4 for y in raised)]
        else:
            pending = remaining_tags(a, self.tags)
        if len(pending) != 3 - count:
            self.exchange_blocked(a, f"已选 {count} 张，待选位置复核不符")
            return
        if tuple(pending) != self.selection_progress:
            self.selection_progress = tuple(pending)
            self.selection_tries = 0
        if self.selection_tries >= 3 and t < self.selection_retry_at:
            return
        if self.selection_tries >= 3 and getattr(self.w, "web_mode", False) is True:
            raise Halt("换牌选择连续三次没有进展，请手动检查")
        if self.selection_tries >= 3:
            self.log("exchange_retry", pending)
            self.selection_tries = 0
        self.selection_tries += 1
        self.selection_retry_at = t + (.45 if self.urgent else .85)
        for expected, x in enumerate(pending, start=count):
            failure = None

            def still_available(frame, slot=x, before=expected):
                nonlocal failure
                if not (self.on_table(frame) and v.exchange(frame)) or v.exchange_waiting(frame):
                    return False
                actual = v.exchange_count(frame, hover=slot)
                self.report_count(actual)
                if actual != before:
                    failure = (frame, f"预计已选 {before} 张，复读 {actual} 张" if actual is not None
                               else "移动后未读清已选张数")
                    return False
                if self.tactics and self.tactics.custom_swap:
                    valid = bool(self.tactics.pending(align_hover(frame, slot), [slot]))
                else:
                    valid = v.tagged(frame, slot, hover=True)
                if not valid:
                    failure = (frame, "移动后未能核实目标牌或推荐标记")
                return valid

            if not self.actions.press(x, 503, verify=still_available):
                self.actions.rest()
                self.log("exchange_changed", x)
                if failure:
                    self.exchange_blocked(*failure)
                return
            self.log("exchange_click", expected + 1)
        self.select_at = now()
        self.log("select", pending)
        if getattr(self.w, "web_mode", False) is True:
            self.confirm()
            return
        self.actions.rest(settle=0.012)
        b = self.w.frame()
        self.snapshot(b, "selected")
        if self.on_table(b) and v.selected(b):
            self.confirm()

    def on_table(self, a):
        return v.table(a)

    def verify_table(self, a):
        return v.all_cpu(a)

    def report_options(self, opts, frame):
        keys = tuple(k for k in _ACTIONS if k in opts)
        if keys == self.prompt_options:
            return
        self.prompt_options = keys
        if not keys:
            return
        message = "识别到" + "、".join(_ACTIONS[k] for k in keys)
        blocked = "win" not in opts and ("uncertain" in opts or keys == ("skip",))
        if blocked:
            message += "，其他选项未读清，暂不跳过"
        self.log("options", message)
        if blocked:
            self.snapshot(frame, "call_uncertain")

    def log(self, name, info="", action=False):
        if name != "countdown":
            self.last_event = name
        t = now()
        row = [
            round(t - self.zero, 3),
            name,
            str(info),
            round(1000 * self.grab, 1),
            round(t - self.turn, 3) if action and self.turn is not None else "",
            round(t - self.first, 3) if action and self.first is not None else "",
        ]
        with open(self.folder / "events.csv", "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(row)
        print(*row, flush=True)
        if name == "options":
            self.emit("log", info)
        elif name == "exchange_click":
            self.emit("log", f"换牌已点击第 {info}/3 张")
        elif name == "exchange_count":
            self.emit("log", f"牌桌显示已选 {info}/3 张")
        elif name == "call_pending":
            self.emit("log", f"{info}，正在复读，暂不跳过")
        elif name in ("call", "pon"):
            self.emit("log", "已点击" + _ACTIONS[info[0] if name == "call" else "pon"])
        elif name == "skip":
            self.emit("log", "已点击跳过" + (f"（{info}）" if info else ""))
        elif name == "skip_cancelled":
            self.emit("log", f"已取消跳过，{info}")
        elif name == "call_cancelled":
            self.emit("log", f"已取消鸣牌，{info}")
        elif name == "discard_alternate":
            self.emit("log", "原牌位复读失败，改用备选牌并重新核验。")
        if name == "cleared":
            self.emit("latency", float(info))
            self.emit("log", f"已出牌，用时 {float(info):.2f} 秒")
            return
        if name == "confirm":
            self.emit("log", f"换牌已确认，用时 {float(info):.2f} 秒")
            self.emit("status", f"第 {self.index} 小局进行中")
            return
        if name == "toggles":
            self.emit("log", "已补点开关，正在复核")
            return
        if name == "retry":
            self.emit("log", "出牌未响应，已在原位置重试")
            return
        if name in ("win", "kan", "riichi", "round_ok", "table", "returned", "final_ok"):
            self.emit(
                "log",
                dict(
                    win="选择和牌",
                    kan="选择杠牌" if self.tactics else "选择暗杠",
                    riichi="选择立直",
                    round_ok="确认小局结算",
                    table="牌桌核验完成",
                    returned="已退出结算",
                    final_ok="确认整局结算",
                )[name],
            )
            return

    def snapshot(self, a, name="frame"):
        if self.record:
            ext = "png" if name in ("exchange_blocked", "call_uncertain") else "jpg"
            save(self.folder / f"{now() - self.zero:07.2f}_{name}.{ext}", a)
            self.shot_at = now()
            return

    def act(self, x, y, *, verify):
        return self.actions.act(x, y, verify=verify)

    def reserve_skip(self, frame, opts):
        """消耗长考时允许舍弃未能复核的鸣牌。仍需新帧确认读秒、跳过和无和牌。"""
        if "skip" not in opts or "win" in opts or not reserve_active(frame):
            return False
        if self.skip(opts["skip"], reserve=True):
            self.last_skip = now()
            self.log("skip", "已进入长考，应急跳过")
            if self.tactics:
                self.tactics.clear_prompt()
        return True

    def skip(self, target, *, right=False, check_offer=None, reserve=False):
        def verify(frame):
            if not self.on_table(frame) or v.exchange(frame):
                return False
            opts = buttons(frame, include_pon=True)
            if self.prompt_options and set(opts) != set(self.prompt_options):
                return False
            if reserve:
                if "skip" not in opts or "win" in opts or not reserve_active(frame):
                    return False
            elif not safe_to_skip(opts):
                return False
            return all(
                abs(x-y) <= 6 for x, y in zip(target, opts["skip"])
            ) and (check_offer is None or check_offer(frame, opts))

        accepted = self.actions.skip(target, verify, right, reserve=reserve)
        if not accepted:
            self.log("skip_cancelled", "复核时按钮或牌面变化、未读清或出现和牌")
        return accepted

    def win(self, target):
        def verify(frame):
            if not self.on_table(frame) or v.exchange(frame):
                return False
            fresh = buttons(frame, include_pon=True).get("win")
            return fresh is not None and all(abs(x-y) <= 6 for x, y in zip(fresh, target))

        if self.actions.press(*target, verify=verify):
            self.last_special = now()
            self.log("win", target, self.turn is not None)
        self.actions.rest()

    def check_discard_timeout(self, t):
        if self.sent_discard and t >= self.discard_limit:
            self.log("discard_unanswered", (self.sent_discard.pick, self.discard_sends))
            raise Halt("出牌后未确认余牌变化，已停止重试，请手动接管")

    def record_rejection(self, plan, frame, reason, detail):
        key = (plan.xs.index(plan.pick), "gate" if detail.get("gate") else "read")
        if ((self.record or getattr(self.w, "electron", False) is True)
                and getattr(self.w, "web_mode", False) is True and key not in self.recovery.saved
                and self.probe_count < (4 if detail.get("gate") else 12) and self.seen and v.controls(frame)
                and not v.exchange(frame)):
            from end_text import dialog_bounds
            if not dialog_bounds(frame):
                # 不保存头像、昵称或整桌，仅保留牌顶、牌面及牌底。
                x = plan.pick
                name = f"{now()-self.zero:09.3f}_reject_{x}_{self.probe_count}.png"
                self.recovery.saved.add(key)
                self.probe_count += 1
                try:
                    save(self.folder / name, frame[433:541, x-28:x+29])
                    detail["crop"] = name
                except Exception as exc:
                    detail["save_error"] = type(exc).__name__
        self.log("discard_probe", dict(x=plan.pick, tile=plan.tile, reason=reason, **detail))

    def click_discard(self, xs, pick, *, bright=None):
        if self.tactics:
            hand = self.tactics.hand
        else:
            choices = discard_priority._readout(self.discard_plan, xs)
            hand = choices.hand if choices else ()
        if len(hand) != len(xs) or pick not in xs or hand[xs.index(pick)] == "?":
            self.log("discard_cancelled", "未读清目标牌")
            self.pick = None
            return False
        plan = Discard(tuple(xs), tuple(hand), pick, bool(self.declared))
        web = getattr(self.w, "web_mode", False) is True
        if web and self.sent_discard is None and self.clicked is None:
            self.recovery.check(now())
            alternate = self.recovery.alternate(plan, self.tactics, self.discard_plan, bright)
            previous = self.recovery.reference
            if previous and abs(previous.pick - alternate) > 3:
                self.log("discard_alternate", (previous.pick, previous.tile, alternate,
                                               plan.hand[plan.xs.index(alternate)]))
            if alternate != pick:
                plan = Discard(plan.xs, plan.hand, alternate, plan.riichi)
                pick = alternate
                if self.declared:
                    self.riichi_choice = pick
                else:
                    self.pick = pick
        if self.sent_discard is not None:
            self.check_discard_timeout(now())
            if self.discard_sends >= 2 or plan != self.sent_discard:
                return False
        unread = False

        def blocked(frame, reason, detail):
            nonlocal unread
            unread = detail.get("target_unread", False)
            if web:
                self.record_rejection(plan, frame, reason, detail)
            elif now() - self.shot_at > 1:
                self.snapshot(frame, "discard_blocked")

        def still_current(frame):
            if web and self.sent_discard is None:
                self.recovery.check(now())
            sent = self.tactics.call_sent_at if self.tactics else None
            if sent is not None and now() - sent >= 2.5:
                raise Halt("吃碰后已等待 2.5 秒，取消迟到的点击，请手动接管。")
            return self.on_table(frame)

        receipt = self.actions.discard(plan, still_current, blocked)
        started, checked = receipt.started, receipt.checked
        if not receipt.accepted:
            self.actions.rest(after=pick)
            reason = receipt.reason
            self.log("discard_cancelled", reason)
            if web and unread and self.clicked is None and self.sent_discard is None:
                self.recovery.failed(plan, now(), self.urgent or bool(self.declared))
                if self.declared:
                    self.riichi_choice = None
            if self.clicked is None and not self.declared:
                self.pick = self.discard_plan = self.retry_plan = None
                if self.tactics:
                    self.tactics.clear_read()
            return False
        self.clicked = receipt.finished
        if self.tactics:
            self.tactics.call_sent_at = None
        self.pending_discard = plan
        if getattr(self.w, "web_mode", False) is True:
            if self.sent_discard is None:
                self.sent_discard = plan
                self.discard_limit = self.clicked + (1.45 if self.urgent else 2.05)
                self.discard_sends = 0
            self.discard_sends += 1
        self.log("timing_ms", {
            "capture": round(self.grab * 1000, 1),
            "turn_to_move": round((started - self.turn) * 1000, 1) if self.turn is not None else None,
            "move_and_capture": round((checked - started) * 1000, 1) if checked else None,
            "verify_and_click": round((self.clicked - checked) * 1000, 1) if checked else None,
            "urgent": self.urgent,
        })
        self.clear_forecast()
        self.actions.rest(after=pick)
        return True

    def finish_turn(self, frame=None, *, verified=None):
        if self.tactics:
            self.tactics.end_call_turn()
        pending = self.pending_discard
        if self.declared and self.clicked is None:
            self.log("unconfirmed", "立直选择未确认")
        if pending and (verified if verified is not None else pending.confirmed(frame)):
            self.clear_discard_feedback()
            if self.tactics:
                self.tactics.record(pending.tile)
            else:
                self.discarded, self.forecast = discard_priority.after_discard(
                    self.discard_plan, pending.xs, pending.pick, self.discarded, folder=self.folder
                )
            if pending.riichi:
                self.riichi_active = True
            self.log("discard_confirmed", pending.tile)
            self.log("cleared", round(self.clicked - self.first, 3), True)
        elif pending:
            self.log("unconfirmed", "未核实出牌后的余牌，不计入本地舍牌")
        self.reset()

    def original_pick(self, frame, xs, bright=None):
        self.discard_plan = discard_priority.clearer_plan(self.discard_plan, self.retry_plan, xs)
        result = discard_priority._readout(self.discard_plan, xs)
        if result is not None:
            known = [x for x, tile in zip(xs, result.hand)
                     if tile != "?" and (bright is None or x in bright)]
            if known:
                eligible = discard_priority.candidates(
                    self.discard_plan, xs, bright=known if len(known) != len(xs) else None
                )
                return random.choice(eligible)
        # 在后台读牌期间等待下一帧。如布局变化、读取失败或所有候选未知，重新取样。
        job = self.discard_plan[1] if self.discard_plan else None
        if job is None or job.done():
            self.discard_plan = discard_priority.prepare(
                frame, xs, self.discarded, self.forecast, folder=self.folder
            )
            self.retry_plan = None
        return None

    def pick_random(self, a, xs):
        early = _EARLIEST_CLICK - (now() - self.first)
        if early > 0 and not self.urgent and self.move_after is None:
            sleep(early)
        if self.tactics:
            return self.tactics.choose(self, xs)
        return self.original_pick(a, xs)

    def special(self, kind, target):
        def verify(frame):
            if not self.on_table(frame) or not v.own(frame) or v.exchange(frame):
                return False
            opts = buttons(frame, include_pon=True)
            return (kind in opts and not {"win", "uncertain", "chi", "pon"}.intersection(opts)
                    and max(abs(x-y) for x, y in zip(target, opts[kind])) <= 6)

        if self.act(*target, verify=verify):
            return True
        if self.tactics:
            self.tactics.kan = None
            if not self.declared:
                self.tactics.clear_read()
        self.log("special_cancelled", kind)
        return False

    def declare(self, a, t, opts):
        if self.riichi_choice is not None and v.action_ok(a) and (not self.riichi_confirmed):
            if not self.act(618, 414, verify=lambda frame: self.on_table(frame) and v.own(frame)
                            and v.action_ok(frame) and not buttons(frame, include_pon=True)):
                return
            self.riichi_confirmed = True
            self.log("riichi_ok", "", True)
            return
        if t - self.last_special < 0.15:
            return
        if "riichi" in opts and t - self.last_special > 0.48 and (self.special_tries < 3):
            if not self.special("riichi", opts["riichi"]):
                return
            self.special_tries += 1
            self.last_special = now()
            return
        choices = bright_tiles(a, self.declared)
        if not choices or self.riichi_attempts >= 3 or self.riichi_confirmed:
            return
        if self.clicked is not None and t - self.clicked < 0.39:
            return
        if self.riichi_choice not in choices:
            if self.tactics:
                self.riichi_choice = self.tactics.choose(self, self.declared, choices)
            else:
                self.riichi_choice = self.original_pick(a, self.declared, choices)
                if self.riichi_choice is None:
                    return
            self.clear_forecast()
        self.snapshot(a, "riichi_choice")
        if not self.click_discard(self.declared, self.riichi_choice, bright=choices):
            return
        self.riichi_attempts += 1
        self.log("riichi_discard", (self.riichi_choice, choices), True)

    def optional_switch(self, frame, status, missing, own, t):
        """每个开关最多尝试两次。仅在没有回合或鸣牌任务的稳定空档操作。"""
        previous, self.switch_seen = self.switch_seen, tuple(status)
        if not missing:
            if not self.switched:
                self.log("switches_ok", status)
            self.switched = True
            return False
        self.switched = False
        if (own or self.turn is not None or self.pending_discard or self.declared
                or not self.playing or self.frozen_until > t or self.prompt_options
                or previous != tuple(status) or None in status or t - self.last_switch < 1.1):
            return False
        for i in missing:
            if self.switch_attempts[i] == 2:
                self.switch_attempts[i] = 3
                self.log("switch_skipped", i)
                self.emit("log", "未确认「" + "理和鸣"[i] + "」开关变化，本小局不再调整，继续打牌")
        index = next((i for i in missing if self.switch_attempts[i] < 2), None)
        if index is None or buttons(frame, include_pon=True):
            return False

        def safe(fresh):
            return (self.on_table(fresh) and not v.exchange(fresh) and not v.own(fresh)
                    and v.switches(fresh)[index] == status[index]
                    and not buttons(fresh, include_pon=True))

        self.last_switch = t
        self.switch_attempts[index] += 1
        if self.actions.press(19, (284, 315, 345)[index], verify=safe):
            self.log("switch_sent", (index, self.switch_attempts[index], status))
        else:
            self.log("switch_changed", index)
        self.actions.rest()
        return True

    def step(self, a, t, prev):
        if self.seen:
            if v.final_ok(a):
                if t - self.settled_at > 1.1:
                    if self.finished_clicks >= 5:
                        raise Halt("终局确认无响应")
                    self.snapshot(a, "finish")
                    if not self.act(833, 496, verify=v.final_ok):
                        return
                    self.finished = True
                    self.playing = False
                    self.clear_forecast(new_round=True)
                    self.finished_clicks += 1
                    self.settled_at = t
                    self.log("final_ok")
                return
            if self.finished:
                return
            target = v.round_ok(a)
            if target and t - self.settled_at > 0.9:
                self.snapshot(a, "round_end")
                def still_round(frame):
                    fresh = v.round_ok(frame)
                    return fresh and max(abs(x-y) for x, y in zip(target, fresh)) <= 6

                if not self.act(*target, verify=still_round):
                    return
                self.log("round_ok", target)
                self.playing = False
                self.finish_turn()
                self.reset_feedback()
                self.clear_forecast(new_round=True)
                self.riichi_active = self.exchange_active = self.exchange_submitted = False
                self.round_closed = True
                self.timer_retry_at = 0
                self.settled_at = t
                return
        if not self.on_table(a):
            return
        if not self.seen:
            if not self.verify_table(a):
                return
            self.seen = True
            self.log("table")
        if v.exchange(a):
            self.begin_exchange(t)
            if v.exchange_waiting(a):
                self.confirm_response("等待中")
            elif not self.exchange_submitted:
                self.read_clock(a, t, "exchange")
                self.swap(a, t)
            return
        if not self.playing:
            self.switch_count = 0
            self.missing_switches = None
            return
        own = v.own(a)
        if self.sent_discard:
            # 轮到自己时灯也会有连续暗帧。通过余牌复核或结算解除锁定。
            plan = self.sent_discard
            if not own and plan.confirmed(a):
                if self.pending_discard is None:
                    self.clear_discard_feedback()
                    self.log("discard_recovered", plan.tile)
                else:
                    self.finish_turn(a, verified=True)
                return
            self.check_discard_timeout(t)
            if not own:
                if self.timer.phase == "discard":
                    self.read_clock(a, t, "discard")
                return
            if self.pending_discard is None:
                return
            if not plan.riichi:
                self.read_clock(a, t, "discard")
                if (self.discard_sends >= 2 or t - self.clicked < .55
                        or not plan.matches(a)):
                    return
                # 第二次只允许同一手牌、同一摸牌、同一目标，移动后还要复核。
                if self.click_discard(plan.xs, plan.pick):
                    self.attempts += 1
                    self.log("retry", (len(plan.xs), plan.pick), True)
                return
        # 接入手动立直选牌或复核期间界面已切换。不能把暗牌当成普通手牌，
        # 也不能把外部开启的选牌界面当作已执行的立直。
        if not self.declared and v.choosing_discard(a):
            if self.turn is not None:
                self.finish_turn()
            return
        packed = self.tactics.packed_size() if self.tactics and self.clicked is None else 0
        if packed and not own and not buttons(a, include_pon=True):
            # 吃碰不会再摸牌。灯暗并不能证明这一巡已经结束，保留食替限制和倒计时。
            if self.timer.phase == "discard":
                self.read_clock(a, t, "discard")
            return
        restored = None
        if own or (self.turn is not None and self.clicked is None):
            adjusted, centers = drawn_layout(a, packed=(packed,) if packed else ())
            if adjusted is not a:
                a, restored = adjusted, centers
        # 回合灯的脉冲与立直特效都可能形成连续暗帧，只保持已有巡次。
        self.holding_riichi = self.holding_light = False
        if own:
            self.last_light = t
        elif self.turn is not None and a is not None and layout(a):
            options = buttons(a, include_pon=True)
            self.holding_riichi = "riichi" in options
            self.holding_light = (not options and self.clicked is None and self.last_light is not None
                                  and t - self.last_light <= .36)
            if self.holding_riichi or self.holding_light:
                self.gone = 0
                return
        if own:
            self.read_clock(a, t, "discard")
            if self.recovery.misses:
                self.urgent = self.w.urgent = True
            if (packed and self.tactics.call_sent_at is not None
                    and t - self.tactics.call_sent_at >= .8):
                # 鸣牌动画已经占用了部分时间，跳过额外的随机思考等待。
                self.urgent = self.w.urgent = True
        elif self.timer.phase != "call":
            self.read_clock(a, t, None)
        if t >= self.frozen_until:
            self.exchange_active = False
        status = v.switches(a)
        desired = (True, True, self.level not in CALL_LEVELS)
        missing = [i for i, (on, wanted) in enumerate(zip(status, desired)) if on != wanted]
        web = getattr(self.w, "web_mode", False) is True
        if web:
            if self.optional_switch(a, status, missing, own, t):
                return
        elif not missing and (not self.switched):
            self.switched = True
            self.log("switches_ok", status)
        if not web and missing and None not in status and (t - self.last_switch > 0.65):
            self.switched = False
            if self.missing_switches is not None and len(missing) < self.missing_switches:
                self.switch_count = 0
            self.missing_switches = len(missing)
            self.switch_count += 1
            if self.switch_count > 4:
                raise Halt("开关状态未更新")
            self.last_switch = now()
            for i in missing:
                def needs_switch(frame, index=i):
                    if not self.on_table(frame) or v.exchange(frame):
                        return False
                    state = v.switches(frame)[index]
                    return state is not None and state != desired[index]

                if not self.actions.press(19, (284, 315, 345)[i], verify=needs_switch):
                    self.actions.rest()
                    self.log("switch_changed", i)
                    return
            self.actions.rest()
            self.log("toggles", status)
            self.snapshot(a, "switch")
            return
        if not missing:
            self.switch_count = 0
            self.missing_switches = None
        if t < self.frozen_until:
            return
        if self.tactics:
            self.tactics.refresh(self, t)
            if (
                self.level in CALL_LEVELS
                and self.tactics.position
                and "self" in self.tactics.position.retired
            ):
                return
        if not own:
            self.gone += 1
            if self.gone >= 2 and self.tactics and self.turn is None and not packed:
                self.tactics.end_call_turn()
            if self.turn is not None and self.gone >= 2 and not packed:
                pending = self.pending_discard
                verified = pending is not None and pending.confirmed(a)
                if pending and not verified and self.verify_since is None:
                    self.verify_since = t
                # 仅复用后续自然帧，不阻塞和牌、鸣牌或下一巡。
                if (not pending or verified or (self.gone >= 4 and t - self.verify_since >= .35)
                        or t - self.verify_since >= .65
                        or buttons(a, include_pon=True)):
                    self.finish_turn(a, verified=verified)
            if self.tactics:
                self.tactics.response(self, a, t, status)
            elif t - self.last_skip > 0.75 and t - self.last_special > .3:
                opts = buttons(a, include_pon=True)
                self.report_options(opts, a)
                if "win" in opts:
                    self.win(opts["win"])
                elif "skip" in opts and self.reserve_skip(a, opts):
                    return
                elif status[2] is False and safe_to_skip(opts) and not layout(a):
                    if self.skip(opts["skip"], right=True):
                        self.last_skip = now()
                        self.log("skip")
            return
        if self.verify_since is not None:
            # 出牌动画中灯会短暂复亮。没有新摸牌和提示时，沿用原复核期限，
            # 不提前丢弃待确认的牌，也不在动画期间重新下发出牌。
            if (self.pending_discard and t - self.verify_since < .65 and not layout(a)
                    and not buttons(a, include_pon=True)):
                return
            self.finish_turn()
            self.read_clock(a, t, "discard")
        self.gone = 0
        if self.tactics:
            self.tactics.clear_prompt()
        if self.tactics:
            xs = self.tactics.layout(a, restored=restored) if restored else self.tactics.layout(a)
        else:
            xs = restored or layout(a)
        opts = buttons(a, include_pon=True) if self.level in CALL_LEVELS else buttons(a)
        self.report_options(opts, a)
        if "win" in opts:
            if t - self.last_special >= .3:
                self.win(opts["win"])
            return
        if not self.declared and t - self.last_skip > .4 and self.reserve_skip(a, opts):
            return
        if "uncertain" in opts:
            self.ordinary_layout = None
            return
        if (not xs and self.tactics and self.tactics.pending_call
                and self.tactics.pending_call.kind == "kan"):
            recover_special(self, a, t, "kan", opts)
            return
        if self.tactics and self.tactics.kan:
            if self.tactics.commit_kan(a, xs):
                self.reset()
            else:
                if recover_special(self, a, t, "kan", opts) or "kan" not in opts:
                    return
        elif self.kan_size:
            if len(xs) == self.kan_size - 3:
                self.reset()
            else:
                if recover_special(self, a, t, "kan", opts) or "kan" not in opts:
                    return
        if not (xs or self.declared):
            return
        if self.turn is None:
            self.turn = t
            if self.w.random_mouse is True:
                self.move_after = t + think_delay(web=getattr(self.w, "web_mode", False) is True)
            self.first = prev
            self.snapshot(a, "draw")
        if self.declared:
            if recover_special(self, a, t, "riichi", opts):
                return
            self.declare(a, t, opts)
            return
        if t - self.last_special < 0.6:
            return
        if self.tactics and not self.clicked:
            if self.tactics.prepare(self, a, t, xs, opts):
                return
        if not self.clicked:
            for key in ("kan", "riichi"):
                if key in opts:
                    if self.special_tries >= 3:
                        return
                    if key == "riichi" and not self.tactics and self.discard_plan is None:
                        self.discard_plan = discard_priority.prepare(
                            a, xs, self.discarded, self.forecast, folder=self.folder
                        )
                    elif key == "kan":
                        self.clear_forecast()
                    self.snapshot(a, key)
                    if not self.special(key, opts[key]):
                        return
                    self.special_tries += 1
                    if key in ("kan", "riichi") and self.special_started is None:
                        self.special_started = t
                    self.last_special = now()
                    self.log(key, opts[key], True)
                    if key == "riichi":
                        self.declared = xs
                    if key == "kan":
                        self.kan_size = len(xs)
                    return
        if self.riichi_active:
            if self.tactics or t - self.turn < (.5 if self.urgent else .9):
                return
            self.riichi_active = False
            self.log("riichi_recheck", "未自动摸切，重新核实手牌")
        if self.tactics:
            if not self.tactics.matches(xs):
                return
        elif self.discard_plan is None and (not self.attempts):
            self.discard_plan = discard_priority.prepare(
                a, xs, self.discarded, self.forecast, folder=self.folder
            )
        elif (
            not self.attempts
            and self.retry_plan is None
            and (t - self.turn >= 0.12)
            and (now() - self.first < _DISCARD_BUDGET)
            and discard_priority.needs_retry(self.discard_plan, xs)
        ):
            self.retry_plan = discard_priority.prepare(
                a, xs, self.discarded, self.forecast, retry_of=self.discard_plan, folder=self.folder
            )
        if "skip" in opts and (not self.clicked) and (self.prompt_misses < 2):
            self.snapshot(a, "unknown_button")
            self.prompt_misses += 1
            return
        if self.clicked is not None and (t - self.clicked < 0.32 or self.attempts >= 4):
            return
        if not self.urgent and not self.attempts:
            if self.move_after is not None:
                if t < self.move_after:
                    return
            elif t - self.turn < .28 and now() - self.first < _DISCARD_BUDGET:
                return
        if self.attempts and self.pick not in xs:
            return
        if self.pick not in xs:
            self.pick = self.pick_random(a, xs)
            if self.pick is None:
                return
        if not self.click_discard(xs, self.pick):
            return
        self.attempts += 1
        self.log("discard" if self.attempts == 1 else "retry", (len(xs), self.pick), True)
        self.snapshot(a, "discard")

    def play(self):
        from river_log import Observer

        observer = Observer(self.folder, self.emit)
        observer.connect(self.tactics)
        try:
            return self._play(observer)
        finally:
            observer.close()

    def _play(self, observer):
        start = now()
        last_table = start
        while now() - start < 1200:
            if (self.folder / "stop").exists():
                raise Halt("收到本地停止指令")
            t = now()
            a = self.w.frame()
            self.grab = now() - t
            if self.finished and (room.private(a) or room.lobby(a)):
                self.log("returned")
                return
            if v.table(a):
                last_table = t
            if t - last_table > 65:
                self.snapshot(a, "unknown")
                raise Halt("持续未识别到指定牌桌")
            self.step(a, t, self.prev)
            if self.playing and last_table == t and t >= self.frozen_until:
                observer.offer(a, self.index, t - self.zero)
            if t - self.shot_at > 0.95:
                self.snapshot(a)
            self.prev = t
            sleep(0.055)
        raise Halt("本局运行超时")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--level", choices=LEVELS, default=ORIGINAL)
    args = parser.parse_args()
    w = Window()
    warmup()
    until = now() + 25
    while not w.focused() and now() < until:
        sleep(0.2)
    if not args.play:
        a = w.frame()
        print("房间已就绪", room.private(a) and room.ready(a))
        return
    for _ in range(args.games):
        game = Session(w, args.record, level=args.level)
        room.begin(w)
        game.play()
        sleep(1)


if __name__ == "__main__":
    try:
        main()
    except Halt as e:
        print("停止运行", e)
        raise SystemExit(1)
