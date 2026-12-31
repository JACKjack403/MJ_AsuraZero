"""AsuraZero 的牌桌操作。"""

import argparse
import csv
import os
import random
from datetime import datetime
from functools import partial
from time import perf_counter as now, sleep
from window import OUT, Window, Halt, save
import room
import vision as v
from handlayout import layout, bright_tiles
from buttons import avatar_check, buttons, safe_to_skip, warmup
from action_recovery import recover_special, remaining_tags
import discard_priority
import reserve_guard
import tiles
from strategy import LEVELS, ORIGINAL, DAGUO, CALL_LEVELS, SOUL_LEVELS
from tactics import Tactics
from decision_core import engine_for
import decision_process
import background_options
from decision_log import DecisionLog
from play_input import GameInput
from pointer_profile import think_delay
from play_read import drawn_layout, hand as read_hand, lit_opponent
from turn_guard import Discard, align_hover, readable
from discard_recovery import DiscardRecovery
from short_turn import ShortTurn
from countdown import Countdown, reserve_active
from diagnostics import background_error

# 从上次观察起预留移动、网页复核、按键和网络时间，不依赖长考时间。
_DISCARD_BUDGET = 1.15
_EARLIEST_CLICK = 0.50
_OPEN_WIN_WAIT = 2.25
_ACTIONS = {"chi": "吃", "pon": "碰", "kan": "杠", "riichi": "立直", "win": "和牌",
            "skip": "跳过", "uncertain": "未识别按钮"}


class Session:
    def __init__(self, w, record=False, emit=None, level=ORIGINAL):
        if level not in LEVELS:
            raise ValueError("未知策略")
        self.level = level
        self.w = w
        # Electron 子进程把普通输出转发到只消费异常的管道，完整事件仍同步落盘。
        self.echo_events = not (background_options.ENABLED and getattr(w, "electron", False) is True)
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
            self.tactics = Tactics(level, engine=engine_for(level, log, worker=decision_process.current()))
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
        self.round_clicks = 0
        self.index = 0
        self.playing = False
        self.riichi_active = False
        self.settled_at = -10
        self.frozen_until = -1
        self.switched = False
        self.last_skip = -10
        self.prompt_options = ()
        self.forecast = None
        self.discarded = frozenset()
        self.reset()
        if self.echo_events:
            print(self.folder, flush=True)
        with open(self.folder / "events.csv", "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(
                ["elapsed_s", "event", "info", "capture_ms", "action_s", "upper_s"]
            )

    # 重置本巡选择和计时。排查重复点击时还要看 clear_discard_feedback，
    # 它管理已发出的动作。
    def reset(self, *, after_meld=False):
        self.recovery = DiscardRecovery()
        self.short_turn = ShortTurn(after_meld=after_meld)
        self.auto_win_at = None
        self.open_win_until = None
        self.timer = Countdown()
        self.urgent = self.w.urgent = False
        self.special_started = self.ordinary_layout = None
        if self.tactics and not after_meld:
            self.tactics.reset_turn()
        self.turn = None
        self.first = None
        self.clicked = None
        self.pending_discard = None
        self.call_progress = None
        self.last_step = None
        self.attempts = 0
        self.pick = None
        self.discard_plan = None
        self.retry_plan = None
        self.next_read = 0
        self.declared = []
        self.last_special = -10
        self.gone = 0
        self.holding_riichi = self.holding_light = False
        self.last_light = None
        self.move_after = None
        self.kan_size = 0
        self.prompt_misses = 0
        self.riichi_choice = None
        self.riichi_sample = None
        self.riichi_progress = None
        self.riichi_selecting = False
        self.riichi_cancelled = False
        self.riichi_confirmed = False
        self.riichi_attempts = 0
        self.special_tries = 0

    @property
    def decision_seconds(self):
        return self.short_turn.seconds(now())

    @property
    def meld_pending(self):
        return bool(self.kan_size or self.tactics and (
            self.tactics.pending_call or self.tactics.pending_pon))

    # 普通摸牌、吃碰后的舍牌和杠后补张各自观察倒计时，不能拿上一个操作阶段的剩余秒数授权等待。
    def observe_discard(self, a, t, *, after_meld=False):
        if after_meld:
            # 余牌或补张已经核实。结束上一个按钮/摸牌阶段，保留新读到的牌和鸣牌计划。
            self.reset(after_meld=True)
            self.last_step = self.last_light = t
            self.short_turn.remember(self.tactics)
        self.read_clock(a, t, "discard")
        current = now()
        # 正常运行时 t 是抓图前的单调时钟，预算也要扣掉本帧 OCR、布局和复读用时。
        elapsed = max(self.grab, current-t) if t >= self.zero else self.grab
        self.short_turn.observe(t, current, self.timer, started=self.turn, grab=elapsed)
        if self.open_win_until is not None and self.short_turn.clock_seen:
            self._clear_open_win()
        if (not self.decision_seconds or self.recovery.misses
                or self.timer.deadline is not None and self.timer.deadline - t < 3):
            self.urgent = self.w.urgent = True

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
        self.confirm_probes = 0
        self.selection_probes = {}
        self.exchange_stale_until = None
        self.pending_confirm = None
        self.confirm_transition = False
        self.confirm_visible = 0
        self.confirm_expired = False
        self.switch_attempts = [0, 0, 0]
        self.switch_seen = None
        self.prompt_probes = {}
        self._opponent_skip = None
        self.reserve_watch = reserve_guard.ReserveWatch()
        self.reserve_due = None
        self.prompt_empty = 0
        self.prompt_win = False

    def clear_discard_feedback(self):
        # 生命周期独立于 reset()。回合灯闪烁和重新识别不能重置重试预算。
        self.sent_discard = None
        self.before_discard = ()
        self.discard_limit = None
        self.discard_sends = 0
        self.discard_expired = False
        self.retry_checked = False
        self.recheck_after_dark = False
        self.progress_sample = None

    def stale_exchange(self):
        # 只退回明确未下发的按下。普通复核失败和已发点击沿用原有上限。
        if getattr(self.w, "stale_stage", None) != "exchange":
            self.exchange_stale_until = None
            return False
        if self.exchange_stale_until is None:
            self.exchange_stale_until = now() + 30
        elif now() >= self.exchange_stale_until:
            raise Halt("换牌截图连续 30 秒未能恢复，请检查牌桌")
        return True

    # 换牌选中、提交和收到确认是三个时点。换牌标题暂时消失也可能是客户端正在播放动画。
    def confirm(self):
        if self.exchange_submitted or self.confirm_attempts >= 2 or self.confirm_expired:
            return
        if self.confirm_probes >= 4:
            self.exchange_blocked(None, "确认按钮复核未通过，等待换牌画面变化")
            return
        self.confirm_probes += 1
        if getattr(self.w, "web_mode", False) is True:
            # 网页在移动到确认按钮后取新帧。未选满或已经提交时不点击。
            submitted = self.actions.press(618, 414, exchange=True)
            self.actions.rest()
            if not submitted:
                if self.stale_exchange():
                    self.confirm_probes -= 1
                    return
                self.exchange_blocked(None, "尚未复核到选满三张和可用的确认按钮")
                return
        elif not self.act(618, 414, verify=lambda a: self.on_table(a) and v.selected(a)
                          and not v.exchange_waiting(a)):
            self.exchange_blocked(None, "换牌确认条件已变化")
            return
        self.exchange_stale_until = None
        self.report_count(3)
        self.exchange_issue = None
        self.last_confirm = now()
        self.confirm_attempts += 1
        if self.pending_confirm is None:
            self.pending_confirm = self.last_confirm
        self.log("confirm_sent", self.confirm_attempts)
        self.emit("log", "已点击换牌确认，等待画面响应" if self.confirm_attempts == 1
                  else "仍显示已选三张，已复核并重试一次")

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
        if self.pending_confirm is None or self.confirm_expired:
            return
        if transitioning:
            self.confirm_visible = 0
        if transitioning and not self.confirm_transition:
            self.confirm_transition = True
            self.log("confirm_transition", "确认按钮或换牌界面已消失，等待发牌或等待提示")
            self.emit("status", "等待换牌动画结束，暂不重复点击")
        if t - self.pending_confirm >= (8 if transitioning else 2.4):
            self.confirm_expired = True
            self.log("confirm_unanswered", self.confirm_attempts)
            self.exchange_blocked(None, "换牌确认暂未响应，停止补点并继续核对阶段")

    # 推荐标记只提供初始位置。选中牌会抬高，每一步都要与当前已选数量核对，才能继续选下一张。
    def swap(self, a, t):
        if self.exchange_submitted:
            return
        if self.pending_confirm is not None:
            enabled = v.selected(a)
            self.check_confirm_timeout(t, transitioning=not enabled)
            if enabled:
                self.confirm_visible += 1
            if (self.confirm_visible >= 2 and t - self.last_confirm >= .85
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
        if self.selection_tries >= 3:
            self.exchange_blocked(a, "换牌选择没有进展，等待已选张数变化")
            return
        self.selection_tries += 1
        self.selection_retry_at = t + (.45 if self.urgent else .85)
        for expected, x in enumerate(pending, start=count):
            failure = None
            # 个别计数或推荐标记闪烁不能让同一张牌获得无限次点击。
            tries = self.selection_probes.get(x, 0)
            if tries >= 3:
                self.exchange_blocked(a, "该牌位已达复核上限，等待换牌画面变化")
                return
            self.selection_probes[x] = tries + 1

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
                # 网页和 Electron 可在一次外层轮询内完成整个换牌。复用移动后
                # 已核实牌桌、换牌计数和目标牌的新帧，补足两帧头像参照。
                check = avatar_check.get()
                if valid and check is not None:
                    check.observe(frame, exchanging=True)
                return valid

            if not self.actions.press(x, 503, verify=still_available):
                self.actions.rest()
                if self.stale_exchange():
                    self.selection_probes[x] = tries
                    if expected == count:
                        self.selection_tries -= 1
                    return
                self.log("exchange_changed", x)
                if failure:
                    self.exchange_blocked(*failure)
                return
            self.exchange_stale_until = None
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
        self.prompt_empty = 0 if keys else self.prompt_empty + 1
        if "win" in opts:
            self.prompt_win = True
        if self.prompt_empty >= 2:
            if not self.declared:
                self.prompt_probes.clear()
                self._opponent_skip = None
            self.prompt_win = False
        self.reserve_due = None
        if self.prompt_empty == 2:
            self.reserve_watch = reserve_guard.ReserveWatch()
        elif ("skip" in opts and not self.prompt_win and self.level in SOUL_LEVELS
              and getattr(self.w, "electron", False) is True and not self.declared):
            self.reserve_due = self.reserve_watch.due(frame, now(), reserve=self.timer.reserve_limit)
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
        if self.echo_events:
            print(*row, flush=True)
        if name in ("options", "tile_count_anomaly"):
            self.emit("log", info)
        elif name == "exchange_click":
            self.emit("log", f"换牌已点击第 {info}/3 张")
        elif name == "exchange_count":
            self.emit("log", f"牌桌显示已选 {info}/3 张")
        elif name == "call_pending":
            self.emit("log", f"{info}，正在短暂复核")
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
        elif name == "short_turn":
            self.emit("log", f"已按当前牌形快速选牌，还有 {info[0]} 张未读清，按下前将复核目标。")
        elif name == "meld_plan":
            self.emit("log", "已核实鸣牌后的余牌，沿用鸣牌前的出牌方案。")
        elif name == "discard_protected":
            self.emit("log", "已改选可听牌的合法牌位，按下前再次核验。")
        elif name == "decision_timeout":
            self.emit("log", "已停止等待策略计算，改用当前可确认的合法动作。")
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

    def prompt_sent(self, kind):
        return self.prompt_probes.get(kind, (0, 0, 0))[1] > 0

    def _begin_draw_prompt(self, frame, xs, opts):
        """鸣牌跳过和摸牌立直或暗杠之间可能没有两帧空白。只解除上一笔跳过的回执。"""
        old = self._opponent_skip
        if (old is None or self.prompt_probes.get("skip") is not old
                or opts.keys() not in ({"riichi", "skip"}, {"riichi", "kan", "skip"}, {"kan", "skip"})
                or self.prompt_win or self.declared or self.riichi_active or self.special_started is not None
                or self.clicked is not None or self.tactics.opened or self.tactics.declined
                or self.tactics.call_sent_at is not None or self.tactics.kan
                or any(self.prompt_sent(k) for k in ("call", "kan", "riichi", "win"))
                or len(xs) != 14 or not 55 <= xs[-1] - xs[-2] <= 65):
            return
        if "riichi" not in opts:
            # 单独的暗杠应紧邻跳过，不能把上一组按钮残留的第二格当作新提示。
            x, y = opts["kan"]
            if abs(opts["skip"][0] - x - 137) > 6 or abs(opts["skip"][1] - y) > 6:
                return
        hand = read_hand(frame, xs, verify=True)
        if not readable(hand, 14) or ("riichi" in opts and not tiles.riichi_discards(hand)):
            return
        # 同屏的杠必须有暗杠牌形佐证，赤五与普通五按同种计数。
        if "kan" in opts and 4 not in tiles._parse(hand)[1]:
            return
        # 保底跳过与普通跳过共用回执。新提示从本帧重新观察长考，不继承已耗秒数。
        del self.prompt_probes["skip"]
        if self.prompt_probes.get("reserve") is old:
            del self.prompt_probes["reserve"]
        self._opponent_skip = None
        self.reserve_watch = reserve_guard.ReserveWatch()

    def prompt_available(self, kind):
        probes, sends, after = self.prompt_probes.get(kind, (0, 0, 0))
        if self.prompt_win and kind != "win":
            return False
        if kind in ("call", "kan", "riichi") and self.prompt_sent("skip"):
            return False
        return probes < 4 and sends < 2 and now() >= after

    # probes 统计尝试次数，sends 只统计已接受的操作。未通过复核也会消耗一次尝试。
    def prompt_action(self, kind, perform):
        # 同一条提示的文字和位置可短暂变化，单帧缺字不重置次数。和牌独立优先。
        if not self.prompt_available(kind):
            return False
        probes, sends, _ = self.prompt_probes.get(kind, (0, 0, 0))
        accepted = perform()
        self.prompt_probes[kind] = probes + 1, sends + int(bool(accepted)), now() + .65 if accepted else 0
        if not accepted and probes == 3:
            self.log("prompt_paused", kind)
        return accepted

    def act(self, x, y, *, verify):
        if self.tactics and (self.tactics.pending_call or self.tactics.pending_pon) and 385 <= y <= 440:
            return self.prompt_action("call", lambda: self.actions.act(x, y, verify=verify))
        return self.actions.act(x, y, verify=verify)

    def short_skip(self, opts):
        """自家明示的可选杠、立直。短考内放弃可选操作，保留和牌优先和新图复核。"""
        if (not safe_to_skip(opts) or not set(opts) <= {"skip", "kan", "riichi"}
                or self.declared or self.riichi_active or self.prompt_win or self.kan_size
                or self.special_started is not None or self.sent_discard is not None
                or self.tactics and (self.tactics.kan or self.tactics.pending_call or self.tactics.pending_pon)):
            return False
        if self.prompt_sent("skip") or self.prompt_sent("kan") or self.prompt_sent("riichi"):
            return True

        def same(fresh, current):
            return (v.own(fresh) and not v.choosing_discard(fresh) and current.keys() == opts.keys()
                    and all(abs(x-y) <= 6 for key in opts for x, y in zip(current[key], opts[key])))

        if self.skip(opts["skip"], check_offer=same):
            self.last_skip = self.last_special = now()
            if self.tactics:
                self.tactics.clear_read()
                self.tactics.declined = True
            self.log("skip", "预留出牌时间，放弃本巡可选立直或杠")
        return True

    def reserve_skip(self, frame, opts):
        """消耗长考时允许舍弃未能复核的鸣牌。仍需新帧确认读秒、跳过和无和牌。"""
        if self.reserve_due and reserve_guard.respond(self, frame, opts, now()):
            return True
        if self.prompt_win or not safe_to_skip(opts) or not reserve_active(frame):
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
            if "win" in opts:
                self.prompt_win = True
                return False
            if self.prompt_options and set(opts) != set(self.prompt_options):
                return False
            if not safe_to_skip(opts) or (reserve and not reserve_active(frame)):
                return False
            return all(
                abs(x-y) <= 6 for x, y in zip(target, opts["skip"])
            ) and (check_offer is None or check_offer(frame, opts))

        def perform():
            accepted = self.actions.skip(target, verify, right, reserve=reserve)
            if not accepted:
                self.log("skip_cancelled", "复核时按钮或牌面变化、未读清或出现和牌")
            return accepted

        return self.prompt_action("skip", perform)

    def win(self, target):
        self.prompt_win = True
        def verify(frame):
            if not self.on_table(frame) or v.exchange(frame):
                return False
            fresh = buttons(frame, include_pon=True).get("win")
            return fresh is not None and all(abs(x-y) <= 6 for x, y in zip(fresh, target))

        if self.prompt_action("win", lambda: self.actions.act(*target, verify=verify)):
            self.last_special = now()
            self.log("win", target, self.turn is not None)

    def check_discard_timeout(self, t):
        if self.sent_discard and not self.discard_expired and t >= self.discard_limit:
            self.discard_expired = True
            self.log("discard_unanswered", (self.sent_discard.pick, self.discard_sends))
            self.emit("log", "出牌暂未确认，已停止补点，继续核对余牌和下一巡")
        return self.discard_expired

    # 这里核实的是客户端是否已经执行上一次舍牌。灯光和动画可能滞后，单凭按钮消失无法确认牌名。
    def discard_feedback(self, a, t, own):
        """按下后只跟踪这一次操作。回合灯暗帧、动画和单次读数都不能重新授权。"""
        plan = self.sent_discard
        remember = (partial(self.tactics.remember_rest, before=self.before_discard)
                    if self.tactics and self.pending_discard else None)
        if not own and plan.confirmed(a, remember=remember):
            if self.pending_discard is None:
                self.clear_discard_feedback()
                self.finish_turn(verified=False)
                self.log("discard_recovered", plan.tile)
            else:
                self.finish_turn(a, verified=True)
            return
        expired = self.check_discard_timeout(t)
        opts = buttons(a, include_pon=True)
        if "win" in opts:
            self.win(opts["win"])
            return
        if own and self.pending_discard and plan.riichi and v.action_ok(a):
            # 立直选牌后的确认是独立动作，不能被补点时限挡住。
            self.declare(a, t, opts)
            return
        previous, self.progress_sample = self.progress_sample, None
        sample = None
        if not own and (expired or opts):
            seat = lit_opponent(a)
            if seat or safe_to_skip(opts):
                xs = layout(a, packed=(len(plan.hand)-1,))
                if xs:
                    # 只用于解锁下一巡。错过余牌时，不补写本地舍牌。
                    sample = ("opponent", seat, tuple(sorted(opts)), len(xs))
        elif own and expired and not v.choosing_discard(a):
            xs = layout(a)
            if len(xs) == len(plan.hand):
                labels = read_hand(a, xs)
                if (readable(labels, len(xs)) and labels != plan.hand
                        and plan.rest_matches(labels[:-1])):
                    sample = ("next_draw", labels)
        if sample:
            same = previous and previous[1] == sample and 0 <= t-previous[0] <= .9
            self.progress_sample = previous if same else (t, sample)
            if same and t-previous[0] >= .06:
                self.clear_discard_feedback()
                self.finish_turn(verified=False)
                self.log("discard_progress", sample[0])
            return
        if not own or opts:
            self.recheck_after_dark = True
        if expired or not own or self.pending_discard is None or opts:
            return
        self.read_clock(a, t, "discard")
        if (self.discard_sends >= 2 or self.retry_checked or t - self.clicked < .55
                or not plan.matches(a, strict=True)):
            return
        if self.recheck_after_dark:
            # 灯灭后重新亮起的单帧也可能是动画。再看一帧，不能直接补点。
            self.recheck_after_dark = False
            return
        if self.click_discard(plan.xs, plan.pick):
            self.attempts += 1
            self.log("retry", (len(plan.xs), plan.pick), True)

    def resume_discard(self, a, t, xs):
        if self.recovery.check(t):
            return True
        if not self.recovery.reported:
            self.log("discard_paused", self.recovery.rejections)
            self.recovery.reported = True
        # 仅普通摸牌且尚未按下时，允许在同巡次数上限内重新读牌。立直和鸣牌沿用原限制。
        retry = (self.level == DAGUO and getattr(self.w, "electron", False) is True
                 and not self.short_turn.after_meld and not self.declared and not self.riichi_active
                 and self.sent_discard is None and self.clicked is None)
        if self.recovery.exhausted or not xs or (self.recovery.final_attempt and not retry):
            return False
        forbidden = self.tactics.discard_forbidden if self.tactics else ()
        labels = read_hand(a, xs, forbidden=forbidden)
        if not self.recovery.observe(t, xs, labels, verified_at=now() if retry else None):
            return False
        self.pick = self.discard_plan = self.retry_plan = None
        if self.tactics:
            self.tactics.clear_read()
            self.tactics.hand, self.tactics.xs = labels, tuple(xs)
        self.urgent = self.w.urgent = True
        self.log("discard_resync", len(xs))
        return True

    def passed_call(self, a, t, size):
        """吃碰请求未成立或超时自动舍牌。只在对手亮灯且余牌张数稳定时解除旧限制。"""
        previous, self.call_progress = self.call_progress, None
        sent = self.tactics.call_sent_at
        if sent is None or t - sent < 2.5:
            return False
        seat = lit_opponent(a)
        if not seat:
            return False
        sizes = (size-1, size+2) if self.tactics.pending_call or self.tactics.pending_pon else (size-1,)
        xs = layout(a, packed=sizes)
        if not xs:
            return False
        labels = read_hand(a, xs)
        if not readable(labels, len(xs)):
            return False
        sample = seat, labels
        if not previous or previous[1] != sample or t - previous[0] > .9:
            self.call_progress = t, sample
            return False
        if t - previous[0] < .06:
            self.call_progress = previous
            return False
        self.tactics.pending_call = self.tactics.pending_claim = None
        self.tactics.pending_pon.clear()
        self.finish_turn(a, verified=False)
        self.log("call_progress", "已进入对手回合，撤销未核实的动作")
        return True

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

    # pick 来自本巡候选。移动引起的抬牌、位置改变或亮牌变化均可能让原坐标失效。
    def click_discard(self, xs, pick, *, bright=None):
        if self.tactics:
            if self.tactics.call_sent_at is not None and self.turn is None:
                return False
            hand = self.tactics.hand
        else:
            choices = discard_priority._readout(self.discard_plan, xs)
            hand = choices.hand if choices else ()
        if not readable(hand, len(xs), unknown=2) or pick not in xs or hand[xs.index(pick)] == "?":
            self.log("discard_cancelled", "未读清目标牌")
            self.pick = None
            self.discard_plan = self.retry_plan = None
            return False
        forbidden = self.tactics.discard_forbidden if self.tactics else ()
        plan = Discard(tuple(xs), tuple(hand), pick, bool(self.declared), forbidden)
        web = getattr(self.w, "web_mode", False) is True
        if self.sent_discard is None and self.clicked is None:
            if not self.recovery.check(now()):
                return False
            alternate = self.recovery.alternate(plan, self.tactics, self.discard_plan, bright)
            if alternate is not None and not plan.riichi:
                alternate = self.short_turn.protect(self, plan.xs, plan.hand, alternate)
            if alternate is None:
                self.recovery.resync = True
                self.log("discard_changed", "原手牌或合法候选变化，等待两帧重新核验")
                return False
            previous = self.recovery.reference
            if previous and abs(previous.pick - alternate) > 3:
                self.log("discard_alternate", (previous.pick, previous.tile, alternate,
                                               plan.hand[plan.xs.index(alternate)]))
            if alternate != pick:
                plan = Discard(plan.xs, plan.hand, alternate, plan.riichi, plan.forbidden)
                pick = alternate
                if self.declared:
                    self.riichi_choice = pick
                else:
                    self.pick = pick
        if self.sent_discard is not None:
            if (self.check_discard_timeout(now()) or self.retry_checked
                    or self.discard_sends >= 2 or plan != self.sent_discard):
                return False
            self.retry_checked = True
        unread = glare = False
        reread_until = None

        def blocked(frame, reason, detail):
            nonlocal unread, glare
            unread = detail.get("target_unread", False)
            glare = (unread and detail.get("layout_seen") and detail["lifts"][0] != 0
                     and set(detail["reads"].values()) == {"?"})
            if web:
                self.record_rejection(plan, frame, reason, detail)
            elif now() - self.shot_at > 1:
                self.snapshot(frame, "discard_blocked")

        def still_current(frame):
            if reread_until is not None and now() >= reread_until:
                return False
            if plan.riichi and (self.riichi_cancelled or
                                plan.xs.index(plan.pick) not in tiles.riichi_discards(plan.hand)):
                return False
            if self.sent_discard is None:
                if not self.recovery.check(now()):
                    return False
            elif self.check_discard_timeout(now()):
                return False
            if (self.short_turn.after_meld and self.turn is not None and now() >= self.turn + 2.5
                    and (self.last_step is None or self.last_step < self.turn + 2.5)):
                # 可操作后跨过复核时限，等下一帧重新判定牌位。
                return False
            return self.on_table(frame)

        receipt = self.actions.discard(plan, still_current, blocked,
                                       strict=self.sent_discard is not None or (
                                           self.recovery.final_attempt and not plan.riichi))
        started = receipt.started
        # 跳过本巡立直/杠后，悬停闪光可能盖住唯一保听牌。未按下才允许同位严格复读一次。
        if (not receipt.accepted and glare and web and self.level in SOUL_LEVELS
                and self.tactics and self.tactics.declined and not plan.riichi
                and self.sent_discard is None and self.clicked is None and not self.recovery.rejections
                and not self.short_turn.after_meld and len(hand) == 14 and "?" not in hand
                and self.timer.phase == "discard" and self.timer.deadline is not None):
            t = now()
            if self.timer.deadline > t + .5 and self.recovery.check(t + .5):
                # 计入尝试上限。先不排除这个牌位，第二帧仍读不清再走原有恢复流程。
                self.recovery.failed(plan, t, self.urgent, unread=False)
                self.log("discard_recheck", "可选动作跳过后目标牌反光，原位核对整手")
                unread = False
                reread_until = min(t + .5, self.timer.deadline - .12)
                receipt = self.actions.discard(plan, still_current, blocked, strict=True)
        checked = receipt.checked
        if not receipt.accepted:
            self.actions.rest(after=pick)
            reason = receipt.reason
            self.log("discard_cancelled", reason)
            if self.clicked is None and self.sent_discard is None:
                self.recovery.failed(plan, now(), self.urgent or bool(self.declared), unread=unread)
                if self.declared:
                    self.riichi_choice = None
            if self.clicked is None and not self.declared:
                self.pick = self.discard_plan = self.retry_plan = None
                if self.tactics:
                    self.tactics.clear_read()
            return False
        self.clicked = receipt.finished
        if self.tactics:
            self.tactics.rest_image = None
            self.tactics.call_sent_at = None
        self.pending_discard = plan
        if self.sent_discard is None:
            # 保留实际发送的计划，后续按它核对余牌。此刻尚未把目标记为已确认的舍牌。
            self.sent_discard = plan
            self.before_discard = receipt.before
            self.discard_limit = self.clicked + (1.45 if self.urgent else 2.05)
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
        if result is not None and readable(result.hand, len(xs), unknown=2):
            known = [x for x, tile in zip(xs, result.hand)
                     if tile != "?" and (bright is None or x in bright)]
            if known:
                eligible = discard_priority.candidates(
                    self.discard_plan, xs, bright=known if len(known) != len(xs) else None
                )
                return random.choice(eligible)
        # 在后台读牌期间等待下一帧。如布局变化、读取失败或所有候选未知，重新取样。
        job = self.discard_plan[1] if self.discard_plan else None
        if (job is None or job.done()) and now() >= self.next_read:
            self.next_read = now() + .12
            self.discard_plan = discard_priority.prepare(
                frame, xs, self.discarded, self.forecast, folder=self.folder
            )
            self.retry_plan = None
        return None

    def _wait_before_pick(self, t):
        if t >= self.move_after:
            return False
        # 亮灯可能早于摸牌布局。短考的本地期限不会因稍后读到 4+20 而重开。
        # 仅压缩 Electron 普通舍牌的随机停顿，预留一次正常计算和下一帧开销。
        limit = self.short_turn.limit
        if self.tactics and getattr(self.w, "electron", False) is True and limit is not None:
            return limit - now() > .42 + .10
        return True

    def pick_random(self, a, xs):
        early = _EARLIEST_CLICK - (now() - self.first)
        if early > 0 and not self.urgent and self.move_after is None and not self.short_turn.after_meld:
            sleep(early)
        if self.tactics:
            return self.tactics.choose(self, xs)
        return self.original_pick(a, xs)

    def special(self, kind, target):
        if not self.prompt_available(kind):
            return False
        original = self.tactics.hand if self.tactics else ()
        centers = self.tactics.xs if self.tactics else ()
        def verify(frame):
            if kind == "kan" and self.tactics and self.tactics.count_error(self.index):
                return False
            if not self.on_table(frame) or not v.own(frame) or v.exchange(frame):
                return False
            opts = buttons(frame, include_pon=True)
            if (kind not in opts or {"win", "uncertain", "chi", "pon"}.intersection(opts)
                    or max(abs(x-y) for x, y in zip(target, opts[kind])) > 6
                    or (self.prompt_options and set(opts) != set(self.prompt_options))):
                return False
            if not original:
                return True
            adjusted, xs = drawn_layout(frame)
            return (readable(original, len(xs)) and len(centers) == len(xs)
                    and all(abs(x-y) <= 3 for x, y in zip(centers, xs))
                    and read_hand(adjusted, xs, verify=True) == original)

        if self.prompt_action(kind, lambda: self.act(*target, verify=verify)):
            return True
        if self.tactics:
            self.tactics.kan = None
            if not self.declared:
                if (kind == "riichi" and self.level == DAGUO and getattr(self.w, "electron", False) is True
                        and set(self.prompt_options) == {"riichi", "skip"}
                        and self.prompt_probes.get(kind, ())[:2] == (1, 0)):
                    self.tactics.cancelled_riichi(self.turn)
                self.tactics.clear_read()
        self.log("special_cancelled", kind)
        return False

    # 立直按钮与立直后的选牌是两次操作，后者还要受新画面的亮牌范围限制。
    def declare(self, a, t, opts):
        if self.pending_discard and self.pending_discard.riichi and v.action_ok(a) and not self.riichi_confirmed:
            def verify(frame):
                return (self.on_table(frame) and v.own(frame) and not v.exchange(frame)
                        and v.action_ok(frame) and not buttons(frame, include_pon=True))

            if not self.prompt_action("riichi_ok", lambda: self.act(618, 414, verify=verify)):
                return
            self.riichi_confirmed = True
            self.log("riichi_ok", "", True)
            return
        if self.riichi_cancelled or t - self.last_special < 0.15:
            return
        if (not self.riichi_selecting and "riichi" in opts and t - self.last_special > 0.48
                and self.special_tries < 3 and self.recovery.check(t)):
            if not self.special("riichi", opts["riichi"]):
                return
            self.special_tries += 1
            self.last_special = now()
            return
        if opts or (a is not None and (not v.choosing_discard(a) or v.action_ok(a))):
            self.riichi_sample = self.recovery.sample = None
            return
        self.riichi_selecting = True
        choices = bright_tiles(a, self.declared)
        if not choices or self.riichi_attempts >= 3 or self.riichi_confirmed:
            self.riichi_sample = self.recovery.sample = None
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
        if not self.recovery.check(t):
            # 立直时暗牌无法全部复读。只保留立直前已读全的整手，连续核实亮牌和目标。
            if self.recovery.exhausted or self.recovery.final_attempt:
                return
            original = self.tactics or discard_priority._readout(self.discard_plan, self.declared)
            if original is None or not readable(original.hand, len(self.declared)):
                return
            plan = Discard(tuple(self.declared), tuple(original.hand), self.riichi_choice, True)
            if not v.choosing_discard(a) or not plan.matches(a):
                self.recovery.sample = None
                return
            sample = self.riichi_choice, tuple(choices)
            if self.riichi_sample != sample:
                self.riichi_sample = sample
                self.recovery.sample = None
            if not self.recovery.observe(t, self.declared, original.hand):
                return
            self.log("riichi_resync", self.riichi_choice)
        self.snapshot(a, "riichi_choice")
        if not self.click_discard(self.declared, self.riichi_choice, bright=choices):
            return
        self.riichi_attempts += 1
        self.log("riichi_discard", (self.riichi_choice, choices), True)

    def hold_declaration(self, a, t):
        """按钮已发出，尚未点牌。暗灯只允许等待或核对已经换手的证据。"""
        previous, self.riichi_progress = self.riichi_progress, None
        self.riichi_sample = self.recovery.sample = None
        if v.choosing_discard(a):
            self.riichi_selecting = True
            return True
        seat = lit_opponent(a)
        if not seat or not layout(a, packed=(len(self.declared)-1,)):
            return True
        # 超时自动摸切可能跳过选牌。两帧同一对手亮灯且手牌变短才丢弃宣言。
        same = previous and previous[0] == seat and 0 <= t - previous[1] <= 1.2
        if same and t - previous[1] >= .04:
            # 已确认换手，无需像灯暗时那样跨帧保留旧的出牌次数。
            self.finish_turn(verified=False)
            return False
        self.riichi_progress = previous if same else (seat, t)
        return True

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

    def _clear_open_win(self):
        self.open_win_until = self.auto_win_at = self.pick = None
        self.tactics.clear_read()

    # 由外层循环逐帧调用。这里的提前返回通常表示等下一帧，不能在同一张旧图上继续执行后续动作。
    def step(self, a, t, prev):
        self.last_step = t
        # 无布局或按钮不明也会提前返回，先让副露等待到期。门清自摸单独处理。
        if self.open_win_until is not None and t >= self.open_win_until:
            self._clear_open_win()
        if self.seen:
            if v.final_ok(a):
                if t - self.settled_at > 1.1:
                    if self.finished_clicks >= 2:
                        return
                    self.finished_clicks += 1
                    self.settled_at = t
                    self.snapshot(a, "finish")
                    if not self.act(833, 496, verify=v.final_ok):
                        return
                    self.finished = True
                    self.playing = False
                    self.clear_forecast(new_round=True)
                    self.log("final_ok")
                return
            if self.finished:
                return
            target = v.round_ok(a)
            if target:
                if t - self.settled_at <= .9 or self.round_clicks >= 3:
                    return
                self.round_clicks += 1
                self.settled_at = t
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
                return
        if not self.on_table(a):
            return
        if not self.seen:
            if not self.verify_table(a):
                return
            self.seen = True
            self.log("table")
        if v.exchange(a):
            self.round_clicks = 0
            self.begin_exchange(t)
            if v.exchange_waiting(a):
                self.confirm_response("等待中")
            elif not self.exchange_submitted:
                self.read_clock(a, t, "exchange")
                self.swap(a, t)
            return
        if not self.playing:
            return
        self.round_clicks = 0
        own = v.own(a)
        if self.sent_discard:
            if self.tactics and self.tactics.feed:
                position = self.tactics.feed.read(self.index, t-self.zero)
                if position and "self" in position.retired:
                    self.clear_discard_feedback()
                    self.finish_turn(verified=False)
                    self.log("discard_retired", "已确认自家退场，取消待核实的舍牌")
                    return
            self.discard_feedback(a, t, own)
            return
        # 接入手动立直选牌或复核期间界面已切换。不能把暗牌当成普通手牌，
        # 也不能把外部开启的选牌界面当作已执行的立直。
        if not self.declared and v.choosing_discard(a):
            if self.turn is not None:
                self.finish_turn()
            return
        packed = self.tactics.packed_size() if self.tactics and self.clicked is None else 0
        if packed:
            if own:
                self.call_progress = None
            elif self.passed_call(a, t, packed):
                return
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
            self.riichi_progress = None
        elif self.declared:
            if self.hold_declaration(a, t):
                self.holding_riichi = True
                self.gone = 0
                return
        elif self.turn is not None and a is not None and layout(a):
            options = buttons(a, include_pon=True)
            self.holding_riichi = "riichi" in options
            self.holding_light = (not options and self.clicked is None and self.last_light is not None
                                  and t - self.last_light <= .36)
            if self.holding_riichi or self.holding_light:
                self.gone = 0
                return
        pending_meld = self.meld_pending
        if own and not pending_meld:
            self.observe_discard(a, t, after_meld=bool(packed and not self.short_turn.after_meld
                                                       and self.turn is None and self.tactics.hand))
        elif not own and self.timer.phase != "call":
            if (self.turn is None and not packed and self.short_turn.last_light is not None
                    and t - self.short_turn.last_light > .36 and lit_opponent(a)):
                self.short_turn = ShortTurn()
            self.read_clock(a, t, None)
        if t >= self.frozen_until:
            self.exchange_active = False
        status = v.switches(a)
        desired = (True, True, self.level not in CALL_LEVELS)
        missing = [i for i, (on, wanted) in enumerate(zip(status, desired)) if on != wanted]
        if self.optional_switch(a, status, missing, own, t):
            return
        if t < self.frozen_until:
            return
        if self.tactics:
            self.tactics.refresh(self, t)
            if (
                self.level in CALL_LEVELS
                and self.tactics.position
                and "self" in self.tactics.position.retired
            ):
                if self.auto_win_at is not None:
                    self.finish_turn(verified=False)
                return
        if not own:
            if self.kan_size or (pending_meld and not packed):
                # 杠动画中会连续灭灯。保留预期余牌，直到补张或操作未成立。
                opts = buttons(a, include_pon=True)
                self.report_options(opts, a)
                if "win" in opts:
                    self.win(opts["win"])
                return
            self.gone += 1
            if self.gone >= 2 and self.tactics and self.turn is None and not packed:
                self.tactics.end_call_turn()
            if self.turn is not None and self.gone >= 2 and not packed:
                self.finish_turn(a, verified=False)
            if self.tactics:
                skipped = self.prompt_sent("skip")
                self.tactics.response(self, a, t, status)
                if ((self.tactics.skip_calls or self.level == DAGUO and getattr(self.w, "electron", False) is True)
                        and not skipped and self.prompt_sent("skip")):
                    keys = set(self.prompt_options)
                    opponent = keys & {"chi", "pon"} or (self.tactics.skip_calls and "kan" in keys)
                    if "skip" in keys and opponent and keys <= {"chi", "pon", "kan", "skip"}:
                        self._opponent_skip = self.prompt_probes["skip"]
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
        self.gone = 0
        if self.tactics:
            self.tactics.clear_prompt()
        if self.tactics:
            xs = self.tactics.layout(a, restored=restored) if restored else self.tactics.layout(a)
        else:
            xs = restored or layout(a)
        opts = buttons(a, include_pon=True) if self.level in CALL_LEVELS else buttons(a)
        if self._opponent_skip is not None and not pending_meld and not packed:
            self._begin_draw_prompt(a, xs, opts)
        self.report_options(opts, a)
        if "win" in opts:
            if t - self.last_special >= .3:
                self.win(opts["win"])
            return
        if pending_meld:
            if self.kan_size:
                # 暗杠手牌少三张，加杠张数不变，按新补张及剩余牌核对。
                ok = (self.tactics.commit_kan(a, xs) if self.tactics and self.tactics.kan
                      else len(xs) == self.kan_size - 3 and readable(read_hand(a, xs), len(xs)))
                if not ok:
                    recover_special(self, a, t, "kan", opts)
                    return
            elif self.meld_pending:
                if self.tactics.pending_call and self.tactics.pending_call.kind == "kan":
                    recover_special(self, a, t, "kan", opts)
                return
            if not xs:
                return
            confirmed = self.kan_size or self.tactics.hand and self.tactics.matches(xs)
            self.observe_discard(a, t, after_meld=bool(confirmed))
        if self.reserve_due and reserve_guard.respond(self, a, opts, t, xs):
            return
        if not self.decision_seconds and self.short_skip(opts):
            return
        if (not self.declared and not self.prompt_sent("skip") and t - self.last_skip > .4
                and self.reserve_skip(a, opts)):
            return
        if "uncertain" in opts:
            self.ordinary_layout = None
            return
        if not (xs or self.declared):
            return
        if self.turn is None:
            self.turn = t
            if self.w.random_mouse is True and not self.short_turn.after_meld:
                self.move_after = t + think_delay(web=getattr(self.w, "web_mode", False) is True)
            self.first = t if self.short_turn.after_meld else prev
            self.snapshot(a, "draw")
        if self.declared:
            if self.prompt_win:
                return
            if self.prompt_sent("reserve") and "skip" in opts:
                return
            if recover_special(self, a, t, "riichi", opts):
                return
            self.declare(a, t, opts)
            return
        if self.prompt_win or (not self.clicked and not opts and not self.resume_discard(a, t, xs)):
            return
        fast = not self.decision_seconds and not opts and not self.riichi_active and not self.clicked
        if t - self.last_special < (.10 if fast and self.last_special == self.last_skip else .6):
            return
        if fast and self.auto_win_at is None:
            self.urgent = self.w.urgent = True
            self.pick = self.short_turn.rescue(self, a, xs, t)
            if self.pick is None:
                return
        elif self.tactics and not self.clicked:
            if self.tactics.prepare(self, a, t, xs, opts):
                return
        # 副露成形也可能无役。只在独立摸牌、自动和开启且本巡没有出牌读秒时
        # 短暂等候。吃碰后的连牌不等，读秒出现立即放行，漏读也不能一直等。
        if (self.level in SOUL_LEVELS and not opts and len(xs) in (11, 8, 5, 2)
                and 55 <= xs[-1] - xs[-2] <= 65 and status[1] is True
                and not self.short_turn.clock_seen and t < self.turn + _OPEN_WIN_WAIT):
            current = self.tactics.hand if self.tactics.matches(xs) else ()
            if self.auto_win_at is not None or not readable(current, len(xs)):
                current = read_hand(a, xs, verify=True)
            if not readable(current, len(xs)):
                if self.auto_win_at is not None:
                    return
            elif tiles._complete(tiles._parse(current)[1], (len(xs) - 2) // 3):
                if self.auto_win_at is None:
                    self.auto_win_at = t
                    self.open_win_until = self.turn + _OPEN_WIN_WAIT
                    self.log("auto_win", "副露后摸入和牌形，暂候自动和牌或出牌读秒")
                return
        # 摸牌布局从门清变成副露（或反向变化）时，丢弃旧巡候选再读一帧。
        if self.open_win_until is not None or (
                self.level in SOUL_LEVELS and self.auto_win_at is not None and len(xs) < 14):
            self._clear_open_win()
            return
        # 门清自摸时仍可能亮灯、显示整手牌数秒。沿用本巡已读的牌，等待时再读新图。
        if not opts and len(xs) == 14 and a is not None and (
                status[1] is True or self.auto_win_at is not None):
            current = (self.tactics.hand if self.auto_win_at is None and self.tactics
                       and self.tactics.matches(xs) else read_hand(a, xs))
            if readable(current, 14):
                if tiles.closed_win(current):
                    if self.auto_win_at is None:
                        self.auto_win_at = t
                        self.log("auto_win", "检测到门清自摸牌形，等待自动和牌")
                    return
                if self.auto_win_at is not None and self.tactics:
                    self.tactics.clear_read()
            elif self.auto_win_at is not None:
                return
        self.auto_win_at = None
        if not self.clicked:
            for key in ("kan", "riichi"):
                if key in opts:
                    if self.special_tries >= 3 or not self.prompt_available(key):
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
                        # 以立直按钮回执开始计时。鼠标移动和复核可能比回合灯的明亮期更长。
                        self.special_started = self.last_special
                        self.recovery.shorten(self.last_special + 2.5)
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
        if opts and not self.clicked:
            if not self.prompt_misses:
                self.snapshot(a, "unknown_button")
                self.prompt_misses += 1
            return
        if self.clicked is not None and (t - self.clicked < 0.32 or self.attempts >= 4):
            return
        if not self.urgent and not self.attempts and not self.short_turn.after_meld:
            if self.move_after is not None:
                if self._wait_before_pick(t):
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
                # 独立房间测试入口没有 Match.advance，同样要看见发牌反馈才进入对局。
                if (self.exchange_active and not self.playing and not v.exchange(a)
                        and (self.exchange_submitted or self.pending_confirm is not None)
                        and (layout(a) or layout(a, packed=(13,)) or buttons(a, include_pon=True))):
                    self.confirm_response("已进入打牌阶段")
                    self.playing = True
                    self.exchange_submitted = False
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
    with decision_process.session(args.level):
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
