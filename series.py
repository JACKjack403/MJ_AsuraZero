"""接续用户手动选择的首局。每次只在确认整局完成后推进一次计数。"""

from time import perf_counter

import cv2

import end_text
import rematch
import vision as v
from buttons import buttons
from discard_recovery import DiscardRecovery
from handlayout import layout
from main import Session
from play_state import RoomState
from river_log import Observer
from strategy import ORIGINAL
from table_identity import TableIdentity
from play_read import lit_opponent
from window import ClientClosed, Halt, Interrupted, ManualStop, SceneChanged, Window


class Match(Session):
    def __init__(self, w, record, emit, level=ORIGINAL):
        super().__init__(w, record, emit, level)
        self.title_key = None
        self.identity = TableIdentity()
        self.unread_since = None
        self.room = RoomState()
        self.last_check = -10
        self.first_board = None
        self.resume_after = None
        self.reported_wait = False
        self.ending_since = None
        self.ended = False
        self.requeued = False
        self.awaiting_next = False
        self.retry_replay_after = 0
        self.replay_seen = False
        self.finishing = False
        self.last_board = None
        self.last_read = -10
        self.pending = None
        self.next_click = 0
        self.next_rematch_click = 0
        self.rematch_clicks = 0
        self.next_wait_log = 0
        self.next_prompt_log = 0
        self.notice = None
        self.next_notice = 0
        self.notice_clicks = {end_text.REWARD: 0, end_text.RECONNECT: 0}
        self.retry_notice = {}
        self.recovering = None
        self.reloaded = False
        self.wait_client = False
        self.still = None
        self.sample_at = self.changed_at = 0
        self.wait_hint = False
        self.progress_at = 0
        self.scene = None
        self.motion_count = 0
        self.effect_at = None
        self.recheck_table = False
        self.animation_since = None
        self.returning_at = None
        self.own_at = None
        self.missing_light = 0

    def need_help(self, reason):
        if not self.wait_hint:
            self.wait_hint = True
            self.log("manual_attention", reason)
            self.emit("attention", reason)

    def clear_help(self, t):
        self.progress_at = t
        if self.wait_hint:
            self.wait_hint = False
            self.emit("recovered", None)

    def check_desktop(self, a, t):
        # 桌面只看现有截图。相同画面重试期间不再发送原来的按键。
        if not self.seen or not self.playing or self.ended or t < self.sample_at:
            return
        self.sample_at = t + 0.75
        sample = a[::8, ::8]
        if self.still is None or cv2.norm(sample, self.still, cv2.NORM_INF):
            self.changed_at = t
            self.still = sample.copy()
        elif t - self.changed_at >= 15 and self.on_table(a):
            raise Interrupted("客户端画面长时间未更新")

    def interrupt(self, t, reason):
        self.first_board = self.pending = self.notice = None
        self.identity = TableIdentity()
        self.title_key = self.unread_since = None
        if self.tactics:
            self.tactics.end_call_turn()
        if not self.ended:
            self.ending_since = None
        if self.recovering is not None:
            return
        self.recovering = t
        self.log("interrupted", reason)
        self.emit("status", "连接中断，等待恢复")
        self.emit("log", f"{reason}。保留当前进度，最多等待 120 秒。")
        self.animation_since = self.returning_at = self.scene = None
        self.motion_count = 0
        self.drop_actions()

    def drop_actions(self):
        # 不沿用转场前选中的牌、鸣牌按钮或尚未确认的立直操作。
        self.own_at = None
        self.recheck_table = True
        if self.pending_discard:
            self.log("unconfirmed", "画面中断，撤销待确认的出牌")
        self.reset()
        self.clear_forecast()
        if not self.exchange_active:
            self.tags = []
        self.selection_tries = 0
        self.switch_count = 0
        self.frozen_until = -1
        if self.tactics:
            self.tactics.clear_prompt()
            self.tactics.kan = self.tactics.call_read = None
            # 已经发出的吃碰只保留预期余牌及期限，不能重发按钮。
            if self.tactics.call_sent_at is None:
                self.tactics.pending_call = self.tactics.pending_claim = None
                self.tactics.pending_pon.clear()
            self.tactics.position = None

    def start_animation(self, t):
        if self.animation_since is None:
            self.animation_since = t
            self.drop_actions()
            self.log("animation_wait")
            self.emit("status", "画面正在切换，等待牌桌或结算")

    def animation_wait(self, a, t, on_table):
        sample = v.scene_sample(a)
        moving = v.scene_moved(self.scene, sample)
        self.scene = sample
        self.motion_count = self.motion_count + 1 if moving else 0
        recent = self.effect_at is not None and 0 <= t - self.effect_at < 2
        if on_table and recent and moving and self.motion_count >= 2:
            # 演出开始时游戏标题和侧栏可能仍然可见。
            self.start_animation(t)
        if not on_table:
            self.own_at = None
            self.returning_at = None
            if (recent or self.motion_count >= 2 or v.scoring_animation(a)) and not end_text.dialog_bounds(a):
                self.start_animation(t)
            return self.animation_since is not None
        if self.animation_since is None:
            return False
        if moving or self.returning_at is None:
            self.returning_at = t
            return True
        if t - self.returning_at < 0.08:
            return True
        self.animation_since = self.returning_at = None
        self.log("animation_end")
        self.emit("status", "已核验牌桌，继续对局")
        return False

    def resumed(self, t):
        self.clear_help(t)
        self.recovering = None
        self.reloaded = False
        self.notice_clicks[end_text.RECONNECT] = 0
        self.retry_notice.pop(end_text.RECONNECT, None)
        self.last_board = t
        self.log("resumed")
        self.emit("log", "已重新核验游戏画面，继续原任务。")
        if self.ended or self.awaiting_next:
            if self.ended:
                self.ending_since = t
            self.emit("status", "等待结算和续局按钮")
        else:
            self.emit("status", "已恢复当前对局")

    def handle_notice(self, a, t):
        """通知不改变局数。正常牌桌不做文字识别，未知画面限频探测。"""
        if not (self.seen or self.awaiting_next):
            return False
        if t < self.next_notice:
            return self.notice is not None
        if v.controls(a) and not end_text.dialog_bounds(a):
            self.notice = None
            self.notice_clicks[end_text.REWARD] = 0
            self.retry_notice.pop(end_text.REWARD, None)
            self.next_notice = t + 0.55
            return False
        target = end_text.notice(a)
        previous = self.notice
        self.notice = target
        if not target:
            self.next_notice = t + 1.5
            return False
        self.pending = None
        if not self.ended:
            self.ending_since = None
        kind, point = target
        self.next_notice = t + (1.5 if self.notice_clicks[kind] >= 3 else 0.45)
        if (
            previous != target
            or t < self.retry_notice.get(kind, 0)
            or self.notice_clicks[kind] >= 3
        ):
            return True

        if not self.actions.press(*point, notice=kind):
            self.notice = None
            return True
        self.notice_clicks[kind] += 1
        self.clear_help(t)
        self.snapshot(a, "notice")
        self.log("notice", target)
        self.retry_notice[kind] = t + (5 if kind == end_text.RECONNECT else 1.6)
        if kind == end_text.RECONNECT:
            self.interrupt(t, "已点击重连")
        else:
            self.emit("log", "已点击奖励通知空白处，继续检查画面。")
        return True

    def confirm_rematch(self, a, t):
        """固定的四人东续局弹窗先于通用结算识别，只复核前景问题和确认按钮。"""
        probe = rematch.inspect(a)
        if not probe.foreground:
            return False
        self.pending = None
        target = probe.point
        if not target:
            if t >= self.next_prompt_log:
                self.log("rematch_wait", probe.detail)
                self.snapshot(a, "rematch_wait")
                self.next_prompt_log = t + 4
            return True
        if t < self.next_rematch_click:
            return True
        fresh = self.w.frame()
        verified = rematch.inspect(fresh)
        check = verified.point
        if not check or max(abs(x - y) for (x, y) in zip(target, check)) > 6:
            self.log("rematch_changed", (target, check, verified.detail))
            return True
        self.rematch_clicks += 1
        self.log("rematch_verified", (self.rematch_clicks, check, verified.detail))
        self.snapshot(fresh, "rematch")
        def still_rematch(frame):
            current = rematch.inspect(frame).point
            return current and max(abs(x-y) for x, y in zip(current, check)) <= 6

        if not self.actions.press(*check, verify=still_rematch):
            self.log("rematch_changed", check)
            return True
        self.clear_help(t)
        self.log("popup_ok", check)
        self.actions.rest()
        self.replay_seen = False
        self.next_rematch_click = t + 1.5
        self.next_click = t + 1.35
        self.retry_replay_after = t + 5
        self.emit(
            "log",
            "已点击四人东匹配确认，等待新牌桌。"
            if self.rematch_clicks == 1
            else "匹配确认仍在，已重新核验并点击。",
        )
        return True

    def on_table(self, a):
        if not v.controls(a) or end_text.dialog_bounds(a):
            return False
        if (self.seen and self.first_board is not None and not self.round_closed and not self.finished
                and not self.ended and not self.awaiting_next and self.recovering is None
                and self.identity.continues(a, self)):
            return True
        if v.match_name(a):
            return True
        if (not self.seen or self.round_closed or self.recovering is not None) and self.identity.consensus(a):
            return True
        patch = cv2.cvtColor(a[85:141, 6:155], cv2.COLOR_BGR2GRAY)
        if self.title_key is not None:
            return cv2.matchTemplate(patch, self.title_key, cv2.TM_CCOEFF_NORMED)[0, 0] > 0.73
        if not self.seen and perf_counter() - self.last_check > 1.25:
            self.last_check = perf_counter()
            if end_text.title(a):
                self.title_key = patch.copy()
                return True
        return False

    def verify_table(self, a):
        return self.first_board is not None and self.on_table(a)

    def ready_to_resume(self, frame, t):
        if self.pending_confirm is not None:
            # 短暂遮住换牌提示、手牌仍在飞入时不能据此认定成功。
            return bool(layout(frame) or layout(frame, packed=(13, 14))
                        or buttons(frame, include_pon=True))
        # 发牌、两次结算确认之间也会显示桌面。先等换牌、摸牌灯或行动提示。
        # 中途接入且暂时无操作时，给发牌动画留出时间，再接管公开信息。
        # 换牌提示消失后，庄家灯会在三张牌飞回前亮起。此时手中仅有 11 张连牌。
        if self.exchange_active and not self.playing and t - self.resume_after < 5:
            if ((v.own(frame) or layout(frame, packed=(11,))) and not layout(frame)
                    and not buttons(frame, include_pon=True)):
                return False
        return (self.playing or self.exchange_active or (v.own(frame) and bool(layout(frame)))
                or bool(buttons(frame, include_pon=True))
                or (t - self.first_board >= 4.5 and not self.round_closed))

    def finish_turn(self, frame=None, *, verified=None):
        recovery = self.recovery
        # 灯暗而且尚未按下时，保留同一手牌的失败记录。对手亮灯才解除。
        keep = (recovery.deadline is not None and self.clicked is None and not verified
                and frame is not None and not lit_opponent(frame))
        if self.clicked is not None or verified:
            self.unread_since = None
        super().finish_turn(frame, verified=verified)
        if keep:
            self.recovery = recovery
        self.own_at = None
        self.missing_light = 0

    def update_help(self, a, t, exchanging):
        # 在处理本帧后判断，避免刚完成动作时仍弹出旧提醒。
        own = (self.playing and not exchanging and t >= self.frozen_until
               and (self.holding_riichi or self.holding_light or v.own(a)))
        if own:
            self.missing_light = 0
            if self.own_at is None:
                self.own_at = self.turn if self.turn is not None else t
            elif self.turn is not None and self.turn > self.own_at:
                # 能读到完整手牌之后才开始计算思考时间。
                self.own_at = self.turn
        elif self.own_at is not None:
            self.missing_light += 1
            if self.playing and not exchanging and self.missing_light < 2:
                return
            self.own_at = None
        if (exchanging and self.exchange_active and not self.exchange_submitted
                and self.exchange_issue and t - self.last_exchange >= 2.5
                and not v.exchange_waiting(a)):
            self.need_help(f"换牌已等待 2.5 秒，{self.exchange_issue}，请检查牌桌。")
        elif own and self.clicked is not None:
            # 点击后的出牌动画、理牌和余牌复核单独计时。重试不能无限延期。
            if t - self.own_at >= 6 or (t - self.clicked >= 2.5 and not (
                    self.pending_discard and self.pending_discard.remaining_matches(a))):
                self.need_help("已点击出牌，仍未确认牌桌响应，请检查牌桌。")
            else:
                self.clear_help(t)
        elif own and self.turn is None and t - self.own_at >= 2.5:
            self.need_help("轮到自己已等待 2.5 秒，仍未识别可操作手牌，请检查牌桌。")
        elif own and t - self.own_at >= 4:
            self.need_help("轮到自己已等待 4 秒，仍未完成出牌，请检查牌桌。")
        elif self.tactics and self.tactics.prompt and not exchanging and not own:
            # 牌桌仍可见不等于鸣牌提示已处理，不能每帧刷新进度时间。
            if t - self.zero - self.tactics.prompt.started >= 10:
                self.need_help("鸣牌提示已等待 10 秒，请检查舍牌和可选操作。")
        else:
            self.clear_help(t)

    def action_overdue(self, a, t):
        """不借用会在暗帧、动画、识别重试时重置的计时器。"""
        if getattr(self.w, "web_mode", False) is not True:
            return False
        joining = (self.seen and self.first_board is not None and not self.exchange_active
                   and self.resume_after is not None and t >= self.resume_after)
        if (not (self.playing or joining) or self.round_closed or self.finished
                or self.sent_discard or self.clicked is not None or t < self.frozen_until):
            self.unread_since = None
            return False
        sent = self.tactics.call_sent_at if self.tactics else None
        if sent is None and self.recovery.deadline is not None and lit_opponent(a):
            self.recovery = DiscardRecovery()
            self.unread_since = None
            return False
        if (self.recovery.deadline is not None and t >= self.recovery.deadline
                and not (v.round_ok(a) or v.final_ok(a) or v.exchange(a) or lit_opponent(a))):
            self.need_help("出牌复核已到安全时限，停止尝试，请手动接管。")
            return True
        if sent is not None:
            if t - sent < 2.5:
                return False
            reason = "吃碰后已等待 2.5 秒，仍未出牌，请手动接管。"
        else:
            if (self.riichi_active or lit_opponent(a)
                    or (self.tactics and self.tactics.position and "self" in self.tactics.position.retired)):
                self.unread_since = None
                return False
            if self.unread_since is None:
                if v.own(a) and v.controls(a) and not v.exchange(a):
                    self.unread_since = t
                return False
            if t - self.unread_since < (4 if self.turn is not None else 2.5):
                return False
            reason = ("轮到自己已等待 4 秒，仍未完成出牌，请检查牌桌。" if self.turn is not None
                      else "轮到自己已等待 2.5 秒，仍未识别可操作手牌，请检查牌桌。")
        if v.round_ok(a) or v.final_ok(a) or v.exchange(a):
            self.unread_since = None
            return False
        if not self.wait_hint and sent is not None:
            self.log("post_call_timeout", (self.tactics.packed_size(), bool(self.tactics.call_read),
                                           bool(self.tactics.after_pon), round(t-sent, 3)))
        self.need_help(reason)
        return True

    def advance(self, a, t, prev):
        if self.requeued:
            return
        if (self.awaiting_next or self.ended) and self.confirm_rematch(a, t):
            return
        if self.handle_notice(a, t):
            return
        if not self.seen or self.round_closed or self.recovering is not None:
            self.identity.observe_title(a, t)
        if self.recovering is not None:
            if v.result_page(a) or v.round_ok(a):
                self.resumed(t)
            elif self.ended or self.awaiting_next:
                if not self.on_table(a):
                    action = end_text.button(a)
                    if not action or action[0] == end_text.RECONNECT:
                        return
                self.resumed(t)
            elif not self.on_table(a):
                self.first_board = None
                return
            elif self.first_board is None:
                self.first_board = t
                return
            elif t - self.first_board < 0.15:
                return
            else:
                self.resumed(t)
                self.playing = not v.exchange(a)
                if self.playing:
                    self.index = max(1, self.index + int(self.round_closed))
                    self.round_closed = False
                self.finished = False
                self.resume_after = None
        if self.ended:
            self.settle(a, t)
            return
        result = v.result_page(a)
        if self.awaiting_next:
            if result or end_text.dialog_bounds(a) or (not self.on_table(a)):
                self.first_board = None
                if t >= self.next_wait_log:
                    state = (
                        "dialog" if end_text.dialog_bounds(a) else "result" if result else "loading"
                    )
                    self.log("await_table", state)
                    self.next_wait_log = t + 8
                self.settle(a, t)
                return
            self.pending = None
        if result:
            self.identity = TableIdentity()
            self.title_key = self.unread_since = None
            self.animation_since = self.returning_at = None
            if self.seen:
                if self.ending_since is None:
                    self.ending_since = t
                    return
                if t - self.ending_since >= 0.15:
                    self.finish_turn()
                    self.playing = False
                    self.ended = True
                    self.clear_help(t)
                    self.snapshot(a, "end")
                    self.log("completed")
            return
        self.ending_since = None
        if self.action_overdue(a, t):
            return
        on_table = self.on_table(a)
        # 确认后标题和左栏可能比「等待中」先消失。此时只允许读反馈。
        if (self.exchange_active and (self.pending_confirm is not None or self.exchange_submitted)
                and v.exchange_waiting(a)):
            if not self.exchange_submitted:
                self.confirm_response("等待中")
                self.emit("status", "已提交换牌，等待其他玩家。")
                self.emit("log", "识别到换牌等待画面，不再点击。")
            self.resume_after = t + .25
            self.clear_help(t)
            return
        if self.seen and self.playing:
            if (not on_table or self.animation_since is not None) and (
                v.round_ok(a) or v.final_ok(a)
            ):
                self.animation_since = self.returning_at = None
            elif self.animation_wait(a, t, on_table):
                return
        if on_table:
            self.identity.remember(a)
            if not self.room.kind and t >= self.room.next_check:
                if self.room.observe(v.room_kind(a), t):
                    self.log("room_kind", self.room.kind)
                    self.emit("room", self.room.kind)
                    self.emit("log", f"已识别房间类型为{self.room.kind}。")
            self.last_board = t
            exchanging = v.exchange(a)
            if self.first_board is None:
                self.first_board = t
                self.resume_after = t + 0.35
                return
            if not self.seen and t - self.first_board < 0.08:
                return
            if exchanging:
                self.begin_exchange(t)
                self.effect_at = None
                # 中途接入时换牌可能已由用户提交。提示消失后仍要能进入打牌状态。
                if not self.playing:
                    self.resume_after = t + 0.45
                if v.exchange_waiting(a) and not self.exchange_submitted:
                    self.confirm_response("等待中")
                    self.emit("status", "已提交换牌，等待其他玩家。")
                    self.emit("log", "识别到换牌等待画面，不再点击。")
            elif ((self.resume_after is not None and t >= self.resume_after
                   or self.resume_after is None and self.pending_confirm is not None)
                  and self.ready_to_resume(a, t)):
                self.resume_after = None
                if self.pending_confirm is not None:
                    self.confirm_response("已进入打牌阶段")
                if not self.playing:
                    self.playing = True
                    self.index = max(1, self.index + int(self.round_closed))
                    self.round_closed = False
                    if not self.exchange_submitted:
                        self.emit("status", "已接入当前对局")
            if self.exchange_submitted and not exchanging and self.playing:
                self.exchange_submitted = False
                self.emit("status", "换牌结束，已接入对局。")
        elif not self.seen:
            self.first_board = None
            return
        if self.pending_confirm is not None and not (on_table and exchanging):
            self.check_confirm_timeout(t, transitioning=not v.exchange(a))
            return
        if self.sent_discard and not on_table and not (v.round_ok(a) or v.final_ok(a)):
            self.check_discard_timeout(t)
        was_closed = self.round_closed
        super().step(a, t, prev)
        if on_table:
            self.update_help(a, t, exchanging)
        if self.round_closed and not was_closed:
            self.identity = TableIdentity()
            self.title_key = None
            self.first_board = None
            self.resume_after = None
        if self.seen and self.awaiting_next:
            self.log("next_table", self.rematch_clicks)
            self.awaiting_next = False
            self.replay_seen = False
            self.next_click = 0
            self.last_read = -10

    @staticmethod
    def can_confirm(a):
        return v.result_page(a) or (v.yellow_confirm(a) and (not v.controls(a)))

    def settle(self, a, t):
        """处理局间画面。只有验过新牌桌，才会开始新一局的计数。"""
        if self.requeued or t < self.next_click or t - self.last_read < 0.25:
            return
        self.last_read = t
        if not v.result_page(a) and v.controls(a) and (not end_text.dialog_bounds(a)):
            self.pending = None
            return
        target = end_text.button(a)
        if not target or target[0] == end_text.RECONNECT:
            self.pending = None
            return
        (text, (x, y)) = target
        if text == end_text.REPLAY:
            if self.awaiting_next and t < self.retry_replay_after:
                self.pending = None
                return
            self.replay_seen = True
        elif text != end_text.POPUP_OK and (
            self.replay_seen or text not in end_text.NEXT or (not self.can_confirm(a)) or (y < 400)
        ):
            self.pending = None
            return
        previous = self.pending
        self.pending = target
        tolerance = 18 if text == end_text.REPLAY else 6
        if (
            not previous
            or text != previous[0]
            or abs(x - previous[1][0]) > tolerance
            or (abs(y - previous[1][1]) > 6)
        ):
            return
        self.pending = None
        fresh = self.w.frame()
        if text != end_text.REPLAY:
            current = end_text.button(fresh)
            if current and current[0] == end_text.REPLAY:
                self.replay_seen = True
                self.pending = current
                return
            if not current or current[0] != text:
                return
            if text != end_text.POPUP_OK and (not self.can_confirm(fresh)):
                return
            if max(abs(x - current[1][0]), abs(y - current[1][1])) > 6:
                return
            latest = self.w.frame()
            if text == end_text.POPUP_OK:
                bounds = end_text.dialog_bounds(latest)
                if not (bounds and end_text.lit(latest, (x, y))):
                    return
                (left, top, width, _) = bounds
                body = (slice(top + 9, y - 24), slice(left + 25, left + width - 25))
                if (
                    y <= top + 33
                    or cv2.blur(cv2.absdiff(fresh[body], latest[body]), (32, 16)).max() > 45
                ):
                    return
            elif not self.can_confirm(latest) or end_text.dialog_bounds(latest):
                return
            span = (
                slice(left + 12, left + width - 12)
                if text == end_text.POPUP_OK
                else slice(max(0, x - 265), x + 266)
            )
            row = (slice(y - 16, y + 17), span)
            change = cv2.absdiff(fresh[row], latest[row])
            if cv2.blur(change, (52, 20)).max() > 42:
                return
            fresh = latest
        else:
            current = end_text.button(fresh)
            if (not current or current[0] != end_text.REPLAY
                    or max(abs(x-current[1][0]), abs(y-current[1][1])) > 7
                    or not end_text.lit(fresh, (x, y))
                    or (not v.result_page(fresh) and v.controls(fresh))):
                return
        target_area = (slice(max(0, y - 12), y + 13), slice(max(0, x - 26), x + 27))
        if cv2.absdiff(a[target_area], fresh[target_area]).mean() > 16:
            return
        self.snapshot(fresh, "result_button")
        def still_result(frame):
            current = end_text.button(frame)
            return (current and current[0] == text
                    and max(abs(x-current[1][0]), abs(y-current[1][1])) <= 6
                    and (text == end_text.POPUP_OK or not v.controls(frame) or v.result_page(frame)))

        if not self.act(x, y, verify=still_result):
            self.log("result_changed", text)
            return
        self.clear_help(t)
        self.next_click = t + 1.35
        if text == end_text.REPLAY:
            if self.awaiting_next:
                self.retry_replay_after = t + 5
                self.log("replay_retry")
                self.emit("log", "续局页仍在，已重试续局。")
                return
            self.requeued = True
            self.log("replay")
            self.emit("log", "已选择续局，等待匹配确认或新牌桌。")
            return
        if text == end_text.POPUP_OK:
            self.replay_seen = False
            self.retry_replay_after = t + 5
            self.log("popup_ok", (x, y))
            self.emit("log", "已确认局间弹窗。")
            return
        self.log("final_ok", text)

    def finish_progress(self, frame, stop):
        """已达目标，只短暂等待可能迟到的任务进度页，绝不进入续局。"""
        self.finishing = True
        previous = None
        for attempt in range(8):
            if stop.is_set() or (self.folder / "stop").exists():
                return
            if attempt:
                if stop.wait(.28):
                    return
                frame = self.w.frame()
            point = end_text.progress_confirm(frame)
            if point and previous and max(abs(x-y) for x, y in zip(previous, point)) <= 6:
                def verify(fresh):
                    target = end_text.progress_confirm(fresh)
                    return bool(target and max(abs(x-y) for x, y in zip(point, target)) <= 6)

                if self.actions.press(*point, verify=verify):
                    self.log("progress_confirm", point)
                    self.emit("log", "已点击任务进度页的确认按钮。")
                else:
                    self.log("progress_changed", point)
                return
            previous = point

    def run_game(self, position, target, stop):
        observer = Observer(self.folder, self.emit)
        observer.connect(self.tactics)
        try:
            return self._run_game(position, target, stop, observer)
        finally:
            observer.close()

    def _run_game(self, position, target, stop, observer):
        start = prev = perf_counter()
        self.grab = 0
        self.awaiting_next = position > 1
        self.retry_replay_after = start + 5
        if self.awaiting_next:
            self.log("await_rematch", (position, target))
        reported = False
        while not stop.is_set():
            if (self.folder / "stop").exists():
                raise ManualStop("收到停止指令")
            t = perf_counter()
            if self.recovering is not None and t - self.recovering >= 120:
                raise Halt("等待恢复超时，请检查网络和游戏登录状态")
            if self.recovering is not None and t - self.recovering >= 12:
                self.need_help("连接仍未恢复，请检查网络和游戏画面。助手正在等待重连。")
            if self.wait_client:
                self.w.check_cancel()
                if not self.w.focused():
                    stop.wait(0.5)
                    continue
                self.wait_client = False
            try:
                a = self.w.frame()
                self.grab = perf_counter() - t
                if stop.is_set():
                    return False
                if getattr(self.w, "web_mode", False) is not True:
                    self.check_desktop(a, t)
                if self.recheck_table:
                    observer.recalibrate(t - self.zero)
                    self.recheck_table = False
                effect = getattr(observer, "last_effect", None)
                if isinstance(effect, tuple) and effect[0] == self.index:
                    self.effect_at = self.zero + effect[1]
                self.advance(a, t, prev)
                idle_time = 0
                if getattr(self.w, "web_mode", False) is True and not stop.is_set():
                    self.w.idle_motion(a, t)
                elif isinstance(self.w, Window) and not stop.is_set():
                    idle_started = perf_counter()
                    self.w.idle_motion(self, a, t)
                    idle_time = perf_counter() - idle_started
            except SceneChanged:
                self.start_animation(t)
                prev = t
                stop.wait(0.12)
                continue
            except Interrupted as exc:
                if not (self.seen or self.awaiting_next):
                    raise
                self.interrupt(t, str(exc))
                if isinstance(exc, ClientClosed):
                    self.w.hwnd = None
                    self.wait_client = True
                    self.emit("status", "请重新打开雀魂并回到原对局")
                    self.need_help("客户端已关闭，请在两分钟内重新打开雀魂，回到原修罗对局。")
                elif (
                    not self.reloaded
                    and self.playing
                    and not self.ended
                    and t - self.recovering >= 8
                    and getattr(self.w, "web_mode", False) is True
                ):
                    self.reloaded = True
                    self.emit("log", "画面仍无响应，尝试刷新一次专用网页。")
                    self.w.reload()
                stop.wait(0.85)
                continue
            if self.recovering is not None:
                prev = t
                stop.wait(0.4)
                continue
            if self.playing and self.last_board == t and t >= self.frozen_until and not self.ended:
                observer.offer(a, self.index, t - self.zero)
            if self.ended and (not reported):
                reported = True
                self.emit("completed", position)
                self.emit("log", f"第 {position} 局已结束，目标 {target} 局。")
                if position >= target:
                    try:
                        self.finish_progress(a, stop)
                    except Halt as exc:
                        # 局数已经核实。可选的进度页取图失败时不重试、不再点击。
                        self.log("progress_unavailable", type(exc).__name__)
                        self.emit("log", "目标局数已完成，未能继续确认任务进度页。")
                    return True
                self.emit("status", "等待结算和续局按钮")
            if self.requeued:
                return True
            animation = self.animation_since is not None and t - self.animation_since < 30
            if self.seen and not animation and not self.wait_hint and t - max(start, self.progress_at) > 10:
                self.snapshot(a, "waiting_screen")
                if self.tactics and self.tactics.prompt and self.last_board == t:
                    reason = self.tactics.prompt.issue or "按钮或牌面复核未通过"
                    self.need_help(f"鸣牌提示未处理，{reason}，请检查牌桌。")
                else:
                    self.need_help("连续 10 秒未能识别下一步操作，请检查游戏弹窗或网络。")
            if not self.seen and t - max(start, self.progress_at) > 45:
                self.need_help("等待修罗牌桌超过 45 秒，请检查是否已进入对局或仍在匹配。")
            elif not self.seen and not self.reported_wait and t - start > 4 and position == 1:
                self.reported_wait = True
                reason = "未识别到修罗之战标题" if v.controls(a) else "未识别到左侧操作栏"
                self.log("waiting_table", reason)
                self.emit("log", reason + "，继续等待。请检查是否已入桌、界面是否被遮挡。")
                self.emit("status", reason + "，暂不点击。")
            if self.ended:
                if t - self.ending_since > 60:
                    self.snapshot(a, "missing_replay")
                    raise Halt("未识别到续局按钮，已停止。请检查结算页。")
            elif not self.seen:
                if t - start > 180:
                    if self.awaiting_next:
                        self.snapshot(a, "waiting_next")
                        raise Halt("等待续局确认或新牌桌超时，请检查当前画面。")
                    raise Halt("等待修罗之战牌桌超时，请先手动匹配")
            # 排名页第一帧恰好到达超时线时，让下一帧完成终局复核。
            elif (t - self.last_board > 90 and self.ending_since is None) or t - start > 2400:
                self.snapshot(a, "unknown")
                raise Halt("牌桌状态长时间没有更新，已停止")
            if self.record and self.seen and t - self.shot_at > 1:
                self.snapshot(a)
            prev = t
            if getattr(self.w, "web_mode", False) is True:
                # 限制整轮频率，扣除抓图、推理耗时，不追补过期帧。
                interval = self.w.interval(self, t)
                stop.wait(max(0.01, interval - (perf_counter() - t)))
                continue
            # 新策略在等待他家出牌时降低截屏频率，轮到自己再恢复。
            waiting = self.tactics and self.turn is None and not self.ended
            delay = 0.12 if not self.seen or waiting else 0.055
            stop.wait(max(.005, delay - idle_time))
        return False
