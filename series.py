"""接续用户手动选择的首局。每次只在确认整局完成后推进一次计数。"""

from collections import Counter
from time import perf_counter

import cv2

import end_text
import frame_reuse
import rematch
import vision as v
from buttons import AvatarCheck, avatar_check, buttons
from discard_recovery import DiscardRecovery
from handlayout import layout
from main import Session
from play_state import RoomState
from river_log import Observer
from strategy import DAGUO, ORIGINAL, SOUL_LEVELS
from table_identity import TableIdentity
from play_read import hand as read_hand, lit_opponent, offer_layout
from faces import crops
from window import ClientClosed, Halt, Interrupted, ManualStop, SceneChanged, Window


TABLE_WAIT = 180


class Match(Session):
    def __init__(self, w, record, emit, level=ORIGINAL):
        super().__init__(w, record, emit, level)
        self.title_key = None
        self.identity = TableIdentity()
        self.unread_since = None
        self.riichi_rest_sample = None
        self.room = RoomState()
        self.last_check = -10
        self.first_board = None
        self.resume_after = None
        self.reported_wait = set()
        self.ending_since = None
        self.ended = False
        self.requeued = False
        self.awaiting_next = False
        self.matching_at = None
        self.retry_replay_after = 0
        self.replay_seen = False
        self.finishing = False
        self.last_board = None
        self.last_read = -10
        self.pending = None
        self.blank_since = None
        self.next_click = 0
        self.next_rematch_click = 0
        self.rematch_deadline = None
        self.rematch_clicks = 0
        self.result_clicks = Counter()
        self.move_attempts = Counter()
        self.next_wait_log = 0
        self.next_prompt_log = 0
        self.notice = None
        self.next_notice = 0
        self.reward_reason = None
        self.reward_stale_until = None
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
        self.win_hint_until = -1
        self.effect_at = None
        self.recheck_table = False
        self.animation_since = None
        self.returning_at = None
        self.after_score = False
        self.dimmed_at = None
        self.dealt_at = None
        self.exchange_candidate = None
        self.opponent_sample = None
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

    # 暂停输入并记住中断时点。重连后若仍在原桌，应先辨认换牌或出牌进度，避免再次提交。
    def interrupt(self, t, reason):
        self.first_board = self.pending = self.notice = None
        self.rematch_deadline = self.reward_stale_until = self.exchange_stale_until = None
        self.identity = TableIdentity()
        self.title_key = self.unread_since = None
        if self.tactics and self.tactics.call_sent_at is None:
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
        self.after_score = False
        self.dealt_at = self.exchange_candidate = None
        self.motion_count = 0
        self.drop_actions()

    def drop_actions(self):
        # 不沿用转场前选中的牌、鸣牌按钮或尚未确认的立直操作。
        self.own_at = None
        self.recheck_table = True
        if self.pending_discard:
            self.log("unconfirmed", "画面中断，撤销待确认的出牌")
        # 动画会抹掉短时识别结果，但不会给同一手牌增加尝试次数。
        recovery = self.recovery
        kan_size, special_started = self.kan_size, self.special_started
        # 余牌已核实但尚未按下时，短暂转场不应丢掉吃碰方案或增加思考时间。
        keep = self.short_turn.after_meld and not self.sent_discard and not kan_size
        if keep:
            short, timer, turn, first = self.short_turn, self.timer, self.turn, self.first
        self.reset(after_meld=keep)
        if keep:
            self.short_turn, self.timer, self.turn, self.first = short, timer, turn, first
            if self.tactics:
                self.tactics.clear_read()
        if kan_size and not self.sent_discard:
            self.kan_size, self.special_started = kan_size, special_started
        self.opponent_sample = self.progress_sample = None
        if not self.sent_discard:
            self.recovery = recovery
            self.recovery.sample = None
        self.clear_forecast()
        if not self.exchange_active:
            self.tags = []
            self.selection_tries = 0
        self.frozen_until = -1
        if self.tactics:
            self.tactics.clear_prompt()
            self.tactics.call_read = None
            if not self.kan_size:
                self.tactics.kan = None
            # 已经发出的吃碰杠保留预期余牌和食替限制，不能重发按钮。
            if self.tactics.call_sent_at is None:
                self.tactics.pending_call = self.tactics.pending_claim = None
                self.tactics.pending_pon.clear()
            self.tactics.position = None

    def start_animation(self, t):
        if self.animation_since is None:
            self.animation_since = t
            # 演出重置本巡。仅给提醒保留已识别的自摸，不复用动作和牌位。
            if self.level in SOUL_LEVELS and self.auto_win_at is not None:
                self.win_hint_until = self.auto_win_at + 7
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
            self.returning_at = self.dealt_at = None
            if v.scoring_animation(a):
                self.after_score = True
            if (recent or self.motion_count >= 2 or self.after_score) and not end_text.dialog_bounds(a):
                self.start_animation(t)
            return self.animation_since is not None
        if self.animation_since is None:
            return False
        if moving or self.returning_at is None:
            self.returning_at = t
            self.dealt_at = None
            return True
        if t - self.returning_at < 0.08:
            return True
        # 计分演出后，庄家灯、14 张手牌和倒计时会先于换牌文字出现。
        # 等待明确的操作提示。若错过了换牌，完整手牌稳定后仍可接入。
        if (self.after_score and t - self.returning_at < 5
                and not v.exchange(a) and not buttons(a, include_pon=True)):
            if not (layout(a) or layout(a, packed=(13, 14))):
                self.dealt_at = None
                return True
            if self.dealt_at is None:
                self.dealt_at = t
            if t - self.dealt_at < .9:
                return True
        self.after_score = False
        self.dealt_at = None
        self.animation_since = self.returning_at = None
        self.log("animation_end")
        self.emit("status", "已核验牌桌，继续对局")
        return False

    def resumed(self, t):
        self.clear_help(t)
        self.recovering = None
        self.reloaded = False
        self.notice_clicks[end_text.RECONNECT] = 0
        self.move_attempts.pop(end_text.RECONNECT, None)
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

    def button_available(self, kind, clicks):
        # 移动后复核失败没有发出点击，也要限制同一按钮上的往返次数。
        return clicks < 3 and self.move_attempts[kind] < 5

    def reward_wait(self, reason):
        if reason != self.reward_reason:
            self.log("reward_wait", reason)
            self.reward_reason = reason

    def handle_notice(self, a, t):
        """通知不改变局数。正常牌桌不做文字识别，未知画面限频探测。"""
        if not (self.seen or self.awaiting_next):
            return False
        if t < self.next_notice:
            return self.notice is not None
        result = self.ended and getattr(self.w, "electron", False) is True
        if v.controls(a) and not end_text.dialog_bounds(a):
            if result:
                self.reward_wait("table_controls")
            self.notice = None
            self.reward_stale_until = None
            self.notice_clicks[end_text.REWARD] = 0
            self.move_attempts.pop(end_text.REWARD, None)
            self.retry_notice.pop(end_text.REWARD, None)
            self.next_notice = t + 0.55
            return False
        target = end_text.notice(a, electron_result=result, diagnose=self.reward_wait if result else None)
        previous = self.notice
        if result and target and previous != target:
            self.reward_reason = None
            if target[0] == end_text.REWARD:
                self.log("reward_candidate", target[1])
        if not target or target[0] != end_text.REWARD:
            self.reward_stale_until = None
        self.notice = target
        if not target:
            self.next_notice = t + 1.5
            return False
        self.pending = None
        if not self.ended:
            self.ending_since = None
        kind, point = target
        available = self.button_available(kind, self.notice_clicks[kind])
        self.next_notice = t + (.45 if available else 1.5)
        if result and kind == end_text.REWARD and not available:
            self.reward_wait("attempt_limit")
        if previous != target or t < self.retry_notice.get(kind, 0) or not available:
            return True

        self.move_attempts[kind] += 1
        if not self.actions.press(*point, notice=kind):
            if kind == end_text.REWARD and getattr(self.w, "stale_stage", None) == "reward":
                self.move_attempts[kind] -= 1
                if self.reward_stale_until is None:
                    self.reward_stale_until = perf_counter() + 30
            else:
                self.reward_stale_until = None
            self.notice = None
            return True
        self.reward_stale_until = None
        self.notice_clicks[kind] += 1
        self.clear_help(t)
        self.snapshot(a, "notice")
        self.log("notice", target)
        if kind == end_text.REWARD and self.ended and getattr(self.w, "electron", False) is True:
            t = perf_counter()
        self.retry_notice[kind] = t + (5 if kind == end_text.RECONNECT else 1.6)
        if kind == end_text.RECONNECT:
            self.interrupt(t, "已点击重连")
        else:
            self.emit("log", "已点击奖励通知空白处，继续检查画面。")
        return True

    def check_rematch_deadline(self):
        if self.rematch_deadline is not None and perf_counter() >= self.rematch_deadline:
            raise Halt("续局确认截图连续 30 秒未恢复，已取消点击，请检查结算页")

    # 此处核实续局弹窗。普通小局结束的确认按钮和任务奖励页各有独立的识别与复核条件。
    def confirm_rematch(self, a, t):
        """固定的四人东续局弹窗先于通用结算识别，只复核前景问题和确认按钮。"""
        probe = rematch.inspect(a)
        if not probe.foreground:
            self.rematch_deadline = None
            return False
        self.pending = None
        target = probe.point
        if not target:
            self.rematch_deadline = None
            if t >= self.next_prompt_log:
                self.log("rematch_wait", probe.detail)
                self.snapshot(a, "rematch_wait")
                self.next_prompt_log = t + 4
            return True
        self.check_rematch_deadline()
        if t < self.next_rematch_click or not self.button_available("rematch", self.rematch_clicks):
            return True
        self.next_rematch_click = t + .55
        fresh = self.w.frame()
        verified = rematch.inspect(fresh)
        check = verified.point
        if not check or max(abs(x - y) for (x, y) in zip(target, check)) > 6:
            self.rematch_deadline = None
            self.log("rematch_changed", (target, check, verified.detail))
            return True
        self.log("rematch_verified", (self.rematch_clicks + 1, check, verified.detail))
        self.snapshot(fresh, "rematch")
        def still_rematch(frame):
            current = rematch.inspect(frame).point
            return current and max(abs(x-y) for x, y in zip(current, check)) <= 6

        electron = getattr(self.w, "electron", False) is True
        verify = rematch.ConfirmCheck(check) if electron else still_rematch
        self.move_attempts["rematch"] += 1
        if not self.actions.press(*check, verify=verify):
            if electron and verify.stale:
                # 仅在 Electron 明确回执未发送按下时重读，不占移动失败和点击次数。
                self.move_attempts["rematch"] -= 1
                if self.rematch_deadline is None:
                    self.rematch_deadline = perf_counter() + 30
                    self.emit("log", "续局确认截图已过期，未点击，正在重新识别。")
                return True
            self.rematch_deadline = None
            self.log("rematch_changed", check)
            return True
        self.rematch_deadline = None
        self.rematch_clicks += 1
        self.clear_help(t)
        if self.matching_at is None:
            self.matching_at = t
        self.log("popup_ok", check)
        self.actions.rest()
        self.replay_seen = True
        # 慢识字不能吃掉已送达点击后的等待时间。
        self.next_rematch_click = (perf_counter() if electron else t) + 1.5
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
        if getattr(getattr(self.w, "layout", None), "uncertain", False) is True:
            return False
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
            return (bool(layout(frame) or layout(frame, packed=(13, 14))
                         or buttons(frame, include_pon=True))
                    and v.exchange_count(frame) is None)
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
        # 灯暗而且尚未按下时，保留同一手牌的失败记录。对手连续亮灯才解除。
        keep = (recovery.deadline is not None and self.clicked is None and not verified
                and frame is not None)
        if self.clicked is not None or verified:
            self.unread_since = None
        super().finish_turn(frame, verified=verified)
        if keep:
            self.recovery = recovery
        self.own_at = None
        self.missing_light = 0

    @property
    def passive_hand(self):
        return self.riichi_active or bool(
            self.tactics and self.tactics.position and "self" in self.tactics.position.retired
        )

    # 提醒用户和终止输入使用不同条件。清除提醒不代表动作成功，也不应重开出牌预算。
    def update_help(self, a, t, exchanging):
        # 在处理本帧后判断，避免刚完成动作时仍弹出旧提醒。
        if self.auto_win_at is not None:
            self.own_at = self.unread_since = None
            if self.open_win_until is None and t - self.auto_win_at >= 6:
                self.need_help("已识别门清自摸，等待自动和牌超过 6 秒，请检查牌桌。")
            else:
                self.clear_help(t)
            return
        own = (self.playing and not exchanging and t >= self.frozen_until
               and (self.holding_riichi or self.holding_light or v.own(a)))
        # 已立直或退场时，立直棒也可能被看成回合灯。有实际操作或回执时照常计时。
        if (own and self.passive_hand and self.turn is None and self.clicked is None
                and not (self.sent_discard or self.declared or self.meld_pending or self.kan_size)
                and not self.short_turn.clock_seen and self.timer.deadline is None
                and not layout(a) and not buttons(a, include_pon=True)):
            self.own_at = self.unread_since = None
            self.missing_light = 0
            own = False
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
        if (self.sent_discard and self.discard_expired and not (own and self.clicked is not None)
                and t - self.discard_limit >= 1):
            self.need_help("出牌后仍未确认余牌，已停止补点，正在核对下一巡。")
        elif (exchanging and self.exchange_active and not self.exchange_submitted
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
        elif own and self.declared and self.special_started is not None:
            if t - self.special_started >= 4:
                self.need_help("立直后已等待 4 秒，仍未确认选牌或返回，请检查牌桌。")
            else:
                self.clear_help(t)
        elif own and v.choosing_discard(a):
            # 中途接入的手动选牌由用户继续，暗下的手牌无需报读牌失败。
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

    def finish_auto_discard(self, a, t):
        """立直棒可能令回合灯常亮。连续核实自动摸切后的余牌才结束这一巡。"""
        previous, self.riichi_rest_sample = self.riichi_rest_sample, None
        if (not self.riichi_active or self.turn is None or not self.tactics
                or getattr(self.w, "electron", False) is not True
                or self.clicked is not None or self.sent_discard or self.pending_discard
                or self.declared or self.meld_pending or self.tactics.call_sent_at is not None
                or self.auto_win_at is not None or self.prompt_win or self.special_started is not None
                or self.recovery.deadline is not None or self.short_turn.clock_seen
                or self.timer.deadline is not None or self.exchange_active or t < self.frozen_until):
            return
        rest = self.tactics.rest_image
        if not rest or layout(a) or v.choosing_discard(a) or buttons(a, include_pon=True):
            return
        xs = layout(a, packed=(len(rest.xs),))
        if len(xs) != len(rest.xs):
            return
        labels = read_hand(a, xs, verify=True)
        if "?" in labels or not rest.aligned(xs, labels, draw=False):
            return
        if (previous and previous[0] == self.turn and previous[1] is rest
                and 0 < t - previous[2] <= 1.5):
            self.finish_turn(verified=False)
            self.unread_since = None
            self.log("riichi_auto_discard", len(xs))
        else:
            self.riichi_rest_sample = self.turn, rest, t

    # 例如七万打出后恰好又摸七万，单看牌名会混淆两巡。这里还要排除实际可操作的新布局。
    def verified_rest_only(self, a, t):
        """仅在普通读牌提醒到期时复核已确认的余牌，不结束巡次或授权操作。"""
        if (self.turn is not None or not self.tactics or not self.tactics.rest_image
                or getattr(self.w, "electron", False) is not True
                or not any(at is not None and t - at >= 2.5 for at in (self.own_at, self.unread_since))):
            return False
        if (not self.playing or self.exchange_active or self.clicked is not None or self.sent_discard
                or self.pending_discard or self.declared or self.meld_pending or self.special_started is not None
                or self.recovery.deadline is not None or self.short_turn.clock_seen or self.timer.deadline is not None
                or self.tactics.call_sent_at is not None or self.tactics.prompt or self.prompt_win
                or layout(a) or v.choosing_discard(a) or buttons(a, include_pon=True)):
            return False
        rest = self.tactics.rest_image
        frame, xs = offer_layout(a)
        if len(xs) != len(rest.xs):
            return False
        labels = read_hand(frame, xs, verify=True)
        # 仅消除出牌已确认后的误提醒。要求同一牌位出现新增高光，且原有笔画复核通过。
        # 不向手牌识别、选牌、点击或回执传递补读结果。
        if labels.count("?") == 1 and rest.aligned(xs, labels, draw=False):
            i = labels.index("?")
            patch = crops(frame, [xs[i]])[0]
            glare = (patch.min(axis=2) > 242) & (rest.patches[i].min(axis=2) < 205)
            if glare.sum() >= 10:
                labels = rest.restore(frame, xs, labels)
        return "?" not in labels and labels == rest.labels and rest.aligned(xs, labels, draw=False)

    def action_overdue(self, a, t):
        """连续确认对手换手并更新提醒。旧超时不屏蔽新帧和操作反馈。"""
        # 摊牌可能先清掉自摸状态，随后才出现演出或更新分数。只记原有提醒窗口，
        # 不重置出牌复核期限，也不延长自动和牌等待。
        electron_draw = self.level == DAGUO and getattr(self.w, "electron", False) is True
        if electron_draw and self.auto_win_at is not None:
            self.win_hint_until = self.auto_win_at + 7
        if (t < self.win_hint_until and not self.short_turn.clock_seen
                and not (self.sent_discard or self.meld_pending or self.declared or self.exchange_active)
                and (not electron_draw or (self.auto_win_at is None and self.timer.deadline is None
                                           and self.clicked is None and self.tactics.call_sent_at is None))
                and (v.own(a) or (electron_draw and not lit_opponent(a)
                                  and (self.recovery.deadline is not None or self.unread_since is not None)))
                and not layout(a) and not buttons(a, include_pon=True)):
            # 摊牌后计分时回合灯可能短暂亮起，没有可出的手牌。
            if electron_draw:
                self.opponent_sample = None  # 过场两侧的亮灯不能算连续两帧。
            self.own_at = self.unread_since = None
            self.clear_help(t)
            return True
        if self.auto_win_at is not None:
            self.unread_since = None
            return False
        if self.verified_rest_only(a, t):
            self.own_at = self.unread_since = None
            self.missing_light = 0
            self.clear_help(t)
            return True
        previous, self.opponent_sample = self.opponent_sample, None
        web = getattr(self.w, "web_mode", False) is True
        if not web and self.recovery.deadline is None:
            return False
        joining = (self.seen and self.first_board is not None and not self.exchange_active
                   and self.resume_after is not None and t >= self.resume_after)
        if (not (self.playing or joining) or self.round_closed or self.finished
                or self.sent_discard or self.clicked is not None or t < self.frozen_until):
            self.unread_since = None
            return False
        if self.declared or v.choosing_discard(a):
            # 已送达立直时按按钮回执计时，不能套用普通摸牌的识别期限。
            self.unread_since = None
            return False
        sent = self.tactics.call_sent_at if self.tactics else None
        opponent = lit_opponent(a) if sent is None else None
        if opponent and self.recovery.deadline is not None:
            if self.animation_since is None and self.on_table(a):
                same = (previous and previous[0] == opponent and 0 <= t - previous[1] <= 1.2
                        and previous[2] is self.recovery)
                if same and t - previous[1] >= .04:
                    self.recovery = DiscardRecovery()
                else:
                    self.opponent_sample = previous if same else (opponent, t, self.recovery)
            self.unread_since = None
            return False
        if not web:
            return False
        if (self.recovery.deadline is not None and t >= self.recovery.deadline
                and not (v.round_ok(a) or v.final_ok(a) or v.exchange(a) or lit_opponent(a))):
            self.need_help("出牌复核超时，已停止重选，等待清晰牌面。")
            return True
        if sent is not None:
            # 动画卡住与已经可操作却未出牌分开提醒。两种提醒均不触发快速出牌。
            start = self.turn if self.short_turn.after_meld and self.turn is not None else sent
            if t - start < 2.5:
                return False
            reason = "鸣牌后已等待 2.5 秒，正在复核手牌和可出牌位。"
        else:
            if self.passive_hand or opponent:
                self.unread_since = None
                return False
            if self.unread_since is None:
                if v.own(a) and v.controls(a) and not v.exchange(a):
                    self.unread_since = t
                return False
            if t - self.unread_since < (4 if self.turn is not None else 2.5):
                # 从未读清恢复到可选牌时，仍是同一巡。收到动作回执再收起提醒，
                # 避免 2.5 秒提醒刚消失，4 秒时又为同一件事提醒。
                return self.wait_hint and t - self.unread_since >= 2.5
            reason = ("轮到自己已等待 4 秒，仍未完成出牌，请检查牌桌。" if self.turn is not None
                      else "轮到自己已等待 2.5 秒，仍未识别可操作手牌，请检查牌桌。")
        if v.round_ok(a) or v.final_ok(a) or v.exchange(a):
            self.unread_since = None
            return False
        if not self.wait_hint and sent is not None:
            self.log("post_call_timeout", (self.tactics.packed_size(), bool(self.tactics.call_read),
                                           bool(self.tactics.after_pon), round(t-start, 3)))
        self.need_help(reason)
        return True

    def advance(self, a, t, prev):
        with frame_reuse.step(a) as frame:
            return self._advance(frame, t, prev)

    def _advance(self, a, t, prev):
        candidate, self.exchange_candidate = self.exchange_candidate, None
        if self.requeued:
            return
        if (self.awaiting_next or self.ended) and self.confirm_rematch(a, t):
            self.reward_stale_until = None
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
                # 断线前已经提交换牌时，标题消失还有可能只是三张牌正在飞回。
                self.playing = not self.exchange_active and not v.exchange(a)
                if self.playing:
                    self.index = max(1, self.index + int(self.round_closed))
                    self.round_closed = False
                self.finished = False
                self.resume_after = None if self.playing else t + .25
        if self.ended:
            # 直接出现四人东匹配询问时，不一定先经过“再来一局”按钮。
            if self.rematch_clicks and self.on_table(a) and not v.result_page(a):
                self.requeued = True
                self.log("rematch_table")
                return
            self.settle(a, t)
            return
        result = v.result_page(a)
        # 跨场时旧成绩页、弹窗和加载页都可能反复出现。
        # 新 Match 在这里消化残留画面，不能提前计为新场。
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
            if self.seen:
                if self.ending_since is None:
                    self.ending_since = t
                    return
                if t - self.ending_since >= 0.15:
                    self.identity = TableIdentity()
                    self.title_key = self.unread_since = None
                    self.animation_since = self.returning_at = None
                    self.finish_turn()
                    self.playing = False
                    self.ended = True
                    self.clear_help(t)
                    self.snapshot(a, "end")
                    self.log("completed")
            else:
                self.first_board = None
            return
        self.ending_since = None
        on_table = self.on_table(a)
        if on_table:
            self.dimmed_at = None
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
                self.after_score = False
                self.dealt_at = None
            elif not on_table and v.dimmed_table(a):
                # 结算遮罩下仍能看见旧灯和手牌轮廓。等待动画期间不计个人出牌时间。
                if self.dimmed_at is None:
                    self.dimmed_at = t
                    self.own_at = self.unread_since = None
                    self.clear_help(t)
                if t - self.dimmed_at < 15:
                    return
            elif self.animation_wait(a, t, on_table):
                if not self.after_score:
                    self.action_overdue(a, t)
                return
        if on_table:
            exchanging = v.exchange(a)
            if (exchanging and self.playing and not self.exchange_active
                    and (candidate is None or not 0 < t - candidate <= 1.5)
                    and v.exchange_count(a) is None and not v.exchange_waiting(a)):
                # 只有标题，先保留当前小局。下一帧仍在换牌再清空牌河和操作回执。
                self.exchange_candidate = t
                return
            check = avatar_check.get()
            if check is not None and (exchanging or check.reference is None):
                seat = None if exchanging else ("self" if v.own(a) else lit_opponent(a))
                check.observe(a, exchanging=exchanging and v.exchange_count(a) is not None, seat=seat)
            self.identity.remember(a)
            if not self.room.kind and t >= self.room.next_check:
                if self.room.observe(v.room_kind(a), t):
                    self.log("room_kind", self.room.kind)
                    self.emit("room", self.room.kind)
                    self.emit("log", f"已识别房间类型为{self.room.kind}。")
            self.last_board = t
            if self.first_board is None:
                self.first_board = t
                self.resume_after = t + 0.35
                return
            if not self.seen and t - self.first_board < 0.08:
                return
            if exchanging:
                self.begin_exchange(t)
                self.unread_since = None
                self.effect_at = None
                self.win_hint_until = -1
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
            self.check_confirm_timeout(t, transitioning=True)
            if self.confirm_expired:
                self.need_help("换牌确认仍未得到反馈，正在等待换牌完成。")
            return
        if self.sent_discard and not on_table and not (v.round_ok(a) or v.final_ok(a)):
            self.check_discard_timeout(t)
        was_closed = self.round_closed
        special = self.special_started is not None
        super().step(a, t, prev)
        if on_table and not exchanging and self.playing:
            self.finish_auto_discard(a, t)
        if special and self.special_started is None and self.turn is None:
            # 取消立直或杠后重新读普通手牌，不能沿用选牌阶段的等待时间。
            self.own_at = self.unread_since = None
            self.missing_light = 0
        if not self.action_overdue(a, t) and on_table:
            self.update_help(a, t, exchanging)
        if self.round_closed and not was_closed:
            self.identity = TableIdentity()
            self.title_key = None
            self.first_board = None
            self.resume_after = None
        if self.seen and self.awaiting_next:
            self.log("next_table", self.rematch_clicks)
            self.matching_at = None
            self.awaiting_next = False
            self.replay_seen = False
            self.result_clicks.clear()
            self.move_attempts.clear()
            self.rematch_clicks = 0
            self.next_click = 0
            self.last_read = -10

    @staticmethod
    def can_confirm(a):
        return v.result_page(a) or (v.yellow_confirm(a) and (not v.controls(a)))

    # 结算页可多次出现同一按钮。候选位置只用于定位，真正按下前仍需确认页面和按钮身份。
    def settle(self, a, t):
        """处理局间画面。只有验过新牌桌，才会开始新一局的计数。"""
        if self.requeued or t < self.next_click or t - self.last_read < 0.25:
            return
        self.last_read = t
        if not v.result_page(a) and v.controls(a) and (not end_text.dialog_bounds(a)):
            self.pending = None
            return
        target = end_text.button(a, allow_progress=True)
        if not target or target[0] == end_text.RECONNECT:
            self.pending = None
            return
        (text, (x, y)) = target
        if text == end_text.REPLAY:
            if self.awaiting_next and t < self.retry_replay_after:
                self.pending = None
                return
        elif text == end_text.PROGRESS_BLANK:
            if self.replay_seen or self.result_clicks[text]:
                self.pending = None
                return
        # 已选择续局也可能遇到任务确认。仍禁止点击普通结算的退出按钮。
        elif text not in (end_text.POPUP_OK, end_text.PROGRESS_OK) and (
            self.replay_seen or text not in end_text.NEXT or (not self.can_confirm(a)) or (y < 400)
        ):
            self.pending = None
            return
        # “确认/确定/继续”在同一页可能交替识别，不能靠文字或坐标抖动刷新次数。
        stage = "next" if text in end_text.NEXT else text
        if not self.button_available(stage, self.result_clicks[stage]):
            self.pending = None
            return
        previous = self.pending
        self.pending = target
        if text == end_text.PROGRESS_BLANK:
            # 等任务动画和迟到的确认按钮。插入其他页面后从头计时。
            if previous != target or self.blank_since is None:
                self.blank_since = t
            if t - self.blank_since < 4:
                return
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
            current = end_text.button(fresh, allow_progress=True)
            if current and current[0] == end_text.REPLAY:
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
                if getattr(self.w, "electron", False) is not True or not end_text.rank_effect_only(
                    fresh, latest, target
                ):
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
        def still_result(frame, current):
            # 移动途中可能弹出四人东询问，此时背景仍能读到“再来一局”。
            if rematch.inspect(frame).foreground:
                return False
            if (not current or current[0] != text
                    or max(abs(x-current[1][0]), abs(y-current[1][1])) > 6):
                return False
            if text == end_text.POPUP_OK:
                return bool(end_text.dialog_bounds(frame) and end_text.lit(frame, (x, y)))
            if text == end_text.REPLAY:
                return end_text.lit(frame, (x, y)) and (not v.controls(frame) or v.result_page(frame))
            return self.can_confirm(frame) and not end_text.dialog_bounds(frame)

        self.next_click = t + 1.35
        self.move_attempts[stage] += 1
        if getattr(self.w, "electron", False) is True:
            verify = end_text.ResultCheck(still_result)
        else:
            def verify(frame):
                return still_result(frame, end_text.button(frame, allow_progress=True))
        if not self.actions.act(x, y, verify=verify):
            self.log("result_changed", text)
            return
        self.result_clicks[stage] += 1
        self.clear_help(t)
        if text == end_text.REPLAY:
            self.replay_seen = True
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
            self.retry_replay_after = t + 5
            if self.matching_at is None:
                self.matching_at = t
            self.log("popup_ok", (x, y))
            self.emit("log", "已确认局间弹窗。")
            return
        if text in (end_text.PROGRESS_OK, end_text.PROGRESS_BLANK):
            self.log("progress_confirm" if text == end_text.PROGRESS_OK else "progress_blank", (x, y))
            self.emit("log", f"已点击{text}，继续查找续局按钮。")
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

    # 观察线程属于这一场，退出时先收尾，不能把上一桌的识别缓存交给下一桌。
    def run_game(self, position, target, stop):
        observer = Observer(self.folder, self.emit, record=self.record)
        observer.connect(self.tactics)
        recover_draw = self.level == DAGUO and getattr(self.w, "electron", False) is True
        token = avatar_check.set(AvatarCheck(recover_draw=recover_draw) if self.level in SOUL_LEVELS else None)
        try:
            return self._run_game(position, target, stop, observer)
        finally:
            avatar_check.reset(token)
            observer.close()

    def _run_game(self, position, target, stop, observer):
        start = prev = perf_counter()
        self.grab = 0
        self.awaiting_next = position > 1
        self.replay_seen = self.awaiting_next
        self.retry_replay_after = start + 5
        if self.awaiting_next:
            self.log("await_rematch", (position, target))
        reported = False
        initial_failures = 0
        players_at = stalled_at = opponent_at = seat = None

        def check_wait(now):
            if matching and now - queued_at >= TABLE_WAIT:
                raise Halt("等待续局匹配或新牌桌已达 180 秒，请检查当前画面。")
            if any(at is not None and now - at >= TABLE_WAIT for at in (players_at, opponent_at, stalled_at)):
                raise Halt("等待同桌玩家或牌桌画面恢复已达 180 秒，请检查当前画面。")

        while not stop.is_set():
            if (self.folder / "stop").exists():
                raise ManualStop("收到停止指令")
            t = perf_counter()
            # 续局确认和已交换牌分别计时，正常轮询、截图重试或重复确认不能续期。
            matching = self.awaiting_next or self.matching_at is not None
            queued_at = self.matching_at if self.matching_at is not None else start
            if self.exchange_submitted and not self.ended:
                if players_at is None:
                    players_at = t
            else:
                players_at = None
            check_wait(t)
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
            # 仅外层被动等候可以重试。点击前的截图、己方读秒和手动接管不借用等待时限。
            waiting = (getattr(self.w, "electron", False) is True and self.recovering is None
                       and (matching or players_at is not None or opponent_at is not None))
            try:
                if waiting:
                    try:
                        a = self.w.frame(waiting=True)
                    except ClientClosed:
                        raise
                    except Interrupted as exc:
                        # 只在局内明确等待对手的首次取图中断时提前请求新帧。
                        # 连续失败仍按原间隔退避，换牌、结算与跨桌等待沿用原流程。
                        quick = (stalled_at is None and opponent_at is not None and self.playing
                                 and not self.ended and not matching and players_at is None)
                        if stalled_at is None:
                            stalled_at = t
                            if not self.seen:
                                self.first_board = None
                            self.pending = self.notice = None
                            self.rematch_deadline = self.reward_stale_until = self.exchange_stale_until = None
                            self.log("wait_capture_retry", str(exc))
                            self.emit("status", "等待画面恢复，暂不操作")
                        stop.wait(.08 if quick else .85)
                        continue
                    # 取图可能跨过截止时间。保留原采集起点，避免少算下一次操作耗时。
                    if stop.is_set():
                        return False
                    arrived = perf_counter()
                    check_wait(arrived)
                    if stalled_at is not None:
                        self.log("wait_capture_resumed", round(arrived - stalled_at, 2))
                        self.emit("status", "截图已恢复，重新核验画面")
                        stalled_at = None
                else:
                    a = self.w.frame()
                initial_failures = 0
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
                with frame_reuse.captured(a):
                    self.advance(a, t, prev)
                # 只对明确在等对手的空档放宽取图等待。提示出现或换手立即结束这段等待。
                current = None
                if (getattr(self.w, "electron", False) is True and self.playing and not self.ended
                        and self.last_board == t and self.turn is None and not self.sent_discard
                        and not self.declared and not self.prompt_options and not self.meld_pending
                        and not (self.tactics and self.tactics.prompt)):
                    current = lit_opponent(a)
                if current != seat:
                    seat = current
                    opponent_at = t if current else None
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
                    # 入桌前偶发取图失败只撤销这次核验，不能借此跳过首桌检查。
                    initial_failures += 1
                    if isinstance(exc, ClientClosed) or initial_failures >= 3 or t - start >= 180:
                        raise
                    self.first_board = self.resume_after = self.title_key = None
                    self.identity = TableIdentity()
                    self.log("capture_retry", initial_failures)
                    prev = t
                    stop.wait(.4)
                    continue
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
            animation = ((self.animation_since is not None and t - self.animation_since < 30)
                         or (self.dimmed_at is not None and t - self.dimmed_at < 15))
            if (self.seen and self.matching_at is None and not animation and not self.wait_hint
                    and t - max(start, self.progress_at) > 10):
                self.snapshot(a, "waiting_screen")
                if self.tactics and self.tactics.prompt and self.last_board == t:
                    reason = self.tactics.prompt.issue or "按钮或牌面复核未通过"
                    self.need_help(f"鸣牌提示未处理，{reason}，请检查牌桌。")
                else:
                    self.need_help("连续 10 秒未能识别下一步操作，请检查游戏弹窗或网络。")
            if not self.seen and not self.awaiting_next and t - max(start, self.progress_at) > 45:
                self.need_help("等待修罗牌桌超过 45 秒，请检查是否已进入对局或仍在匹配。")
            elif not self.seen and t - start > 4 and position == 1:
                if getattr(getattr(self.w, "layout", None), "uncertain", False) is True:
                    reason = "已找到左侧操作栏，正在核对计分盘与牌桌比例"
                elif end_text.dialog_bounds(a):
                    reason = "前景弹窗遮挡牌桌"
                elif not v.controls(a):
                    reason = "左侧操作栏暂未读清" if v.toolbar(a) else "等待牌桌和左侧操作栏出现"
                else:
                    reason = "正在核验修罗之战标题"
                if reason not in self.reported_wait:
                    self.reported_wait.add(reason)
                    self.log("waiting_table", reason)
                    self.log("table_evidence", {
                        "glyphs": v.toolbar(a), "switches": v.switches(a),
                        "title": v.title_evidence(a)[0],
                        "toggle": round(v.score(a, "toggle", 7, 271), 3),
                    })
                    self.emit("log", reason + "，将继续核验。")
                    self.emit("status", reason + "，暂不点击。")
            if self.ended:
                if self.matching_at is None and t - self.ending_since > 60:
                    self.snapshot(a, "missing_replay")
                    raise Halt("未识别到续局按钮，已停止。请检查结算页。")
            elif not self.seen:
                if not self.awaiting_next and t - start > TABLE_WAIT:
                    raise Halt("等待修罗之战牌桌超时，请先手动匹配")
            # 排名页第一帧恰好到达超时线时，让下一帧完成终局复核。
            elif (t - self.last_board > 90 and self.ending_since is None
                  and players_at is None and not self.exchange_submitted) or t - start > 2400:
                self.snapshot(a, "unknown")
                raise Halt("牌桌状态长时间没有更新，已停止")
            if (self.record and self.wait_hint and self.playing and self.last_board == t
                    and not self.ended and observer.debug_frames):
                observer.debug_frames.offer(a, self.index, t - self.zero, "attention")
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
