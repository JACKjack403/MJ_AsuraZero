"""接续用户手动选择的首局。每次只在确认整局完成后推进一次计数。"""

from time import perf_counter
import cv2
from window import Halt
from main import Session
from strategy import ORIGINAL
from river_log import Observer
import end_text
import rematch
import vision as v


class Match(Session):
    def __init__(self, w, record, emit, level=ORIGINAL):
        super().__init__(w, record, emit, level)
        self.title_key = None
        self.last_check = -10
        self.first_board = None
        self.resume_after = None
        self.ending_since = None
        self.ended = False
        self.requeued = False
        self.awaiting_next = False
        self.retry_replay_after = 0
        self.replay_seen = False
        self.last_board = None
        self.last_read = -10
        self.pending = None
        self.next_click = 0
        self.next_rematch_click = 0
        self.rematch_clicks = 0
        self.next_wait_log = 0
        self.next_prompt_log = 0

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
        self.w.click(*check)
        self.log("popup_ok", check)
        self.w.move(792, 356)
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
        if not v.controls(a):
            return False
        if v.match_name(a):
            return True
        patch = cv2.cvtColor(a[89:114, 6:151], cv2.COLOR_BGR2GRAY)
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

    def advance(self, a, t, prev):
        if self.requeued:
            return
        if (self.awaiting_next or self.ended) and self.confirm_rematch(a, t):
            return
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
            if self.seen:
                if self.ending_since is None:
                    self.ending_since = t
                    return
                if t - self.ending_since >= 0.15:
                    self.finish_turn()
                    self.playing = False
                    self.ended = True
                    self.snapshot(a, "end")
                    self.log("completed")
            return
        self.ending_since = None
        if self.on_table(a):
            self.last_board = t
            if self.first_board is None:
                self.first_board = t
                self.resume_after = t + 1.15
                return
            if not self.seen and t - self.first_board < 0.08:
                return
            if self.resume_after is not None:
                if v.exchange(a):
                    self.resume_after = None
                elif t >= self.resume_after and (not self.playing):
                    self.playing = True
                    self.index = 1
                    self.resume_after = None
                    self.emit("status", "已接入当前对局")
        elif not self.seen:
            self.first_board = None
            return
        super().step(a, t, prev)
        if self.seen:
            if self.awaiting_next:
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
        if not target:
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
        elif not end_text.lit(fresh, (x, y)) or (not v.result_page(fresh) and v.controls(fresh)):
            return
        target_area = (slice(max(0, y - 12), y + 13), slice(max(0, x - 26), x + 27))
        if cv2.absdiff(a[target_area], fresh[target_area]).mean() > 16:
            return
        self.snapshot(fresh, "result_button")
        self.act(x, y)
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
                raise Halt("收到停止指令")
            t = perf_counter()
            a = self.w.frame()
            self.grab = perf_counter() - t
            if stop.is_set():
                return False
            self.advance(a, t, prev)
            if self.playing and self.last_board == t and t >= self.frozen_until and not self.ended:
                observer.offer(a, self.index, t - self.zero)
            if self.ended and (not reported):
                reported = True
                self.emit("completed", position)
                self.emit("log", f"第 {position} 局已结束，目标 {target} 局。")
                if position >= target:
                    return True
                self.emit("status", "等待结算和续局按钮")
            if self.requeued:
                return True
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
            elif t - self.last_board > 90 or t - start > 2400:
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
            stop.wait(0.12 if not self.seen or waiting else 0.055)
        return False
