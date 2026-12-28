"""网页截图和输入。只操作专用 page，绝不回退到桌面输入。"""

from ctypes.wintypes import POINT
import random
from math import hypot
from time import monotonic, perf_counter

import cv2
import numpy as np

import end_text
import idle_motion
from reserve_guard import ReserveCheck
import rematch
import vision as v
from buttons import buttons, safe_to_skip
from action_recovery import BACK
from play_read import lit_opponent
from room import score
from strategy import CALL_LEVELS
from web_session import VIEW, decode_view, emergency
from web_layout import TableLayout
from window import SIZE, Halt, Interrupted, SceneChanged, _validate_point, click_plan

# 用实测牌面上沿 y=593 对齐读牌模板 (约 y=468)，鼠标走相反映射。
TOP = 9
HEIGHT = VIEW[1] - 2 * TOP
BOUNDS = (0, TOP, VIEW[0], HEIGHT)


def _curve(start, end, bounds, speed=1.0):
    """二次贝塞尔曲线，随机选择弯曲方向、弧度和用时。"""
    dx, dy = end.x - start.x, end.y - start.y
    distance = hypot(dx, dy)
    if distance < 6:
        return
    left, top, width, height = bounds
    along = random.uniform(0.35, 0.65)
    bend = random.choice((-1, 1)) * random.uniform(0.10, 0.30)
    cx = min(left + width - 1, max(left, start.x + along * dx - bend * dy))
    cy = min(top + height - 1, max(top, start.y + along * dy + bend * dx))
    duration = min(0.19, 0.06 + 0.16 * distance / width) * random.uniform(0.85, 1.1)
    duration /= speed
    steps = min(10, max(4, round(duration / 0.019)))
    for i in range(1, steps):
        t = i / steps
        t = t * t * (3 - 2 * t)  # 起步和接近目标时减速
        s = 1 - t
        x = s * s * start.x + 2 * s * t * cx + t * t * end.x
        y = s * s * start.y + 2 * s * t * cy + t * t * end.y
        yield POINT(round(x), round(y)), duration / steps


def point(x, y):
    _validate_point(x, y)
    return POINT(round(x * VIEW[0] / SIZE[0]), TOP + round(y * HEIGHT / SIZE[1]))


def normalize(raw, page=None):
    # Electron 从专用窗口传来未经压缩的 BGR 图像。
    if isinstance(raw, np.ndarray) and raw.ndim == 3:
        if raw.shape != (VIEW[1], VIEW[0], 3) or raw.dtype != np.uint8:
            raise Halt("Electron 截图尺寸异常")
        img = raw
    else:
        img = decode_view(raw, page)
    return cv2.resize(img[TOP : TOP + HEIGHT], SIZE, interpolation=cv2.INTER_LINEAR)


def _near(a, b, radius=7):
    return b is not None and max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= radius


def is_lobby(frame):
    # 网页样本的“友人场”分数约 0.65。这里仅作否决，不据此点击。
    return score(frame, "friend", 566, 353, 16) > 0.54


_DARK_LAMP = "移动后自家回合灯未亮"


def discard_gate(match, frame, target, right):
    if match is None or not match.seen or match.ended or match.awaiting_next:
        return "未核验当前对局"
    if is_lobby(frame):
        return "检测到大厅"
    if right or target[1] != 502 or not 55 <= target[0] <= 860:
        return "出牌坐标或鼠标按键无效"
    if not match.on_table(frame):
        if end_text.dialog_bounds(frame):
            return "检测到前景弹窗"
        return "牌桌连续性未通过" if v.controls(frame) else "未检测到操作栏"
    if v.exchange(frame):
        return "仍在换牌阶段"
    if not v.own(frame):
        return _DARK_LAMP
    return None


# 网页输入按动作类型检查允许区域和当前牌桌。鼠标坐标落在游戏视口内只能证明没有越界。
def allowed(match, frame, target, discard=False, right=False, *, verify=None):
    """移动后在新帧确认目标。大厅、断线页和无法辨认的遮罩默认无操作。"""
    if discard:
        return verify is not None and not discard_gate(match, frame, target, right) and verify(frame)
    if match is None or is_lobby(frame):
        return False
    x, y = target
    if match.ended or (match.awaiting_next and not match.seen):
        if discard or right:
            return False
        if getattr(match, "finishing", False):
            return match.ended and verify is not None and _near(target, end_text.progress_confirm(frame))
        if isinstance(verify, rematch.ConfirmCheck):
            return target == verify.target and verify(frame)
        check = rematch.inspect(frame)
        if check.foreground:
            return _near(target, check.point)
        # 续局入口只允许出现在已核实的结算流程中，禁用大厅区域的点击。
        if v.controls(frame) and not v.result_page(frame):
            return False
        result = (verify.read(frame) if isinstance(verify, end_text.ResultCheck)
                  else end_text.button(frame, allow_progress=True))
        if not result or not _near(target, result[1]):
            return False
        word = result[0]
        if word in (end_text.PROGRESS_OK, end_text.PROGRESS_BLANK):
            return verify is not None and (word == end_text.PROGRESS_OK or not match.replay_seen)
        if word == end_text.POPUP_OK:
            return bool(end_text.dialog_bounds(frame) and end_text.lit(frame, target))
        if word == end_text.REPLAY:
            return end_text.lit(frame, target)
        return word in end_text.NEXT and match.can_confirm(frame) and y >= 400
    if not match.seen:
        return False
    if (
        not discard
        and not right
        and x >= 710
        and y >= 450
        and (_near(target, v.round_ok(frame)) or (target == (833, 496) and v.final_ok(frame)))
    ):
        return True
    if not match.on_table(frame):
        return False
    if y == 503:
        return x in match.tags and v.exchange(frame) and not v.exchange_waiting(frame)
    if target == BACK:
        return bool(match.declared) and verify is not None and not right and v.own(frame)
    if (
        target == (618, 414)
        and not right
        and ((v.selected(frame) and not v.exchange_waiting(frame))
             or (bool(match.declared) and v.action_ok(frame)))
    ):
        return True
    if x == 19 and y in (284, 315, 345):
        i = (284, 315, 345).index(y)
        state = v.switches(frame)[i]
        return state is not None and state != (True, True, match.level not in CALL_LEVELS)[i]
    opts = buttons(frame, include_pon=True)
    if "win" in opts:
        return not right and _near(target, opts["win"])
    if isinstance(verify, ReserveCheck):
        # 只有这个调用仍会复核金色读秒及实际动作，普通输入不放宽。
        return (not right and verify.session is match and target == verify.target
                and verify.matches(opts))
    if _near(target, opts.get("skip")):
        return safe_to_skip(opts)
    if "uncertain" in opts:
        return False
    if right:
        return False
    # 移动期间提示可能切换，吃、碰、杠按钮也可能复用同一坐标。
    tactics = getattr(match, "tactics", None)
    if tactics is not None and match.level in CALL_LEVELS:
        call = tactics.pending_call
        if call or tactics.kan:
            expected = call.kind if call else "kan"
            return "win" not in opts and _near(target, opts.get(expected))
    # 普通立直、杠等必须由发起者核对原动作，单凭坐标重合不能授权。
    return verify is not None and any(_near(target, p) for p in opts.values())


class WebWindow:
    web_mode = True

    def __init__(self, browser, stop, *, random_mouse=True, show_pointer=False):
        self.browser = browser
        self.electron = getattr(browser, "electron", False) is True
        self.stop = stop
        self.random_mouse = random_mouse
        self.match = None
        self.pos = getattr(browser, "last_position", None) or point(792, 356)
        self.last = None
        self.changed = self.sampled = 0.0
        self.bad_frames = 0
        self.lobby_since = None
        self.layout = TableLayout()
        self.pointer = None
        self.urgent = False
        self.next_idle = None
        self.discard_rejection = None
        if show_pointer and getattr(browser, "hwnd", None):
            from web_pointer import Pointer

            self.pointer = Pointer(browser.hwnd)

    def check(self):
        if self.stop.is_set() or (getattr(self.browser, "input_locked", False) is not True and emergency()):
            self.stop.set()
            raise Halt("已按要求停止网页操作")
        self.browser.check()

    def _wait(self, seconds):
        if seconds > 0:
            self.stop.wait(seconds)
        self.check()

    def frame(self, *, waiting=False):
        while True:
            frame = self._read_frame(waiting)
            if frame is not None:
                return frame
            # 超过采样间隔再取图，避免未重采样的旧画面进入点击复核。
            self._wait(.75)

    def _read_frame(self, waiting):
        from playwright.sync_api import TimeoutError as CaptureTimeout

        self.check()
        if self.pointer:
            self.pointer.show(self.pos)
        try:
            if waiting and self.electron:
                matching = self.match is not None and (
                    self.match.awaiting_next or getattr(self.match, "matching_at", None) is not None)
                raw = self.browser.capture(waiting=True, matching=matching)
            else:
                raw = self.browser.capture()
        except CaptureTimeout as exc:
            self.check()
            raise Interrupted("网页截图超时") from exc
        self.check()
        raw_view = normalize(raw, self.browser.page)
        before = self.layout.mapping
        a = self.layout.align(raw_view)
        if before != self.layout.mapping and self.match is not None:
            self.match.log("table_alignment", self.layout.mapping)
        now = monotonic()
        if self.match is not None and (is_lobby(a) or (a is not raw_view and is_lobby(raw_view))):
            # 大厅模板仅作否决。单帧命中同样禁止输入，连续命中才终止任务。
            if self.lobby_since is None:
                self.lobby_since = now
            if now - self.lobby_since >= .5:
                raise Halt("当前在大厅，请先手动匹配修罗首局。网页不会点击大厅入口")
            raise SceneChanged("疑似大厅，等待复核")
        self.lobby_since = None
        if now - self.sampled >= 0.7:
            self.sampled = now
            patch = a[::8, ::8]
            if self.last is None or not np.array_equal(patch, self.last):
                self.changed = now
                self.last = patch.copy()
            elif now - self.changed > 15 and (self.match is None or self.match.on_table(a)):
                # 双帧恢复后网络画面仍可能静止。局内先只读重试，避免触发网页重载。
                # 匹配和同桌等待仍由外层的 180 秒期限控制。
                if (self.electron and not waiting and self.match is not None
                        and self.match.seen and self.match.playing and not self.match.ended
                        and not self.match.awaiting_next and getattr(self.match, "matching_at", None) is None):
                    if now - self.changed >= 30:
                        raise Halt("游戏画面连续 30 秒未更新，已交还手动操作")
                    return None
                raise Interrupted("网页画面长时间未更新")
            self.bad_frames = self.bad_frames + 1 if patch.max() < 15 else 0
            if self.bad_frames >= 3:
                raise Interrupted("网页连续黑屏")
        return a

    def reload(self):
        from playwright.sync_api import TimeoutError as NavigationTimeout

        self.check()
        if self.pointer:
            self.pointer.close()
        try:
            self.browser.page.reload(wait_until="commit", timeout=5000)
        except NavigationTimeout:
            # 请求可能仍会完成，交给下一帧复核，不重复发刷新请求。
            pass
        self.check()
        self.last = None
        self.bad_frames = 0
        self.layout = TableLayout()

    @staticmethod
    def interval(match, now):
        if match.ended or match.awaiting_next:
            return 0.32
        if not match.seen:
            return 0.42 if match.first_board is None else 0.10
        if match.frozen_until > now:
            return 0.25
        if not match.playing or match.turn is not None:
            return 0.09
        return 0.135 if match.level in CALL_LEVELS else 0.22

    def _send(self, pt):
        self.check()
        if not (0 <= pt.x < VIEW[0] and TOP <= pt.y < TOP + HEIGHT):
            raise Halt("轨迹超出网页")
        self.browser.page.mouse.move(pt.x, pt.y)
        self.pos = self.browser.last_position = pt
        if self.pointer:
            self.pointer.show(pt)

    def destination(self, x, y):
        _validate_point(x, y)
        sx, sy = self.layout.mapping.source(x, y)
        if not (0 < sx < SIZE[0]-.5 and 0 < sy < SIZE[1]-.5):
            raise SceneChanged("目标不在当前可见牌桌内")
        return point(sx, sy)

    def move(self, x, y, settle=0.025):
        self.next_idle = None
        dest = self.destination(x, y)
        if self.random_mouse:
            deadline = monotonic()
            # 换牌与出牌的移动保留弧线，减少额外帧等待。
            speed = 1.8 if 495 <= y <= 509 or (x, y) == (792, 356) else 1.0
            if self.urgent:
                speed = 5.0
            for pt, delay in _curve(self.pos, dest, BOUNDS, speed):
                deadline += delay
                if monotonic() > deadline + delay:
                    continue  # 浏览器阻塞时跳过到期的中间点，终点始终发送。
                self._send(pt)
                # 浏览器已花在移动上的时间从等待中扣除。
                self._wait(deadline - monotonic())
        self._send(dest)
        self._wait(settle)

    def idle_motion(self, frame, t):
        if self.layout.uncertain:
            return
        origin = self.layout.mapping.inverse(self.pos.x * SIZE[0] / VIEW[0],
                                             (self.pos.y - TOP) * SIZE[1] / HEIGHT)
        idle_motion.advance(self, self.match, frame, t, origin, buttons,
                            lambda x, y: self._send(self.destination(x, y)), web=True)

    def _wait_for_light(self, frame, target, mapping):
        """只在本巡首次按下前原位等灯。每次都重新核实牌桌，不延长选牌期限。"""
        match = self.match
        if (match.turn is None or match.sent_discard is not None or match.clicked is not None
                or match.last_light is None or match.last_light < match.turn):
            return frame, _DARK_LAMP
        until = perf_counter() + (.16 if self.urgent else .36)
        for deadline in (match.timer.deadline, match.recovery.deadline):
            if deadline is not None:
                until = min(until, deadline - .12)
        if match.short_turn.after_meld:
            until = min(until, match.turn + 2.5)
        for _ in range(6):
            if (lit_opponent(frame) or buttons(frame, include_pon=True)
                    or perf_counter() + .04 >= until):
                break
            self._wait(.04)
            frame = self.frame()
            if self.layout.uncertain or self.layout.mapping != mapping:
                return frame, "等待亮灯时牌桌位置变化"
            reason = discard_gate(match, frame, target, False)
            if perf_counter() >= until:
                return frame, "等待亮灯超过复核期限"
            if reason != _DARK_LAMP:
                return frame, reason
        return frame, _DARK_LAMP

    # 移动、重新取图、复核和按键是分开的步骤。坐标变换或目标页面变化后需要放弃原计划。
    def click(self, x, y, right=False, discard=False, *, notice=None, exchange=False, verify=None):
        self.stale_stage = None
        target = (int(x), int(y))
        if not self.match or not (self.match.seen or self.match.awaiting_next):
            raise Halt("未确认修罗对局，禁止点击")
        px, py, settle, hold, pause = click_plan(*target, discard, self.random_mouse,
                                                 urgent=self.urgent, web=True)
        switch = x == 19 and y in (284, 315, 345)
        if discard:
            self.discard_rejection = None
            # 紧急出牌也要给游戏留出识别悬停和按住状态的时间。
            settle, hold, pause = max(.035, settle), max(.070, hold), max(.035, pause)
        if switch or exchange:
            px, py = target
            settle, hold, pause = .055, .085, .065
        if self.layout.uncertain:
            return False
        mapping = self.layout.mapping
        self.move(px, py, settle)
        fresh = self.frame()
        if self.layout.uncertain or self.layout.mapping != mapping:
            return False
        if switch and verify is None:
            return False
        if exchange and (
            target != (618, 414) or not v.selected(fresh) or v.exchange_waiting(fresh)
        ):
            return False
        accepted = True
        stage = None
        if notice is not None:
            result = self.electron and getattr(self.match, "ended", False) is True
            if result and notice == end_text.REWARD:
                stage = "reward"
                # 全宽礼物识字慢时提前留出 100ms 传输余量。快速路径仍直接走按下前检查。
                started = perf_counter()
            if right or discard or end_text.notice(fresh, electron_result=result) != (notice, target):
                if stage == "reward":
                    self.match.log("reward_target_changed", target)
                return False
            if stage == "reward" and (
                (target == end_text.REWARD_BLANK and self.match.reward_stale_until is not None)
                or perf_counter() - started >= (.85 if target == end_text.REWARD_BLANK else .95)
            ):
                latest = self.frame()
                if (self.layout.uncertain or self.layout.mapping != mapping
                        or not (np.array_equal(latest, fresh)
                                or end_text.same_reward_banner(fresh, latest, target))):
                    self.match.log("reward_frame_changed", target)
                    return False
        elif discard:
            reason = discard_gate(self.match, fresh, target, right)
            if reason == _DARK_LAMP and verify is not None:
                fresh, reason = self._wait_for_light(fresh, target, mapping)
            if reason:
                self.discard_rejection = reason, fresh
            accepted = not reason and verify is not None and verify(fresh)
        else:
            accepted = allowed(self.match, fresh, target, right=right, verify=verify) and (
                verify is None or verify(fresh))
        if not accepted:
            if fresh[::8, ::8].max() < 15:
                raise Interrupted("操作时网页黑屏，已取消本次点击")
            if end_text.notice(fresh):
                raise Interrupted("操作时出现前景通知，已取消本次点击")
            if self.match.playing and not self.match.ended and not end_text.dialog_bounds(fresh):
                if v.round_ok(fresh) or v.result_page(fresh) or (
                    not v.controls(fresh)
                    and v.scene_moved(getattr(self.match, "scene", None), v.scene_sample(fresh))
                ):
                    raise SceneChanged("画面切换，取消待执行操作")
            # 移动期间标题、按钮或牌面消失只否决本次操作。下一轮从新帧重新决策。
            if switch or exchange or verify is not None:
                return False
            raise Halt("网页目标已变化，已取消本次点击并停止。请检查牌桌")
        # 结算识字偶尔慢于 Electron 的 950ms 限制。用刚取到的画面复核原目标，
        # 不复用旧帧授权，变化时直接交还外层限次识别。
        settlement = self.electron and isinstance(verify, end_text.ResultCheck)
        if settlement:
            latest = self.frame()
            if (self.layout.uncertain or self.layout.mapping != mapping or is_lobby(latest)
                    or (v.controls(latest) and not v.result_page(latest))
                    or not verify.unchanged(latest)):
                return False
        self.check()
        # 原版仅在“跳过”使用右键。网页改点已核验的跳过按钮，避免浏览器菜单。
        mouse = self.browser.page.mouse
        if self.electron and isinstance(verify, rematch.ConfirmCheck):
            if self.match.rematch_deadline is not None:
                # 慢识字后以新截图授权。像素有变化时在新图上重读完整问题和按钮。
                latest = self.frame()
                if (self.layout.uncertain or self.layout.mapping != mapping
                        or not (np.array_equal(fresh, latest) or verify(latest))):
                    return False
                self.match.check_rematch_deadline()
            stage = "rematch"
        elif (self.electron and not discard and not right and notice is None
              and getattr(self.match, "exchange_active", False) is True
              and (exchange or (y == 503 and callable(verify) and x in self.match.tags))):
            stage = "exchange"
            until = self.match.exchange_stale_until
            if until is not None and perf_counter() >= until:
                raise Halt("换牌截图连续 30 秒未能恢复，请检查牌桌")
        if settlement:
            if mouse.down(button="left", settlement=True) is False:
                # 未按下，不松开、不沿用旧坐标。由结算流程限次重读并复核目标。
                self.match.log("result_recheck", target)
                return False
        elif stage:
            if stage == "reward" and self.match.reward_stale_until is not None:
                if perf_counter() >= self.match.reward_stale_until:
                    raise Halt("奖励页截图连续 30 秒未能恢复，请检查结算页")
            if mouse.down(button="left", stage=stage) is False:
                # 尚未按下。退出本轮，下一帧重新判断通知、弹窗或已选张数。
                self.stale_stage = stage
                if stage == "rematch":
                    verify.stale = True
                self.match.log(stage + "_recheck", target)
                return False
        else:
            mouse.down(button="left")
        try:
            if self.pointer:
                self.pointer.show(self.pos, click=True)
            self._wait(hold)
        finally:
            mouse.up(button="left")
        self._wait(pause)
        return True
