"""网页截图和输入。只操作专用 page，绝不回退到桌面输入。"""

from ctypes.wintypes import POINT
from time import monotonic

import cv2
import numpy as np

import end_text
import rematch
import vision as v
from buttons import buttons
from room import score
from strategy import EXPERT
from web_session import VIEW, emergency
from window import SIZE, Halt, Interrupted, _curve, _validate_point, click_plan

# 用实测牌面上沿 y=593 对齐读牌模板 (约 y=468)，鼠标走相反映射。
TOP = 9
HEIGHT = VIEW[1] - 2 * TOP
BOUNDS = (0, TOP, VIEW[0], HEIGHT)


def point(x, y):
    _validate_point(x, y)
    return POINT(round(x * VIEW[0] / SIZE[0]), TOP + round(y * HEIGHT / SIZE[1]))


def normalize(raw):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != VIEW[::-1]:
        raise Halt("网页尺寸变化，已停止。请恢复 100% 缩放")
    return cv2.resize(img[TOP : TOP + HEIGHT], SIZE, interpolation=cv2.INTER_LINEAR)


def _near(a, b, radius=7):
    return b is not None and max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= radius


def is_lobby(frame):
    # 网页样本的“友人场”分数约 0.65。这里仅作否决，不据此点击。
    return score(frame, "friend", 566, 353, 16) > 0.54


def allowed(match, frame, target, discard=False, right=False):
    """移动后在新帧确认目标。大厅、断线页和无法辨认的遮罩默认无操作。"""
    if match is None or is_lobby(frame):
        return False
    x, y = target
    if match.ended or (match.awaiting_next and not match.seen):
        if discard or right:
            return False
        check = rematch.inspect(frame)
        if check.foreground:
            return _near(target, check.point)
        # 续局入口只允许出现在已核实的结算流程中，禁用大厅区域的点击。
        if v.controls(frame) and not v.result_page(frame):
            return False
        result = end_text.button(frame)
        if not result or not _near(target, result[1]):
            return False
        word = result[0]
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
    if discard:
        return y == 502 and 55 <= x <= 860 and v.own(frame) and not v.exchange(frame)
    if y == 503:
        return x in match.tags and v.exchange(frame)
    if (
        target == (618, 414)
        and not right
        and (v.selected(frame) or (bool(match.declared) and v.action_ok(frame)))
    ):
        return True
    if x == 19 and y in (284, 315, 345):
        i = (284, 315, 345).index(y)
        state = v.switches(frame)[i]
        return state is not None and state != (True, True, match.level != EXPERT)[i]
    opts = buttons(frame, include_pon=True)
    if right:
        return _near(target, opts.get("skip")) and "win" not in opts
    # 移动期间提示可能切换，吃、碰、杠按钮也可能复用同一坐标。
    tactics = getattr(match, "tactics", None)
    if tactics is not None and match.level == EXPERT:
        call = tactics.pending_call
        if call or tactics.kan:
            expected = call.kind if call else "kan"
            return "win" not in opts and _near(target, opts.get(expected))
    return any(_near(target, p) for p in opts.values())


class WebWindow:
    web_mode = True

    def __init__(self, browser, stop, *, random_mouse=True):
        self.browser = browser
        self.stop = stop
        self.random_mouse = random_mouse
        self.match = None
        self.pos = getattr(browser, "last_position", None) or point(792, 356)
        self.last = None
        self.changed = self.sampled = 0.0
        self.bad_frames = 0

    def check(self):
        if self.stop.is_set() or emergency():
            self.stop.set()
            raise Halt("已按要求停止网页操作")
        self.browser.check()

    def _wait(self, seconds):
        if seconds > 0:
            self.stop.wait(seconds)
        self.check()

    def frame(self):
        from playwright.sync_api import TimeoutError as CaptureTimeout

        self.check()
        try:
            raw = self.browser.page.screenshot(type="png", scale="css", timeout=2500)
        except CaptureTimeout as exc:
            self.check()
            raise Interrupted("网页截图超时") from exc
        self.check()
        a = normalize(raw)
        if self.match is not None and is_lobby(a):
            raise Halt("当前在大厅，请先手动匹配修罗首局。网页不会点击大厅入口")
        now = monotonic()
        if now - self.sampled >= 0.7:
            self.sampled = now
            patch = a[::8, ::8]
            if self.last is None or not np.array_equal(patch, self.last):
                self.changed = now
                self.last = patch.copy()
            elif now - self.changed > 15 and (self.match is None or self.match.on_table(a)):
                raise Interrupted("网页画面长时间未更新")
            self.bad_frames = self.bad_frames + 1 if patch.max() < 15 else 0
            if self.bad_frames >= 3:
                raise Interrupted("网页连续黑屏")
        return a

    def reload(self):
        from playwright.sync_api import TimeoutError as NavigationTimeout

        self.check()
        try:
            self.browser.page.reload(wait_until="commit", timeout=5000)
        except NavigationTimeout:
            # 请求可能仍会完成，交给下一帧复核，不重复发刷新请求。
            pass
        self.check()
        self.last = None
        self.bad_frames = 0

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
        return 0.135 if match.level == EXPERT else 0.22

    def _send(self, pt):
        self.check()
        if not (0 <= pt.x < VIEW[0] and TOP <= pt.y < TOP + HEIGHT):
            raise Halt("轨迹超出网页")
        self.browser.page.mouse.move(pt.x, pt.y)
        self.pos = self.browser.last_position = pt

    def move(self, x, y, settle=0.025):
        dest = point(x, y)
        if self.random_mouse:
            deadline = monotonic()
            for pt, delay in _curve(self.pos, dest, BOUNDS):
                self._send(pt)
                deadline += delay
                # 浏览器已花在移动上的时间从等待中扣除。
                self._wait(deadline - monotonic())
        self._send(dest)
        self._wait(settle)

    def click(self, x, y, right=False, discard=False, *, notice=None):
        target = (int(x), int(y))
        if not self.match or not (self.match.seen or self.match.awaiting_next):
            raise Halt("未确认修罗对局，禁止点击")
        px, py, settle, hold, pause = click_plan(*target, discard, self.random_mouse)
        self.move(px, py, settle)
        fresh = self.frame()
        if notice is not None:
            if right or discard or end_text.notice(fresh) != (notice, target):
                return False
        elif not allowed(self.match, fresh, target, discard, right):
            if fresh[::8, ::8].max() < 15:
                raise Interrupted("操作时网页黑屏，已取消本次点击")
            if end_text.notice(fresh):
                raise Interrupted("操作时出现前景通知，已取消本次点击")
            raise Halt("网页目标已变化，已取消本次点击并停止。请检查牌桌")
        self.check()
        # 原版仅在“跳过”使用右键。网页改点已核验的跳过按钮，避免浏览器菜单。
        mouse = self.browser.page.mouse
        mouse.down(button="left")
        try:
            self._wait(hold)
        finally:
            mouse.up(button="left")
        self._wait(pause)
        return True
