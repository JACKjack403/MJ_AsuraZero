"""AsuraZero 的屏幕输入输出。只使用可见前台客户区和标准鼠标事件。"""

import ctypes as C
import random
import sys
from ctypes import wintypes as W
from pathlib import Path
from time import perf_counter, sleep

import idle_motion
from pointer_profile import desktop_click, desktop_path

import cv2
import numpy as np
from PIL import ImageGrab

BASE = Path(__file__).resolve().parent
OUT = (Path(sys.executable).parent if getattr(sys, "frozen", False) else BASE) / "out"
SIZE = (918, 562)
TITLES = ("雀魂麻將", "雀魂麻将")


def save(path, im):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    (ok, data) = cv2.imencode(path.suffix, im)
    if not ok:
        raise OSError(path)
    data.tofile(str(path))


def load(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


class Halt(RuntimeError):
    pass


class ManualStop(Halt):
    """用户明确中止或切回手动操作，面板不发故障提醒。"""

    manual_stop = True


class Interrupted(Halt):
    """截图暂时不可用。只有已接管的任务可进入等待恢复流程。"""


class SceneChanged(Halt):
    """网页复核时进入全屏演出或结算，只取消旧动作。"""


class ClientClosed(Interrupted):
    """原客户端窗口已经销毁，区别于用户切到其他窗口。"""


def _validate_point(x, y):
    if not (0 < x < SIZE[0] and 0 < y < SIZE[1]):
        raise Halt("点击点超出游戏画面")


def client_padding(width, height):
    # 较宽的客户端仍按宽度绘制牌桌，补足上下边距，点击时逆向扣除。
    if width / height <= SIZE[0] / SIZE[1] + .055:
        return 0
    return max(0, round((width * SIZE[1] / SIZE[0] - height) / 2))


def normalize_client(bgr):
    h, w = bgr.shape[:2]
    pad = client_padding(w, h)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, 0, 0, cv2.BORDER_CONSTANT)
    return cv2.resize(bgr, SIZE, interpolation=cv2.INTER_LINEAR)


def client_point(bounds, x, y):
    left, top, width, height = bounds
    pad = client_padding(width, height)
    px = round(x * width / SIZE[0])
    py = round(y * (height + 2*pad) / SIZE[1]) - pad
    if not (0 <= px < width and 0 <= py < height):
        raise Halt("目标落在客户区外的补边")
    return W.POINT(left + px, top + py)


def click_plan(x, y, discard, random_mouse, *, urgent=False, web=False):
    """在基准画面生成落点和时序，网页使用独立的短等待。"""
    _validate_point(x, y)
    if urgent:
        return x, y, .012, .036, .008
    settle, hold, pause = (0.11, 0.08, 0.105) if discard else (0.055, 0.057, 0.055)
    fast = y == 503 or (x, y) == (618, 414)
    if fast:
        settle, hold, pause = 0.025, 0.04, 0.025
    elif discard and random_mouse:
        settle, hold, pause = 0.065, 0.06, 0.055
    if random_mouse:
        radius = 7 if discard else 3
        x = random.randint(max(1, x - radius), min(SIZE[0] - 1, x + radius))
        y = random.randint(max(1, y - radius), min(SIZE[1] - 1, y + radius))
        if not web and not fast:
            return x, y, *desktop_click(discard, random)
        settle *= random.uniform(0.8, 1.4)
        hold *= random.uniform(0.8, 1.3)
        pause *= random.uniform(0.8, 1.3)
    return x, y, settle, hold, pause


class Window:
    urgent = False

    def __init__(self, stop=None, *, random_mouse=True):
        self.stop = stop
        self.random_mouse = random_mouse
        self.next_idle = self.idle_origin = None
        self.u = u = C.WinDLL("user32", use_last_error=True)
        try:
            u.SetProcessDpiAwarenessContext(C.c_void_p(-4))
        except AttributeError:
            u.SetProcessDPIAware()
        u.GetForegroundWindow.restype = W.HWND
        u.FindWindowW.argtypes = (W.LPCWSTR, W.LPCWSTR)
        u.FindWindowW.restype = W.HWND
        u.GetAncestor.restype = W.HWND
        u.GetAncestor.argtypes = (W.HWND, W.UINT)
        u.WindowFromPoint.argtypes = [W.POINT]
        u.WindowFromPoint.restype = W.HWND
        u.GetAsyncKeyState.restype = C.c_short
        for key in (123, 27):
            u.GetAsyncKeyState(key)
        self.hwnd = None

    def activate(self):
        """开始时只还原已有客户端，绝不启动游戏进程或在运行中夺回焦点。"""
        if self.focused():
            return True
        for title in TITLES:
            h = self.u.FindWindowW(None, title)
            if h:
                self.hwnd = h
                if self.u.IsIconic(W.HWND(h)):
                    self.u.ShowWindow(W.HWND(h), 9)
                self.u.SetForegroundWindow(W.HWND(h))
                sleep(0.45)
                return self.focused()
        raise Halt("请先打开雀魂并进入大厅")

    def focused(self):
        u = self.u
        h = u.GetForegroundWindow()
        s = C.create_unicode_buffer(255)
        if not (h and u.GetWindowTextW(W.HWND(h), s, 255)):
            return False
        if s.value not in TITLES or u.IsIconic(W.HWND(h)):
            return False
        if self.hwnd is None:
            self.hwnd = h
        return self.hwnd == h

    def check_cancel(self):
        if self.stop is not None and self.stop.is_set():
            raise Halt("已按要求停止")
        if self.u.GetAsyncKeyState(123) & 32769 or self.u.GetAsyncKeyState(27) & 32769:
            raise ManualStop("收到 F12 或 Esc，已停止")

    # 桌面输入会影响真实光标。窗口归属、位置或焦点变化时，之前从截图取得的坐标可能已经失效。
    def check(self):
        self.check_cancel()
        if not self.focused():
            if getattr(self, "hwnd", None) and not self.u.IsWindow(W.HWND(self.hwnd)):
                raise ClientClosed("客户端窗口已关闭")
            raise ManualStop("雀魂已失焦，已停止")
        (r, p) = (W.RECT(), W.POINT(0, 0))
        if not (
            self.u.GetClientRect(W.HWND(self.hwnd), C.byref(r))
            and self.u.ClientToScreen(W.HWND(self.hwnd), C.byref(p))
        ):
            raise Halt("无法确定游戏可见区域")
        (w, h) = (r.right, r.bottom)
        if w < 800 or h < 480 or not SIZE[0] / SIZE[1] - .055 <= w / h <= 1.70:
            raise Halt(f"请使用约 16:10 或 2560×1510 比例的客户区，当前为 {w}×{h}")
        return (p.x, p.y, w, h)

    def frame(self):
        (x, y, w, h) = self.check()
        self.bounds = (x, y, w, h)
        im = np.asarray(ImageGrab.grab((x, y, x + w, y + h), all_screens=True))
        if self.check() != self.bounds or im.shape[:2] != (h, w):
            raise Halt("截取时窗口位置发生变化")
        return cv2.cvtColor(normalize_client(im), cv2.COLOR_RGB2BGR)

    def _check_target(self, p):
        if self.check() != self.bounds:
            raise Halt("窗口尺寸或位置已改变")
        if self.u.GetAncestor(self.u.WindowFromPoint(p), 2) != self.hwnd:
            raise Halt("点击位置被其他窗口遮挡")

    def _cursor(self):
        p = W.POINT()
        if not self.u.GetCursorPos(C.byref(p)):
            raise Halt("无法读取鼠标位置")
        return p

    def _check_cursor(self, expected):
        real = self._cursor()
        if max(abs(expected.x - real.x), abs(expected.y - real.y)) > 3:
            raise ManualStop("用户移动了鼠标，已停止")

    def _set_cursor(self, p):
        if not self.u.SetCursorPos(p.x, p.y):
            raise Halt("移动指针失败")

    def move(self, x, y, settle=0.025, *, returning=False, quick=False):
        _validate_point(x, y)
        self.next_idle = self.idle_origin = None
        p = client_point(self.bounds, x, y)
        self._check_target(p)
        if self.random_mouse and self.urgent is not True:
            deadline = perf_counter()
            for px, py, delay in desktop_path(self._cursor(), p, self.bounds, random,
                                               returning=returning, quick=quick):
                point = W.POINT(px, py)
                self._set_cursor(point)
                deadline += delay
                sleep(max(0, deadline - perf_counter()))
                self._check_target(p)
                self._check_cursor(point)
        self._set_cursor(p)
        sleep(settle)
        self._check_target(p)
        self._check_cursor(p)
        if returning or (x, y) == (792, 356):
            self.idle_origin = (x, y)
            self.idle_bounds = self.bounds

    def idle_motion(self, match, frame, t):
        from buttons import buttons

        def send(x, y):
            if self.bounds != self.idle_bounds:
                raise Halt("待机期间窗口位置发生变化")
            dest = client_point(self.bounds, x, y)
            self._check_target(dest)
            self._check_cursor(client_point(self.bounds, *self.idle_origin))
            if any(self.u.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 4)):
                raise ManualStop("用户按下鼠标，已停止")
            self._set_cursor(dest)
            self.idle_origin = (x, y)

        idle_motion.advance(self, match, frame, t, self.idle_origin, buttons, send, web=False)

    # 移动会改变客户端悬停状态。真正按下前需使用移动后的画面复核，失败时不能沿用旧目标。
    def click(self, x, y, right=False, discard=False, *, notice=None, verify=None):
        u = self.u
        target = (x, y)
        x, y, settle, hold, pause = click_plan(x, y, discard, self.random_mouse,
                                               urgent=self.urgent is True)
        if target[1] == 503:
            self.move(x, y, settle, quick=True)
        else:
            self.move(x, y, settle)
        if verify is not None:
            before, cursor = self.bounds, self._cursor()
            fresh = self.frame()
            if self.bounds != before:
                raise Halt("复核时窗口位置发生变化")
            if not verify(fresh):
                return False
            self._check_target(cursor)
            self._check_cursor(cursor)
        if notice is not None:
            import end_text

            before, cursor = self.bounds, self._cursor()
            if (
                right
                or discard
                or end_text.notice(self.frame()) != (notice, target)
                or self.bounds != before
            ):
                return False
            self._check_target(cursor)
            self._check_cursor(cursor)
        (down, up) = (8, 16) if right else (2, 4)
        u.mouse_event(down, 0, 0, 0, 0)
        try:
            sleep(hold)
        finally:
            u.mouse_event(up, 0, 0, 0, 0)
        sleep(pause)
        return True


if __name__ == "__main__":
    import time

    win = Window()
    print("雀魂在前台", win.focused())
    if win.focused():
        t0 = time.perf_counter()
        sample = win.frame()
        print(win.bounds, "截图耗时", round((time.perf_counter() - t0) * 1000, 1), "ms")
        save(BASE / "out" / "check.png", sample)
