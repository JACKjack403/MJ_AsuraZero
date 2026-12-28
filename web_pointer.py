"""在专用 Chrome 上叠加透明窗口，网页和 CDP 截图中都不绘制指针。"""

import ctypes as C
from functools import lru_cache
from threading import Thread
from time import monotonic

import win32con as wc
import win32event as event
import win32gui as gui
from PIL import Image, ImageDraw

from web_session import VIEW

_SIZE = 80
_CENTER = 36
_DURATION = 0.42
_BITMAP = C.WinDLL("gdi32").CreateBitmap
_BITMAP.restype = C.c_void_p
_BITMAP.argtypes = [C.c_int, C.c_int, C.c_uint, C.c_uint, C.c_void_p]


@lru_cache(maxsize=16)
def _sprite(frame):
    """预乘透明度的 BGRA。第 0 帧为常驻箭头，其他帧为点击圆环。"""
    image = Image.new("RGBA", (_SIZE * 3, _SIZE * 3))
    draw = ImageDraw.Draw(image)
    if frame:
        t = (frame - 1) / 12
        r = round(36 + 55 * t)
        alpha = round(255 * min(1, (1 - t) * 1.8))
        p = _CENTER * 3
        draw.ellipse((p-r, p-r, p+r, p+r), (255, 185, 45, alpha // 5),
                     (255, 224, 102, alpha), width=9)
    pts = [(0, 0), (25, 15), (14, 17), (21, 29), (15, 32), (8, 20), (1, 28), (0, 0)]
    path = [((x + _CENTER) * 3, (y + _CENTER) * 3) for x, y in pts]
    draw.line(path, "#002f47", width=16, joint="curve")
    draw.polygon(path, "#13ddff")
    draw.line(path, "white", width=7, joint="curve")
    return image.resize((_SIZE, _SIZE), Image.Resampling.LANCZOS).convert("RGBa").tobytes("raw", "BGRa")


def _paint(hwnd, rect, pos, frame):
    left, top, right, bottom = rect
    x = round(pos[0] * (right - left) / VIEW[0]) - _CENTER
    y = round(pos[1] * (bottom - top) / VIEW[1]) - _CENTER
    # 贴近边缘时裁掉超出网页的部分。
    origin = max(0, -x), max(0, -y)
    size = (min(_SIZE, right - left - x) - origin[0],
            min(_SIZE, bottom - top - y) - origin[1])
    dest = left + max(0, x), top + max(0, y)
    bits = _sprite(frame)
    dc = gui.CreateCompatibleDC(0)
    try:
        bitmap = _BITMAP(_SIZE, _SIZE, 1, 32, bits)
        if not bitmap:
            raise C.WinError()
        try:
            old = gui.SelectObject(dc, bitmap)
            try:
                gui.UpdateLayeredWindow(hwnd, 0, dest, size, dc, origin, 0, (0, 0, 255, 1), wc.ULW_ALPHA)
            finally:
                gui.SelectObject(dc, old)
        finally:
            gui.DeleteObject(bitmap)
    finally:
        gui.DeleteDC(dc)


class Pointer:
    def __init__(self, owner):
        self.owner = owner
        self.thread = None
        self.state = None
        self.hwnd = None
        self.wake = event.CreateEvent(None, False, False, None)

    def show(self, pos, *, click=False):
        viewport = gui.FindWindowEx(self.owner, None, "Chrome_RenderWidgetHostHWND", None)
        if not viewport or not gui.IsWindowVisible(viewport):
            self.close()
            return
        rect = gui.GetWindowRect(viewport)
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            self.close()
            return
        if self.thread and not self.thread.is_alive():
            self.close()
        key = viewport, rect, (pos.x, pos.y)
        if not click and self.state and self.state[0] == key:
            return
        self.state = key, monotonic() if click else None
        if self.thread is None:
            self.thread = Thread(target=self._run, name="web-pointer", daemon=True)
            self.thread.start()
        else:
            event.SetEvent(self.wake)

    # 指示器只负责把后台鼠标位置画给用户看。预览轨迹不参与命中测试，也不会充当输入回执。
    def _run(self):
        # 自己处理窗口消息，浏览器截图或策略计算不会阻塞点击动画。
        C.windll.user32.SetThreadDpiAwarenessContext(C.c_void_p(-4))
        style = wc.WS_EX_TRANSPARENT | wc.WS_EX_LAYERED | wc.WS_EX_NOACTIVATE | wc.WS_EX_TOOLWINDOW
        hwnd = gui.CreateWindowEx(style, "Static", "", wc.WS_POPUP, 0, 0, 0, 0, self.owner, 0, 0, None)
        self.hwnd = hwnd
        try:
            visible = False
            while gui.IsWindow(hwnd):
                state = self.state
                if state is None:
                    break
                (viewport, _, pos), clicked = state
                if not gui.IsWindow(viewport):
                    break
                # 在绘制线程中按物理像素重新定位，避免 125% 缩放下的坐标虚拟化。
                rect = gui.GetWindowRect(viewport)
                elapsed = monotonic() - clicked if clicked else _DURATION
                frame = 1 + int(12 * elapsed / _DURATION) if elapsed < _DURATION else 0
                _paint(hwnd, rect, pos, frame)
                if not visible:
                    # 紧邻专用窗口，不置顶、不抢焦点，不盖住用户的前台窗口。
                    above = gui.GetWindow(self.owner, wc.GW_HWNDPREV)
                    if above == hwnd:
                        above = gui.GetWindow(hwnd, wc.GW_HWNDPREV)
                    if above and gui.GetWindowLong(above, wc.GWL_EXSTYLE) & wc.WS_EX_TOPMOST:
                        above = wc.HWND_TOP
                    flags = wc.SWP_NOMOVE | wc.SWP_NOSIZE | wc.SWP_NOACTIVATE | wc.SWP_SHOWWINDOW
                    gui.SetWindowPos(hwnd, above or wc.HWND_TOP, 0, 0, 0, 0, flags | wc.SWP_NOOWNERZORDER)
                    visible = True
                # 待机时完全休眠，只有点击后的 420 ms 需要定时重画。
                timeout = 35 if frame else event.INFINITE
                result = event.MsgWaitForMultipleObjects((self.wake,), False, timeout, wc.QS_ALLINPUT)
                if result == event.WAIT_OBJECT_0 + 1 and gui.PumpWaitingMessages():
                    break
        finally:
            if gui.IsWindow(hwnd):
                gui.DestroyWindow(hwnd)
            self.hwnd = None

    def close(self):
        if self.thread is not None:
            self.state = None
            event.SetEvent(self.wake)
            self.thread.join(timeout=1)
            if not self.thread.is_alive():
                self.thread = None
