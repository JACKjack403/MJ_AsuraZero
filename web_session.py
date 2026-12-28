"""专用 Chrome 临时会话。所有 Playwright 对象均留在同一个工作线程。"""

import base64
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from ctypes import wintypes as W
from queue import Queue
from threading import Event
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

ENTRY = "https://game.maj-soul.com/1/"
VIEW = (1152, 720)
CHROME_ARGS = ["--window-size=1200,840", "--force-device-scale-factor=1", "--mute-audio"]
USER = C.WinDLL("user32", use_last_error=True)
USER.GetForegroundWindow.restype = W.HWND
USER.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
USER.IsWindow.argtypes = USER.IsIconic.argtypes = USER.IsWindowEnabled.argtypes = [W.HWND]
USER.EnableWindow.argtypes = [W.HWND, W.BOOL]


def official(url):
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.netloc in ("game.maj-soul.com", "game.maj-soul.net")
        and parts.path.rstrip("/") == "/1"
    )


def process_id(hwnd):
    pid = W.DWORD()
    USER.GetWindowThreadProcessId(hwnd, C.byref(pid))
    return pid.value


def find_window(tag):
    matches = []

    @C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    def visit(hwnd, _):
        title = C.create_unicode_buffer(256)
        USER.GetWindowTextW(W.HWND(hwnd), title, len(title))
        if title.value.startswith(tag):
            matches.append(hwnd)
        return True

    USER.EnumWindows(visit, 0)
    return matches[0] if len(matches) == 1 else None


def emergency():
    return all(USER.GetAsyncKeyState(key) & 0x8000 for key in (0x11, 0x12, 0x7B))


@contextmanager
def light_worker():
    """限定本次网页任务的 CPU 并发，退出时还原前台模式。"""
    import cv2

    kernel = C.WinDLL("kernel32")
    kernel.GetCurrentThread.restype = W.HANDLE
    thread = W.HANDLE(kernel.GetCurrentThread())
    priority = kernel.GetThreadPriority(thread)
    threads = cv2.getNumThreads()
    changed = priority == 0 and kernel.SetThreadPriority(thread, -1)
    try:
        cv2.setNumThreads(1)
        yield
    finally:
        cv2.setNumThreads(threads)
        if changed:
            kernel.SetThreadPriority(thread, priority)


class ViewportCapture:
    """复用专用页面的一条连接。直接取当前可视区，不要求 Chrome 临时缩放或裁切。"""

    def __init__(self, page):
        self.session = page.context.new_cdp_session(page)

    def __call__(self):
        result = self.session.send(
            "Page.captureScreenshot",
            {"format": "png", "fromSurface": True, "captureBeyondViewport": False},
            timeout=2500,
        )
        return base64.b64decode(result["data"])


def decode_view(raw, page=None):
    """只对 CSS 坐标仍为标准尺寸的 125% 原生帧作本地缩小。"""
    import cv2
    import numpy as np
    from window import Halt

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is not None:
        if image.shape[:2] == VIEW[::-1]:
            return image
        if image.shape[:2] == (900, 1440) and page is not None:
            geometry = page.evaluate(
                "[innerWidth,innerHeight,visualViewport.width,visualViewport.height,"
                "visualViewport.scale,scrollX,scrollY]"
            )
            if geometry == [*VIEW, *VIEW, 1, 0, 0]:
                return cv2.resize(image, VIEW, interpolation=cv2.INTER_AREA)
    raise Halt("网页尺寸变化，已停止。请恢复 100% 缩放")


class Browser:
    def __init__(self):
        self.input_locked = False
        self.driver = self.browser = self.page = None
        self.capture = None
        self.hwnd = self.pid = None

    def open(self):
        from playwright.sync_api import sync_playwright

        self.close()
        self.last_position = None
        self.driver = sync_playwright().start()
        try:
            self.browser = self.driver.chromium.launch(
                channel="chrome",
                headless=False,
                chromium_sandbox=True,
                timeout=20000,
                args=CHROME_ARGS,
            )
            context = self.browser.new_context(
                viewport={"width": VIEW[0], "height": VIEW[1]},
                device_scale_factor=1,
                accept_downloads=False,
            )
            page = self.page = context.new_page()
            self.capture = ViewportCapture(page)
            page.set_default_timeout(3000)
            # 在打开官网之前绑定空白窗口，不枚举 GPU，不附加用户浏览器。
            tag = "Shura-" + uuid4().hex
            page.set_content(f"<title>{tag}</title>")
            until = monotonic() + 3
            while True:
                self.hwnd = find_window(tag)
                if self.hwnd:
                    break
                if monotonic() >= until:
                    raise RuntimeError("无法绑定独立 Chrome 窗口")
                page.wait_for_timeout(80)
            self.pid = process_id(self.hwnd)
            page.goto(ENTRY, wait_until="commit", timeout=25000)
            if not self.pid or not official(page.url):
                raise RuntimeError("未能打开雀魂国际中文服")
        except Exception:
            self.close()
            raise

    def alive(self):
        return bool(
            self.page
            and self.browser.is_connected()
            and not self.page.is_closed()
            and USER.IsWindow(self.hwnd)
            and process_id(self.hwnd) == self.pid
        )

    # 任务期间限制专用窗口的外部输入，退出路径也要恢复控制。此处的窗口检查独立于牌桌识别。
    @contextmanager
    def protect_input(self):
        """仅禁用已绑定的专用 Chrome 原生窗口。页面输入继续走 Playwright。"""
        from window import Halt

        self.check()
        hwnd, pid = self.hwnd, self.pid
        if not USER.IsWindowEnabled(hwnd):
            raise Halt("专用网页当前不可操作，请先关闭浏览器弹窗")
        try:
            USER.EnableWindow(hwnd, False)
            if not USER.IsWindow(hwnd) or process_id(hwnd) != pid or USER.IsWindowEnabled(hwnd):
                raise Halt("未能开启专用网页防误触，任务未启动")
            self.input_locked = True
            yield
        finally:
            self.input_locked = False
            if USER.IsWindow(hwnd) and process_id(hwnd) == pid:
                USER.EnableWindow(hwnd, True)
                if USER.IsWindow(hwnd) and not USER.IsWindowEnabled(hwnd):
                    raise Halt("无法恢复网页输入，请在面板关闭并重新打开专用网页")

    def check(self):
        from window import Halt, ManualStop

        if not self.alive():
            raise Halt("独立网页已断开，请重新打开")
        page = self.page
        if (
            len(page.context.pages) != 1
            or not official(page.url)
            or page.viewport_size != {"width": VIEW[0], "height": VIEW[1]}
        ):
            raise Halt("网页地址、标签页或尺寸变了，请只保留专用雀魂页面")
        if USER.IsIconic(self.hwnd):
            raise Halt("请还原网页并用其他窗口覆盖，不要最小化")
        if self.input_locked:
            if USER.IsWindowEnabled(self.hwnd):
                raise Halt("专用网页防误触已失效，已停止操作")
        elif USER.GetForegroundWindow() == self.hwnd:
            raise ManualStop("已切回专用网页，停止自动操作")

    def close(self):
        browser, driver = self.browser, self.driver
        self.capture = None
        self.page = self.browser = self.driver = self.hwnd = self.pid = None
        try:
            if browser:
                browser.close()
        finally:
            if driver:
                driver.stop()


class WebWorker:
    """面板只投递任务和接收状态。空闲时不截屏，也不处理鼠标。"""

    def __init__(self, events: Queue):
        self.events = events
        self.browser = Browser()
        self.skip_fill = Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shura-web")

    def _state(self, state, message):
        self.events.put(("web", (state, message)))

    # 浏览器对象由单个工作线程管理。面板只提交连接任务，后续对局沿用同一个线程中的会话。
    def connect(self, account=None):
        self.skip_fill.clear()

        def task():
            try:
                self.browser.open()
            except Exception as exc:  # noqa: BLE001 通过面板报告浏览器启动失败
                detail = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                self._state("error", f"无法打开网页，请检查 Chrome、依赖和网络。{detail}")
            else:
                message = "网页已打开。请手动登录并匹配修罗首局，切回面板后开始。"
                if account is not None:
                    from login_fill import autofill

                    self._state("filling", "正在等待邮箱登录页，请保持网页在前台。")
                    try:
                        filled = autofill(self.browser.page, account, self.skip_fill, self.browser.capture)
                    except Exception:
                        # 浏览器异常可能含输入框信息，不能传入界面或日志。
                        filled = False
                    if not self.browser.alive():
                        self.browser.close()
                        self._state("off", "专用网页已关闭。")
                        return
                    message = (
                        "已填写邮箱和密码。请在网页点击「进入游戏」，手动匹配首局。"
                        if filled else "已停止自动填写，请在网页核对并手动登录。"
                    )
                self._state("ready", message)

        self.pool.submit(task)

    def disconnect(self):
        def task():
            try:
                self.browser.close()
            finally:
                self._state("off", "专用网页已关闭。")

        self.pool.submit(task)

    def health(self):
        def task():
            from playwright.sync_api import Error

            detail = "网页已断开，请重新打开。"
            try:
                if self.browser.alive():
                    self.browser.page.wait_for_timeout(1)
                    if self.browser.alive():
                        return
            except (Error, OSError, RuntimeError):
                detail = "浏览器通信中断，请重新打开网页。"
            finally:
                self.events.put(("health", None))
            self._state("error", detail)
            self.browser.close()

        self.pool.submit(task)

    def submit(self, fn, *args):
        self.pool.submit(fn, *args, self.browser)

    def shutdown(self):
        self.skip_fill.set()
        self.pool.submit(self.browser.close)
        self.pool.shutdown(wait=False)
