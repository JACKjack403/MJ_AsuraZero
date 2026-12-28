"""原生面板与 Electron 的专用连接。预填时仅在内存中识别登录区。"""

import base64
import ctypes
import json
import msvcrt
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
from time import monotonic, sleep


HOME = Path(__file__).resolve().parent / "electron"


def runtime():
    for folder in (HOME / "runtime", HOME / "node_modules" / "electron" / "dist"):
        exe = folder / "electron.exe"
        if exe.is_file():
            return exe
    raise FileNotFoundError("未安装 Electron，请在项目目录执行 npm install --prefix electron 后再试。")


def launch(*args, pipe=None):
    env = os.environ.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    env["ASURAZERO_PYTHON"] = str(Path(sys.executable).with_name("python.exe"))
    env["OPENCV_OPENCL_RUNTIME"] = "disabled"
    if pipe:
        env["ASURAZERO_PIPE"] = pipe
    out = HOME.parent / "out"
    out.mkdir(exist_ok=True)
    with (out / "electron-start.log").open("ab") as log:
        return subprocess.Popen([runtime(), HOME, *args], cwd=HOME.parent, env=env,
                                creationflags=subprocess.CREATE_NO_WINDOW,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log)


# 管道名称只用于找到端点。发送预填信息前还要确认服务端进程属于这次启动的 Electron。
def owned_pipe(stream, pid):
    """仅允许向本次启动的 Electron 进程提供凭据。"""
    server = ctypes.c_ulong()
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
    return bool(ctypes.windll.kernel32.GetNamedPipeServerProcessId(
        handle, ctypes.byref(server)) and server.value == pid)


class ElectronSession:
    def __init__(self, events, *, account=None, panel_test=False):
        self.events = events
        self._account = None if panel_test else account
        self.filling = self._account is not None
        self._write_lock = threading.Lock()
        self.ready = False
        self.epoch = 0
        self.stream = None
        self.closing = False
        self.pipe = r"\\.\pipe\asurazero-" + secrets.token_hex(24)
        self.process = launch(*(["--panel-test"] if panel_test else []), pipe=self.pipe)
        threading.Thread(target=self._listen, name="electron-panel", daemon=True).start()

    def send(self, action, **settings):
        packet = dict(action=action, epoch=self.epoch, **settings)
        try:
            stream = self.stream
            if stream is not None:
                data = (json.dumps(packet) + "\n").encode("ascii")
                with self._write_lock:
                    return stream.write(data) == len(data)
        except (OSError, ValueError):
            pass
        return False

    def close(self):
        self.closing = True
        self._account = None
        self.send("close")

    def cancel_fill(self):
        self._account = None
        self.filling = False
        self.send("cancelFill")

    # 截图只用于内存中的登录区域判断。读到空白表单后取走一次性账号，避免页面刷新后重复填写。
    def _login_probe(self, png):
        if self._account is None or self.closing:
            return
        try:
            import cv2
            import numpy as np
            from login_fill import login_region

            raw = np.frombuffer(base64.b64decode(png, validate=True), np.uint8)
            if not login_region(cv2.imdecode(raw, cv2.IMREAD_COLOR)):
                self.send("retryFill")
                return
            account, self._account = self._account, None
            if account and not self.closing:
                self.send("fill", email=account.email, password=account.password)
        except Exception:
            # 不向日志传递可能含有表单内容的异常信息。
            self.send("cancelFill")

    def _open(self, suffix, mode):
        deadline = monotonic() + 15
        while self.process.poll() is None and monotonic() < deadline:
            try:
                return open(self.pipe + suffix, mode, buffering=0 if not suffix else -1)
            except FileNotFoundError:
                sleep(.08)
        raise TimeoutError

    # 后台监听与面板事件循环分离。管道断开属于连接状态变化，不能把它当作本场正常完成。
    def _listen(self):
        reason = "Electron 窗口已关闭。"
        try:
            with self._open("", "r+b") as stream, self._open("-events", "rb") as reader:
                self.stream = stream
                if self.closing:
                    self.send("close")
                elif self.filling:
                    if (self._account and owned_pipe(stream, self.process.pid)
                            and owned_pipe(reader, self.process.pid)):
                        self.send("waitLogin")
                    else:
                        self._account = None
                        self.events.put(("electron", (self, "filled", False)))
                for line in reader:
                    kind, value = json.loads(line)
                    if kind == "loginProbe":
                        self._login_probe(value)
                        continue
                    if kind == "filled":
                        self._account = None
                    self.events.put(("electron", (self, kind, value)))
        except TimeoutError:
            reason = "Electron 未连接，请检查是否已有游戏窗口或查看 electron-start.log。"
        except (OSError, ValueError):
            if not self.closing:
                reason = "Electron 连接中断，请检查游戏窗口和 electron-start.log。"
        finally:
            self._account = None
            self.stream = None
            self.events.put(("electron", (self, "closed", reason)))


if __name__ == "__main__":
    if sys.argv[1:] not in (["--self-test"], ["--preflight"]):
        raise SystemExit("请选择 --self-test 或 --preflight")
    raise SystemExit(launch(sys.argv[1]).wait())
