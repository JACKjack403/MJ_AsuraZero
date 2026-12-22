"""原生面板与 Electron 的专用连接。仅传设置和状态，画面留在 Electron。"""

import json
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


class ElectronSession:
    def __init__(self, events, *, panel_test=False):
        self.events = events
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
                return stream.write(data) == len(data)
        except (OSError, ValueError):
            pass
        return False

    def close(self):
        self.closing = True
        self.send("close")

    def _open(self, suffix, mode):
        deadline = monotonic() + 15
        while self.process.poll() is None and monotonic() < deadline:
            try:
                return open(self.pipe + suffix, mode, buffering=0 if not suffix else -1)
            except FileNotFoundError:
                sleep(.08)
        raise TimeoutError

    def _listen(self):
        reason = "Electron 窗口已关闭。"
        try:
            with self._open("", "r+b") as stream, self._open("-events", "rb") as reader:
                self.stream = stream
                if self.closing:
                    self.send("close")
                for line in reader:
                    kind, value = json.loads(line)
                    self.events.put(("electron", (self, kind, value)))
        except TimeoutError:
            reason = "Electron 未连接，请检查是否已有游戏窗口或查看 electron-start.log。"
        except (OSError, ValueError):
            if not self.closing:
                reason = "Electron 连接中断，请检查游戏窗口和 electron-start.log。"
        finally:
            self.stream = None
            self.events.put(("electron", (self, "closed", reason)))


if __name__ == "__main__":
    if sys.argv[1:] not in (["--self-test"], ["--preflight"]):
        raise SystemExit("请选择 --self-test 或 --preflight")
    raise SystemExit(launch(sys.argv[1]).wait())
