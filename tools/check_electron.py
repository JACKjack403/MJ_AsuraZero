"""在真实 Tk 面板与本地 Electron 之间验证启动、设置、完成和接管。禁用外网。"""

from functools import partial
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
import tkinter as tk
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from electron_session import ElectronSession
from panel import Panel
from strategy import SOUL


# 同时驱动本地面板和 Electron 验证消息往返。
# 任务完成和用户接管分别检查，不能只看窗口关闭。
def main():
    subprocess.run([sys.executable, "-B", "fixtures_trial.py"], cwd=ROOT, check=True)
    root = tk.Tk()
    root.withdraw()
    with patch("panel.load_account", return_value=None):
        panel = Panel(root)

    def wait(test, seconds=15):
        until = monotonic() + seconds
        while not test() and monotonic() < until:
            root.update()
            sleep(.025)
        if not test():
            raise AssertionError(panel.log.get("1.0", "end"))

    client = None
    try:
        panel.mode_buttons[2].invoke()
        panel.level.set(SOUL)
        panel.random_mouse.set(False)
        with patch("electron_session.ElectronSession", partial(ElectronSession, panel_test=True)):
            panel.web_button.invoke()
        client = panel.electron
        assert client
        wait(lambda: client.ready)
        assert panel.go["state"] == "normal"
        panel.preview_board.set(True)
        panel.count.set("2")
        panel.go.invoke()
        assert panel.busy
        wait(lambda: not panel.busy, 24)
        assert panel.completed == 2 and not panel.failed and panel.worst > 0, panel.log.get("1.0", "end")
        assert "已选择续局" in panel.log.get("1.0", "end")
        print("Tk → Electron → Tk", panel.progress_text["text"], panel.latest["text"])
        wait(lambda: client.ready)
        panel._electron_event(client, "requestStart", client.epoch)
        assert panel.busy and panel.target == 2
        wait(lambda: panel.completed == 1)
        assert panel.busy
        panel.halt.invoke()
        wait(lambda: not panel.busy)
        assert panel.completed == 1 and "交还手动控制" in panel.log.get("1.0", "end")
        print("Takeover after game 1/2 OK")
        panel.web_button.invoke()
        wait(lambda: panel.electron is None)
        panel.mode_buttons[0].invoke()
        assert panel.mode.get() == "desktop"
        assert client.process.wait(8) == 0
        print("Return to desktop mode OK")
    finally:
        if client and client.process.poll() is None:
            client.close()
        root.destroy()


if __name__ == "__main__":
    main()
