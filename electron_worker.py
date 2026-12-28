"""Electron 专用识别进程。只读写继承的匿名管道，不连接浏览器调试端口。"""
import json
import sys
import threading
import traceback

wire = sys.stdout.buffer
sys.stdout = sys.stderr
channel = sys.stdin.buffer
lock = threading.Lock()

import cv2
import numpy as np

import runner
from buttons import warmup
from strategy import LEVELS
from web_session import VIEW, light_worker
from window import Halt, Interrupted, ManualStop


# 标准流是协议通道，每条控制消息占一行。并发事件需在同一把锁内写完并刷新，防止两行交错。
def send(op, **data):
    packet = (json.dumps(dict(op=op, **data), ensure_ascii=False) + "\n").encode("utf-8")
    with lock:
        try:
            wire.write(packet)
            wire.flush()
        except OSError as exc:
            raise ManualStop("Electron 已关闭输入管道") from exc


def read_reply():
    line = channel.readline(1024)
    if not line or line.strip() == b"STOP":
        raise ManualStop("已交还手动操作")
    return line


# 回复先读一行标记。BGRA 后按视口尺寸读定长字节，图像内容可能含换行，不能继续逐行读取。
def rpc(op, **data):
    send(op, **data)
    reply = read_reply()
    if op == "capture" and data.get("waiting") and reply == b"RETRY_FRAME\n":
        raise Interrupted("等待期间截图暂未返回")
    if op == "capture" and reply == b"BGRA\n":
        size = VIEW[0]*VIEW[1]*4
        block = channel.read(size)
        if len(block) != size:
            raise ManualStop("截图管道关闭")
        return cv2.cvtColor(np.frombuffer(block, np.uint8).reshape(VIEW[1], VIEW[0], 4),
                            cv2.COLOR_BGRA2BGR)
    if (op == "down" and reply == b"RECHECK\n"
            and (data.get("settlement") or data.get("stage") in ("exchange", "rematch", "reward"))):
        return False
    if reply != b"OK\n":
        raise Halt("Electron 窗口或坐标已变化，停止操作")


class Input:
    def move(self, x, y):
        rpc("move", x=int(x), y=int(y))

    def down(self, button, *, settlement=False, stage=None):
        if button != "left":
            raise Halt("Electron 模式只允许左键")
        if stage:
            return rpc("down", stage=stage)
        return rpc("down", settlement=settlement)

    def up(self, button):
        rpc("up")


class Bridge:
    electron = True
    input_locked = True
    last_position = None
    mouse = Input()

    def __init__(self):
        self.page = self

    def check(self):
        if stop.is_set():
            raise ManualStop("已停止操作")

    def capture(self, *, waiting=False, matching=False):
        return rpc("capture", waiting=waiting, matching=matching)

    def reload(self, **_kwargs):
        raise Halt("连接没有恢复，请手动检查后重新启动")


stop = threading.Event()


def emit(kind, value):
    if kind in {"status", "log", "room", "completed", "attention", "recovered", "latency", "clock"}:
        send("event", kind=kind, value=value)


def main():
    with light_worker():
        warmup()
        # 提前装载倒计时识别所需的本地模型，避免第一次换牌时冷启动。
        import end_text
        list(end_text._read([np.zeros((40, 128, 3), dtype=np.uint8)]))
        send("ready", levels=LEVELS)
        settings = json.loads(read_reply())
        level = settings["level"]
        if level not in LEVELS:
            raise Halt("策略不可用")
        runner.run(settings["games"], settings["record"], stop, emit, level=level,
                   web=Bridge(), random_mouse=settings["randomMouse"])
        send("end", success=True, reason="已完成目标局数")


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, ManualStop):
        pass
    except Halt as exc:
        send("end", success=False, reason=str(exc))
    except Exception as exc:
        traceback.print_exc()
        send("end", success=False, reason="识别进程异常 " + type(exc).__name__)
