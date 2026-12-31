"""桌面窗口和运行逻辑之间的接口。"""

from contextlib import contextmanager, nullcontext
from time import monotonic
import ctypes as C
from ctypes import wintypes as W
from window import OUT, Window, Halt
from series import Match
from buttons import warmup
from strategy import LEVELS, ORIGINAL
from diagnostics import task_log
import decision_process


# 这里保护整个任务，包括两桌之间的等待。若只锁点击，两份面板仍可能交替操作同一牌桌。
@contextmanager
def exclusive():
    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (C.c_void_p, W.BOOL, W.LPCWSTR)
    kernel.CreateMutexW.restype = W.HANDLE
    handle = kernel.CreateMutexW(None, False, "Local\\QueHunFriendPractice_Desktop")
    exists = C.get_last_error() == 183
    if not handle:
        raise Halt("无法检查是否已有任务运行")
    try:
        if exists:
            raise Halt("已有任务正在运行")
        yield None
    finally:
        kernel.CloseHandle(W.HANDLE(handle))


def run(games, record, stop, emit, *, random_mouse=True, level=ORIGINAL, web=None, show_pointer=False):
    if level not in LEVELS:
        raise ValueError("未知策略")
    if not isinstance(games, int) or not 1 <= games <= 99:
        raise ValueError("局数须为 1 到 99")
    from web_session import Browser
    protect = web.protect_input if isinstance(web, Browser) else nullcontext
    mode = "electron" if getattr(web, "electron", False) is True else "web" if web is not None else "desktop"
    with (task_log(OUT, games, level, mode, stop) as state, exclusive(),
          decision_process.session(level, emit), protect()):
        if stop.is_set():
            return
        if web is None:
            w = Window(stop, random_mouse=random_mouse)
        else:
            from web_window import WebWindow

            w = WebWindow(web, stop, random_mouse=random_mouse, show_pointer=show_pointer)
        if web is None and not w.activate():
            emit("status", "请在 15 秒内切至雀魂")
            limit = monotonic() + 15
            while not w.focused() and monotonic() < limit:
                w.check_cancel()
                if stop.wait(0.1):
                    return
        w.check()
        warmup()
        # position 是任务内第几场，
        # Match.index 才是场内第几小局。新场复用窗口，重新建立牌局状态。
        for position in range(1, games + 1):
            state.update(position=position, stage="checking", session=None)
            if stop.is_set():
                return
            w.check()
            emit("room", None)
            emit("status", f"等待第 {position} 局 · 修罗之战")
            emit(
                "log", "等待已进入的友人场或比赛场。" if position == 1 else "正在检查续局弹窗，等待下一桌。"
            )
            s = Match(w, record, emit, level)
            state.update(session=s, stage="playing" if position == 1 else "rematch")
            if web is not None:
                w.match = s
            try:
                if not s.run_game(position, games, stop):
                    return
            finally:
                if s.ended or s.awaiting_next:
                    state["stage"] = "settlement" if s.ended else "rematch"
                elif s.recovering is not None:
                    state["stage"] = "recovery"
                else:
                    state["stage"] = "playing" if s.seen else "waiting"
                s.clear_forecast()
                if web is not None:
                    w.match = None
                    if w.pointer:
                        w.pointer.close()
        state["stage"] = "completed"
