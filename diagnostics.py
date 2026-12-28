"""任务退出和异常记录。不保存网页内容、异常参数、完整路径或截图。"""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from threading import Lock
import traceback

from window import Halt


_write_lock = Lock()


def _append(file, entry):
    try:
        file.parent.mkdir(exist_ok=True, parents=True)
        with _write_lock, file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        # 写入失败时保留原始异常，让面板仍能报告真正的故障。
        pass


# 诊断文件保留异常类型和定位所需的栈信息。第三方异常可能含路径或网页内容，不能直接序列化异常对象。
def _failure(exc):
    detail = {"exception": type(exc).__name__}
    if isinstance(exc, Halt):
        detail["reason"] = str(exc)
    else:
        detail["reason"] = "网页通信异常" if type(exc).__module__.startswith("playwright") else "运行异常"
    detail["stack"] = [
        f"{Path(f.filename).name}:{f.lineno} {f.name}"
        for f in traceback.extract_tb(exc.__traceback__)[-8:]
    ]
    return detail


def background_error(folder, component, exc):
    _append(folder / "diagnostics.jsonl", {
        "time": datetime.now().isoformat(timespec="milliseconds"),
        "event": "background_error", "component": component, **_failure(exc)
    })


def submit_job(folder, component, pool, function, *args):
    """即使调用方不再查询该任务，也能记录工作线程中的异常。"""
    if folder is None:
        return pool.submit(function, *args)

    def run():
        start = perf_counter()
        try:
            return function(*args)
        except Exception as exc:
            _append(folder / "diagnostics.jsonl", {
                "time": datetime.now().isoformat(timespec="milliseconds"),
                "event": "background_error", "component": component,
                "elapsed_ms": round((perf_counter() - start) * 1000, 1), **_failure(exc)
            })
            raise

    try:
        return pool.submit(run)
    except RuntimeError as exc:
        background_error(folder, component + "_submit", exc)
        raise


# 任务日志覆盖等待、对局和收尾。具体一次出牌的证据在该场目录中，不能只凭任务退出原因推断失败步骤。
@contextmanager
def task_log(folder, games, level, mode, stop):
    start = perf_counter()
    file = folder / "tasks.jsonl"
    task = {"task": datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
            "mode": mode, "level": level, "target": games}
    _append(file, dict(task, event="started"))
    state = {"position": 0, "stage": "startup"}
    final = {"event": "completed"}
    try:
        yield state
        if stop.is_set() or state["stage"] != "completed":
            final = {"event": "stopped", "reason": "收到停止请求" if stop.is_set() else "任务中止"}
    except Exception as exc:
        manual = stop.is_set() or getattr(exc, "manual_stop", False)
        final = {"event": "stopped" if manual else "error", **_failure(exc)}
        raise
    finally:
        session = state.pop("session", None)
        if session is not None and isinstance(session.folder, Path):
            state.update(run=session.folder.name, round=session.index, last_event=session.last_event,
                         capture_ms=round(session.grab * 1000, 1), attempts=session.attempts)
            if session.timer.last:
                state["clock"] = vars(session.timer.last)
            if session.pending_discard:
                state["unconfirmed_tile"] = session.pending_discard.tile
        summary = dict(task, **state, **final, elapsed_s=round(perf_counter() - start, 3))
        _append(file, summary)
        if session is not None and isinstance(session.folder, Path):
            _append(session.folder / "diagnostics.jsonl", summary)
            try:
                session.log("task_" + final["event"], final.get("reason", ""))
            except OSError:
                pass
