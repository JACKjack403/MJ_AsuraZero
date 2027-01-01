"""单任务共用一个隔离进程。一次只发一个请求，超时后不接收旧回复。"""
from concurrent.futures import Future, TimeoutError as FutureTimeout
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Lock, Thread
from time import perf_counter

import rust_tiles

_current = ContextVar("decision_process", default=None)
current = _current.get


def _pump(proc, inbox, ready):
    """把管道的读写放在同一个可丢弃的线程上，写入和读取都受调用方时限约束。"""
    reply = ready
    try:
        import decision_wire as wire

        if wire.read(proc.stdout) != ("ready", wire.VERSION, proc.pid):
            raise ValueError("协议版本错误")
        reply.set_result(None)
        while True:
            item = inbox.get()
            if item is None:
                return
            message, reply = item
            proc.stdin.write(wire.pack(message))
            proc.stdin.flush()
            reply.set_result(wire.read(proc.stdout))
    except Exception as exc:
        if not reply.done():
            reply.set_exception(exc)
    finally:
        proc.stdin.close()
        proc.stdout.close()


class DecisionProcess:
    def __init__(self):
        self.proc = None
        self.failed = None
        self._thread = None
        self._lock = Lock()
        self._inbox = Queue()
        self._sequence = self.completed = 0
        self.cpu = 0.

    def start(self, *, warm_soul=True):
        """跨档位进程在握手前预热模型。固定档位的 session 仅为魂天预热。"""
        if self.proc is not None or self.failed:
            raise RuntimeError("重复启动决策进程")
        path = Path(__file__).resolve().with_name("decision_worker.py")
        env = dict(os.environ, ASURA_DECISION_WORKER="1", OPENCV_OPENCL_RUNTIME="disabled")
        env["ASURA_WARM_SOUL"] = "1" if warm_soul else "0"
        python = sys.executable
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            # Windows 的 venv 启动器会再创建一个进程。直接启动真实解释器并继承
            # 同一虚拟环境，确保终止的是实际执行计算的 PID。握手再次核对。
            python = sys._base_executable
            env["__PYVENV_LAUNCHER__"] = sys.executable
        self.proc = subprocess.Popen(
            [python, "-B", "-X", "utf8", str(path)], cwd=path.parent,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ready = Future()
        try:
            self._thread = Thread(target=_pump, args=(self.proc, self._inbox, ready),
                                  name="decision-ipc", daemon=True)
            self._thread.start()
            ready.result(timeout=3.)
        except Exception:
            self.disable("startup")
            self.close()
            raise

    def disable(self, reason):
        self.failed = self.failed or reason
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self._inbox.put(None)

    def close(self):
        proc = self.proc
        if proc is None:
            return
        self._inbox.put(None)
        try:
            proc.wait(timeout=.4)
        except subprocess.TimeoutExpired:
            self.disable("shutdown")
            try:
                proc.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                pass
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join(timeout=.2)
        else:
            proc.stdin.close()
            proc.stdout.close()
        self.proc = None

    def decide(self, request, deadline):
        if self.failed or self.proc is None or not self._lock.acquire(blocking=False):
            return None
        try:
            if self.proc.poll() is not None:
                self.disable("exited")
                return None
            self._sequence += 1
            answer = Future()
            self._inbox.put(((self._sequence, request, deadline), answer))
            try:
                serial, status, action, self.cpu = answer.result(
                    timeout=max(0., deadline - perf_counter()))
                if type(serial) is not int or serial != self._sequence or status not in ("ok", "timeout"):
                    raise ValueError("过期或错误回复")
            except FutureTimeout as exc:
                self.disable("deadline")
                raise TimeoutError from exc
            except Exception:
                self.disable("protocol")
                return None
            if status == "timeout" or perf_counter() >= deadline:
                raise TimeoutError
            self.completed += 1
            return action
        finally:
            self._lock.release()


@contextmanager
def session(level, emit=None):
    """随整个任务创建和关闭。故障后本次任务沿用原版，下次启动重新自检。"""
    from strategy import ORIGINAL, SOUL
    if (level == ORIGINAL or os.getenv("ASURA_RUST_DECISION", "1") != "1"
            or os.getenv("ASURA_DAGUO_FAST", "1") != "1" or not rust_tiles._decision_abi()):
        yield
        return
    worker = DecisionProcess()
    try:
        worker.start(warm_soul=level == SOUL)
    except Exception:
        if emit:
            emit("log", "决策子进程未通过启动检查，沿用原版。")
        yield
        return
    token = _current.set(worker)
    try:
        if emit:
            emit("log", "Rust 决策计算已通过自检。")
        yield
    finally:
        _current.reset(token)
        worker.close()
        if worker.failed and emit:
            emit("log", f"决策子进程已停用，原因 {worker.failed}。")


def self_check():
    """由构建检查调用，缺 DLL、无法启动、自动回退都不能通过。"""
    from decision_core import Request, Table, engine_for
    from strategy import DAGUO
    hand = tuple("1m 2m 3m 4p 5p 6p 1s 2s 3s 7s 8s 9s 5z 6z".split())
    with session(DAGUO):
        worker = current()
        if worker is None:
            raise RuntimeError("未能启动决策进程")
        request = Request(Table(DAGUO, hand), "discard", allowed=(13,))
        res = engine_for(DAGUO, worker=worker).resolve(request)
        if (res.fallback or worker.failed or worker.completed != 1
                or res.action.decision.index != 13 or res.action.decision.outs != (31,)):
            raise RuntimeError("决策进程返回不符")


if __name__ == "__main__":
    self_check()
    print("Rust decision process OK")
