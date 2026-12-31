"""一次 Match.advance 内的只读像素判定。缓存不进入牌局对象或后台观察线程。"""

from contextlib import contextmanager
from functools import wraps
from threading import local

import numpy as np

from background_options import ENABLED


_thread = local()


@contextmanager
def captured(frame):
    """仅限取图主循环。此时标准化图由当前线程独占，还没有交给后台观察器。"""
    previous = getattr(_thread, "capture", None)
    _thread.capture = frame
    try:
        yield
    finally:
        _thread.capture = previous


@contextmanager
def step(frame, *, enabled=None):
    """只对返回的快照生效。每次调用独立，包含显式关闭的嵌套调用。"""
    previous = getattr(_thread, "current", None)
    active = ENABLED if enabled is None else enabled
    current = None
    borrowed = False
    if (active and type(frame) is np.ndarray and frame.dtype == np.uint8
            and frame.ndim == 3 and frame.shape[2] == 3 and frame.size):
        # 客户端的 cvtColor 和网页的 resize/warpAffine 分别创建本次独占的新图。
        # 只在主循环确认来源后借用。外部回放、共享视图和嵌套调用另建不可变快照。
        borrowed = (frame is getattr(_thread, "capture", None) and frame.flags.owndata
                    and frame.flags.c_contiguous and frame.flags.writeable)
        if not borrowed:
            frame = np.frombuffer(frame.tobytes(), np.uint8).reshape(frame.shape)
        current = frame, frame.shape, {}
    try:
        if borrowed:
            frame.flags.writeable = False
        _thread.current = current
        yield frame
    finally:
        _thread.current = previous
        if borrowed:
            frame.flags.writeable = True


def once(read):
    """仅包装单帧纯函数，附带参数（如悬停位置）时始终重新计算。"""
    @wraps(read)
    def wrapped(*args, **kwargs):
        current = getattr(_thread, "current", None)
        if (current is None or len(args) != 1 or kwargs or args[0] is not current[0]
                or args[0].flags.writeable or args[0].shape != current[1]
                or not args[0].flags.c_contiguous or args[0].dtype != np.uint8):
            return read(*args, **kwargs)
        values = current[2]
        if read not in values:
            result = read(args[0])
            # switches 返回可修改的列表，调用者对它的修改不能影响下一次读取。
            values[read] = result.copy() if isinstance(result, list) else result
            return result
        result = values[read]
        return result.copy() if isinstance(result, list) else result

    return wrapped
