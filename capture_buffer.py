"""Electron 同步截图通道。观察线程可能仍持有前一帧，只有接收区可以复用。"""

import threading

import cv2
import numpy as np

import background_options

_buffers = threading.local()


def receive_bgra(channel, view):
    width, height = view
    shape = (height, width, 4)
    if background_options.ENABLED:
        block = getattr(_buffers, "bgra", None)
        if block is None or block.shape != shape:
            block = _buffers.bgra = np.empty(shape, dtype=np.uint8)
        # 阻塞式 stdin.buffer 负责收齐一帧。短读立即停止，绝不把残留像素交给识别。
        if channel.readinto(block) != block.nbytes:
            return None
    else:
        size = width * height * 4
        data = channel.read(size)
        if len(data) != size:
            return None
        block = np.frombuffer(data, np.uint8).reshape(shape)
    return cv2.cvtColor(block, cv2.COLOR_BGRA2BGR)
