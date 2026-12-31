"""当前帧的像素统计和批量输入。可选 DLL 只接收独立的 BGR 字节串。"""

import ctypes
from pathlib import Path
import warnings

import cv2
import numpy as np

from background_options import ENABLED

LIBRARY = Path(__file__).resolve().parent / "native/vision/target/release/asura_vision.dll"


def load_counter(path=LIBRARY):
    try:
        lib = ctypes.CDLL(str(path))
        lib.asura_vision_abi.argtypes = ()
        lib.asura_vision_abi.restype = ctypes.c_uint32
        if lib.asura_vision_abi() != 1:
            raise RuntimeError("像素库版本不匹配")
        fn = lib.asura_face_pixels
        fn.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
        fn.restype = ctypes.c_int32
        # 分开检查明暗、色差临界值和混合输入，避免多算和漏算相互抵消。
        hits = bytes((117, 117, 201, 255, 255, 255, 201, 117, 117))
        misses = bytes((0, 0, 0, 116, 116, 116, 117, 202, 117))
        for data, expected in ((hits, 3), (misses, 0), (misses + hits, 3)):
            if fn(data, len(data)) != expected:
                raise RuntimeError("像素库自检失败")
        return fn
    except (OSError, AttributeError, RuntimeError, ctypes.ArgumentError) as exc:
        warnings.warn(f"沿用原有像素统计。{exc}", RuntimeWarning)
        return None


COUNTER = load_counter() if ENABLED and LIBRARY.is_file() else None


def face_ratio(crop):
    if (not ENABLED or COUNTER is None or crop.dtype != np.uint8 or crop.ndim != 3
            or crop.shape[2] != 3 or not 0 < crop.nbytes <= 1024 * 1024):
        return None
    # 裁片常有行间空隙或负步长。显式压实后交给只读接口，绝不越过裁片边界。
    data = np.ascontiguousarray(crop).tobytes()
    try:
        hits = COUNTER(data, len(data))
    except (OSError, ctypes.ArgumentError, ValueError, TypeError, OverflowError):
        return None
    pixels = len(data) // 3
    return hits / pixels if type(hits) is int and 0 <= hits <= pixels else None


def tile_tensor(images, border):
    # 逐元素运算与通道换位可交换。先取得独占输出，原地计算，不写入调用方的裁片。
    x = np.asarray(images).transpose(0, 3, 1, 2).astype(np.float32, order="C", copy=True)
    np.subtract(220, x, out=x)
    x /= 150
    x[:, :, :border] = x[:, :, -border:] = 0
    x[:, :, :, :border] = x[:, :, :, -border:] = 0
    return x


def min_channel(image):
    """沿用逐像素三通道最小值，非 BGR8 输入保持 NumPy 路径。"""
    if ENABLED and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3 and image.size:
        blue, green, red = cv2.split(image)
        return cv2.min(blue, cv2.min(green, red))
    return image.min(axis=2)


def changed(a, b):
    # 原规则 max(absdiff, axis=2) > 50。三通道全部 <= 50 的补集逐像素等价。
    diff = cv2.absdiff(a, b)
    if ENABLED and diff.dtype == np.uint8 and diff.ndim == 3 and diff.shape[2] == 3:
        return cv2.inRange(diff, (0, 0, 0), (50, 50, 50)) == 0
    return diff.max(axis=2) > 50
