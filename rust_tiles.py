"""本地牌形计算。优先使用已构建且通过自检的 Rust 库，设置 ASURA_RUST_TILES=0 可关闭。"""

import ctypes
import os
from pathlib import Path
import warnings


LIBRARY = Path(__file__).resolve().parent / "native" / "target" / "release" / "asura_tiles.dll"


class _Counts(ctypes.Structure):
    _fields_ = [("tiles", ctypes.c_uint8 * 34)]


def _pack(counts):
    if not isinstance(counts, tuple) or len(counts) != 34:
        return None
    try:
        return _Counts.from_buffer_copy(bytes(counts))
    except (ValueError, TypeError, OverflowError):
        return None


class Native:
    """返回 None 时由调用方保留原有算法，包括换三张期间的非标准牌数。"""

    def __init__(self, path=LIBRARY):
        lib = ctypes.CDLL(str(path))
        lib.asura_abi.argtypes = ()
        lib.asura_abi.restype = ctypes.c_int32
        if lib.asura_abi() != 1:
            raise RuntimeError("牌形计算库接口版本不匹配")
        for name, extra in (("shanten", 1), ("complete", 1), ("melds", 0), ("outs", 2)):
            fn = getattr(lib, "asura_" + name)
            fn.argtypes = (_Counts,) + (ctypes.c_int32,) * extra
            fn.restype = ctypes.c_int64
        self.lib = lib
        # ABI 1 旧库没有批量舍牌入口，原有四个入口仍可独立使用。
        self._cuts = getattr(lib, "asura_cuts", None)
        if self._cuts is not None:
            self._cuts.argtypes = (_Counts, ctypes.c_int32, ctypes.c_int32)
            self._cuts.restype = ctypes.c_int64
            probe = (1,) + (0,) * 32 + (1,)
            if self.cuts(probe, 0, 0) != (0, 33):
                self._cuts = None
        one = (1,) + (0,) * 33
        pair = (2,) + (0,) * 33
        if (self.shanten(one, 0) != 0 or not self.complete(pair, 0)
                or self.melds(pair) != 0 or self.outs(one, 0, 0, ()) != (0,)):
            raise RuntimeError("牌形计算库自检失败")

    def shanten(self, counts, needed):
        data = _pack(counts)
        if data is not None and type(needed) is int and 0 <= needed <= 4:
            result = self.lib.asura_shanten(data, needed)
            if -1 <= result <= 2 * needed:
                return result
        return None

    def complete(self, counts, needed):
        data = _pack(counts)
        if data is not None and type(needed) is int and 0 <= needed <= 4:
            result = self.lib.asura_complete(data, needed)
            if result in (0, 1):
                return bool(result)
        return None

    def melds(self, counts):
        data = _pack(counts)
        if data is not None:
            result = self.lib.asura_melds(data)
            if 0 <= result <= 4:
                return result
        return None

    @property
    def supports_cuts(self):
        return self._cuts is not None

    def cuts(self, full, needed, depth):
        if (self._cuts is None or type(needed) is not int or not 0 <= needed <= 4
                or type(depth) is not int or not 0 <= depth <= 2 * needed):
            return None
        data = _pack(full)
        if data is None:
            return None
        mask = self._cuts(data, needed, depth)
        if not 0 <= mask < 1 << 34:
            return None
        result = []
        while mask:
            bit = mask & -mask
            i = bit.bit_length() - 1
            if not full[i]:
                return None
            result.append(i)
            mask ^= bit
        return tuple(result)

    def outs(self, base, needed, depth, left):
        if (type(needed) is not int or not 0 <= needed <= 4
                or type(depth) is not int or not 0 <= depth <= 8):
            return None
        data = _pack(base)
        if data is None:
            return None
        if depth and (len(left) != 34 or (4 in base and any(
                n == 4 and left[i] for i, n in enumerate(base)))):
            return None
        mask = self.lib.asura_outs(data, needed, depth)
        if not 0 <= mask < 1 << 34:
            return None
        # 听牌时必须保留已经打光的和牌张供振听判断。其余进张按当前分支库存过滤。
        out = []
        while mask:
            bit = mask & -mask
            i = bit.bit_length() - 1
            if not depth or left[i]:
                out.append(i)
            mask ^= bit
        return tuple(out)


def _load():
    mode = os.environ.get("ASURA_RUST_TILES")
    if mode == "1" or (mode is None and LIBRARY.is_file()):
        try:
            return Native()
        except (OSError, AttributeError, RuntimeError) as error:
            warnings.warn(f"Rust 牌形库不可用，沿用 Python 计算。{error}", RuntimeWarning)
    return None


backend = _load()


def _decision_abi():
    if backend is None or not backend.supports_cuts:
        return False
    probe = getattr(backend.lib, "asura_decision_abi", None)
    if probe is None:
        return False
    probe.argtypes = ()
    probe.restype = ctypes.c_int32
    return probe() == 1


# 启动后固定后端，防止混用跨请求缓存。旧 DLL 仅用于原牌形接口。
_DECISION = os.getenv("ASURA_DECISION_WORKER") == "1" and _decision_abi()


def decision_enabled():
    return _DECISION


class _Order(ctypes.Structure):
    _fields_ = [("river", ctypes.c_uint64), ("red", ctypes.c_uint16),
                ("size", ctypes.c_uint8), ("ids", ctypes.c_uint8 * 14)]


class _Groups(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint8), ("groups", ctypes.c_uint16 * 14)]


def _order_function():
    if backend is None or os.getenv("ASURA_RUST_DECISION", "1") != "1":
        return None
    fn = getattr(backend.lib, "asura_order_v1", None)
    if fn is not None:
        fn.argtypes = (_Order,)
        fn.restype = _Groups
        probe = fn(_Order(0, 0, 2, (27, 28)))
        if probe.count == 1 and probe.groups[0] == 3:
            return fn
    return None


_order = _order_function()


def order(hand, ids, river):
    if _order is None or backend is None:
        return None
    red = sum(1 << j for j, name in enumerate(hand) if name.startswith("0"))
    known = sum(1 << j for j, i in enumerate(ids) if i >= 0)
    data = _Order(sum(1 << i for i in river), red, len(hand), tuple(i if i >= 0 else 255 for i in ids))
    result = _order(data)
    if not 1 <= result.count <= len(hand):
        return None
    groups = []
    for mask in result.groups[:result.count]:
        if not mask or mask & ~known:
            return None
        known ^= mask
        groups.append(tuple(i for i in range(len(hand)) if mask & (1 << i)))
    return tuple(groups) if not known else None
