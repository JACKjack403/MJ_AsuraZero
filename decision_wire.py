"""只传递有界的、带类型的牌局值。协议不开放任意类加载或对象执行。"""
from dataclasses import fields
import json
import math

from calls_ai import Call, CallPlan
from decision_core import Table, Request, Ready, Action
from soul import Entry, Forecast
from soul_defense import Plan, Choice
from soul_opponents import Opponent
from strategy import Decision
from table_state import Rival, Position

VERSION = 1
LIMIT = 256 * 1024
_TYPES = (Table, Request, Ready, Action, Entry, Forecast, Plan, Choice, Opponent, Decision,
          Call, CallPlan, Rival, Position)
_BY_NAME = {c.__name__: c for c in _TYPES}
_FIELDS = {c: tuple(f.name for f in fields(c)) for c in _TYPES}


def _encode(value):
    if isinstance(value, frozenset):
        return {"set": sorted(value)}
    attrs = _FIELDS[type(value)]
    return {type(value).__name__: tuple(getattr(value, name) for name in attrs)}


def _decode(value):
    if isinstance(value, list):
        return tuple(map(_decode, value))
    if isinstance(value, dict):
        if len(value) != 1:
            raise ValueError("决策字段异常")
        tag, items = next(iter(value.items()))
        if not isinstance(items, list):
            raise ValueError("决策字段缺失")
        if tag == "set":
            return frozenset(map(_decode, items))
        cls = _BY_NAME[tag]
        if len(items) != len(_FIELDS[cls]):
            raise ValueError("决策字段数不符")
        return cls(*map(_decode, items))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("非有限数")
    return value


def pack(message):
    line = (json.dumps(message, default=_encode, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf8")
    if len(line) > LIMIT:
        raise ValueError("决策消息过长")
    return line


def read(stream):
    line = stream.readline(LIMIT + 1)
    if not line or len(line) > LIMIT or not line.endswith(b"\n"):
        raise EOFError("决策进程无完整回复")
    return _decode(json.loads(line))
