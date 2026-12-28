"""只计算不可变的本巡候选。主线程超时后不排队，不接收迟到的决定。"""

from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import replace
from threading import Lock, Thread
from time import perf_counter

from decision_core import Engine
from fast_shape import fallback_index, protect_tenpai, tenpai_indices
from play_policy import NoCandidate
import tiles


class DecisionTimeout(TimeoutError):
    pass


# 一次只允许运行一个策略任务。若算法没有返回，后续巡次直接走保守选择，
# 不启动更多线程，退出时也不等待旧算法。线程不接触牌桌会话和输入设备。
_slot = Lock()


def _calculate(policy, kind, cached, deep, bright, until, options):
    if kind == "response":
        return policy.response(options)
    if kind == "kan":
        return cached, policy.own_kan()
    if kind not in ("discard", "riichi"):
        raise ValueError("未知策略任务")
    if cached is None:
        cached = policy.decide(deep=deep)
    if perf_counter() >= until:
        raise DecisionTimeout("expired")
    if kind == "riichi":
        return cached, policy.declare(cached)
    return cached, policy.choose(cached, bright, deep=deep)


# 槽位由计算线程释放。前台停止等待后，旧计算可能还在运行，此时新请求会直接得到 busy。
def _worker(reply, policy, kind, cached, deep, bright, until, options):
    try:
        try:
            result = _calculate(policy, kind, cached, deep, bright, until, options)
        finally:
            _slot.release()
    except BaseException as exc:
        reply.set_exception(exc)
    else:
        reply.set_result(result)


def evaluate(policy, kind, until, *, cached=None, deep=False, bright=None, options=()):
    """until 是绝对时限。鸣牌返回原 (valid, plan)，其余返回 (首选决策, 结果)。"""
    if perf_counter() >= until:
        raise DecisionTimeout("expired")
    # 仅采纳及时结果的记录，日志回调也不交给工作线程。
    records = []
    record = policy.engine.record if isinstance(policy.engine, Engine) else None
    if record is not None:
        def collect(request, result):
            records.append((request, result))
        policy = replace(policy, engine=replace(policy.engine, record=collect))
    reply = Future()
    args = (reply, policy, kind, cached, deep, None if bright is None else tuple(bright),
            until, frozenset(options))
    if not _slot.acquire(blocking=False):
        raise DecisionTimeout("busy")
    try:
        Thread(target=_worker, args=args, name="turn-decision", daemon=True).start()
    except RuntimeError as exc:
        _slot.release()
        raise DecisionTimeout("unavailable") from exc
    try:
        result = reply.result(timeout=max(0., until - perf_counter()))
    except (FutureTimeout, TimeoutError) as exc:
        raise DecisionTimeout("expired") from exc
    if perf_counter() >= until:
        raise DecisionTimeout("expired")
    for request, entry in records:
        record(request, entry)
    return result


# 在牌形比较之前先排除禁打、未识别和不在亮牌集合中的位置，空集合交由调用方处理。
def fallback(policy, bright=None, excluded=()):
    """超时后只比较本手牌形，不重开策略搜索。"""
    hand = policy.hand
    known = [i for i, name in enumerate(hand)
             if name in tiles._IDS and tiles._IDS[name] not in policy.table.blocked and i not in excluded
             and (bright is None or i in bright)]
    if not known:
        raise NoCandidate("没有已核实的合法候选")
    table = policy.table
    return fallback_index(hand, known, table.position.dora if table.position else (),
                          shown=table.shown, river=table.river, position=table.position,
                          melds=table.melds, level=table.level)
