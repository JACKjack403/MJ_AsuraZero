"""读牌、出牌排序和下一巡预判。操作线程只取已完成的结果。"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from threading import Event
from faces import FaceReader, crops
from hand_model import initial_read
from diagnostics import submit_job
from tiles import best_indices, discard_order, possible_draws, safe_indices
from window import BASE

_reader_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tile-reader")
_strategy_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tile-shape")
_forecast_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tile-forecast")
_honors = frozenset(f"{n}z" for n in range(1, 8))
_terminals = frozenset(f"{n}{s}" for n in (1, 9) for s in "mps")


@lru_cache(maxsize=1)
def reader():
    return FaceReader(BASE / "samples" / "tiles")


def preferred_indices(hand, allowed=None):
    """超时按字牌、幺九、中张回退，先排除刻子与唯一的字牌雀头。"""
    safe = safe_indices(hand, allowed)
    for group in (_honors, _terminals):
        choices = tuple(i for i in safe if hand[i] in group)
        if choices:
            return choices
    if len(safe) < len(hand):
        return safe
    return ()


def _ready(job):
    if job is not None and job.done() and (not job.cancelled()) and (job.exception() is None):
        return job.result()
    return None


def _forecast(base, discarded, draws, stop):
    table = {}
    for draw in draws:
        if stop.is_set():
            break
        hand = base + (draw,)
        groups = discard_order(hand, discarded)
        table[draw] = tuple(frozenset(hand[i] for i in group) for group in groups)
    return table


@dataclass(frozen=True)
class Forecast:
    base: tuple[str, ...]
    discarded: frozenset[str]
    stop: Event
    job: Future

    def cancel(self):
        self.stop.set()
        self.job.cancel()

    def lookup(self, hand, discarded):
        if (
            self.stop.is_set()
            or self.discarded != discarded
            or self.base != tuple(sorted(hand[:-1]))
        ):
            return ()
        table = _ready(self.job)
        if not table or hand[-1] not in table:
            return ()
        return tuple(
            tuple(i for (i, name) in enumerate(hand) if name in group) for group in table[hand[-1]]
        )


@dataclass(frozen=True)
class Choices:
    fallback: tuple[int, ...]
    strategy: Future | None = None
    hand: tuple[str, ...] = ()
    predicted: tuple[tuple[int, ...], ...] = ()


def _merge_reads(first, second):
    """同巡同位置两帧互补。已读清的牌有冲突、或合并出现第五张时不拼接。"""
    if not first or len(first) != len(second):
        return second
    if any(a != b and "?" not in (a, b) for (a, b) in zip(first, second)):
        return second
    merged = tuple(b if a == "?" else a for (a, b) in zip(first, second))
    normal = [t.replace("0", "5") for t in merged if t != "?"]
    if any(normal.count(t) > 4 for t in set(normal)):
        return second
    return merged


def _read(frame, centers, discarded, forecast, previous=(), folder=None):
    hand = tuple(initial_read(frame, crops(frame, centers), reader()))
    if len(hand) != len(centers):
        raise ValueError("手牌数量与位置不符")
    if previous and "?" in hand:
        hand = _merge_reads(previous, hand)
    fallback = preferred_indices(hand)
    if forecast is not None:
        groups = forecast.lookup(hand, discarded)
        if groups:
            return Choices(fallback, hand=hand, predicted=groups)
    try:
        job = submit_job(folder, "discard_order", _strategy_pool, discard_order, hand, discarded)
        return Choices(fallback, job, hand)
    except RuntimeError:
        return Choices(fallback, hand=hand)


# 昏天把读牌放到后台，结果属于提交时的牌位。当前帧变化后仍须检查能否沿用。
def prepare(frame, xs, discarded=frozenset(), forecast=None, *, retry_of=None, folder=None):
    centers = tuple(xs)
    prior = _readout(retry_of, centers)
    try:
        return (
            centers,
            submit_job(
                folder, "hand_read", _reader_pool, _read, frame, centers, discarded, forecast,
                prior.hand if prior else (), folder
            ),
        )
    except RuntimeError:
        return (centers, None)


def _readout(plan, xs):
    if plan is None:
        return None
    (centers, job) = plan
    if len(xs) != len(centers) or any(abs(x - y) > 4 for (x, y) in zip(xs, centers)):
        return None
    return _ready(job)


def needs_retry(plan, xs):
    """首帧有遮挡或摸牌仍在移动，才利用已有的后续帧复读。"""
    if plan is None or (plan[1] is not None and (not plan[1].done())):
        return False
    first = _readout(plan, xs)
    return first is None or "?" in first.hand


def clearer_plan(plan, retry, xs):
    """复读结果不能覆盖之前读清的牌，也不等待第二次识别。"""
    second = _readout(retry, xs)
    if not (second and second.hand):
        return plan
    first = _readout(plan, xs)
    if not (first and first.hand):
        return retry
    if second.hand.count("?") < first.hand.count("?") and all(
        t == "?" or t == u for (t, u) in zip(first.hand, second.hand)
    ):
        return retry
    return plan


# 预判依据出牌后应留下的牌，实际手牌与预期不符时要回到当前画面读牌。
def after_discard(plan, xs, pick, discarded, *, folder=None):
    """核实余牌后投递下一巡任务。未识别的留牌不参与预判。"""
    choices = _readout(plan, xs)
    if not choices or not choices.hand or pick not in xs:
        return (discarded, None)
    i = xs.index(pick)
    hand = choices.hand
    if hand[i] != "?":
        discarded = discarded | {hand[i]}
    base = tuple(sorted(hand[:i] + hand[i + 1 :]))
    draws = possible_draws(base)
    if not draws:
        return (discarded, None)
    stop = Event()
    try:
        job = submit_job(folder, "forecast", _forecast_pool, _forecast, base, discarded, draws, stop)
    except RuntimeError:
        return (discarded, None)
    return (discarded, Forecast(base, discarded, stop, job))


# 这里把手牌下标还原为可点坐标。立直后的亮牌集合比整手范围更小。
def candidates(plan, xs, *, allow_strategy=True, bright=None):
    visible = xs if bright is None else bright
    choices = _readout(plan, xs)
    if choices is None:
        return visible
    allowed = None if bright is None else tuple(i for (i, x) in enumerate(xs) if x in bright)
    fallback = choices.fallback
    if allowed is not None:
        fallback = preferred_indices(choices.hand, allowed) if choices.hand else allowed
    if allow_strategy:
        groups = choices.predicted or _ready(choices.strategy) or ()
        if groups:
            selected = best_indices(choices.hand, groups, allowed) if choices.hand else groups[0]
            if selected:
                return [xs[i] for i in selected]
    if choices.strategy is not None:
        choices.strategy.cancel()
    return [xs[i] for i in fallback] or visible
