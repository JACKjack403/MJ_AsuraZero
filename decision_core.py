"""按牌桌快照决策。默认调用现有算法，实验版本仅在注入它的会话中生效。"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol

import calls_ai
import strategy
import tiles
from table_state import Position

if TYPE_CHECKING:
    from soul import Modules


@dataclass(frozen=True)
class Table:
    level: str
    hand: tuple
    river: tuple = ()
    shown: tuple = ()
    sent: tuple = ()
    melds: tuple = ()
    pons: frozenset = frozenset()
    blocked: tuple = ()
    opened: bool = False
    riichi_offer: bool | None = None
    position: Position | None = None

    def allowed(self, indices):
        if self.level in strategy.SOUL_LEVELS and self.opened and self.melds:
            # 魂天有完整牌组时逐张计役，保留后付、对对和、片和等选择。
            return tuple(i for i in indices if tiles._IDS.get(self.hand[i]) not in self.blocked)
        if not self.opened:
            return tuple(indices)
        honors = self.position.honors if self.position else strategy.VALUE_HONORS
        return tuple(calls_ai.candidates(self.hand, self.shown, honors, self.blocked, indices))


@dataclass(frozen=True)
class Ready:
    """立直判断只需要这些信息，无需保留搜索树。"""

    index: int
    outs: tuple
    copies: int
    danger: float
    planned: bool | None


@dataclass(frozen=True)
class Request:
    table: Table
    kind: Literal["discard", "riichi", "response", "own_kan", "exchange"]
    allowed: tuple | None = None
    locked: bool = False
    deep: bool = False
    options: tuple = ()
    recommended: tuple = ()
    ready: Ready | None = None


@dataclass(frozen=True)
class Action:
    kind: Literal[
        "discard", "riichi", "chi", "pon", "kan", "ankan", "kakan", "exchange", "pass", "wait"
    ]
    decision: strategy.Decision | None = None
    call: calls_ai.Call | None = None
    picks: tuple = ()
    comparison: tuple = ()


@dataclass(frozen=True)
class Result:
    action: Action
    version: str
    elapsed_ms: float
    budget_ms: float
    fallback: str | None = None
    requested_version: str | None = None


class Algorithm(Protocol):
    version: str

    def decide(self, request: Request, deadline: float) -> Action: ...


class Current:
    """稳定版本。子类可以只替换一类决策，其余操作继续沿用原算法。"""

    version = "v1"
    modules: "Modules | None" = None

    def decide(self, request, deadline):
        t = request.table
        if request.kind == "discard":
            d = self.discard(request, deadline)
            return Action("discard", decision=d) if d else Action("wait")
        if request.kind == "riichi":
            return Action("riichi" if self.declare(t, request.ready) else "pass")
        if request.kind == "exchange":
            picks = strategy.exchange(t.hand, request.recommended)
            return Action("exchange", picks=picks) if picks else Action("wait")
        if request.kind == "response":
            if t.level == strategy.DAGUO:
                from soul_stage4 import respond

                return respond(request, deadline)
            call = calls_ai.response(t.hand, request.options, t.position, t.river, t.shown)
        elif request.kind == "own_kan":
            call = calls_ai.own_kan(
                t.hand, t.river, t.shown, t.pons, t.position, t.level in strategy.CALL_LEVELS,
                attack=t.level == strategy.DAGUO,
            )
        else:
            raise ValueError("未知决策类型")
        return Action(call.kind, call=call) if call else Action("pass")

    def discard(self, request, deadline):
        return self._discard(request, deadline, self.modules)

    def _discard(self, request, deadline, modules):
        t = request.table
        return strategy.decide(
            t.hand,
            t.level,
            t.river,
            t.shown,
            request.allowed,
            sent=t.sent,
            melds=t.melds,
            riichi=True if request.locked else t.riichi_offer,
            locked=request.locked,
            position=t.position,
            deep=request.deep,
            deadline=deadline,
            modules=modules,
        )

    def declare(self, table, ready):
        import rust_policy

        choice = rust_policy.declare(table, ready)
        if choice is not None:
            return choice
        if table.level in strategy.SOUL_LEVELS and ready.planned is not None:
            return ready.planned
        p = table.position
        if not p:
            return True
        if p.scores and p.scores[-1] < 1000:
            return False
        if table.level not in strategy.CALL_LEVELS or table.level == strategy.DAGUO:
            return True
        if p.threat >= 0.95 and ready.danger > 0.7 and ready.copies < 4:
            return False
        rest = table.hand[: ready.index] + table.hand[ready.index + 1 :]
        return not (
            calls_ai.yaku(tiles._parse(rest)[1], table.shown, p.honors, ready.outs)
            and p.lead > 4500
            and (p.opponents == 1 or p.threat >= 0.77)
        )


_STABLE = Current()


def _valid(request, action):
    """实验版本只能选已确认的操作。明暗杠和鸣牌须能从手牌还原组合及余牌。"""
    t = request.table
    if request.kind == "discard":
        d = action.decision
        return (
            action.kind == "discard"
            and isinstance(d, strategy.Decision)
            and type(d.index) is int
            and d.index in request.allowed
            and 0 <= d.index < len(t.hand)
            and strategy.valid(t.hand)
            and tiles._IDS[t.hand[d.index]] not in t.blocked
        )
    if request.kind == "exchange":
        return (
            action.kind == "exchange"
            and len(action.picks) == len(set(action.picks)) == 3
            and all(type(i) is int and 0 <= i < len(t.hand) for i in action.picks)
            and strategy.valid(t.hand)
        )
    if action.kind == "pass":
        return action.call is None
    if request.kind == "riichi":
        return action.kind == "riichi"
    if not action.call or action.kind != action.call.kind:
        return False
    if request.kind == "own_kan":
        return action.call == calls_ai.own_kan(
            t.hand, t.river, t.shown, t.pons, t.position, t.level in strategy.CALL_LEVELS,
            attack=t.level == strategy.DAGUO,
        )
    return action.call in calls_ai.offers(t.hand, request.options, t.position,
                                          attack=t.level == strategy.DAGUO)


@dataclass(frozen=True)
class Engine:
    algorithm: Algorithm = _STABLE
    record: Callable[[Request, Result], None] | None = None
    quick_discard: bool = False
    worker: object | None = None

    def _decide(self, request, limit):
        worker = self.worker
        # 未知牌、没有允许位置和同巡过期快选保持原路径，不为 IPC 延长预算。
        if (worker is None or worker.failed or not strategy.valid(request.table.hand)
                or (request.kind == "discard" and not request.allowed)
                or limit - perf_counter() < .003):
            return self.algorithm.decide(request, limit)
        try:
            action = worker.decide(request, limit)
            if action is not None and _worker_valid(request, action):
                return action
            if action is not None:
                worker.disable("invalid")
        except TimeoutError:
            if self.algorithm is not _STABLE:
                raise
            request = replace(request, deep=False)
        except Exception:
            worker.disable("invalid")
        # 输入进程只加载原有基础牌形接口，故障时绝不再次调用新核心。
        return self.algorithm.decide(request, limit)

    # 算法只提出动作。引擎处理候选范围、请求证据和算法回退，屏幕上的最终许可仍由执行层复核。
    def resolve(self, request: Request, *, deadline=None) -> Result:
        t = request.table
        start = perf_counter()
        limit = start + strategy.search_seconds(t.level)
        if deadline is not None:
            limit = min(limit, deadline)
        if request.kind == "discard" and request.allowed is None:
            request = replace(request, allowed=t.allowed(range(len(t.hand))))
        reason = None
        version = self.algorithm.version
        # 提示与舍牌不一致时必须等待，绝不能把缺证据解释为主动跳过。
        if request.kind == "response" and not calls_ai.matches_offer(
            t.hand, request.options, t.position
        ):
            action = Action("wait")
        elif request.kind == "riichi" and request.ready is None:
            action = Action("pass")
        elif self.algorithm is _STABLE:
            action = self._decide(request, limit)
        else:
            try:
                # 只给内置的快速出牌路径使用。复读时不重开搜索时限，也要保留流局判断。
                quick = start >= limit and self.quick_discard and request.kind == "discard"
                if quick:
                    request = replace(request, deep=False)
                elif start >= limit:
                    raise TimeoutError
                action = self._decide(request, limit)
                if not _valid(request, action):
                    reason = "invalid"
                elif not quick and perf_counter() >= limit:
                    reason = "timeout"
            except TimeoutError:
                reason = "timeout"
            except Exception as exc:  # noqa: BLE001 仅隔离实验版本，稳定版异常照常上报
                reason = type(exc).__name__
            if reason:
                if request.kind == "response" and t.level == strategy.DAGUO:
                    # 大果的基线也使用同一鸣牌比较，失败后不得重试同一计算。
                    action = Action("pass", comparison=(("reason", "鸣牌比较未完成"),))
                elif t.level == strategy.SOUL and request.kind == "response" and reason == "timeout":
                    # 已确认舍牌但没算完鸣牌收支时，不用旧规则重新发起吃碰。
                    action = Action("pass", comparison=(("reason", "鸣牌决策超时"),))
                else:
                    version = _STABLE.version
                    action = _STABLE.decide(replace(request, deep=False), limit)
        result = Result(
            action,
            version,
            (perf_counter() - start) * 1000,
            max(0, limit - start) * 1000,
            reason,
            self.algorithm.version,
        )
        if self.record is not None:
            self.record(request, result)
        return result


def _worker_valid(request, action):
    if type(action) is not Action or not _valid(request, action):
        return False
    if request.kind == "discard":
        d = action.decision
        return (action.call is None and not action.picks and type(d.shanten) is int
                and 0 <= d.shanten <= 8 and d.copies >= 0
                and all(type(i) is int and 0 <= i < 34 for i in d.outs))
    if action.decision is not None:
        return False
    if action.kind == "exchange":
        return action.call is None
    if action.picks:
        return False
    if action.kind in ("riichi", "pass"):
        return action.call is None
    call = action.call
    if call.plan is None:
        return True
    p = call.plan
    return (type(p) is calls_ai.CallPlan and call.kind in ("chi", "pon")
            and p.tile in call.rest and tiles._IDS[p.tile] not in call.forbidden
            and all(type(i) is int and 0 <= i < 34 for i in p.outs))


def engine_for(level, record=None, *, worker=None):
    if level in strategy.SOUL_LEVELS:
        if level == strategy.SOUL:
            from mortal_soul import MortalSoul

            algorithm = MortalSoul.create(warm=worker is None)
        else:
            from soul_stage4 import Daguo

            algorithm = Daguo()
        return Engine(algorithm, record, quick_discard=True, worker=worker)
    return Engine(record=record, worker=worker)
