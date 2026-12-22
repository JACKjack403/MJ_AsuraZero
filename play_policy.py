"""对不可变牌面作决定。只使用牌名、动作名和手牌下标，不依赖屏幕坐标或输入设备。"""

from dataclasses import dataclass

import strategy
import tiles
from decision_core import Engine, Ready, Request, Table, engine_for


class NoCandidate(ValueError):
    """没有同时满足牌面、亮牌和食替限制的候选。"""


@dataclass(frozen=True)
class TurnPolicy:
    table: Table
    engine: Engine
    deadline: float | None = None

    @property
    def hand(self):
        return self.table.hand

    @property
    def river(self):
        return self.table.river

    @classmethod
    def capture(cls, state, *, hand=None, position=None):
        table = Table(
            state.level,
            tuple(state.hand if hand is None else hand),
            tuple(state.river),
            tuple(state.shown),
            tuple(state.custom_swap.values()),
            tuple(state.melds),
            frozenset(state.pons),
            tuple(state.blocked),
            state.opened,
            state.riichi_offer,
            state.position if position is None else position,
        )
        engine = getattr(state, "engine", None) or engine_for(table.level)
        return cls(table, engine, state.search_deadline)

    def exchange(self, recommended):
        return self.engine.resolve(
            Request(self.table, "exchange", recommended=tuple(recommended))
        ).action.picks

    def response(self, options):
        request = Request(self.table, "response", options=tuple(sorted(options)))
        action = self.engine.resolve(request).action
        return action.kind != "wait", action.call

    def own_kan(self):
        return self.engine.resolve(Request(self.table, "own_kan")).action.call

    def declare(self, d):
        ready = None
        if (
            d
            and d.shanten == 0
            and d.copies
            and not (self.table.level in strategy.CALL_LEVELS and d.furiten)
        ):
            ready = Ready(d.index, d.outs, d.copies, d.danger, d.plan.declare if d.plan else None)
        request = Request(self.table, "riichi", ready=ready)
        return self.engine.resolve(request).action.kind == "riichi"

    def decide(self, *, deep, allowed=None, locked=False):
        indices = None if allowed is None else tuple(allowed)
        request = Request(self.table, "discard", allowed=indices, locked=locked, deep=deep)
        return self.engine.resolve(request, deadline=self.deadline).action.decision

    def choose(self, cached, bright, *, deep):
        allowed = (
            self.table.allowed(bright)
            if bright is not None
            else [
                i
                for i, name in enumerate(self.hand)
                if tiles._IDS.get(name) not in self.table.blocked
            ]
        )
        if not allowed:
            raise NoCandidate("没有可选的出牌位置")
        d = cached
        if d and (d.index not in allowed or (bright is not None and d.plan and not d.plan.declare)):
            d = self.decide(deep=deep, allowed=allowed, locked=bright is not None)
        if d:
            return d.index, d
        known = [i for i in allowed if self.hand[i] != "?"]
        if not known:
            raise NoCandidate("无法确认可打的牌")
        dora = self.table.position.dora if self.table.position else ()
        ordinary = [
            i for i in known if self.hand[i][0] != "0" and tiles._IDS[self.hand[i]] not in dora
        ]
        return tiles.choose_discard(list(self.hand), ordinary or known), None
