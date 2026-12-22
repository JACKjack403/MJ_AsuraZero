"""对不可变牌面作决定。只使用牌名、动作名和手牌下标，不依赖屏幕坐标或输入设备。"""

from dataclasses import dataclass

import calls_ai
import strategy
import tiles


@dataclass(frozen=True)
class TurnPolicy:
    level: str
    hand: tuple
    river: tuple
    shown: tuple
    sent: tuple
    melds: tuple
    pons: frozenset
    blocked: tuple
    opened: bool
    riichi_offer: bool | None
    position: object

    @classmethod
    def capture(cls, state, *, hand=None, position=None):
        return cls(state.level, tuple(state.hand if hand is None else hand),
                   tuple(state.river), tuple(state.shown), tuple(state.custom_swap.values()),
                   tuple(state.melds), frozenset(state.pons), tuple(state.blocked), state.opened,
                   state.riichi_offer, state.position if position is None else position)

    def response(self, options):
        if not calls_ai.matches_offer(self.hand, options, self.position):
            return False, None
        return True, calls_ai.response(self.hand, options, self.position, self.river, self.shown)

    def own_kan(self):
        return calls_ai.own_kan(self.hand, self.river, self.shown, self.pons, self.position,
                                self.level in strategy.CALL_LEVELS)

    def declare(self, d):
        return bool(d and d.shanten == 0 and d.copies
                    and not (self.level in strategy.CALL_LEVELS and d.furiten)
                    and not self._stay_silent(d))

    def _stay_silent(self, d):
        if self.level == strategy.SOUL and d.plan:
            return not d.plan.declare
        p = self.position
        if not p:
            return False
        if p.scores and p.scores[-1] < 1000:
            return True
        if self.level not in strategy.CALL_LEVELS:
            return False
        if p.threat >= 0.95 and d.danger > 0.7 and d.copies < 4:
            return True
        # 有确定役且领先时，特别是只剩一家时，保留改变听口或撤退的余地。
        rest = self.hand[: d.index] + self.hand[d.index + 1 :]
        return (
            calls_ai.yaku(tiles._parse(rest)[1], self.shown, p.honors, d.outs)
            and p.lead > 4500
            and (p.opponents == 1 or p.threat >= 0.77)
        )

    def _allowed(self, indices):
        if not self.opened:
            return indices
        honors = self.position.honors if self.position else strategy.VALUE_HONORS
        return calls_ai.candidates(self.hand, self.shown, honors, self.blocked, indices)

    def decide(self, *, deep, allowed=None, locked=False):
        if allowed is None:
            allowed = self._allowed(range(len(self.hand)))
        return strategy.decide(
            self.hand, self.level, self.river, self.shown, allowed,
            sent=self.sent, melds=self.melds,
            riichi=True if locked else self.riichi_offer,
            locked=locked, position=self.position, deep=deep,
        )

    def choose(self, cached, bright, *, deep):
        allowed = (self._allowed(bright) if bright is not None else
                   [i for i, name in enumerate(self.hand) if tiles._IDS.get(name) not in self.blocked])
        if not allowed:
            raise ValueError("没有可选的出牌位置")
        d = cached
        if d and (d.index not in allowed or (bright is not None and d.plan and not d.plan.declare)):
            d = self.decide(deep=deep, allowed=allowed, locked=bright is not None)
        if d:
            return d.index, d
        known = [i for i in allowed if self.hand[i] != "?"]
        if not known:
            raise ValueError("无法确认可打的牌")
        dora = self.position.dora if self.position else ()
        ordinary = [
            i for i in known if self.hand[i][0] != "0" and tiles._IDS[self.hand[i]] not in dora
        ]
        return tiles.choose_discard(list(self.hand), ordinary or known), None
