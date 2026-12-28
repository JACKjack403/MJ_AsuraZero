"""普通出牌的本地时限和快速候选。历史读数只能补信息，不能提供点击许可。"""

from concurrent.futures import Future

from decision_wait import fallback_index, protect_tenpai, tenpai_indices
import discard_priority
import play_read
import strategy
import tiles
from turn_guard import readable


class ShortTurn:
    def __init__(self, *, after_meld=False):
        self.after_meld = after_meld
        self.confirmed = None
        self.clock_seen = False
        self.cutoff = None
        self.last_light = None
        self.limit = None
        self.next_read = 0
        self.reported = False

    def observe(self, t, current, clock, *, started=None, grab=0.):
        # 普通摸牌从亮灯起算。鸣牌只从核实余牌或岭上补张的首帧起算。
        # started 只接受本巡可操作时间，不能用鸣牌按钮回执时间。
        start = min(started, t) if started is not None else t
        self.last_light = t
        cutoff = start + 1.15
        if clock.phase == "discard":
            self.clock_seen |= clock.deadline is not None
            if clock.in_reserve:
                cutoff = t
            elif clock.deadline is not None:
                # 读到实际秒数时按普通时间安排，留足移动、复核及网络延迟。
                cutoff = clock.deadline - 1.4
        self.cutoff = cutoff if self.cutoff is None else min(cutoff, self.cutoff)
        # 单帧内也要扣除取图和后续耗时。外部时间轴可以是录像的相对时间。
        limit = current + max(0., self.cutoff-t-max(0., grab))
        self.limit = limit if self.limit is None else min(limit, self.limit)

    # 返回本次前台最多还能等待的秒数。剩余时间不足时缩短等待，不替后台搜索追加预算。
    def seconds(self, current):
        if self.limit is None:
            return .42
        remaining = self.limit - current
        return min(.18 if self.clock_seen and remaining < 1.6 else .42, max(0., remaining))

    def remember(self, state):
        if state and state.xs and readable(state.hand, len(state.xs)):
            self.confirmed = tuple(state.xs), tuple(state.hand)

    def complete(self, xs, hand):
        """仅用本巡已经核实的同一排余牌补缺。不能据此批准点击缺字位置。"""
        if self.confirmed and "?" in hand:
            centers, labels = self.confirmed
            if (len(centers) == len(xs) == len(hand)
                    and all(abs(x-y) <= 3 for x, y in zip(xs, centers))
                    and all(a == b or b == "?" for a, b in zip(labels, hand))):
                return labels
        return hand

    # 改选前先判断能否保持听牌。保听只约束选择，实际点击仍要通过新图复核。
    def protect(self, s, xs, hand, pick):
        """只有魂天首次正常出牌时的完整防守或改良决策可拆听。"""
        state = s.tactics
        blocked = state.blocked if state else ()
        full = self.complete(xs, hand)
        legal = [i for i, tile in enumerate(full) if tile in tiles._IDS and tiles._IDS[tile] not in blocked]
        ready = tenpai_indices(full, legal)
        preferred = xs.index(pick)
        if (ready and preferred not in ready and preferred in legal
                and getattr(state, "level", None) == strategy.SOUL
                and not self.reported and not s.urgent and not s.attempts and s.decision_seconds
                and not s.declared and not s.riichi_active and not s.recovery.excluded
                and not s.recovery.rejections and not s.recovery.final_attempt
                and not s.recovery.resync and "?" not in hand and state.matches(xs)
                and state.intentional_fold(hand, preferred)):
            event = "soul_fold" if state.decision.fold else "soul_rebuild"
            s.log(event, (hand[preferred], state.decision.plan.mode))
            return pick
        allowed = [i for i in (sorted(ready) if ready else legal)
                   if i not in s.recovery.excluded and hand[i] != "?"]
        if not allowed:
            return None
        if preferred in allowed:
            return pick
        index = protect_tenpai(full, allowed, preferred, shown=state.shown if state else (),
                               level=getattr(state, "level", None),
                               melds=state.melds if state else (),
                               river=state.river if state else s.discarded,
                               position=state.position if state else None)
        if index is None:
            return None
        s.log("discard_protected", (hand[preferred], hand[index]))
        return xs[index]

    # 短考救急只处理首次按下前的候选。发出舍牌后的等待和防重复点击由 Session 管理。
    def rescue(self, s, frame, xs, t):
        """同步读最新图，绕过未完成的后台任务。仅选择当前可核实的牌。"""
        if t < self.next_read:
            return None
        self.next_read = t + .08
        state = s.tactics
        position = state.position if state else None
        forbidden = state.discard_forbidden if state else ()
        current = play_read.hand(frame, xs, indicators=position.indicators if position else (),
                                 forbidden=forbidden)
        if len(current) != len(xs) or not xs:
            return None
        previous = ()
        if state:
            if state.matches(xs):
                previous = state.hand
            elif len(state.partial_xs) == len(xs) and all(
                    abs(x-y) <= 3 for x, y in zip(state.partial_xs, xs)):
                previous = state.partial
        else:
            plan = discard_priority.clearer_plan(s.discard_plan, s.retry_plan, xs)
            choices = discard_priority._readout(plan, xs)
            if choices:
                previous = choices.hand
        if any(a != b and "?" not in (a, b) for a, b in zip(previous, current)):
            # 有实质冲突时本帧不操作，废弃旧计划。下一帧再按现局识别。
            if state:
                state.clear_read()
                state.rest_image = None
            s.discard_plan = s.retry_plan = s.pick = None
            return None
        visible = current
        # 即使暗牌补读后已无缺字，也要独立复核可出牌位。
        if "?" in current or forbidden:
            check = play_read.hand(frame, xs, verify=True, forbidden=forbidden)
            if len(check) != len(xs) or any(a != b and "?" not in (a, b)
                                            for source in (current, previous)
                                            for a, b in zip(source, check)):
                if state:
                    state.clear_read()
                s.discard_plan = s.retry_plan = s.pick = None
                return None
            # 目标必须由当前帧的独立复读认出。旧牌不能把未知位置变成候选。
            visible = tuple(a if a == b else "?" for a, b in zip(current, check))
            current = discard_priority._merge_reads(current, check)
        hand = self.complete(xs, discard_priority._merge_reads(previous, current))
        if state and state.rest_image:
            if not state.rest_image.aligned(xs, hand, draw=True):
                state.rest_image = None
                state.clear_read()
                return None
            hand = state.rest_image.restore(frame, xs, hand, draw=True)
        if not readable(hand, len(xs), unknown=2) or not readable(visible, len(xs), unknown=2):
            if state and readable(hand, len(xs), unknown=len(xs)):
                state.partial, state.partial_xs = hand, tuple(xs)
            return None
        blocked = state.blocked if state else ()
        dora = position.dora if position else ()
        legal = [i for i, name in enumerate(hand) if name in tiles._IDS and tiles._IDS[name] not in blocked]
        ready = tenpai_indices(hand, legal)
        allowed = [i for i in legal if (not ready or i in ready) and visible[i] == hand[i]
                   and i not in s.recovery.excluded]
        if not allowed:
            if ready and ready.issubset(s.recovery.excluded):
                s.recovery.resync = True
            return None
        # 只比较本手，不再等后台多巡搜索。优先沿用本巡核实过的决策。
        known = state.decision if state and state.hand == hand else None
        planned = state.planned_index(hand) if state else None
        index = fallback_index(hand, allowed, dora, shown=state.shown if state else (),
                               level=getattr(state, "level", None),
                               melds=state.melds if state else (),
                               river=state.river if state else s.discarded, position=position,
                               preferred=planned if planned is not None else known.index if known else None)
        if index is None:
            return None
        if state:
            state.hand, state.xs = hand, tuple(xs)
            state.decision = known
        else:
            for pending in (s.discard_plan, s.retry_plan):
                if pending and pending[1] is not None:
                    pending[1].cancel()
            ready = Future()
            ready.set_result(discard_priority.Choices((index,), hand=hand))
            s.discard_plan, s.retry_plan = (tuple(xs), ready), None
        if not self.reported:
            s.log("short_turn", (hand.count("?"), hand[index]))
            self.reported = True
        return xs[index]
