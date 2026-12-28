"""牌局状态。只接收已读出的牌、布局和桌面快照，不读取画面或发送输入。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from calls_ai import CallPlan
    from table_state import Position

import tiles


class RoundState:
    def __init__(self, level):
        self.level = level
        self.feed = None
        self.new_round()

    def new_round(self):
        self.reset_turn()
        self.rest_image = None
        self.river = []
        self.shown = []
        self.melds = []
        self._interrupted = False
        self.custom_swap = {}
        self.pending_pon = {}
        self.position = None
        self.pons = set()
        self.opened = False
        self.blocked = ()
        self.pending_call = None
        self.call_read = None
        self.call_sent_at = None
        self.claimed = None
        self.pending_claim = None
        self.last_prompt = -10
        self.skip_calls = False
        self._count_lock = None
        self.clear_prompt()
        self.after_pon = 0
        self.kan = None

    def update_position(self, current, elapsed, *, locked):
        if self._interrupted and current and current.ippatsu:
            current = replace(current, ippatsu=())
        if current and self.claimed:
            # 牌河末张要连续四帧变短才从日志删除，自家实际鸣牌已由余牌核实。
            # 这段时间内移除那一张，避免副露和牌河重复扣减。
            seat, old, move = self.claimed
            row = next((r.river for r in current.rivals if r.seat == seat), ())
            if row == old and elapsed - move[2] < 2.5:
                current = replace(current, last=move).without_last()
            else:
                self.claimed = None
        if self.position != current:
            self.position = current
            if not locked:
                self.decision = None

    def reset_turn(self):
        self.search_deadline = None
        self._planned_call = None
        self.clear_read()

    def clear_read(self):
        """同巡复读时保留已经开始的出牌时限。"""
        self.read_wait = False
        self.hand = ()
        self.partial = ()
        self.partial_xs = ()
        self.xs = ()
        self.decision = None
        self.last_read = -10
        self.declined = False
        self.riichi_offer = None

    def end_call_turn(self):
        # 食替限制仅适用于鸣牌后的第一次出牌，与是否成功读取余牌无关。
        self.after_pon = 0
        self._planned_call = None
        self.blocked = ()
        self.call_sent_at = self.call_read = None

    def packed_size(self):
        if self.pending_call and self.pending_call.kind in ("chi", "pon"):
            return len(self.pending_call.rest)
        if self.pending_pon:
            return len(next(iter(self.pending_pon)))
        return self.after_pon

    def clear_prompt(self):
        self.prompt = self.prompt_gap = None

    def matches(self, xs):
        return len(self.xs) == len(xs) and all(abs(x - y) <= 3 for x, y in zip(self.xs, xs))

    def record(self, tile):
        self._planned_call = None
        self._interrupted = False
        self.river.append(tile)

    def _interrupt_ippatsu(self):
        # 自家吃碰杠由余牌确认，后台牌河快照可能还没更新。
        self._interrupted = True
        if self.position and self.position.ippatsu:
            self.position = replace(self.position, ippatsu=())

    @property
    def call_plan(self) -> CallPlan | None:
        if self._planned_call and not (self.pending_call or self.pending_pon or self.kan):
            return self._planned_call.plan
        return None

    # 鸣牌后牌位会重排。按确认的余牌和预案牌名重新定位，不能沿用鸣牌前的数字下标。
    def planned_index(self, hand) -> int | None:
        """只在吃碰后的实测余牌完全一致时，按完整牌名重找本巡可出的牌位。"""
        plan = self.call_plan
        if (not plan or not hand or len(hand) not in (2, 5, 8, 11) or self.after_pon != len(hand)
                or any(name not in tiles._IDS for name in hand)
                or sorted(hand) != sorted(self._planned_call.rest) or plan.tile not in hand
                or max(tiles._parse((*hand, *self.shown))[1]) > 4):
            return None
        tile = tiles._IDS[plan.tile]
        if tile in self.blocked or tile in self._planned_call.forbidden:
            return None
        return hand.index(plan.tile)

    # 此时才把待确认的吃碰计入已公开牌。先记账会在按钮取消或组合选择失败时污染后续向听计算。
    def accept_call(self, hand):
        call = self.pending_call
        if call is None or len(hand) != len(call.rest) + (call.kind == "kan"):
            return False
        if sorted(hand[:len(call.rest)]) != sorted(call.rest):
            return False
        self.opened = True
        self.rest_image = None
        self.claimed, self.pending_claim = self.pending_claim, None
        self.shown.extend(call.meld)
        self.melds.append((call.kind, call.meld))
        self._interrupt_ippatsu()
        if call.kind == "pon":
            self.pons.add(tiles._IDS[call.meld[0]])
        self.blocked = call.forbidden
        self.after_pon = 0 if call.kind == "kan" else len(hand)
        self.pending_call = None
        self.reset_turn()
        if call.kind in ("chi", "pon") and call.plan:
            self._planned_call = call
        return True

    def accept_pon(self, hand):
        meld = self.pending_pon.get(tuple(sorted(hand)))
        if not meld:
            return False
        self.shown.extend(meld)
        self.melds.append(("pon", meld))
        self._interrupt_ippatsu()
        self.pons.add(tiles._IDS[meld[0]])
        self.rest_image = None
        self.opened = True
        self.after_pon = len(hand)
        self.pending_pon = {}
        self.reset_turn()
        return True

    # 杠可能来自暗手，也可能升级原来的碰。确认时要同时处理补张和已公开牌组。
    def accept_kan(self, size, hand):
        if not self.kan or size != len(self.kan.rest) + 1:
            return False
        if self.kan.kind == "kakan":
            tile = tiles._IDS[self.kan.meld[0]]
            if (
                len(hand) != size or any(label not in tiles._IDS for label in hand)
                or max(tiles._parse(hand)[1]) > 4
                or any(tiles._IDS[x] == tile for x in hand)
                or sorted(hand[:-1]) != sorted(self.kan.rest)
            ):
                return False
            self.pons.discard(tile)
            for i, (kind, group) in enumerate(self.melds):
                if kind == "pon" and tiles._IDS[group[0]] == tile:
                    self.melds[i] = ("kakan", group + self.kan.meld)
                    break
        else:
            self.melds.append((self.kan.kind, self.kan.meld))
        self.shown.extend(self.kan.meld)
        self._interrupt_ippatsu()
        self.rest_image = None
        self._planned_call = None
        self.kan = None
        return True


def _fits_history(row, history):
    """保留已核实的旧格。反光缺字可以等待复核，有明确冲突或整行被挡时不能沿用。"""
    if len(row) != len(history):
        return False
    covered = 0
    for tile, old in zip(row, history):
        if tile.name == old:
            continue
        if tile.name != "?" or old not in tiles._IDS:
            return False
        covered += 1
    return not covered or covered <= 2 and covered < len(row)


def offered_discard(rows, position, elapsed):
    """只供提示首帧预判。相对已确认牌河仅新增一张，鸣牌前须用新画面再次核对。"""
    if not rows or "self" not in rows or not _fits_history(rows["self"], position.own):
        return None
    changed = []
    for rival in position.rivals:
        if rival.seat not in rows:
            return None
        row = rows[rival.seat]
        if _fits_history(row, rival.river):
            continue
        if (not row or not _fits_history(row[:-1], rival.river) or row[-1].name not in tiles._IDS
                or row[-1].confidence < .88 or row[-1].sideways):
            return None
        changed.append(replace(rival, river=rival.river + (row[-1].name,)))
    if len(changed) != 1:
        return None
    new = changed[0]
    proposed = replace(position, last=(new.seat, new.river[-1], elapsed),
                       rivals=tuple(new if r.seat == new.seat else r for r in position.rivals))
    return proposed if max(proposed.visible((), ())) <= 4 else None


def _same_rivers(a, b):
    return (a.own == b.own and tuple((r.seat, r.river) for r in a.rivals)
            == tuple((r.seat, r.river) for r in b.rivals))


@dataclass
class CallPrompt:
    """只保留同一提示期间的舍牌证据。决策用最新快照，点击由新帧单独授权。"""

    started: float
    keys: frozenset
    baseline: Position | None
    confirmed: Position | None = None
    issue: str | None = None
    retry: Position | None = None
    reads: int = 0
    next_read: float = 0.
    first_buttons: tuple = ()
    lamp: str | None = None
    rejected_skips: int = 0
    next_skip: float = 0.
    policy_left: float = .35  # 同一次提示内所有策略计算共用，不包括等待新图。
    evidence_since: float | None = None

    def reset_evidence(self, elapsed, keys=frozenset(), baseline=None):
        """文字或灯位闪动时丢弃旧证据，保留已消耗的时间和复核次数。"""
        return CallPrompt(self.started, keys, baseline, issue=self.issue if self.policy_left <= 0 else None,
                          policy_left=self.policy_left, rejected_skips=self.rejected_skips,
                          next_skip=self.next_skip, reads=self.reads, evidence_since=elapsed)

    def matches(self, options, seat):
        return (self.keys == options.keys() and (not self.lamp or seat in (None, self.lamp))
                and all(max(abs(a-b) for a, b in zip(old, options[key])) <= 6
                        for old, key in zip(self.first_buttons, sorted(self.keys))))

    def poll(self, elapsed, options, seat, *, short=False):
        """提示刚出现时立即识别。无有效进展时减少读牌，及时结束同一提示。"""
        if not self.first_buttons:
            self.first_buttons = tuple(options[k] for k in sorted(options))
        if not self.matches(options, seat):
            return "changed"
        if seat:
            self.lamp = seat
        # 首次仍按策略判断。时间紧张时停止复读，跳过也不能把四次复核都耗在牌面上。
        if (self.reads and short or self.rejected_skips >= 2 or self.policy_left <= 0
                or self.reads >= 2 and (elapsed - self.started >= 1.35 or self.reads >= 6)):
            return "expired"
        if elapsed < self.next_read:
            return "wait"
        self.reads += 1
        self.next_read = elapsed + min(.32, .08 + self.reads * .05)
        return "read"

    def recover_call(self, current, elapsed, rows, seat):
        """错过新增事件时，连续两次核对同一灯位、四家稳定牌河和末张。"""
        previous, self.retry = self.retry, None
        actions = self.keys - {"skip"}
        if ("skip" not in self.keys or not actions or actions - {"chi", "pon", "kan"}
                or seat not in ("left", "top", "right") or "chi" in actions and seat != "left"):
            return None
        if (not current or current.last or not rows or not rows.get(seat)
                or rows[seat][-1].sideways or rows[seat][-1].confidence < .88):
            return None
        # 历史记录可能把特效误存为额外的未知尾格。只在新图中该格已经消失时
        # 暂时修正本次提示的快照，绝不把当前画面的倒数第二张当作最新舍牌。
        prior = next((r for r in current.rivals if r.seat == seat), None)
        if prior is None:
            return None
        if len(prior.river) == len(rows[seat])+1 and prior.river[-1] == "?":
            current = replace(current, rivals=tuple(
                replace(r, river=r.river[:-1]) if r.seat == seat else r for r in current.rivals))
        expected = {r.seat: r.river for r in current.rivals}
        expected["self"] = current.own
        if rows.keys() != expected.keys() or any(
            not _fits_history(rows[s], names) or any(n not in tiles._IDS for n in names)
            for s, names in expected.items()
        ):
            return None
        if rows[seat][-1].name not in tiles._IDS:
            return None
        candidate = replace(current, last=(seat, rows[seat][-1].name, elapsed))
        self.retry = candidate
        if (not previous or not .08 <= elapsed - previous.last[2] <= 1.25
                or previous.last[0] != seat or not _same_rivers(previous, current)):
            return None
        return candidate

    # 在同一提示的基线上寻找新增舍牌。重读牌河是为了补证据，不能跨提示借用上一次的来源。
    def resolve(self, current, elapsed, read_rows):
        if current is None:
            self.confirmed = None
            return None, False
        # 后台记录的是舍牌首次出现的时刻，允许它略早于操作提示。
        since = self.started if self.evidence_since is None else self.evidence_since
        if current.last and since - .48 <= current.last[2] <= elapsed:
            self.confirmed = current
            return current, True
        if self.confirmed and not current.last and _same_rivers(current, self.confirmed):
            # 超过后台的事件时限后仍可重读手牌，但不再允许末张缺字。
            return replace(current, last=self.confirmed.last), False
        self.confirmed = None
        # 首帧高亮消退时，后台可能已把新增牌计入牌河。此时与提示前的
        # 快照比较，只认恰好新增一张、与当前快照及新画面一致的结果。
        if self.baseline and not _same_rivers(self.baseline, current):
            before = {r.seat: r.river for r in self.baseline.rivals}
            changed = [r for r in current.rivals if before.get(r.seat) != r.river]
            if (current.own == self.baseline.own and len(changed) == 1 and changed[0].river
                    and changed[0].river[:-1] == before.get(changed[0].seat)):
                retry = offered_discard(read_rows(), self.baseline, elapsed)
                if retry and _same_rivers(retry, current):
                    return replace(current, last=retry.last), False
                return None, False
            self.baseline = None
        return offered_discard(read_rows(), current, elapsed), False


@dataclass
class RoomState:
    """每一整局重新判定。两张不同时间的画面一致后锁定，局间结算不重判。"""

    kind: str | None = None
    candidate: str | None = None
    next_check: float = -1

    def observe(self, kind, t):
        if self.kind or t < self.next_check:
            return False
        if kind and kind == self.candidate:
            self.kind = kind
            return True
        self.candidate = kind
        self.next_check = t + (.08 if kind else 1.25)
        return False
