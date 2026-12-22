"""牌局状态。只接收已读出的牌、布局和桌面快照，不读取画面或发送输入。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from table_state import Position

import tiles


class RoundState:
    def __init__(self, level):
        self.level = level
        self.feed = None
        self.new_round()

    def new_round(self):
        self.reset_turn()
        self.river = []
        self.shown = []
        self.melds = []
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
        self.clear_prompt()
        self.after_pon = 0
        self.kan = None

    def update_position(self, current, elapsed, *, locked):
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
        self.blocked = ()
        self.call_sent_at = self.call_read = None

    def packed_size(self):
        if self.pending_call and self.pending_call.kind in ("chi", "pon"):
            return len(self.pending_call.rest)
        if self.pending_pon:
            return len(next(iter(self.pending_pon)))
        return self.after_pon

    def clear_prompt(self):
        self.prompt = None

    def matches(self, xs):
        return len(self.xs) == len(xs) and all(abs(x - y) <= 3 for x, y in zip(self.xs, xs))

    def record(self, tile):
        self.river.append(tile)

    def accept_call(self, hand):
        call = self.pending_call
        if call is None or len(hand) != len(call.rest) + (call.kind == "kan"):
            return False
        if sorted(hand[:len(call.rest)]) != sorted(call.rest):
            return False
        self.opened = True
        self.claimed, self.pending_claim = self.pending_claim, None
        self.shown.extend(call.meld)
        self.melds.append((call.kind, call.meld))
        if call.kind == "pon":
            self.pons.add(tiles._IDS[call.meld[0]])
        self.blocked = call.forbidden
        self.after_pon = 0 if call.kind == "kan" else len(hand)
        self.pending_call = None
        self.reset_turn()
        return True

    def accept_pon(self, hand):
        meld = self.pending_pon.get(tuple(sorted(hand)))
        if not meld:
            return False
        self.shown.extend(meld)
        self.melds.append(("pon", meld))
        self.pons.add(tiles._IDS[meld[0]])
        self.opened = True
        self.after_pon = len(hand)
        self.pending_pon = {}
        self.reset_turn()
        return True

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
        self.kan = None
        return True


def offered_discard(rows, position, elapsed):
    """只供提示首帧预判。相对已确认牌河仅新增一张，鸣牌前须用新画面再次核对。"""
    if not rows or tuple(t.name for t in rows["self"]) != position.own:
        return None
    changed = []
    for rival in position.rivals:
        row = rows[rival.seat]
        names = tuple(t.name for t in row)
        if names == rival.river:
            continue
        if (not row or names[:-1] != rival.river or names[-1] not in tiles._IDS
                or row[-1].confidence < .88 or row[-1].sideways):
            return None
        changed.append(replace(rival, river=names))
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

    def recover_call(self, current, elapsed, rows, seat):
        """错过新增事件时，连续两次核对同一灯位、四家稳定牌河和末张。"""
        previous, self.retry = self.retry, None
        if self.keys == {"chi", "skip"}:
            if seat != "left":
                return None
        elif self.keys != {"pon", "skip"} or seat not in ("left", "top", "right"):
            return None
        if (not current or current.last or not rows or not rows.get(seat)
                or rows[seat][-1].sideways or rows[seat][-1].confidence < .88):
            return None
        expected = {r.seat: r.river for r in current.rivals}
        expected["self"] = current.own
        if rows.keys() != expected.keys() or any(
            tuple(t.name for t in rows[s]) != names or any(n not in tiles._IDS for n in names)
            for s, names in expected.items()
        ):
            return None
        candidate = replace(current, last=(seat, rows[seat][-1].name, elapsed))
        self.retry = candidate
        if (not previous or not .08 <= elapsed - previous.last[2] <= .85
                or previous.last[0] != seat or not _same_rivers(previous, current)):
            return None
        return candidate

    def resolve(self, current, elapsed, read_rows):
        if current is None:
            self.confirmed = None
            return None, False
        # 后台记录的是舍牌首次出现的时刻，允许它略早于操作提示。
        if current.last and self.started - .48 <= current.last[2] <= elapsed:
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
