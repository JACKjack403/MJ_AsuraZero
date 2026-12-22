"""供浑天、混天和魂天使用的不可变牌桌快照，不跨线程传递画面或可变日志对象。"""

from collections import Counter
from dataclasses import dataclass, replace

import cv2

import tiles
from river import SEATS, Reader

OTHERS = SEATS[:3]
IDS = tiles._IDS
VALUES = (27, 31, 32, 33)


def dealer(frame, b):
    # 四个风位角标中仅庄家为红底。按上家、对家、下家、自家排列。
    found = []
    for seat, (x, y) in zip(SEATS, [(-86, -61), (86, -61), (91, 60), (-91, 60)]):
        cx, cy = round(b.x + x * b.sx), round(b.y + y * b.sy)
        w, h = round(17 * b.sx), round(9 * b.sy)
        crop = frame[cy - h : cy + h, cx - w : cx + w]
        if not crop.size:
            continue
        _, g, r = cv2.split(crop)
        if ((r > 95) & (cv2.subtract(r, g) > 60)).mean() > 0.23:
            found.append(seat)
    return found[0] if len(found) == 1 else None


@dataclass(frozen=True)
class Rival:
    seat: str
    river: tuple = ()
    sideways: bool = False
    groups: tuple = ()
    called: tuple = ()
    declaration: str | None = None
    passed: tuple = ()

    @property
    def safe(self):
        return frozenset(IDS[x] for x in self.river + self.called if x in IDS)


@dataclass(frozen=True)
class Position:
    rivals: tuple = ()
    own: tuple = ()
    indicators: tuple = ()
    dora: tuple = ()
    retired: tuple = ()
    count: int | None = None
    dealer: str | None = None
    scores: tuple = ()
    # (座位，牌名，首次出现的时刻)，仅连续两帧确认的单张新增弃牌。
    last: tuple | None = None
    own_called: tuple = ()

    @property
    def active(self):
        return tuple(r for r in self.rivals if r.seat not in self.retired)

    @property
    def honors(self):
        if self.dealer is None:
            return VALUES
        return tuple(dict.fromkeys((*VALUES, 27 + (SEATS.index(self.dealer) + 1) % 4)))

    @property
    def opponents(self):
        if "self" in self.retired:
            return 0
        if self.count is not None:
            return max(0, 3 - max(len(self.retired), self.count))
        return None if not self.retired else 3 - len(self.retired)

    @property
    def tsumo(self):
        n = self.opponents
        if n is None:
            return 2 / 3
        if not n:
            return 0.0
        if self.dealer in (None, "self"):
            return n / 3
        # 闲家自摸时庄家付两份。未知退场座位按余下座位平均。
        pool = [s for s in OTHERS if s not in self.retired]
        return (n + (n / len(pool) if self.dealer in pool else 0)) / 4

    @property
    def lead(self):
        if not self.scores:
            return 0
        return self.scores[-1] - max(self.scores[:3])

    def without_last(self):
        if not self.last:
            return self
        seat, label, _ = self.last
        return replace(
            self,
            last=None,
            rivals=tuple(
                replace(r, river=r.river[:-1], called=(*r.called, label))
                if r.seat == seat and r.river and r.river[-1] == label
                else r
                for r in self.rivals
            ),
        )

    def visible(self, local, shown):
        # 屏幕中的自家牌河、已被鸣走的自家舍牌与本地点击历史有重叠。
        def counts(names):
            return Counter(IDS[x] for x in names if x in IDS)

        own = counts(self.own) | (counts(local) - counts(self.own_called))
        public = own + counts(shown) + counts(self.indicators)
        for r in self.rivals:
            public.update(counts(r.river))
            for group in r.groups:
                public.update(counts(group))
        return tuple(public[i] for i in range(34))

    def pressure(self, r):
        g = r.groups
        exposed = [IDS[x] for m in g for x in m if x in IDS]
        bonus = sum(self.dora.count(t) for t in exposed)
        yakuhai = sum(exposed.count(t) >= 3 for t in VALUES)
        suits = {i // 9 for i in exposed if i < 27}
        flush = next(iter(suits)) if len(suits) == 1 and len(g) >= 2 else None
        weight = max(1.0 if r.sideways else 0.0, (0, 0.17, 0.47, 0.82, 1.0)[min(4, len(g))])
        if len(r.river) >= 12:
            weight = max(0.23, weight + 0.11)
        if g:
            weight += 0.12 * yakuhai + 0.12 * min(3, bonus) + 0.14 * (flush is not None)
        return weight * (1.18 if r.seat == self.dealer else 1), flush

    @property
    def threat(self):
        return max((self.pressure(r)[0] for r in self.active), default=0.0)

    def danger(self, counts, visible):
        """危险度仅作排序，逐家判断现物、筋、壁、字牌、染手，保留多家夹击的风险。"""
        seen = tuple(min(a + b, 4) for a, b in zip(counts, visible))
        rivals = [(r.safe, *self.pressure(r)) for r in self.active]
        risk = []
        for i in range(34):
            per = []
            for safe, weight, flush in rivals:
                if not weight or i in safe:
                    continue
                if i >= 27:
                    cost = (1.05 if i in VALUES else 0.86) * [1.0, 1.0, 0.64, 0.29, 0.07][seen[i]]
                else:
                    rank = i % 9
                    # 只有所有可能的两面方向都通过筋或壁，才显著降险。
                    sides = []
                    for step in (-1, 1):
                        if not 0 <= rank + 3 * step < 9:
                            continue
                        wall = max(seen[i + step], seen[i + 2 * step])
                        sides.append(
                            0.16
                            if wall == 4
                            else 0.26
                            if i + 3 * step in safe
                            else 0.66
                            if wall == 3
                            else 1.0
                        )
                    cost = (0.22 + 0.87 * sum(sides) / len(sides)) * (
                        0.71 if rank in (0, 8) else 1.0
                    )
                    if flush is not None:
                        cost *= 1.55 if i // 9 == flush else 0.69
                per.append(weight * cost * (1 + 0.32 * self.dora.count(i)))
            risk.append(max(per, default=0.0) * 0.68 + 0.32 * sum(per))
        return tuple(risk)


def snapshot(journal, button, last):
    extra = journal.table.confirmed
    melds = extra.get("melds", {})
    called = {s: [] for s in SEATS}
    groups = {s: [] for s in OTHERS}
    for s, info in melds.items():
        for m in info["groups"]:
            codes = tuple(m["tiles"])
            if m.get("base") in IDS:
                codes = tuple(m["base"] if x == "?" else x for x in codes)
            groups[s].append(codes)
            if m.get("source") and m.get("called_index"):
                called[m["source"]].append(codes[m["called_index"] - 1])
    rivers = {s: tuple(t.name for t in journal.stable[s]) for s in SEATS}
    rivals = tuple(
        Rival(
            s,
            rivers[s],
            any(t.sideways for t in journal.stable[s]),
            tuple(groups[s]),
            tuple(called[s]),
            next((t.name for t in journal.stable[s] if t.sideways), None),
        )
        for s in OTHERS
    )
    status = extra.get("retirement", {})
    pts = extra.get("scores")
    return Position(
        rivals,
        rivers["self"],
        tuple(extra.get("dora_indicators", ())),
        tuple(IDS[x] for x in extra.get("dora", ()) if x in IDS),
        tuple(status.get("retired_seats", ())),
        status.get("retired_count"),
        button,
        tuple(pts[s] for s in SEATS) if pts else (),
        last,
        tuple(called["self"]),
    )


class PassHistory:
    """只用连续可见、逐张确认的弃牌。下一次弃牌才证实上一次已通过。"""

    def __init__(self):
        self.rows = None
        self.pending = None
        self.passed = {s: set() for s in OTHERS}

    def update(self, journal, position):
        rows = {
            s: tuple((t.name, t.sideways) for t in journal.stable[s])
            for s in SEATS
        }
        previous = self.rows
        self.rows = rows
        changed = [s for s in SEATS if previous and previous[s] != rows[s]]
        if changed:
            s = changed[0]
            row = rows[s]
            if len(changed) != 1 or not row or row[:-1] != previous[s]:
                # 牌河修正、缩短或同时更新，时间关系不再可靠。
                self.pending = None
                self.passed = {seat: set() for seat in OTHERS}
            elif row[-1][0] not in IDS or journal.stable[s][-1].confidence < 0.88:
                self.pending = None
            else:
                if self.pending:
                    tile, seats = self.pending
                    for seat in seats:
                        self.passed[seat].add(tile)
                seats = tuple(
                    r.seat for r in position.active
                    if r.seat != s and r.sideways and r.declaration in IDS
                )
                self.pending = row[-1][0], seats
        return replace(position, rivals=tuple(
            replace(r, passed=tuple(sorted(self.passed[r.seat])))
            for r in position.rivals
        ))


def same_discard(frame, position, *, confirmed_call=False, reader=None):
    """按下前核对四家牌河长度和末张，避免提示切换后沿用上一张的决定。"""
    if not position.last:
        return False
    seat, code, _ = position.last
    index = next((len(r.river) - 1 for r in position.rivals if r.seat == seat), -1)
    rows = (reader or Reader()).read(frame, verify=(seat, index))
    if not rows or index < 0:
        return False
    row = rows[seat]
    if not row or row[-1].name not in (code, "?"):
        return False
    # 仅执行已由后台连续两帧确认的鸣牌时，允许最新一帧因高亮临时缺字。
    # 跳过、首帧推断和读到另一张牌均不得走此分支。
    if not confirmed_call and (row[-1].name == "?" or row[-1].confidence < .88):
        return False
    expected = {r.seat: r.river for r in position.rivals}
    expected["self"] = position.own
    return all(len(rows[s]) == len(names) and all(
        t.name in ("?", name) or name == "?" for t, name in zip(rows[s], names)
    ) for s, names in expected.items())


class Feed:
    """后台写入完整快照后一次替换。前台不等待推理，不读磁盘。"""

    def __init__(self, track_passes=False):
        self.track_passes = track_passes
        self.history = None
        self.latest = None
        self.valid_after = -1
        self.previous = None
        self.candidate = None
        self.button = None
        self.seen_dealer = None

    def publish(self, journal, frame, reader, elapsed):
        number = journal.round
        if not self.latest or self.latest[0] != number:
            self.previous = self.candidate = self.button = self.seen_dealer = None
            self.history = None
        elif elapsed - self.latest[1] > 0.85 or self.latest[1] <= self.valid_after:
            self.history = None
        if reader.status != "visible" or journal.last_status != "visible":
            self.history = None
            self.previous = self.candidate = self.seen_dealer = None
            self.latest = number, elapsed, None, None
            return
        button = dealer(frame, reader.board)
        if button and button == self.seen_dealer:
            self.button = button
        self.seen_dealer = button
        rows = {s: tuple(t.name for t in journal.previous.get(s, ())) for s in SEATS}
        # 局部遮挡时继续使用已确认的公开信息，但不能把画面恢复当成新增舍牌。
        partial = bool(journal.obscured.intersection(SEATS))
        if not partial and self.previous and elapsed - self.latest[1] <= 0.85:
            delta = [s for s in SEATS if self.previous[s] != rows[s]]
            if delta:
                self.candidate = None
                if len(delta) == 1 and delta[0] != "self":
                    s = delta[0]
                    if rows[s] and rows[s][:-1] == self.previous[s] and rows[s][-1] in IDS:
                        self.candidate = s, rows[s][-1], elapsed
        else:
            self.candidate = None
        self.previous = None if partial else rows
        last = None
        if self.candidate:
            s, _, when = self.candidate
            if (
                0 < elapsed - when < 1.45
                and journal.previous[s][-1].confidence >= 0.88
                and rows[s] == tuple(t.name for t in journal.stable[s])
            ):
                last = self.candidate
        position = snapshot(journal, self.button, last)
        # 被鸣走的牌可能暂时同时出现在牌河和副露，等画面稳定后再采用。
        if max(position.visible((), ())) > 4:
            self.previous = self.candidate = None
            position = None
        if partial or position is None:
            self.history = None
        elif self.track_passes:
            if self.history is None:
                self.history = PassHistory()
            position = self.history.update(journal, position)
        seed = reader.fork() if position and not partial and isinstance(reader, Reader) else None
        self.latest = number, elapsed, position, seed

    def _fresh(self, number, elapsed):
        data = self.latest
        if data and data[0] == number and data[1] > self.valid_after and 0 <= elapsed - data[1] <= 0.95:
            return data
        return None

    def read(self, number, elapsed):
        data = self._fresh(number, elapsed)
        return data[2] if data else None

    def prompt_reader(self, number, elapsed):
        data = self._fresh(number, elapsed)
        return data[3].fork() if data and data[3] else Reader()
