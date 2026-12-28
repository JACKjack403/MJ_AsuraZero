"""供浑天、混天和魂天使用的不可变牌桌快照，不跨线程传递画面或可变日志对象。"""

from dataclasses import replace

import cv2

from river import LABELS, Reader
from table_state import IDS, OTHERS, SEATS, Position, Rival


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


# 输入是后台已确认的区域记录。被鸣走的舍牌同时带有来源信息，后续合并本地出牌记录时需要去重。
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

    def __init__(self, track_ippatsu=False):
        self.rows = None
        self.pending = None
        self.passed = {s: set() for s in OTHERS}
        self.track_ippatsu = track_ippatsu
        self.groups = None
        self.ippatsu = set()

    def update(self, journal, position):
        rows = {
            s: tuple((t.name, t.sideways) for t in journal.stable[s])
            for s in SEATS
        }
        previous = self.rows
        self.rows = rows
        changed = [s for s in SEATS if previous and previous[s] != rows[s]]
        if self.track_ippatsu:
            groups = tuple(r.groups for r in position.rivals)
            if groups != self.groups or len(changed) > 1:
                self.ippatsu.clear()
            elif changed:
                seat = changed[0]
                row = rows[seat]
                if (seat == "self" or not row or row[:-1] != previous[seat]
                        or row[-1][0] not in IDS or journal.stable[seat][-1].confidence < .88):
                    self.ippatsu.clear()
                else:
                    self.ippatsu.discard(seat)
                    if row[-1][1] and not any(flag for _, flag in previous[seat]):
                        self.ippatsu.add(seat)
            self.groups = groups
            self.ippatsu.intersection_update(r.seat for r in position.active if r.sideways)
            position = replace(position, ippatsu=tuple(sorted(self.ippatsu)))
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

    def __init__(self, track_passes=False, *, track_ippatsu=False):
        self.track_passes = track_passes
        self.track_ippatsu = track_ippatsu
        self.history = None
        self.latest = None
        self.valid_after = -1
        self.previous = None
        self.candidate = None
        self.button = None
        self.seen_dealer = None
        self._excess = None
        self.count_error = None
        self._clean = None
        self.count_recovered = None

    # 解除保护的证据比维持上一份出牌参考更严格。暗杠的外侧牌背允许未知，内侧两张必须可读。
    @staticmethod
    def _verified_counts(journal, rows):
        # 已确认的旧快照仍可用于出牌，但不能单独解除保护。
        raw = getattr(journal, "previous_table", None)
        confirmed = journal.table.confirmed
        if not raw or journal.obscured or getattr(journal, "over_limit", None):
            return False
        indicators = raw.get("dora_indicators")
        if (not indicators or "?" in indicators or indicators != confirmed.get("dora_indicators")
                or raw["melds"] != confirmed.get("melds")):
            return False
        for seat in OTHERS:
            info = raw["melds"].get(seat)
            if not info or not info["complete"]:
                return False
            for g in info["groups"]:
                names = g["tiles"][1:3] if g["kind"] == "ankan" else g["tiles"]
                if g.get("inferred") or any(name not in IDS for name in names):
                    return False
        return all(
            seat in journal.previous and rows[seat] == tuple(t.name for t in journal.stable[seat])
            and all(t.name in IDS and t.confidence >= .88 for t in journal.previous[seat])
            for seat in SEATS
        )

    # 只有同一份完整桌面持续出现才可解除对应异常。仍有新舍牌、牌组变化或停帧时重新累计。
    def _recover_count(self, journal, rows, visible, elapsed):
        if (elapsed <= self.valid_after or self.latest[2] is None
                or not visible[IDS[self.count_error[1]]]
                or not self._verified_counts(journal, rows)):
            self._clean = None
            return
        # 相同的完整桌面连续可见。换牌、重定位、遮挡和停帧均打断计时。
        signature = rows, visible, journal.previous_table["melds"], journal.previous_table["dora_indicators"]
        if self._clean:
            previous, since, last, n = self._clean
            if previous == signature and last > self.valid_after and 0 < elapsed - last <= .6:
                if n + 1 >= 5 and elapsed - since >= 1.25:
                    self.count_recovered = self.count_error
                    self.count_error = self._clean = None
                    return
                self._clean = signature, since, elapsed, n + 1
                return
        self._clean = signature, elapsed, elapsed, 1

    def _check_count(self, number, elapsed, excess):
        # 副露比来源家的牌河缩短先确认。短暂重复仍只丢弃快照，不改变本局鸣牌。
        if not excess:
            self._excess = None
            return
        tile, count = excess
        if (not self._excess or self._excess[0] != tile or not self.latest
                or elapsed - self.latest[1] > .85):
            self._excess = tile, elapsed, 1
            return
        _, since, frames = self._excess
        frames += 1
        self._excess = tile, since, frames
        if not self.count_error and frames >= 3 and elapsed - since >= .75:
            self.count_recovered = None
            self.count_error = number, tile, count

    # 先判断当前帧是否可用，再更新候选舍牌。
    # latest 的时间戳供前台拒绝过期快照，不能用读取时间代替。
    def publish(self, journal, frame, reader, elapsed):
        number = journal.round
        if not self.latest or self.latest[0] != number:
            self._excess = None
            self._clean = None
            if self.count_error and self.count_error[0] != number:
                self.count_error = None
            if self.count_recovered and self.count_recovered[0] != number:
                self.count_recovered = None
            self.previous = self.candidate = self.button = self.seen_dealer = None
            self.history = None
        elif elapsed - self.latest[1] > 0.85 or self.latest[1] <= self.valid_after:
            self.history = None
        if reader.status != "visible" or journal.last_status != "visible":
            self._clean = None
            self._check_count(number, elapsed, journal.over_limit if journal.last_status == "inconsistent" else None)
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
        visible = position.visible((), ())
        count = max(visible)
        excess = None
        if count > 4 and not partial:
            tile = visible.index(count)
            # 末张被鸣走后，牌河要四帧才能确认缩短。旧末张尚在时不累计该牌。
            shrinking = any(len(rows[s]) < len(row) and IDS.get(row[-1].name) == tile
                            for s, row in journal.stable.items())
            if not shrinking:
                excess = LABELS[tile], count
        conflict = getattr(journal.table, "over_limit", None)
        self._check_count(number, elapsed, excess or (conflict if not partial else None))
        if count > 4 or conflict:
            self.previous = self.candidate = None
            position = None
        if partial or position is None:
            self.history = None
        elif self.track_passes:
            if self.history is None:
                self.history = PassHistory(self.track_ippatsu)
            position = self.history.update(journal, position)
        seed = reader.fork() if position and not partial and isinstance(reader, Reader) else None
        self.latest = number, elapsed, position, seed
        if self.count_error:
            self._recover_count(journal, rows, visible, elapsed)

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
