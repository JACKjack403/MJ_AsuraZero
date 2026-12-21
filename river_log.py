"""牌河观察记录。单向消费画面，任何识别结果都不会发送给策略。"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from river import LABELS, SEATS
from table_history import TableHistory
from table_read import TableReader


def _normal(name):
    return "5" + name[1] if name.startswith("0") else name


def describe(rivers, table=None):
    total = Counter()
    seats = {}
    for seat in SEATS:
        row = rivers[seat]
        labels = [t.name for t in row]
        known = [_normal(x) for x in labels if x != "?"]
        sideways = [i for i, t in enumerate(row, 1) if t.sideways]
        total.update(known)
        types = Counter(x[1] for x in known)
        seats[seat] = {
            "tiles": labels,
            "count": len(labels),
            "unknown": [i for i, name in enumerate(labels, 1) if name == "?"],
            "sideways": sideways,
            "after_sideways": labels[sideways[0] :] if len(sideways) == 1 else None,
            "confidence": [t.confidence for t in row],
            "suits": {k: types[k] for k in "mpsz"},
            "terminal_honor_count": sum(x[1] == "z" or x[0] in "19" for x in known),
            "by_tile": dict(Counter(known)),
        }
    return {
        **(table or {}),
        "seats": seats,
        "visible_counts": dict(total),
        "outside_rivers_upper_bound": {k: max(0, 4 - total[k]) for k in LABELS if k[0] != "0"},
        "red_fives": dict(
            Counter(t.name for row in rivers.values() for t in row if t.name.startswith("0"))
        ),
        "unknown_count": sum(len(s["unknown"]) for s in seats.values()),
        "over_four": [name for name, n in total.items() if n > 4],
    }


def _key(row):
    return tuple((t.name, t.sideways) for t in row)


class Journal:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.round = None
        self.previous = {}
        self.stable = {}
        self.last_status = None
        self.last_written = None
        self.table = TableHistory()
        self.previous_table = None
        self.repeats = {}

    def _event(self, kind, elapsed, **info):
        record = {"round": self.round, "seconds": round(elapsed, 3), "event": kind, **info}
        with (self.folder / "river_events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    def update(self, round_no, elapsed, rivers, table=None, status=None):
        if self.round != round_no:
            self.round = round_no
            self.previous = {}
            self.stable = {s: [] for s in SEATS}
            self.table = TableHistory()
            self.previous_table = None
            self.repeats.clear()
            self._event("round_start", elapsed)
            self.last_status = None
        status = status or ("visible" if rivers is not None else "unavailable")
        changed = status != self.last_status
        if rivers is None:
            table = None
        if table != self.previous_table:
            changed = True
            self.previous_table = table
        for kind, info in self.table.update(table):
            self._event(kind, elapsed, **info)
            changed = True
        if rivers is None:
            if changed:
                self._event(status, elapsed)
            self.previous = {}
            self.repeats.clear()
        else:
            for seat, row in rivers.items():
                before = self.previous.get(seat)
                self.repeats[seat] = (
                    self.repeats.get(seat, 0) + 1
                    if before is not None and _key(before) == _key(row)
                    else 1
                )
                if before is None or _key(before) != _key(row):
                    self._event(
                        "observed",
                        elapsed,
                        seat=seat,
                        tiles=[t.name for t in row],
                        sideways=[i for i, t in enumerate(row, 1) if t.sideways],
                        confidence=[t.confidence for t in row],
                    )
                    changed = True
                if before is None:
                    continue
                stable = self.stable[seat]
                # 闪光、横幅或手部动画可能让旧牌被暂时读成另一张。
                # 修改已知牌或删去末张之前要求更长的连续稳定画面。
                if len(row) < len(stable) - 1:
                    continue
                if self.repeats[seat] < 4 and (
                    len(row) < len(stable)
                    or any(
                        a.name != "?"
                        and b.name != "?"
                        and (a.name, a.sideways) != (b.name, b.sideways)
                        for a, b in zip(stable, row)
                    )
                ):
                    continue
                # 按位置核对，后续摸打不阻塞前面格子的确认。短时遮挡不抹去旧结果。
                for i, (a, b) in enumerate(zip(before, row)):
                    if (a.name, a.sideways) != (b.name, b.sideways):
                        break
                    if i < len(stable) and (
                        b.name == "?"
                        or (stable[i].name, stable[i].sideways) == (b.name, b.sideways)
                    ):
                        continue
                    old = stable[i].name if i < len(stable) else None
                    if old is None:
                        stable.append(b)
                    else:
                        stable[i] = b
                    self._event(
                        "added" if old is None else "corrected",
                        elapsed,
                        seat=seat,
                        position=i + 1,
                        tile=b.name,
                        previous=old,
                        sideways=b.sideways,
                        confidence=b.confidence,
                        tsumogiri=None,
                    )
                    changed = True
                # 舍牌可能被拿走。保留已观察事件，不能仅从消失推定由谁吃碰。
                if len(before) == len(row) == len(stable) - 1 and _key(before) == _key(row) == _key(
                    stable[:-1]
                ):
                    self._event(
                        "shorter", elapsed, seat=seat, removed=[t.name for t in stable[len(row) :]]
                    )
                    del stable[len(row) :]
                    changed = True
            self.previous = rivers
        self.last_status = status
        if changed or self.last_written is None:
            snapshot = {
                "round": self.round,
                "seconds": round(elapsed, 3),
                "status": status,
                "observed": describe(rivers, table) if rivers is not None else None,
                "confirmed": describe(self.stable, self.table.confirmed),
            }
            tmp = self.folder / "rivers.tmp"
            tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.folder / "rivers.json")
            self.last_written = elapsed


class Observer:
    """固定一个 CPU 工作线程。识别忙时跳帧，不积压截图。"""

    def __init__(self, folder, emit):
        self.journal = Journal(folder)
        # 助手路径已由上游核验修罗牌桌。
        self.reader = TableReader(shura=True)
        self.emit = emit
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="river")
        self.job = None
        self.next_at = 0
        self.failed = False
        self.feed = None

    def connect(self, tactics):
        if tactics is not None:
            from position_ai import Feed

            self.feed = Feed()
            tactics.feed = self.feed

    def _process(self, frame, number, elapsed):
        try:
            # 不同小局的画面可能被缩放到同一尺寸，计分盘对齐也不代表宝牌框对齐。
            if self.journal.round is not None and number != self.journal.round:
                self.reader = TableReader(shura=True)
            rivers = self.reader.read(frame)
            self.journal.update(number, elapsed, rivers, self.reader.extra, self.reader.status)
            if self.feed is not None:
                self.feed.publish(self.journal, frame, self.reader, elapsed)
        except Exception as exc:  # noqa: BLE001 观察任务故障不得终止主循环
            self.failed = True
            self.emit("attention", f"牌河记录暂停，原任务继续运行。{exc}")

    def offer(self, frame, number, elapsed):
        if self.failed or elapsed < self.next_at or (self.job and not self.job.done()):
            return
        self.next_at = elapsed + 0.25
        self.job = self.worker.submit(self._process, frame, number, elapsed)

    def close(self):
        self.worker.shutdown(wait=True)
