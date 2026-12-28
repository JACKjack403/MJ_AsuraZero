"""牌河观察记录。校验连续帧后向策略提供快照。"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2

from diagnostics import background_error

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


def _over_limit(rivers):
    counts = Counter(_normal(t.name) for row in rivers.values() for t in row if t.name != "?")
    return next(((name, n) for name, n in counts.items() if n > 4), None)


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
        self.slot_repeats = {}
        self.obscured = set()

    def _event(self, kind, elapsed, **info):
        record = {"round": self.round, "seconds": round(elapsed, 3), "event": kind, **info}
        with (self.folder / "river_events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    # previous 保存可供下一帧比较的观察值，
    # stable 保存已确认的牌河。候选先独立合并，通过四张上限才提交。
    def update(self, round_no, elapsed, rivers, table=None, status=None):
        if self.round != round_no:
            self.round = round_no
            self.previous = {}
            self.stable = {s: [] for s in SEATS}
            self.table = TableHistory()
            self.previous_table = None
            self.repeats.clear()
            self.slot_repeats.clear()
            self._event("round_start", elapsed)
            self.last_status = None
        status = status or ("visible" if rivers is not None else "unavailable")
        observed = rivers
        self.over_limit = _over_limit(rivers) if rivers is not None else None
        if rivers is not None and table and table.get("obscured_fifth"):
            # 读图已否决被挡牌名，原始冲突仍参与连续超量保护，绝不发布这一帧。
            self.over_limit = table["obscured_fifth"][0], 5
        if self.over_limit:
            # 原始误读留作诊断，不能累计确认帧或沿用旧快照。
            status = "inconsistent"
            rivers = None
        elif (rivers is not None and not any(rivers.values())
              and sum(bool(row) for row in self.stable.values()) >= 2):
            # 同一小局中多家已确认的牌河不会同时清空。和牌暗场也可能将碰发读成碰六索。
            # 中断本帧的连续确认，恢复时重新取证。换小局已在上方独立重置。
            status = "rechecking"
            rivers = None
        changed = status != self.last_status
        if rivers is None:
            table = None
        self.obscured = set((table or {}).get("obscured", ()))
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
            self.slot_repeats.clear()
        else:
            if self.last_status == "inconsistent" and not self.previous:
                status = "rechecking"
            candidate = {s: row.copy() for s, row in self.stable.items()}
            changes = []
            for seat, row in rivers.items():
                if seat in self.obscured:
                    # 遮挡不是空牌河。该家暂停计票，保留已经确认的牌。
                    self.repeats.pop(seat, None)
                    self.slot_repeats.pop(seat, None)
                    continue
                before = self.previous.get(seat)
                # 末张消失按长度计数，牌面修正则逐格计数，避免新舍牌打断旧格复核。
                same_length = before is not None and len(before) == len(row)
                self.repeats[seat] = self.repeats.get(seat, 0) + 1 if same_length else 1
                votes = self.slot_repeats.get(seat, ())
                old_keys = _key(before or ())
                self.slot_repeats[seat] = [
                    votes[i] + 1 if i < len(votes) and old_keys[i] == key else 1
                    for i, key in enumerate(_key(row))
                ]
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
                stable = candidate[seat]
                if len(row) < len(stable) - 1 and self.repeats[seat] < 4:
                    status = "rechecking"
                for i, b in enumerate(row):
                    if i > len(stable):
                        break  # 不跳过尚未确认的空位追加新牌
                    if i < len(stable) and (
                        b.name == "?"
                        or (stable[i].name, stable[i].sideways) == (b.name, b.sideways)
                    ):
                        continue
                    old = stable[i].name if i < len(stable) else None
                    # 末张外的发光环有时能连续几帧撑出一个低置信度空格。
                    # 保留原始观察，但须等该格可读或其后出现真实牌再扩展稳定牌河。
                    if old is None and b.name == "?" and b.confidence < .88 and i == len(row)-1:
                        continue
                    if self.slot_repeats[seat][i] < (4 if old not in (None, "?") else 2):
                        continue
                    if old is None:
                        stable.append(b)
                    else:
                        stable[i] = b
                    info = dict(
                        seat=seat,
                        position=i + 1,
                        tile=b.name,
                        previous=old,
                        sideways=b.sideways,
                        confidence=b.confidence,
                        tsumogiri=None,
                    )
                    changes.append(("added" if old is None else "corrected", info))
                # 舍牌可能被拿走。保留已观察事件，不能仅从消失推定由谁吃碰。
                if len(row) < len(stable) and self.repeats[seat] >= 4:
                    removed = [t.name for t in stable[len(row) :]]
                    changes.append(("shorter", {"seat": seat, "removed": removed}))
                    del stable[len(row) :]
            # 不同位置独立确认，旧值和新值合并后仍须满足四张上限。
            self.over_limit = _over_limit(candidate)
            if self.over_limit:
                status = "inconsistent"
            else:
                self.stable = candidate
                for kind, info in changes:
                    self._event(kind, elapsed, **info)
                    changed = True
            self.previous = {s: row for s, row in rivers.items() if s not in self.obscured}
        if status != self.last_status:
            changed = True
        self.last_status = status
        if changed or self.last_written is None:
            snapshot = {
                "round": self.round,
                "seconds": round(elapsed, 3),
                "status": status,
                "observed": describe(observed, table) if observed is not None else None,
                "confirmed": describe(self.stable, self.table.confirmed),
            }
            tmp = self.folder / "rivers.tmp"
            tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.folder / "rivers.json")
            self.last_written = elapsed


class AnomalyFrames:
    """仅调试模式启用。单张在途，忙时直接放弃，不占用牌河线程编码。"""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anomaly")
        self.lock = Lock()
        self.job = None
        self.saved = set()

    def offer(self, frame, number, elapsed, reason, board=None):
        if not self.lock.acquire(blocking=False):
            return
        try:
            key = number, reason
            if key in self.saved or len(self.saved) >= 24 or (self.job and not self.job.done()):
                return
            name = f"{elapsed:08.3f}_r{number}_anomaly_{reason}"
            self.job = self.worker.submit(self._write, name, frame.copy(), board)
            self.saved.add(key)
        except Exception:  # 调试留图失败不能干扰操作或牌河观察
            pass
        finally:
            self.lock.release()

    # 这里的文件名由 offer 按取图时的局内时间生成。写盘完成时间不能用来对齐点击日志。
    def _write(self, name, frame, board):
        try:
            ok, png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise ValueError("PNG")
            (self.folder / (name + ".png")).write_bytes(png.tobytes())
            if board is not None:
                coords = {k: getattr(board, k) for k in ("x", "y", "sx", "sy")}
                (self.folder / (name + ".json")).write_text(json.dumps(coords), encoding="utf-8")
        except Exception as exc:
            background_error(self.folder, "anomaly_png", exc)

    def close(self):
        self.worker.shutdown(wait=True)


class Observer:
    """固定一个 CPU 工作线程。识别忙时跳帧，不积压截图。"""

    def __init__(self, folder, emit, *, record=False):
        self.journal = Journal(folder)
        self.debug_frames = AnomalyFrames(folder) if record else None
        # 助手路径已由上游核验修罗牌桌。
        self.reader = TableReader(shura=True)
        self.emit = emit
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="river")
        self.job = None
        self.next_at = 0
        self.failed = False
        self.failures = 0
        self.invalid_frames = 0
        self.last_effect = None
        self.feed = None
        self.recheck = False

    def recalibrate(self, elapsed):
        # 主线程只设置标志，已有识别任务结束后再在工作线程丢弃旧坐标。
        self.recheck = True
        self.last_effect = None
        if self.feed is not None:
            self.feed.valid_after = elapsed

    def connect(self, tactics):
        if tactics is not None:
            from position_ai import Feed
            from strategy import DAGUO, SOUL_LEVELS

            self.feed = Feed(track_passes=tactics.level in SOUL_LEVELS,
                             track_ippatsu=tactics.level == DAGUO)
            tactics.feed = self.feed

    # 同一工作线程依次完成读图、更新记录和发布快照。前台只读发布结果，不等待这里的推理结束。
    def _process(self, frame, number, elapsed, recheck=False):
        try:
            # 不同小局的画面可能被缩放到同一尺寸，计分盘对齐也不代表宝牌框对齐。
            if self.journal.round is not None and number != self.journal.round:
                self.reader = TableReader(shura=True)
            elif recheck:
                self.reader.recalibrate()
            had_board = self.reader.board is not None
            rivers = self.reader.read(frame)
            # 全屏演出有时完全盖住计分盘。仅在原有定位刚丢失时提示一次，
            # 主循环仍须结合画面运动确认转场，避免冷启动或静止弹窗反复延长等待。
            if self.reader.status == "effect" or (had_board and self.reader.status == "unavailable"):
                self.last_effect = number, elapsed
            self.journal.update(number, elapsed, rivers, self.reader.extra, self.reader.status)
            if self.feed is not None:
                self.feed.publish(self.journal, frame, self.reader, elapsed)
            if self.debug_frames:
                reason = None
                if self.journal.table.over_limit:
                    reason = "meld_count"
                elif self.journal.over_limit or getattr(self.feed, "_excess", None):
                    reason = "tile_count"
                elif self.journal.table.ankan_conflict:
                    reason = "ankan_change"
                elif self.reader.frame_notes:
                    reason = self.reader.frame_notes[0]
                if reason:
                    self.debug_frames.offer(frame, number, elapsed, reason, self.reader.board)
            self.invalid_frames = (
                self.invalid_frames + 1 if self.journal.last_status == "inconsistent" else 0
            )
            if self.invalid_frames >= 3:
                self.reader = TableReader(shura=True)
                self.invalid_frames = 0
            if self.failed:
                self.failed = False
                self.failures = 0
                self.emit("log", "牌河观察已恢复，重新确认公开信息。")
        except Exception as exc:  # noqa: BLE001 观察任务故障不得终止主循环
            self.failed = True
            self.failures += 1
            self.next_at = elapsed + min(8, .5 * 2**min(self.failures-1, 4))
            self.reader = TableReader(shura=True)
            self.journal.previous.clear()
            self.journal.repeats.clear()
            self.journal.slot_repeats.clear()
            if self.feed is not None:
                self.feed.valid_after = max(self.feed.valid_after, elapsed)
                self.feed.latest = None
            background_error(self.journal.folder, "river", exc)
            if self.failures == 1:
                self.emit("log", "牌河记录暂时中断，将在后续画面重新定位。")

    def offer(self, frame, number, elapsed):
        if elapsed < self.next_at or (self.job and not self.job.done()):
            return
        self.next_at = elapsed + 0.25
        self.job = self.worker.submit(self._process, frame, number, elapsed, self.recheck)
        self.recheck = False

    def close(self):
        self.worker.shutdown(wait=True)
        if self.debug_frames:
            self.debug_frames.close()
