"""同一小局内，按区域独立确认公开信息。"""

from river import SEATS
from table_read import meld_excess, retirement


class TableHistory:
    def __init__(self):
        self.pending = {}
        self.confirmed = {}
        self.winners = []
        self.base_count = None
        self.marker_floor = 0
        self.over_limit = None
        self.ankan_conflict = False

    def interrupt(self):
        self.pending.clear()

    # 候选按区域分别计数。某一家的副露变化不必打断其他家的确认，同一区域中断后则要重新累计。
    def _stable(self, key, value, frames=2):
        previous, n = self.pending.get(key, (None, 0))
        n = n + 1 if value == previous else 1
        self.pending[key] = value, n
        return value is not None and n >= frames

    # 这里利用分数变化推断退场者。立直扣点和和牌得分必须区分，单家减少一千点不足以认定有人和牌。
    def _points(self, scores):
        old = self.confirmed.get("scores")
        if not old:
            return True
        # 立直供托只扣点，和牌结算会出现至少一名得点者及一名付款者。
        delta = {s: scores[s] - old[s] for s in SEATS}
        gains = [s for s, x in delta.items() if x > 0]
        if any(delta[s] for s in self.winners):
            return False
        if not gains:
            return all(x in (0, -1000) for x in delta.values())
        if not any(x < 0 for x in delta.values()) or sum(delta.values()) % 1000:
            return False
        if len(gains) + len(self.winners) + (self.base_count or 0) > 3:
            return False
        self.winners.extend(gains)
        return True

    def update(self, data):
        self.over_limit = None
        self.ankan_conflict = False
        if data is None:
            self.interrupt()
            return []
        events = []
        confirmed = self.confirmed

        def assign(key, value):
            if value != confirmed.get(key):
                confirmed[key] = value
                events.append((key, {"value": value}))

        for seat, info in data["melds"].items():
            excess = meld_excess(info["groups"])
            if excess:
                # 原始读数留给牌数保护，不能写入已确认的副露。
                self.over_limit = excess
                self.pending.pop(seat, None)
                continue
            old = confirmed.get("melds", {}).get(seat, {}).get("groups", [])
            new = info["groups"]
            # 已落桌的同一暗杠不会换牌。允许纠正首读，但不能随两帧抖动改写。
            changed = seat == "top" and any(
                a["kind"] == b["kind"] == "ankan" and a.get("base") != b.get("base")
                for a, b in zip(old, new)
            )
            self.ankan_conflict |= changed
            if not self._stable(seat, info, 4 if changed else 2) or not info["complete"]:
                continue
            saved = confirmed.setdefault("melds", {})
            # 同一局副露不会消失。碰可以在原位置升级成加杠。
            if len(new) < len(old):
                continue
            if any(
                a["kind"] in ("kakan", "daiminkan", "ankan") and a["kind"] != b["kind"]
                for a, b in zip(old, new)
            ):
                continue
            if any("?" not in a["tiles"] and "?" in b["tiles"] for a, b in zip(old, new)):
                continue
            if saved.get(seat) != info:
                saved[seat] = info
                events.append(("melds", {"seat": seat, "groups": new}))

        indicators = data["dora_indicators"]
        if self._stable("indicators", indicators):
            old = confirmed.get("dora_indicators", [])
            if (
                indicators != old
                and len(indicators) >= len(old)
                and not any(a != "?" and b == "?" for a, b in zip(old, indicators))
            ):
                confirmed["dora"] = data["dora"]
                assign("dora_indicators", indicators)

        mode = data["shura"]
        if self._stable("mode", mode):
            assign("shura", mode)
        if mode is not True:
            self.pending.pop("marks", None)
            self.pending.pop("scores", None)
            return events

        scores = data["scores"]
        marks = data["win_markers"]
        steady = self._stable("marks", marks, 3)
        if steady:
            assign("win_markers", marks)
            self.marker_floor = max(marks, self.marker_floor)
        if self._stable("scores", scores, 3) and scores != confirmed.get("scores"):
            first = "scores" not in confirmed
            if self._points(scores):
                if first and not self.winners:
                    if steady and marks:
                        self.base_count = marks
                    elif data["retirement"]["source"] == "opening":
                        self.base_count = 0
                assign("scores", scores)

        # 中途接入时，红色和牌标记可提供人数，但无法反推赢家。
        if self.base_count is not None:
            count = self.base_count + len(self.winners)
            if count <= 3:
                source = (
                    ("mixed" if self.base_count else "scores")
                    if self.winners
                    else "markers"
                    if count
                    else "opening"
                )
                assign("retirement", retirement(count, self.winners, source))
        elif self.marker_floor and self.marker_floor >= len(self.winners):
            assign("retirement", retirement(self.marker_floor, self.winners, "markers"))
        elif self.winners:
            assign("retirement", retirement(None, self.winners, "partial"))
        elif steady:
            assign("retirement", retirement())
        return events
