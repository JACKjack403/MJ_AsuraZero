"""牌桌公开信息的离线测试。使用现有本地牌面，不依赖网络或游戏进程。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from river import SEATS, Tile
from river_log import Journal
from table_history import TableHistory
from table_read import (
    animation,
    dora_for,
    indicators,
    markers,
    melds,
    read_scores,
    retirement,
)
from window import BASE, load


def face(code):
    src = load(BASE / "samples" / "tiles" / (code + ".png"))
    return cv2.resize(src[6:70], (24, 32), interpolation=cv2.INTER_AREA)


# 构造条带时用横牌位置和叠牌模拟占宽，后续副露的起点取决于前一组的方向。
def strip(*groups):
    out = np.zeros((52, 424, 3), np.uint8)
    x = 0
    for codes, side, stacked in groups:
        for i, name in enumerate(codes):
            if name == "?":
                out[:32, x : x + 24] = (30, 145, 230)
            elif side == i:
                out[:24, x : x + 32] = cv2.rotate(face(name), cv2.ROTATE_90_CLOCKWISE)
                if stacked:
                    out[24:48, x : x + 32] = cv2.rotate(face(name), cv2.ROTATE_90_CLOCKWISE)
                x += 7
            else:
                out[:32, x : x + 24] = cv2.rotate(face(name), cv2.ROTATE_180)
            x += 24
    return out


class TestRead(unittest.TestCase):
    def test_chi_pon_and_source(self):
        image = strip((["6p", "0p", "4p"], 2, False), (["6z"] * 3, 1, False))
        groups = melds(image, "right")["groups"]
        self.assertEqual([g["kind"] for g in groups], ["chi", "pon"])
        self.assertEqual(groups[0]["tiles"], ["4p", "0p", "6p"])
        self.assertEqual(groups[0]["source"], "self")
        self.assertEqual(groups[1]["source"], "left")

    def test_three_kans(self):
        for codes, side, stacked, kind in [
            (["3m"] * 4, 0, False, "daiminkan"),
            (["7z"] * 4, 3, False, "daiminkan"),
            (["4z"] * 3, 1, True, "kakan"),
            (["?", "8p", "8p", "?"], None, False, "ankan"),
        ]:
            with self.subTest(kind=kind, side=side):
                result = melds(strip((codes, side, stacked)), "top")
                self.assertTrue(result["complete"])
                self.assertEqual(result["groups"][0]["kind"], kind)
                self.assertEqual(len(result["groups"][0]["tiles"]), 4)

    def test_indicators(self):
        back = np.full((32, 24, 3), (223, 203, 193), np.uint8)
        self.assertEqual(
            indicators(np.hstack([face("9s"), face("4z"), back, back, back])), ["9s", "4z"]
        )
        self.assertIsNone(indicators(np.hstack([back] * 5)))
        self.assertEqual(
            [dora_for(x) for x in ["9s", "0p", "4z", "5z", "7z", "?"]],
            ["1s", "6p", "1z", "6z", "5z", "?"],
        )

    def test_obscured_score_rejected(self):
        with patch("end_text._read", return_value=[("25000", 1.0)] * 3 + [("25000", 0.4)]):
            self.assertIsNone(read_scores([]))
        with patch("end_text._read", return_value=[("25000", 1.0)] * 3 + [("29000", 0.99)]):
            self.assertIsNone(read_scores([]))

    def test_effect_and_markers(self):
        center = np.zeros((258, 525, 3), np.uint8)
        center[95:109, 136:158] = (172, 175, 220)
        self.assertEqual(len(markers(center)), 1)
        self.assertFalse(animation(center))
        center[60:150, 120:400] = (45, 65, 230)
        self.assertTrue(animation(center))


def state(values=(25000, 25000, 25000, 25000), marks=0, opening=False):
    return {
        "scores": dict(zip(SEATS, values)),
        "shura": True,
        "melds": {s: {"groups": [], "complete": True} for s in SEATS[:3]},
        "dora_indicators": ["9m"],
        "dora": ["1m"],
        "win_markers": marks,
        "retirement": retirement(0, source="opening") if opening else retirement(),
    }


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.history = TableHistory()

    def repeat(self, item):
        for _ in range(3):
            self.history.update(item)
        return self.history.confirmed.get("retirement")

    def test_riichi_effect_and_multiple_winners(self):
        self.repeat(state(opening=True))
        before = self.repeat(state((25000, 24000, 25000, 25000)))
        self.assertEqual(before["retired_count"], 0)
        flash = state((24000, 24000, 26000, 25000), 1)
        self.history.update(flash)
        self.history.update(flash)
        self.history.update(None)
        self.history.update(flash)
        self.assertEqual(self.history.confirmed["retirement"], before)
        win = state((26000, 27000, 22000, 25000), 1)
        self.assertEqual(self.repeat(win), retirement(2, ["left", "top"], "scores"))
        self.assertEqual(self.repeat(win)["retired_count"], 2)
        last = state((26000, 27000, 20000, 27000), 2)
        self.assertEqual(self.repeat(last)["remaining_count"], 1)

    def test_no_invented_retirement_on_late_join(self):
        result = self.repeat(state())
        self.assertIsNone(result["retired_count"])
        result = self.repeat(state(marks=2))
        self.assertEqual(result, retirement(2, source="markers"))
        self.assertEqual(self.repeat(state()), result)

    def test_hidden_table_and_round_transition(self):
        rows = {s: [Tile("3p", 0.99), Tile("5z", 0.99)] for s in SEATS}
        with tempfile.TemporaryDirectory() as d:
            journal = Journal(d)
            for i in range(3):
                journal.update(1, i, rows, state(opening=True))
            journal.update(1, 4, None, status="effect")
            data = json.loads((Path(d) / "rivers.json").read_text(encoding="utf-8"))
            self.assertIsNone(data["observed"])
            self.assertEqual(data["confirmed"]["dora"], ["1m"])
            self.assertEqual(data["confirmed"]["seats"]["top"]["count"], 2)
            journal.update(2, 6, None, status="exchange")
            self.assertEqual(journal.table.confirmed, {})

    def test_meld_upgrade_and_obstruction(self):
        item = state()

        def put(kind):
            data = state()
            data["melds"]["left"]["groups"] = [
                {"kind": kind, "tiles": ["2s"] * (3 if kind == "pon" else 4)}
            ]
            self.repeat(data)

        put("pon")
        put("kakan")
        self.repeat(item)
        put("pon")
        self.assertEqual(self.history.confirmed["melds"]["left"]["groups"][0]["kind"], "kakan")
