"""本地模拟网页采样、牌河背景和连续读牌，不需要运行游戏。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import discard_priority
import faces
import river
import strategy
import vision
from position_ai import Feed
from river_log import Journal, describe
from table_read import TableReader
from tactics import Tactics
from web_window import HEIGHT, VIEW
from window import BASE, SIZE, load


def rows(*names):
    return {s: [river.Tile(n, 0.99) for n in names] if s == "left" else [] for s in river.SEATS}


class RiverBackground(unittest.TestCase):
    def test_empty_table_with_real_anchor(self):
        for color in [(190, 160, 125), (200, 200, 200), (232, 232, 232), (70, 100, 55)]:
            with self.subTest(color=color):
                frame = np.full((720, 1280, 3), color, np.uint8)
                frame[200:348, 528:752] = cv2.cvtColor(river._anchor(), cv2.COLOR_GRAY2BGR)
                reader = TableReader(shura=True)
                self.assertEqual(reader.read(frame), rows())
                self.assertEqual(reader.status, "visible")

    def test_real_prefix_on_light_cloth(self):
        strip = np.full((160, 154, 3), (190, 160, 125), np.uint8)
        for i, code in enumerate(("6s", "5z", "1p")):
            img = load(BASE / "samples" / "tiles" / f"{code}.png")
            strip[:32, i*24:i*24+24] = cv2.resize(img[6:70], (24, 32), interpolation=cv2.INTER_AREA)
        with patch("river.strip", return_value=strip):
            data = river.Reader().read(strip, river.Board(459, 220, 0.717, 0.717))
        for seat in river.SEATS:
            self.assertEqual([t.name for t in data[seat]], ["6s", "5z", "1p"])


class RiverValidation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.journal = Journal(Path(tmp.name))
        self.feed = Feed()
        self.reader = SimpleNamespace(board=river.Board(459, 220, .717, .717), status="visible")
        self.frame = np.zeros((562, 918, 3), np.uint8)
        self.t = 0

    def update(self, data):
        self.t += 0.3
        self.journal.update(1, self.t, data)
        self.feed.publish(self.journal, self.frame, self.reader, self.t)
        return self.feed.read(1, self.t)

    def test_impossible_counts_invalidate_previous_snapshot(self):
        self.update(rows("1m"))
        self.assertIsNotNone(self.update(rows("1m")))
        for bad in [rows(*["6s"] * 16), rows("0m", "5m", "5m", "5m", "5m")]:
            for _ in range(4):
                self.assertIsNone(self.update(bad))
                self.assertEqual(describe(self.journal.stable)["visible_counts"], {"1m": 1})
        self.assertIsNone(self.update(rows("1m", "2s")))
        position = self.update(rows("1m", "2s"))
        self.assertEqual(position.rivals[0].river, ("1m", "2s"))
        self.assertIsNone(position.last)

    def test_partial_confirmations_cannot_create_a_fifth_copy(self):
        for _ in range(2):
            self.update(rows("1m", "1m", "1m", "1m"))
        data = rows("?", "1m", "1m", "1m")
        data["right"] = [river.Tile("1m", .99)]
        for _ in range(2):
            result = self.update(data)
            self.assertFalse(describe(self.journal.stable)["over_four"])
        self.assertIsNone(result)

    def test_recover_from_false_long_row_only_when_stable(self):
        for _ in range(2):
            self.update(rows("1m", "2p", "3s", "4z"))
        for _ in range(3):
            self.assertIsNone(self.update(rows("1m")))
            self.assertEqual(len(self.journal.stable["left"]), 4)
        self.assertEqual(self.update(rows("1m")).rivals[0].river, ("1m",))


class HandRecognition(unittest.TestCase):
    # 对同一场景改变采样尺寸，区分缩放误差与牌面分类错误。
    def test_viewport_resampling(self):
        samples = sorted((BASE / "samples" / "tiles").glob("*.png"))
        for dy in (-2, -1, 0, 1, 2):
            for path in samples:
                frame = np.zeros((562, 918, 3), np.uint8)
                image = load(path)
                for x in vision.SLOTS:
                    frame[469+dy:540+dy, x-22:x+23] = image
                web = cv2.resize(frame, (VIEW[0], HEIGHT))
                hand = faces.crops(cv2.resize(web, SIZE), vision.SLOTS)
                expected = path.stem.split("_")[0]
                self.assertEqual(discard_priority.reader().read(hand), [expected] * 14, (path, dy))

    def test_same_turn_complementary_reads(self):
        t = Tactics(strategy.EXPERT)
        session = Mock(turn=10, riichi_active=False)
        xs = vision.SLOTS
        hand = tuple("1m 2m 3m 4m 5m 7m 7m 1p 2p 3p 6s 7s 9s 9s".split())
        with patch("play_read.hand", side_effect=[("?",) + hand[1:], hand[:-1] + ("?",)]):
            self.assertTrue(t.prepare(session, None, 10.2, xs, {}))
            self.assertFalse(t.prepare(session, None, 10.4, xs, {}))
        self.assertEqual(t.hand, hand)
        self.assertIsNotNone(t._decision())

    def test_partial_hand_budget_protects_red_and_unknown(self):
        t = Tactics(strategy.EXPERT)
        session = Mock(turn=10, first=9.85, riichi_active=False)
        hand = tuple("1m 1m 3m 0m 8m 9m 9m ? 6p 7p 5s 6s 8s 8s".split())
        with patch("play_read.hand", return_value=hand):
            self.assertTrue(t.prepare(session, None, 10.2, vision.SLOTS, {}))
            self.assertFalse(t.prepare(session, None, 10.7, vision.SLOTS, {}))
        pick = t.choose(session, vision.SLOTS)
        self.assertNotIn(hand[vision.SLOTS.index(pick)], {"0m", "?"})

    def test_no_cross_turn_merge(self):
        t = Tactics(strategy.STANDARD)
        session = Mock(turn=10, riichi_active=False)
        with patch("play_read.hand", side_effect=[("1m", "?"), ("?", "2p")]):
            self.assertTrue(t.prepare(session, None, 10.2, [120, 180], {}))
            t.reset_turn()
            self.assertTrue(t.prepare(session, None, 10.4, [120, 180], {}))
