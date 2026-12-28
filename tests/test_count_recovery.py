"""保护触发后，只接受同一小局连续、可信的纠正。"""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import strategy
from position_ai import Feed
from river import SEATS, Tile
from river_log import Journal
from tactics import Tactics
from tests.test_table_read import state


def table(name):
    data = state()
    data["melds"]["top"]["groups"] = [
        {"kind": "ankan", "base": name, "tiles": ["?", name, name, "?"]}
    ]
    return data


class TestRecovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.j = Journal(temp.name)
        self.tactics = Tactics(strategy.DAGUO)
        self.feed = self.tactics.feed = Feed()
        self.s = SimpleNamespace(index=2, zero=0., clicked=None, declared=[], log=Mock())
        self.reader = SimpleNamespace(status="visible", board=None)
        self.rows = dict({s: [] for s in SEATS}, self=[Tile("4s", 1.)])
        self.now = 0.
        dealer = patch("position_ai.dealer", return_value=None)
        dealer.start()
        self.addCleanup(dealer.stop)

    def run_frames(self, n, data, *, refresh=True):
        for _ in range(n):
            self.now += .25
            self.j.update(2, self.now, self.rows, data)
            self.feed.publish(self.j, None, self.reader, self.now)
            if refresh:
                self.tactics.refresh(self.s, self.now)

    def test_recover_once_and_rearm(self):
        for i in (1, 2):
            self.run_frames(7, table("4s"))
            self.assertTrue(self.tactics.skip_calls)
            self.assertEqual(self.feed.count_error, (2, "4s", 5))
            self.run_frames(8, table("3s"))
            self.assertTrue(self.tactics.skip_calls)
            self.run_frames(2, table("3s"))
            self.assertIsNone(self.feed.count_error)
            self.assertFalse(self.tactics.skip_calls)
            self.assertEqual(self.s.log.call_count, i * 2)

    # 在看似即将达标时插入一次异常，验证之前的稳定时长不会被跨段拼接。
    def test_interrupted_or_incomplete_evidence(self):
        self.run_frames(6, table("4s"))
        for issue in ("inferred", "hidden", "partial", "unknown", "missing", "gap", "reset", "weak"):
            self.run_frames(4, table("3s"))
            bad = table("3s")
            if issue == "inferred":
                bad["melds"]["top"]["groups"][0]["inferred"] = [1]
            if issue == "hidden":
                bad["obscured"] = ["right"]
            if issue == "partial":
                bad["melds"]["left"]["complete"] = False
            if issue == "unknown":
                bad["dora_indicators"] = ["?"]
            if issue == "gap":
                self.now += 1
            if issue == "reset":
                self.feed.valid_after = self.now
            if issue == "weak":
                self.rows["self"] = [Tile("4s", .77)]
            self.run_frames(1 if issue in ("gap", "reset") else 8, None if issue == "missing" else bad)
            self.rows["self"] = [Tile("4s", 1.)]
            self.assertTrue(self.tactics.skip_calls, issue)
        self.run_frames(7, table("3s"))
        self.assertFalse(self.tactics.skip_calls)

    def test_unrelated_skip_stays_locked(self):
        self.tactics.skip_calls = True
        self.run_frames(7, table("4s"))
        self.run_frames(12, table("3s"))
        self.assertIsNone(self.feed.count_error)
        self.assertTrue(self.tactics.skip_calls)

    def test_unresolved_duplicate_reaches_original_protection(self):
        bad = table("4s")
        bad["melds"]["top"]["groups"] = [
            {"kind": "pon", "tiles": ["4p"] * 3, "base": "4p"}
        ] * 2
        self.run_frames(4, bad)
        self.assertEqual(self.feed.count_error, (2, "4p", 6))
        self.assertTrue(self.tactics.skip_calls)
        self.assertIsNone(self.feed.read(2, self.now))
        self.run_frames(12, state())
        self.assertTrue(self.tactics.skip_calls)

    def test_stale_proof_cannot_release(self):
        self.run_frames(6, table("4s"))
        self.run_frames(11, table("3s"), refresh=False)
        self.tactics.refresh(self.s, self.now + 2)
        self.assertTrue(self.tactics.skip_calls)
