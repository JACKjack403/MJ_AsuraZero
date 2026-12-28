"""公开牌异常回归。实战帧仅在本机存在时读入。"""
import unittest
from unittest.mock import patch

import river
import table_read as tr
from table_history import TableHistory
from tests.test_table_read import state
from window import BASE, load


def sample(test, name):
    path = BASE / "out" / ("run_20261228_" + name)
    if not path.is_file():
        test.skipTest("缺本机比赛场调试帧")
    return load(path)


def pon(name):
    return {"kind": "pon", "base": name, "tiles": [name] * 3}


class TestGroups(unittest.TestCase):
    def test_count_red_hidden_and_valid_overlap(self):
        seq = {"kind": "chi", "tiles": ["4p", "0p", "6p"]}
        self.assertIsNone(tr.meld_excess([seq, pon("5p")]))
        self.assertEqual(tr.meld_excess([seq, seq, pon("5p")]), ("5p", 5))
        quad = {"kind": "ankan", "base": "5p", "tiles": ["?", "5p", "5p", "?"]}
        self.assertEqual(tr.meld_excess([quad, seq]), ("5p", 5))

    def test_conflict_keeps_previous_and_signals_protection(self):
        h = TableHistory()
        data = state()
        data["melds"]["top"]["groups"] = [pon("4p")]
        for _ in range(2):
            h.update(data)
        bad = state()
        bad["melds"]["top"]["groups"] = [pon("4p")] * 2
        for _ in range(6):
            h.update(bad)
        self.assertEqual(h.over_limit, ("4p", 6))
        self.assertEqual(h.confirmed["melds"]["top"], data["melds"]["top"])
        h.update(data)
        self.assertIsNone(h.over_limit)

    def test_no_guess_or_rewrite(self):
        b = river.Board(0, 0, 1, 1)
        bad = {"complete": True, "groups": [dict(pon("4p"), inferred=[3]), pon("4p")]}
        ok = {"complete": True, "groups": [pon("1p"), pon("4p")]}
        other = {"complete": True, "groups": [pon("1p"), pon("3p")]}
        for samples in ([ok, other], [other, other], [ok, bad]):
            with patch.object(tr, "_read_melds", return_value=bad), patch.object(tr, "rect"), \
                    patch.object(tr, "melds", side_effect=samples):
                self.assertIs(tr.read_melds(None, b, "top", None), bad)
        with patch.object(tr, "_read_melds", return_value=ok), patch.object(tr, "rect") as crop:
            self.assertIs(tr.read_melds(None, b, "top", None), ok)
            crop.assert_not_called()

    def test_second_game(self):
        f = sample(self, "200114_973618/0231.94_frame.jpg")
        b = river.locate(f)
        for a in (b, river.Board(b.x + 2, b.y + 1, b.sx, b.sy)):
            info = tr.read_melds(f, a, "top", tr.rect(f, a, "top"))
            self.assertTrue(info["complete"])
            seq, triplet = info["groups"]
            self.assertEqual(sorted(seq["tiles"]), ["7m", "8m", "9m"])
            self.assertEqual(triplet["tiles"], ["4p"] * 3)
