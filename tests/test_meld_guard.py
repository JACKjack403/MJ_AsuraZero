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
    def test_single_chi_needs_two_matching_reads_and_no_other_group(self):
        b = river.Board(0, 0, 1, 1)
        missing = {"complete": False, "groups": []}
        group = {"kind": "chi", "tiles": ["8m", "7m", "9m"], "source": "right", "called_index": 1}
        good = {"complete": True, "groups": [group]}
        conflict = dict(good, groups=[dict(group, tiles=["6m", "7m", "8m"])])
        for other in (missing, conflict, dict(good, groups=[pon("5m")]),
                      dict(good, groups=[group, pon("1p")])):
            with patch.object(tr, "rect"), patch.object(tr, "melds", side_effect=[good, other]*2):
                self.assertIs(tr._single_chi(None, b, missing), missing)
        with patch.object(tr, "rect"), patch.object(tr, "melds", return_value=good) as read:
            self.assertEqual(tr._single_chi(None, b, missing), good)
            self.assertEqual(read.call_count, 2)

    def test_top_single_chi_keeps_called_tile_through_flicker(self):
        h = TableHistory()
        reader = tr.TableReader(shura=True)
        for i, name in enumerate(("0191.55_frame", "0192.66_frame", "0196.04_frame", "0196.59_draw")):
            f = sample(self, f"200114_973618/{name}.jpg")
            reader.read(f)
            h.update(reader.extra)
            if i == 0:
                self.assertNotIn("top", h.confirmed.get("melds", {}))
                continue
            info = h.confirmed["melds"]["top"]
            self.assertTrue(info["complete"])
            group, = info["groups"]
            self.assertEqual((group["kind"], group["source"], group["called_index"]),
                             ("chi", "right", 1))
            self.assertEqual(group["tiles"], ["8m", "7m", "9m"])

    def test_win_effect_cannot_replace_pon_or_erase_rivers(self):
        from tempfile import TemporaryDirectory
        from river_log import Journal
        with TemporaryDirectory() as tmp:
            journal = Journal(tmp)
            rows = {seat: [river.Tile("1p", .99)] for seat in river.SEATS}
            empty = {seat: [] for seat in river.SEATS}
            data = state()
            data["melds"]["top"]["groups"] = [pon("6z")]
            for i in range(2):
                journal.update(3, i, rows, data)
            dark = state()
            dark["melds"]["top"]["groups"] = [pon("6s")]
            for i in range(2, 8):
                journal.update(3, i, empty, dark)
                self.assertEqual(journal.last_status, "rechecking")
                self.assertEqual(journal.table.confirmed["melds"]["top"], data["melds"]["top"])
                self.assertEqual(journal.stable, rows)
            journal.update(3, 8, rows, data)
            self.assertEqual(journal.last_status, "visible")
            journal.update(4, 9, empty, state())
            self.assertEqual(journal.last_status, "visible")
            self.assertEqual(journal.stable, empty)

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


class TestAnkan(unittest.TestCase):
    def test_light_back_pair(self):
        f = sample(self, "214321_048023/0835.25_frame.jpg")
        b = river.locate(f)
        strip = tr.rect(f, b, "top")
        result = tr.read_melds(f, b, "top", strip)
        self.assertTrue(result["complete"])
        self.assertEqual(result["groups"][0]["tiles"], ["?", "7s", "7s", "?"])
        with patch.object(river, "_identify", return_value=[river.Tile("7s", .99), river.Tile("6s", .99)]):
            self.assertIsNone(tr._light_back_ankan(strip))
        strip[:, :24] = strip[:, 24:48]
        self.assertIsNone(tr._light_back_ankan(strip))
        strip[:, 72:96] = strip[:, :24]
        self.assertIsNone(tr._light_back_ankan(strip))

    def test_third_game(self):
        f = sample(self, "201500_559508/0327.45_frame.jpg")
        b = river.locate(f)
        for dx, dy in ((0, 0), (0, 2), (-3, 2), (1, 3)):
            a = river.Board(b.x + dx, b.y + dy, b.sx, b.sy)
            r = tr.rect(f, a, "top")
            g, = tr.read_melds(f, a, "top", r)["groups"]
            self.assertEqual(g["tiles"], ["?", "3s", "3s", "?"])
        with patch.object(river, "_identify", return_value=[river.Tile("4s", .94)] * 4):
            self.assertIs(tr._aligned_ankan(tr.rect(f, b, "top"), 0, g), g)

    # 短暂跳变不能改写暗杠，但初读也可能错。中断后重新给足连续帧才允许纠正。
    def test_flicker_then_correction(self):
        history = TableHistory()

        def read(name):
            data = state()
            data["melds"]["top"]["groups"] = [
                {"kind": "ankan", "base": name, "tiles": ["?", name, name, "?"]}
            ]
            history.update(data)
            return history.confirmed.get("melds", {}).get("top")

        read("4s")
        first = read("4s")
        for name in ["3s", "3s", "4s", "3s", "3s", "3s"]:
            self.assertEqual(read(name), first)
        self.assertTrue(history.ankan_conflict)
        history.update(None)
        for _ in range(3):
            self.assertEqual(read("3s"), first)
        self.assertEqual(read("3s")["groups"][0]["base"], "3s")
        read("3s")
        self.assertFalse(history.ankan_conflict)
