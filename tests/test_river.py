"""牌河观察只用本地样本，不启动客户端，也不联网。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import river
from observe import tile_name
from river import SEATS, Tile
from river_log import Journal, Observer, describe
from window import BASE, load


def crop(name):
    face = load(BASE / "samples" / "tiles" / (name + ".png"))
    return cv2.resize(face[6:70], (24, 32), interpolation=cv2.INTER_AREA)


def row(*names, sideways=None):
    out = np.zeros((160, 154, 3), np.uint8)
    for i, name in enumerate(names):
        y = (i // 6) * 32
        x = (i % 6) * 24
        if i == sideways:
            out[y + 4 : y + 28, x : x + 32] = cv2.rotate(crop(name), cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            if sideways is not None and i // 6 == sideways // 6 and i > sideways:
                x += 8
            out[y : y + 32, x : x + 24] = crop(name)
    return out


def rivers(*names):
    return {seat: [Tile(n, 0.99) for n in names] if seat == "left" else [] for seat in SEATS}


class RiverReading(unittest.TestCase):
    def test_reject_occluded_fifth_without_disabling_count_protection(self):
        from table_read import TableReader
        for folder, image, seat, index, wrong, clear, expected in (
            ("211555_592895", "0591.362_r3", "right", 1, "1m", "0592.13_frame.jpg", "6m"),
            ("214321_048023", "0449.444_r2", "left", 17, "1s", "0450.21_frame.jpg", "1p"),
        ):
            root = BASE / "out" / ("run_20261228_" + folder)
            p = root / (image + "_anomaly_tile_count.png")
            if not all(f.exists() for f in (p, p.with_suffix(".json"), root / clear)):
                self.skipTest("缺少本机牌河遮挡图")
            b = river.Board(**json.loads(p.with_suffix(".json").read_text()))
            reader = TableReader(shura=True)
            with tempfile.TemporaryDirectory() as tmp:
                log = Journal(tmp)
                for i in range(3):
                    result = reader.read(load(p), b)
                    self.assertEqual(result[seat][index].name, "?")
                    self.assertNotIn((seat, index // 6), reader.cache)
                    log.update(1, i * .4, result, reader.extra)
                    self.assertEqual(log.over_limit, (wrong, 5))
                    self.assertEqual(log.last_status, "inconsistent")
                result = reader.read(load(root / clear), b)
                self.assertEqual(result[seat][index].name, expected)
                self.assertNotIn("obscured_fifth", reader.extra)

    def test_chinese_tile_names(self):
        self.assertEqual(len({tile_name(t) for t in river.LABELS}), 37)
        self.assertEqual(
            [tile_name(t) for t in ("6m", "0p", "6s", "1z", "5z", "6z", "7z", "?")],
            ["六万", "赤五筒", "六索", "东", "白", "发", "中", "未知"],
        )

    def test_blue_highlight(self):
        tinted = (crop("6s") * (1, 0.88, 0.54)).astype(np.uint8)
        self.assertEqual(river._identify([(tinted, False)])[0].name, "6s")

    def test_left_exposed_edge(self):
        strip = row("6m")
        strip[:32, 24:32] = 180
        with patch("river.strip", return_value=strip):
            result = river.Reader().read(strip, river.Board(459, 220, 0.717, 0.717))
        self.assertEqual([(t.name, t.sideways) for t in result["left"]], [("6m", False)])

    def test_all_tile_types(self):
        self.assertEqual(len(river.LABELS), 37)
        cells = [(crop(name), False) for name in river.LABELS]
        self.assertEqual([t.name for t in river._identify(cells)], list(river.LABELS))
        self.assertEqual(river._net().get_providers(), ["CPUExecutionProvider"])

    def test_blank_frame_ignored(self):
        self.assertIsNone(river.Reader().read(np.zeros((562, 918, 3), np.uint8)))

    def test_positions_and_cache(self):
        frame = np.zeros((562, 918, 3), np.uint8)
        b = river.Board(459, 220, 0.717, 0.717)
        strips = {
            "left": row("1m", "2p", "3s", "4z", "0s", "5p", "5z", sideways=2),
            "top": row("2m", "2m"),
            "right": row("1s"),
            "self": row(),
        }
        reader = river.Reader()
        with patch("river.strip", side_effect=lambda a, b, s: strips[s]):
            first = reader.read(frame, b)
            self.assertEqual(
                [t.name for t in first["left"]], ["1m", "2p", "3s", "4z", "0s", "5p", "5z"]
            )
            self.assertEqual([i for i, t in enumerate(first["left"]) if t.sideways], [2])
            self.assertEqual([t.name for t in first["top"]], ["2m", "2m"])
            with patch("river.classify_many", wraps=river.classify_many) as net:
                self.assertEqual(reader.read(frame, b), first)
                net.assert_not_called()
                strips["right"] = row("1s", "1p")
                self.assertEqual(len(reader.read(frame, b)["right"]), 2)
                self.assertTrue(net.called)

    # 在同一读取器上依次追加、替换和缩短，才能发现行缓存是否错误保留旧尾牌。
    def test_incremental_append_replace_shorten_and_verify(self):
        board = river.Board(459, 220, .717, .717)
        frame = np.zeros((562, 918, 3), np.uint8)
        strips = {seat: row() for seat in SEATS}
        strips["top"] = row("1m", "2p", "3s")
        reader = river.Reader()
        with patch("river.strip", side_effect=lambda a, b, s: strips[s]):
            reader.read(frame, board)
            with patch("river._identify", wraps=river._identify) as classify:
                def check(r, names, count, **kwargs):
                    classify.reset_mock()
                    strips["top"] = row(*names)
                    current = r.read(frame, board, **kwargs)
                    self.assertEqual([t.name for t in current["top"]], names)
                    self.assertEqual(sum(len(call.args[0]) for call in classify.call_args_list), count)

                check(reader, ["1m", "2p", "3s", "4z"], 1)
                check(reader, ["1m", "2p", "3s"], 0)
                check(reader, ["1m", "2p", "3s", "6z"], 1)
                check(reader, ["1m", "2p", "3s", "6z"], 0)
                check(reader, ["1m", "4p", "3s", "6z"], 1)
                copy = reader.fork()
                check(copy, ["1m", "4p", "3s", "6z"], 1, verify=("top", 3))
                check(copy, ["1m", "4p", "3s", "7z"], 1)
                check(reader, ["1m", "4p", "3s", "6z"], 0)

    def test_unknown_slot_is_retried(self):
        board = river.Board(459, 220, .717, .717)
        image = row("1m", "2p")
        reader = river.Reader()
        with patch("river.strip", side_effect=lambda a, b, s: image if s == "left" else row()):
            with patch("river._identify", return_value=[Tile("1m", 1), Tile("?", .15)]):
                reader.read(image, board)
            with patch("river._identify", wraps=river._identify) as read:
                self.assertEqual(reader.read(image, board)["left"][-1].name, "2p")
                self.assertEqual(len(read.call_args.args[0]), 1)

    def test_hidden_tile_is_not_white_dragon(self):
        cell = np.full((32, 24, 3), (35, 60, 105), np.uint8)
        self.assertEqual(river._identify([(cell, False)])[0].name, "?")

    def test_red_and_normal_share_four(self):
        data = rivers("5m", "0m", "?", "1z")
        data["top"] = [Tile("5m", 0.9, True), Tile("5m", 0.9), Tile("5m", 0.9)]
        result = describe(data)
        self.assertEqual(result["visible_counts"]["5m"], 5)
        self.assertEqual(result["outside_rivers_upper_bound"]["5m"], 0)
        self.assertEqual(result["over_four"], ["5m"])
        self.assertEqual(result["red_fives"], {"0m": 1})
        self.assertEqual(result["unknown_count"], 1)
        self.assertEqual(result["seats"]["left"]["unknown"], [3])
        self.assertEqual(result["seats"]["top"]["after_sideways"], ["5m", "5m"])


class RiverHistory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.journal = Journal(self.folder)

    def current(self):
        return json.loads((self.folder / "rivers.json").read_text(encoding="utf-8"))

    def events(self):
        return [
            json.loads(line)
            for line in (self.folder / "river_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_observer_error_is_logged_without_stopping_play(self):
        obs = Observer(self.folder, Mock())
        self.addCleanup(obs.close)
        with patch.object(obs.reader, "read", side_effect=RuntimeError("private")):
            obs._process(None, 1, 0)
        self.assertTrue(obs.failed)
        data = (self.folder / "diagnostics.jsonl").read_text(encoding="utf-8")
        self.assertEqual(json.loads(data)["component"], "river")
        self.assertNotIn("private", data)

    def test_observer_recovers_on_fresh_frame_after_backoff(self):
        obs = Observer(self.folder, Mock())
        self.addCleanup(obs.close)
        obs.feed = Mock(valid_after=0, latest="old")
        with patch.object(obs.reader, "read", side_effect=RuntimeError("temporary")):
            obs._process(None, 1, 2.)
        self.assertTrue(obs.failed)
        self.assertIsNone(obs.feed.latest)
        self.assertEqual(obs.feed.valid_after, 2.)
        frame = np.zeros((562, 918, 3), np.uint8)
        obs.offer(frame, 1, 2.2)
        self.assertIsNone(obs.job)
        obs.offer(frame, 1, 2.6)
        obs.job.result(timeout=5)
        self.assertFalse(obs.failed)
        self.assertEqual(obs.failures, 0)
        obs.feed.publish.assert_called_once()

    def test_history_dedup_and_reset(self):
        j = self.journal
        j.update(1, 0, rivers("1m"))
        self.assertEqual(self.current()["confirmed"]["seats"]["left"]["tiles"], [])
        j.update(1, 0.3, rivers("1m", "2s"))
        self.assertEqual(self.current()["confirmed"]["seats"]["left"]["tiles"], ["1m"])
        j.update(1, 0.6, rivers("1m", "2s"))
        j.update(1, 0.9, rivers("1m", "2s"))
        self.assertEqual([e["tile"] for e in self.events() if e["event"] == "added"], ["1m", "2s"])
        j.update(1, 1.2, None)
        self.assertIsNone(self.current()["observed"])
        j.update(1, 1.5, rivers("1m"))
        self.assertEqual(self.current()["confirmed"]["seats"]["left"]["count"], 2)
        j.update(1, 1.8, rivers("1m"))
        j.update(1, 2.1, rivers("1m"))
        self.assertEqual(self.current()["confirmed"]["seats"]["left"]["count"], 2)
        j.update(1, 2.4, rivers("1m"))
        self.assertEqual(self.events()[-1]["removed"], ["2s"])
        j.update(2, 2.7, rivers())
        self.assertEqual(self.current()["confirmed"]["visible_counts"], {})

    def test_unknown_can_be_corrected(self):
        for i, name in enumerate(["?", "?", "0m", "0m", "?", "?"]):
            self.journal.update(2, i, rivers(name))
        self.assertEqual(self.current()["confirmed"]["seats"]["left"]["tiles"], ["0m"])
        self.assertEqual(sum(e["event"] == "corrected" for e in self.events()), 1)

    def test_observer_resets_layout_only_at_round_change(self):
        observer = Observer(self.folder, Mock())
        self.addCleanup(observer.close)
        frame = np.zeros((562, 918, 3), np.uint8)
        first = observer.reader
        first.hud = (2, 67, 0.73, 0.78)
        observer._process(frame, 1, 0)
        observer._process(frame, 1, 0.3)
        self.assertIs(observer.reader, first)
        observer._process(frame, 2, 0.6)
        self.assertFalse(observer.failed)
        self.assertIsNone(observer.reader.hud)
        self.assertIsNot(observer.reader, first)

    def test_observer_isolates_failure(self):
        emit = Mock()
        observer = Observer(self.folder, emit)
        observer.reader.read = Mock(side_effect=RuntimeError("test"))
        observer.offer(None, 1, 0)
        observer.close()
        self.assertTrue(observer.failed)
        emit.assert_called_once()
