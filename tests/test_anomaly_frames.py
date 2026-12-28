import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np

from river import Board, SEATS, Tile
from river_log import AnomalyFrames, Observer
from tests.test_meld_guard import sample
from window import load


class TestAnomalyFrames(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.folder = Path(td.name)
        self.frame = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)

    # 人为挂起编码并改写原数组，同时验证入队不等待、忙时不排队和结果不受原图复用影响。
    def test_busy_and_duplicate_do_not_queue_or_wait(self):
        started, release = Event(), Event()
        writer = AnomalyFrames(self.folder)
        original = self.frame.copy()
        encode = cv2.imencode

        def slow(*args):
            started.set()
            release.wait(3)
            return encode(*args)

        with patch("river_log.cv2.imencode", side_effect=slow):
            try:
                writer.offer(self.frame, 1, 1., "attention")
                self.assertTrue(started.wait(2))
                self.frame[:] = 0
                writer.offer(self.frame, 1, 2., "tile_count")
                self.assertFalse(writer.job.done())
            finally:
                release.set()
            writer.job.result(timeout=2)
            writer.offer(self.frame, 1, 3., "attention")
            writer.close()
        p, = self.folder.glob("*.png")
        np.testing.assert_array_equal(load(p), original)

    def test_disabled_and_failed_write(self):
        obs = Observer(self.folder, Mock())
        self.assertIsNone(obs.debug_frames)
        obs.close()
        obs = Observer(self.folder, Mock(), record=True)
        rows = {s: [] for s in SEATS}
        rows["left"] = [Tile("1s", 1.)] * 5
        with patch.object(obs.reader, "read", return_value=rows), \
                patch("river_log.cv2.imencode", side_effect=OSError):
            obs._process(self.frame, 1, 1.)
            obs.close()
        self.assertFalse(obs.failed)
        self.assertFalse(list(self.folder.glob("*.png")))
        self.assertIn("anomaly_png", (self.folder / "diagnostics.jsonl").read_text(encoding="utf-8"))

    def test_lossless_game_frame_and_coordinates(self):
        frame = sample(self, "200114_973618/0231.94_frame.jpg")
        obs = Observer(self.folder, Mock(), record=True)
        try:
            obs._process(frame, 2, 231.94)
            b = obs.reader.board
            self.assertIsInstance(b, Board)
        finally:
            obs.close()
        p, = self.folder.glob("*_anomaly_meld_recheck.png")
        np.testing.assert_array_equal(load(p), frame)
        self.assertEqual(Board(**json.loads(p.with_suffix(".json").read_text())), b)
