"""截图归属、模型输入和 Electron 事件落盘必须和回退路径一致。"""

from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import background_options
from capture_buffer import receive_bgra
import end_text
import hand_model
import main


class CaptureTests(TestCase):
    def test_complete_frames_and_short_read(self):
        source = np.random.default_rng(33).integers(0, 256, (720, 1152, 4), dtype=np.uint8)
        for enabled in (False, True):
            with patch.object(background_options, "ENABLED", enabled):
                wire = io.BufferedReader(io.BytesIO(source.tobytes() + (255-source).tobytes() + b"x"))
                first = receive_bgra(wire, (1152, 720))
                second = receive_bgra(wire, (1152, 720))
                self.assertIsNone(receive_bgra(wire, (1152, 720)))
                self.assertIsNone(receive_bgra(wire, (1152, 720)))
                np.testing.assert_array_equal(first, source[:, :, :3])
                np.testing.assert_array_equal(second, 255-source[:, :, :3])
                self.assertFalse(np.shares_memory(first, second))

    def test_owned_per_thread_and_size(self):
        barrier = threading.Barrier(2)

        def read(value):
            buffers = []

            class Source:
                def readinto(self, buffer):
                    buffers.append(buffer)
                    buffer.fill(value)
                    barrier.wait(timeout=5)
                    return buffer.nbytes

            for view in ((7, 6), (7, 6), (8, 2)):
                image = receive_bgra(Source(), view)
                self.assertEqual(image.shape, (view[1], view[0], 3))
                self.assertTrue((image == value).all())
            self.assertIs(buffers[0], buffers[1])
            self.assertIsNot(buffers[0], buffers[2])
            return buffers[0]

        with patch.object(background_options, "ENABLED", True), ThreadPoolExecutor(2) as pool:
            a, b = pool.map(read, [37, 191])
            self.assertIsNot(a, b)


class PreprocessingTests(TestCase):
    def compare(self, read, source):
        backup = np.asarray(source).copy()
        with patch.object(background_options, "ENABLED", False):
            expected = read(source)
        with patch.object(background_options, "ENABLED", True):
            result = read(source)
        self.assertEqual(expected.shape, result.shape)
        self.assertEqual(expected.dtype, result.dtype)
        self.assertEqual(expected.tobytes(), result.tobytes())
        self.assertTrue(result.flags.c_contiguous)
        np.testing.assert_array_equal(source, backup)

    def test_hand_batches_and_ocr(self):
        rng = np.random.default_rng(12)
        source = rng.integers(0, 256, (14, 71, 90, 3), dtype=np.uint8)
        source.flags.writeable = False
        for count in (1, 5, 13, 14):
            self.compare(hand_model.features, list(source[:count, :, ::2]))
        self.compare(hand_model.features, source[:, :, :45])
        self.compare(hand_model.features, tuple(source[:, :69, :44]))
        self.compare(end_text._tensor, source[0, ::-1, ::2])
        self.compare(end_text._tensor, np.arange(256, dtype=np.uint8).repeat(3).reshape(16, 16, 3))


class EventTests(TestCase):
    def test_event_delivery(self):
        for electron, enabled in ((False, True), (True, False), (True, True)):
            emit = Mock()
            with (TemporaryDirectory() as tmp, patch.object(main, "OUT", Path(tmp)),
                  patch.object(main, "now", return_value=15),
                  patch.object(background_options, "ENABLED", enabled), patch("builtins.print") as echo):
                session = main.Session(SimpleNamespace(electron=electron), emit=emit)
                session.log("options", "example")
                emit.assert_called_once_with("log", "example")
                self.assertEqual(echo.call_count, 0 if enabled and electron else 2)
                with (session.folder / "events.csv").open(encoding="utf-8-sig") as stream:
                    self.assertEqual(list(csv.reader(stream))[1], ["0", "options", "example", "0", "", ""])
