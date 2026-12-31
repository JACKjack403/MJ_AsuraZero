"""仅比较当帧像素、模型输入和识别结果，不需游戏或硬件采集。"""

from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import cv2
import numpy as np

import river
import river_geometry
import table_read
import vision_native as vn


class VisionNative(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(116)

    def test_missing_legacy_and_incompatible_library(self):
        with self.assertWarns(RuntimeWarning):
            self.assertIsNone(vn.load_counter(vn.LIBRARY.with_name("missing-vision.dll")))
        outdated = Mock()
        outdated.asura_vision_abi.return_value = 0
        for library in (object(), outdated):
            with patch.object(vn.ctypes, "CDLL", return_value=library), self.assertWarns(RuntimeWarning):
                self.assertIsNone(vn.load_counter())
        library = Mock()
        library.asura_vision_abi.return_value = 1
        library.asura_face_pixels.return_value = 3  # 始终返回 3，不能通过阴性样本。
        with patch.object(vn.ctypes, "CDLL", return_value=library), self.assertWarns(RuntimeWarning):
            self.assertIsNone(vn.load_counter())

    @skipUnless(vn.LIBRARY.is_file(), "未构建可选的像素统计库")
    def test_rust_face_ratio(self):
        fn = vn.load_counter()
        self.assertIsNotNone(fn)
        image = self.rng.integers(0, 256, (52, 424, 3), dtype=np.uint8)
        edges = np.array([[[116, 116, 116], [117, 117, 201], [117, 117, 202], [255, 255, 255]]], np.uint8)
        for crop in (image[:, :23], image[::2, 20:45], image[::-1], np.rot90(image), edges):
            with patch.object(vn, "ENABLED", False):
                expected = table_read._face_ratio(crop)
            with patch.object(vn, "ENABLED", True), patch.object(vn, "COUNTER", fn):
                self.assertEqual(vn.face_ratio(crop), expected)
                self.assertEqual(table_read._face_ratio(crop), expected)

    def test_counter_failure_and_unsupported_input(self):
        crop = self.rng.integers(0, 256, (19, 23, 3), dtype=np.uint8)
        counter = Mock()
        with patch.object(vn, "COUNTER", counter):
            with patch.object(vn, "ENABLED", False):
                expected = table_read._face_ratio(crop)
                self.assertIsNone(vn.face_ratio(crop))
            with patch.object(vn, "ENABLED", True):
                for other in (crop[:0], crop[..., 0], crop[:, :, :2], crop.astype(np.float32),
                              np.zeros((512, 700, 3), np.uint8)):
                    self.assertIsNone(vn.face_ratio(other))
                counter.assert_not_called()
                counter.side_effect = [-1, crop.size // 3 + 1, None, OSError()]
                for _ in range(4):
                    self.assertEqual(table_read._face_ratio(crop), expected)
                self.assertEqual(counter.call_count, 4)

    def test_batch_input_bytes_and_ownership(self):
        tiles = self.rng.integers(0, 256, (14, 32, 30, 3), dtype=np.uint8)
        for batch in (tiles[:, :, :24], tiles[:, ::-1, 3:27].astype(np.float32)):
            before = batch.copy()
            for border in (1, 2):
                expected = (220 - np.asarray(batch, dtype=np.float32)) / 150
                expected[:, :border] = expected[:, -border:] = 0
                expected[:, :, :border] = expected[:, :, -border:] = 0
                actual = vn.tile_tensor(batch, border)
                self.assertEqual(actual.tobytes(), expected.transpose(0, 3, 1, 2).tobytes())
                self.assertTrue(actual.flags.c_contiguous and actual.flags.owndata)
            np.testing.assert_array_equal(before, batch)

        with patch.object(river, "_net") as net:
            net.return_value.run.return_value = [self.rng.random((14, len(river.LABELS)), dtype=np.float32)]
            results = []
            for enabled in (False, True):
                with patch.object(vn, "ENABLED", enabled):
                    votes = river.classify_many(list(tiles[:, :, :24]))
                    results.append((votes, net.return_value.run.call_args.args[1]["tiles"].tobytes()))
            self.assertEqual(*results)

    def test_motion_mask_all_channel_differences(self):
        ramp = np.arange(256, dtype=np.uint8)
        for c in range(3):
            a = np.zeros((256, 256, 3), np.uint8)
            b = a.copy()
            a[:, :, c] = ramp[:, None]
            b[:, :, c] = ramp
            expected = (cv2.absdiff(a, b).max(axis=2) > 50).astype(np.uint8)
            for enabled in (False, True):
                with patch.object(vn, "ENABLED", enabled):
                    np.testing.assert_array_equal(vn.changed(a, b).view(np.uint8), expected)

    def test_surface_tint_and_cloth(self):
        for value in (0, 134, 135, 170, 171, 210, 211, 246, 247, 255, None):
            row = self.rng.integers(0, 256, (32, 160, 3), dtype=np.uint8)[:, 155:1:-1]
            if value is not None:
                row[..., 0] = value
            lo = row.min(axis=2)
            for cloth in (None, ((4, 10, 8), (48, 52, 71))):
                with patch.object(vn, "ENABLED", False):
                    expected = river_geometry._surface(row, lo, cloth)
                    layouts = [river_geometry._layout(row, seat, cloth) for seat in river.SEATS]
                with patch.object(vn, "ENABLED", True):
                    np.testing.assert_array_equal(vn.min_channel(row), lo)
                    np.testing.assert_array_equal(river_geometry._surface(row, lo, cloth), expected)
                    self.assertEqual([river_geometry._layout(row, seat, cloth) for seat in river.SEATS], layouts)

    def test_markers_skip_only_empty_mask(self):
        view = np.zeros((258, 525, 3), np.uint8)
        for count in range(5):
            if count:
                x = 88 + 32 * (count - 1)
                view[110:128, x:x+18] = (150, 150, 200)
            with patch.object(vn, "ENABLED", False):
                expected = table_read.markers(view)
            with patch.object(vn, "ENABLED", True):
                self.assertEqual(table_read.markers(view), expected)
            if count < 4:
                self.assertEqual(len(expected), count)
            else:
                self.assertIsNone(expected)

    def test_group_reuses_only_the_current_image(self):
        img = np.full((52, 424, 3), 210, np.uint8)
        img[:32:4, :103:4] = 20
        img[26:] = 0
        with patch.object(river, "classify_many", side_effect=lambda tiles: [("1m", .99)] * len(tiles)):
            ratio = table_read._face_ratio
            with patch.object(vn, "ENABLED", False), patch.object(table_read, "_face_ratio", wraps=ratio) as slow:
                expected = table_read._group(img, "right")
                self.assertIsNotNone(expected)
            with patch.object(vn, "ENABLED", True), patch.object(table_read, "_face_ratio", wraps=ratio) as fast:
                self.assertEqual(table_read._group(img, "right"), expected)
                self.assertLess(fast.call_count, slow.call_count)
                img[:22] //= 3
                self.assertIsNone(table_read._group(img, "right"))
