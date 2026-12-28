"""上家发光舍牌和跨格闪光。只使用样本及本机已有截图。"""

from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

import river
from river_geometry import cells_in
from test_river import crop, row
from window import BASE, load


RUN = BASE / "out" / "run_20261222_194823_300953"


class RiverEffects(TestCase):
    def test_glowing_edge_is_not_an_extra_discard(self):
        for shade in (180, 200, 220):
            with self.subTest(shade=shade):
                strip = row("3s")[:32]
                # 厚侧面与牌外光圈，两者中间是无笔画的阴影。
                strip[:, 24:30] = shade
                strip[:, 30:33] = 170
                strip[:, 33:] = 110
                strip[:, 51:54] = 170
                cells, side = cells_in(strip, "left", None)
                self.assertIsNone(side)
                self.assertEqual([t.name for t in river._identify(cells)], ["3s"])

        for side in (None, 0, 1):
            cells, index = cells_in(row("6p", "3s", sideways=side)[:32], "left", None)
            self.assertEqual(index, side)
            self.assertEqual([t.name for t in river._identify(cells)], ["6p", "3s"])

    def test_blank_requires_flat_paper_and_both_edges(self):
        tile = np.full((32, 24, 3), (247, 246, 236), np.uint8)
        tile[:, :2] = 155
        self.assertIsNone(river._highlighted_blank(tile))
        tile[:, -2:] = 155
        result = river._identify([(tile, False)])[0]
        self.assertEqual(result.name, "5z")
        self.assertGreaterEqual(result.confidence, .93)
        tile[8:23, 10:12] = 90
        self.assertIsNone(river._highlighted_blank(tile))
        tile[:, 2:-2] = 255
        self.assertIsNone(river._highlighted_blank(tile))

    def test_shifted_ink_requires_agreement(self):
        tile = crop("6p")
        shifted = cv2.addWeighted(np.roll(tile, -2, 1), .7, np.roll(tile, -1, 1), .3, 0)
        result = river._identify([(shifted, False)])[0]
        self.assertEqual(result.name, "6p")
        self.assertGreaterEqual(result.confidence, .88)
        for dissent in (("6p", .87), ("4p", .99)):
            with patch("river.classify_many", return_value=[("6p", .99)] * 3 + [dissent]):
                self.assertIsNone(river._centered_ink(shifted, "6p"))

    def test_diagonal_glare_blocks_even_high_confidence(self):
        tile = np.full((32, 24, 3), 210, np.uint8)
        cv2.line(tile, (4, 27), (19, 4), (255, 255, 255), 4)
        with patch("river.classify_many", return_value=[("4p", .999)]):
            self.assertEqual(river._identify([(tile, False)])[0].name, "?")
        self.assertEqual(river._identify([(crop("6p"), False)])[0].name, "6p")

    # 使用高亮中的实际弃牌，验证特效处理不会把仍可见的牌当作空格。
    @skipUnless((RUN / "0000.31_frame.jpg").is_file(), "本机未安装上家发光舍牌截图")
    def test_actual_highlighted_discards(self):
        # 沿用起始计分盘与当帧重新定位可能相差一像素。
        cached = river.Reader()
        cached.resolve(load(RUN / "0000.31_frame.jpg"))
        groups = (
            ("9s3z6s7m3z5z", "0039.36 0040.48 0041.60 0042.71"),
            ("9s3z6s7m3z5z5z", "0049.27 0050.39 0051.47 0052.62"),
            ("9s3z6s7m3z5z5z3s", "0059.76 0060.87 0061.98 0063.11"),
            ("9s3z6s7m3z5z5z3s6p", "0071.02 0072.13 0073.25 0074.36"),
            ("9s3z6s7m3z5z5z3s6p2m", "0081.13 0082.23 0083.33 0084.43"),
            ("2z1s1z9m7z1s3z5m", "0225.55 0226.66 0227.76 0228.89"),
            ("7s4m6s1s2m", "0340.41 0341.54 0342.65 0343.76 0345.18"),
        )
        for names, times in groups:
            for timestamp in times.split():
                frame = load(RUN / (timestamp + "_frame.jpg"))
                last = len(names) // 2 - 1
                for reader in (cached, river.Reader()):
                    with self.subTest(timestamp=timestamp, cached=reader is cached):
                        tiles = reader.read(frame, verify=("left", last))["left"]
                        # 闪光扫过倒数第二张的六筒，不能记成四筒。
                        expected = names.replace("6p", "?") if timestamp == "0081.13" else names
                        self.assertEqual("".join(t.name for t in tiles), expected)
                        self.assertFalse(any(t.sideways for t in tiles))
                        self.assertGreaterEqual(tiles[-1].confidence, .88)
