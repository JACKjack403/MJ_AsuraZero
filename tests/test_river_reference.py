"""牌河字形复核。实战标注来自原图及同一牌河无遮挡的前后帧。"""

from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

import river
from river_reference import Reference, match
from test_river import crop
from window import BASE, load


OUT = BASE / "out"


class RiverReference(TestCase):
    def test_alignment_from_independent_samples(self):
        for code in ("2m", "6p", "6s", "3m"):
            with self.subTest(code=code):
                shifted = cv2.warpAffine(crop(code), np.float32([[1, 0, -3], [0, 1, 1]]),
                                         (24, 32), borderMode=cv2.BORDER_REPLICATE)
                ref = match(shifted)
                self.assertEqual((ref.name, ref.dx, ref.dy), (code, 3, -1))
                self.assertGreater(ref.margin, .05)

    def test_disagreement_never_supplies_a_different_name(self):
        tile = crop("6p")
        core = tile[3:-3, 3:-3]
        lo = core.min(axis=2)
        spread = core.max(axis=2) - lo
        with patch("river_reference.match", return_value=Reference("4p", .98, .2, 3, -1)):
            self.assertEqual(river._check_reference(tile, "6p", .94, lo, spread), ("?", 0.))
        with patch("river_reference.match", return_value=Reference("6p", .95, .2, 3, -1)):
            for last in (("6p", .87), ("4p", .99)):
                with patch("river.classify_many", return_value=[("6p", .99)]*4 + [last]):
                    self.assertEqual(river._check_reference(tile, "6p", .81, lo, spread), ("6p", .81))

    @skipUnless((OUT / "cloth_review" / "9-4.png").is_file(), "未安装多桌布截图")
    def test_shifted_last_column_in_replay_screens(self):
        for key, code in (("9-3", "2m"), ("9-4", "3m")):
            frame = load(OUT / "cloth_review" / f"{key}.png")
            tile = river.Reader().read(frame, verify=("left", 5))["left"][5]
            self.assertEqual(tile.name, code)
            self.assertGreaterEqual(tile.confidence, .88)

    @skipUnless((OUT / "cloth_review" / "4-1.png").is_file(), "未安装多桌布截图")
    def test_downscaled_sideways_requires_two_matching_faces(self):
        # 已标注原图的额外缩放压力测试，不计作独立截图。
        original = load(OUT / "cloth_review" / "4-1.png")
        frame = cv2.resize(original, (720, round(original.shape[0]*720/original.shape[1])),
                           interpolation=cv2.INTER_AREA)
        reader = river.Reader()
        for verify in (None, ("right", 5)):
            row = reader.read(frame, verify=verify)["right"][:6]
            self.assertEqual("".join(("!" if t.sideways else "") + t.name for t in row),
                             "1s2p4p1p!5s7s")

    @skipUnless((OUT / "replay" / "4740.jpg").is_file(), "未安装连续回放截图")
    def test_blue_highlight_does_not_cut_the_row(self):
        # 下家第一行七万或一万因同牌提示染蓝，后方还有第一行余牌和第二行。
        for index in (3600, 4650, 4680, 4710, 4740):
            with self.subTest(index=index):
                frame = load(OUT / "replay" / f"{index}.jpg")
                expected = "4z6p7m1m1z3s9m" + ("" if index == 3600 else "8m4m")
                row = river.Reader().read(frame)["right"]
                self.assertEqual("".join(t.name for t in row), expected)
                self.assertFalse(any(t.sideways for t in row))

    # 光斑会抹掉筒子上的圆点。分歧时允许未知，不能因此确认另一张牌。
    @skipUnless((OUT / "client_replay" / "11395.png").is_file(), "未安装客户端录像帧")
    def test_glare_may_hide_pips_but_cannot_change_the_tile(self):
        # 11355 至 11395 原图逐家核对，期间一直是同一和牌提示。
        expected = {"left": "9s4m8m1z6s1z1m9s", "self": "4z2z4s2p2p2z4z5m"}
        for index in (11355, 11360, 11365, 11370, 11375, 11380, 11385, 11395):
            rows = river.Reader().read(load(OUT / "client_replay" / f"{index}.png"))
            for seat, labels in expected.items():
                with self.subTest(index=index, seat=seat):
                    self.assertEqual(len(rows[seat]), len(labels)//2)
                    for j, tile in enumerate(rows[seat]):
                        self.assertIn(tile.name, (labels[j*2:j*2+2], "?"))
                    self.assertGreaterEqual(rows["left"][4].confidence, .88)
                    if index == 11395:
                        self.assertEqual("".join(t.name for t in rows[seat]), labels)

    @skipUnless((OUT / "replay" / "11430.jpg").is_file(), "未安装连续回放截图")
    def test_overlay_or_hand_cannot_replace_known_discards(self):
        for index, seat, slot, code in ((4770, "self", 3, "2m"), (5190, "self", 6, "3z"),
                                         (9990, "left", 1, "9s"), (11430, "left", 6, "1z")):
            frame = load(OUT / "replay" / f"{index}.jpg")
            tile = river.Reader().read(frame)[seat][slot-1]
            self.assertIn(tile.name, (code, "?"), index)
