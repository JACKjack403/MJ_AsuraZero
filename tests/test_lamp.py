"""回合灯离线回归。弱光只能延续已核实的座位，不建立新座位。"""

from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

import vision
from lamp import same_pulse
from play_read import lit_opponent
from window import load


OUT = Path(__file__).resolve().parents[1] / "out"
SEATS = ("left", "top", "right")


def weak_seats(frame):
    return tuple(seat for seat in SEATS if same_pulse(frame, seat))


class LampShape(TestCase):
    def setUp(self):
        self.a = np.full((562, 918, 3), (90, 78, 81), np.uint8)
        self.warm = (112, 151, 193)
        self.a[211:239, 401:407] = self.warm

    def test_rejects_missing_controls_and_malformed_frames(self):
        self.assertFalse(weak_seats(self.a))
        for frame in (None, self.a[:-1], self.a[:, :, 0], self.a.astype(float)):
            self.assertFalse(weak_seats(frame))
        self.assertFalse(same_pulse(self.a, "self"))
        self.assertFalse(same_pulse(self.a, None))

    def test_pale_own_light_needs_a_narrow_band(self):
        self.a[263:267, 439:478] = (204, 227, 249)
        self.a[274, 439:464] = (204, 227, 249)
        self.assertTrue(vision.own(self.a))
        self.a[258:261, 439:478] = (204, 227, 249)
        self.assertFalse(vision.own(self.a))

    @patch("lamp.vision.controls", return_value=True)
    def test_needs_both_ends_sides_and_interior(self, controls):
        self.assertEqual(weak_seats(self.a), ("left",))
        for where in (np.s_[201:249, 401:407], np.s_[211:239, 397:410]):
            a = self.a.copy()
            a[where] = self.warm
            self.assertFalse(weak_seats(a))
        self.a[219:231, 401:407] = 120
        self.assertFalse(weak_seats(self.a))

    @patch("lamp.vision.controls", return_value=True)
    def test_other_weak_or_strong_light_vetoes(self, controls):
        for where in (np.s_[211:239, 512:517], np.s_[184:189, 439:479], np.s_[264:270, 439:479]):
            for color in (self.warm, (75, 245, 255)):
                a = self.a.copy()
                a[where] = color
                self.assertFalse(weak_seats(a))


class RealLamps(TestCase):
    @skipUnless((OUT / "client_replay" / "8310.png").exists(), "未安装客户端实战抽帧")
    def test_same_prompt_on_client(self):
        for seat, strong, faint in (
            ("right", 2070, (2100,)),
            ("right", 8295, (8300, 8310)),
            ("left", 9270, (9300, 9360)),
        ):
            frame = load(OUT / "client_replay" / f"{strong}.png")
            self.assertEqual(lit_opponent(frame), seat)
            self.assertFalse(weak_seats(frame))
            for i in faint:
                with self.subTest(frame=i):
                    a = load(OUT / "client_replay" / f"{i}.png")
                    self.assertIsNone(lit_opponent(a))
                    self.assertEqual(weak_seats(a), (seat,))

    # 同一提示内短暂变暗可以延续原座位，但亮灯转移后不能把证据移给另一家。
    @skipUnless((OUT / "run_20261222_154732_724768").is_dir(), "未保留历史对局")
    def test_seat_stays_fixed_across_pulses(self):
        for folder, seat, bright, weak in (
            ("114341_287905", "left", "0017.68", ("0019.00", "0023.00")),
            ("143251_077356", "right", "0178.39", ("0179.75", "0186.79")),
            ("154732_724768", "top", "0159.85", ("0161.26", "0175.07", "0181.25")),
        ):
            run = OUT / ("run_20261222_" + folder)
            self.assertEqual(lit_opponent(load(run / (bright + "_frame.jpg"))), seat)
            for t in weak:
                with self.subTest(run=folder, time=t):
                    a = load(run / (t + "_frame.jpg"))
                    self.assertIsNone(lit_opponent(a))
                    self.assertEqual(weak_seats(a), (seat,))
        a = load(OUT / "run_20261222_154732_724768/0165.21_frame.jpg")
        self.assertIsNone(lit_opponent(a))
        self.assertFalse(weak_seats(a))

    @skipUnless((OUT / "replay" / "6450.jpg").is_file(), "未保留手臂遮挡实图")
    def test_arm_and_win_animation_are_not_own_light(self):
        for i in (6450, 9810, 11610):
            with self.subTest(frame=i):
                self.assertFalse(vision.own(load(OUT / "replay" / f"{i}.jpg")))

    @skipUnless((OUT / "run_20261222_153758_939815").is_dir(), "未保留历史立直牌桌")
    def test_gold_stick_does_not_hide_or_replace_own_light(self):
        folder = OUT / "run_20261222_153758_939815"
        self.assertFalse(vision.own(load(folder / "0099.50_frame.jpg")))
        for f in ("0109.33_draw.jpg", "0133.90_draw.jpg", "0145.41_draw.jpg"):
            self.assertTrue(vision.own(load(folder / f)))
