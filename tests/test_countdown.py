"""在本地绘制计时数字，检查整条 OCR 路径及保守回退。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFont, ImageDraw

from countdown import Countdown, Reading, read, reserve_active


def draw_timer(sec, reserve=None, color="white"):
    im = Image.new("RGB", (918, 562), (22, 58, 55))
    d = ImageDraw.Draw(im)
    d.text((754, 432), str(sec), color, font=ImageFont.truetype("arialbd.ttf", 56), anchor="rs")
    if reserve is not None:
        d.text((759, 432), "+" + str(reserve), "#ffd43b",
               font=ImageFont.truetype("arialbd.ttf", 32), anchor="ls")
    return np.array(im)[:, :, ::-1].copy()


class TimerTests(TestCase):
    def test_enter_reserve_without_extending_deadline(self):
        clock = Countdown()
        clock.update(draw_timer(1, 20), 4, "exchange")
        self.assertIsNone(clock.update(draw_timer(20), 4.4, "exchange"))
        self.assertIsNone(clock.update(draw_timer(21, color="#ffd43b"), 4.8, "exchange"))
        for t, sec in [(5, 20), (6, 19)]:
            self.assertEqual(clock.update(draw_timer(sec, color="#ffd43b"), t+.1, "exchange"),
                             Reading(sec, None))
            self.assertTrue(clock.in_reserve)
            self.assertTrue(clock.urgent(t))
            self.assertEqual(clock.deadline, 5)
        self.assertIsNone(clock.update(draw_timer(20, color="#ffd43b"), 7, "exchange"))
        clock.update(draw_timer(5, 20), 8, "discard")
        self.assertFalse(clock.in_reserve)
        self.assertFalse(clock.urgent(8))

    def test_recognizes_clock(self):
        for sec, extra in [(5, 20), (1, 20), (10, None), (0, None)]:
            with self.subTest(sec=sec, extra=extra):
                self.assertEqual(read(draw_timer(sec, extra)), Reading(sec, extra))
        self.assertEqual(read(draw_timer(2, color="#ffd43b")), Reading(2, None))

    def test_reserve_needs_large_gold_digits(self):
        self.assertFalse(reserve_active(draw_timer(1, 20)))
        self.assertFalse(reserve_active(draw_timer(10)))
        for sec in (20, 10, 2):
            self.assertTrue(reserve_active(draw_timer(sec, color="#ffd43b")))
        with patch("countdown.read", side_effect=RuntimeError("读秒失败")):
            self.assertFalse(reserve_active(draw_timer(2, color="#ffd43b")))
        with patch("countdown.read", return_value=None):
            self.assertFalse(reserve_active(draw_timer(2, color="#ffd43b")))

    def test_dubious_digits(self):
        with patch("end_text._read") as ocr:
            self.assertIsNone(read(np.zeros((562, 918, 3), np.uint8)))
            ocr.assert_not_called()
            for results in [[("1", .8)], [("2", .95), ("1", .99)], [("5+15", .99)]]:
                ocr.return_value = results
                self.assertIsNone(read(draw_timer(1)))

    # 同一阶段重复读到相同秒数时不能续时。阶段切换后又不能把旧期限带到新提示。
    def test_reading_never_extends_time_and_expires_with_phase(self):
        c = Countdown()
        with patch("countdown.read", side_effect=[
            Reading(4, 20), None, Reading(9, 20), Reading(10, None),
        ]) as ocr:
            c.update(None, 10, "discard")
            c.update(None, 10.1, "discard")
            ocr.assert_called_once()
            self.assertFalse(c.urgent(11))
            c.update(None, 11, "discard")
            c.update(None, 12, "discard")
            self.assertTrue(c.urgent(12))
            self.assertEqual(c.last, Reading(4, 20))
            c.update(None, 12.1, "exchange")
            self.assertFalse(c.urgent(12.1))
            c.update(None, 12.2, None)
            self.assertIsNone(c.last)
