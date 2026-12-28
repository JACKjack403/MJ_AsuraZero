"""在固定浏览器视口中改变游戏内部比例，核对读牌位置和输入坐标。"""

import base64
from threading import Event
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

import play_read
import river
import vision
import web_window
from tests.test_turn_safety import board, HAND
from tools.check_web import screen, stamp
from web_layout import TableLayout, DEFAULT


def shifted(k, *, center=True):
    a = board()
    stamp(a, "toggle", 7, 271)
    if center:
        ref = cv2.resize(river._anchor(), (160, 106))
        a[172:278, 379:539] = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
        a[263:273, 439:478] = (10, 230, 244)
    return cv2.warpAffine(a, np.float32([[k, 0, 0], [0, k, 281*(1-k)]]), (918, 562))


class WebLayout(TestCase):
    def test_individual_rows_survive_single_occlusion(self):
        a = shifted(1)
        a[301:329, :42] = (245, 170, 80)
        self.assertEqual([i for i, _, _ in vision.toolbar(a)], [0, 2, 3])
        self.assertTrue(vision.controls(a))
        a[330:360, :42] = (245, 170, 80)
        self.assertFalse(vision.controls(a))

    def test_color_alone_does_not_authorize_the_toolbar(self):
        for color in ((195, 160, 131), (79, 232, 66), (240, 240, 240)):
            a = shifted(1)
            a[248:410, :46] = color
            self.assertFalse(vision.toolbar(a))
            self.assertFalse(vision.controls(a))

    # 同时核对手牌、灯位和反向映射，防止画面看起来正常而点击坐标偏移。
    def test_scale_hand_lamps_and_inverse_mapping(self):
        layout = TableLayout()
        for k in (.98, 1.02, 1.05, 1.077, 1.):
            with self.subTest(k=k):
                frame = shifted(k)
                a = layout.align(frame)
                self.assertFalse(layout.uncertain)
                self.assertTrue(vision.controls(a) and vision.own(a) and vision.match_name(a))
                self.assertEqual(vision.switches(a), [True, False, False, False])
                self.assertEqual(play_read.hand(a, play_read.layout(a)), HAND)
                for x, y in ((19, 345), (219, 502), (618, 414), (732, 502), (833, 496)):
                    sx, sy = layout.mapping.source(x, y)
                    self.assertAlmostEqual(sx, x*k, delta=2)
                    self.assertAlmostEqual(sy, y*k+281*(1-k), delta=2)
                    self.assertEqual(layout.mapping.inverse(sx, sy), (x, y))
        self.assertIs(layout.mapping, DEFAULT)

    def test_shift_without_center_or_title_waits_and_recovers(self):
        layout = TableLayout()
        for a in (shifted(1.077, center=False), shifted(1.077)):
            if river.locate(a):
                a[65:141, :235] = 0
            layout.align(a)
            self.assertTrue(layout.uncertain)
            self.assertIs(layout.mapping, DEFAULT)
        self.assertTrue(vision.own(layout.align(shifted(1.077))))
        self.assertFalse(layout.uncertain)

    def test_scale_change_while_moving_cancels_press(self):
        browser = Mock(input_locked=True, last_position=None)
        browser.capture.side_effect = [base64.b64decode(screen(shifted(k))) for k in (1.077, 1.)]
        w = web_window.WebWindow(browser, Event(), random_mouse=False)
        w.match = Mock(seen=True, ended=False, awaiting_next=False)
        self.assertTrue(vision.own(w.frame()))
        self.assertGreater(w.layout.mapping.scale, 1.07)
        self.assertFalse(w.click(732, 502, discard=True, verify=lambda a: True))
        x, y = browser.page.mouse.move.call_args.args
        self.assertAlmostEqual(x, 732*1.077*1152/918, delta=3)
        self.assertAlmostEqual(y, 9+(281+221*1.077)*702/562, delta=3)
        browser.page.mouse.down.assert_not_called()
        self.assertIs(w.layout.mapping, DEFAULT)
