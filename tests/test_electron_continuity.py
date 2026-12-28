"""复现标题遮挡、鸣牌连牌和回合灯闪烁。只读合成帧。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import strategy
import vision
from calls_ai import Call
from handlayout import layout
from series import Match
from table_identity import TableIdentity
from tests.test_turn_safety import HAND, XS, board
from turn_guard import Discard


def no_title(frame):
    frame[65:141, :235] = (52, 43, 194)
    return frame


def lit(frame):
    frame[263:273, 439:478] = (10, 230, 244)
    return frame


class Header(TestCase):
    def test_languages_channels_and_missing_glyph(self):
        for template in (vision._titles()[0], vision._web_strokes("strokes")[0]):
            h, w = template.shape
            for channel in range(3):
                frame = no_title(board())
                frame[65:141, :235, channel] = 0
                region = frame[114:114+h, 80:80+w, channel]
                region[:] = template
                self.assertTrue(vision.match_name(frame))
                region[:, -16:] = 0
                self.assertEqual(vision.title_evidence(frame)[0], 1)
                self.assertFalse(vision.match_name(frame))
                region[:, -33:] = 0
                self.assertEqual(vision.title_evidence(frame)[0], 0)

    def test_multi_frame_consensus_needs_stable_title_and_hand(self):
        frame = no_title(board())
        frame[114:133, 80:125, 1] = vision._titles()[0][:, :45]
        identity = TableIdentity()
        for t in (0, .2):
            identity.observe_title(frame, t)
            for _ in range(4):
                self.assertFalse(identity.consensus(frame))
        identity.observe_title(frame, .4)
        self.assertTrue(identity.consensus(frame))
        other = frame.copy()
        other[433:] = board(HAND[:11])[433:]
        self.assertFalse(identity.consensus(other))
        identity.observe_title(other, .6)
        self.assertFalse(identity.consensus(other))
        identity.observe_title(frame, 2)
        self.assertFalse(identity.consensus(frame))

    def test_hover_on_each_slot(self):
        identity = TableIdentity()
        for size in (14, 13, 11, 10, 8, 7, 5, 4, 2):
            for x in XS[:size]:
                with self.subTest(size=size, x=x):
                    self.assertEqual(identity.read(board(HAND[:size], x)), HAND[:size])

    def test_side_decoration_cannot_cut_a_longer_hand(self):
        frame = board(HAND[:11])
        frame[467:471, 744:784] = (255, 255, 255)
        self.assertEqual(len(layout(frame, packed=(11,))), 11)
        self.assertFalse(layout(board(HAND[:13]), packed=(11,)))
        self.assertFalse(layout(board(), packed=(13,)))


class LiveTable(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=True, random_mouse=False)
        with patch("main.OUT", Path(tmp.name)):
            self.m = Match(self.w, False, Mock(), strategy.SOUL)
        self.m.grab = 0
        self.m.playing = self.m.seen = True
        self.m.index = 1
        self.m.first_board = self.m.zero
        self.t = self.m.tactics

    def feed(self, frame, dt):
        t = self.m.zero + dt
        self.m.advance(frame, t, t-.1)

    def test_missing_title_accepts_draw_discard_but_not_unrelated_hand(self):
        self.feed(board(HAND[:13]), .1)
        self.assertTrue(self.m.on_table(no_title(board())))
        self.assertFalse(self.m.on_table(no_title(board(("9m",) + HAND[1:]))))
        self.assertFalse(self.m.on_table(no_title(board(HAND[:10]))))
        self.m.sent_discard = Discard(XS, HAND, XS[0])
        self.assertTrue(self.m.on_table(no_title(board(HAND[1:]))))
        other = no_title(board(HAND[1:]))
        other[260:406, :60] = 0
        self.assertFalse(self.m.on_table(other))
        self.m.interrupt(3, "断线")
        self.assertFalse(self.m.on_table(no_title(board(HAND[:13]))))

    def test_short_hand_needs_matching_center(self):
        frame = board(HAND[:5])
        frame[195:250:6, 416:502] = 252
        self.m.identity.remember(frame)
        self.assertTrue(self.m.on_table(no_title(frame)))
        self.assertFalse(self.m.on_table(no_title(board(HAND[:5]))))

    def test_no_title_cannot_start(self):
        self.m.seen = self.m.playing = False
        self.m.first_board = None
        for dt in (.1, .3, .6, 1.2):
            self.feed(no_title(board()), dt)
        self.assertFalse(self.m.seen)
        self.w.click.assert_not_called()

    def test_three_character_entry_waits_for_repeated_frames(self):
        self.m.seen = self.m.playing = False
        self.m.first_board = None
        frame = no_title(board(HAND[:13]))
        frame[114:133, 80:125, 1] = vision._titles()[0][:, :45]
        with patch("end_text.title", return_value=False):
            for dt in (.1, .3):
                self.feed(frame, dt)
                self.assertIsNone(self.m.first_board)
            self.feed(frame, .5)
            self.assertFalse(self.m.seen)
            self.feed(frame, .7)
            self.assertTrue(self.m.seen)
        self.w.click.assert_not_called()

    def setup_pon(self):
        self.t.pending_call = Call("pon", ("8s",)*3, HAND[:11], (25,))
        self.t.call_sent_at = self.m.zero

    # 把标题遮挡、鼠标悬停和舍牌回执放在同一条时间线上，检验中间帧是否导致重复操作。
    def test_pon_hover_pulses_and_discard_receipt_without_title(self):
        self.m.identity.remember(board(HAND[:11] + ("8s", "8s")))
        self.setup_pon()
        def click(x, y, *, verify, **kwargs):
            return verify(no_title(lit(board(HAND[:11], x))))
        self.w.click.side_effect = click
        self.feed(no_title(lit(board(HAND[:11], XS[4]))), .2)
        self.assertEqual(self.t.after_pon, 11)
        for dt in (.35, .55, .75):
            self.feed(no_title(board(HAND[:11])), dt)
        self.assertEqual(self.t.blocked, (25,))
        self.assertEqual(self.m.timer.phase, "discard")
        self.feed(no_title(lit(board(HAND[:11]))), .95)
        self.w.click.assert_called_once()
        plan = self.m.sent_discard
        self.assertIsNotNone(plan)
        self.assertIsNone(self.t.call_sent_at)
        rest = list(plan.hand)
        rest.remove(plan.tile)
        self.feed(no_title(board(tuple(rest))), 1.2)
        self.assertEqual(self.t.river, [plan.tile])
        self.assertFalse(self.t.blocked)
        self.assertIsNone(self.m.sent_discard)

    def test_complementary_reads_no_conflict_or_guess(self):
        self.setup_pon()
        right = HAND[:11]
        first, second = ("?",) + right[1:], right[:-1] + ("?",)
        wrong = ("9m",) + right[1:]
        with patch("play_read.hand", side_effect=[wrong, first, second]):
            self.assertFalse(self.t.layout(board(right)))
            self.assertFalse(self.t.layout(board(right)))
            self.assertEqual(len(self.t.layout(board(right))), 11)
        self.assertEqual(self.t.hand, right)
        self.assertEqual(len(self.t.melds), 1)

    def test_late_hover_cannot_click_after_pon_deadline(self):
        self.setup_pon()
        frame = lit(board(HAND[:11]))
        xs = self.t.layout(frame)
        self.w.click.side_effect = lambda *args, verify, **kw: verify(frame)
        with patch("main.now", return_value=self.m.zero+2.51):
            self.assertFalse(self.m.click_discard(xs, xs[0]))
        self.assertIsNone(self.m.sent_discard)
        with patch("main.now", return_value=self.m.zero+2.8):
            self.feed(frame, 2.8)
        self.assertIsNotNone(self.m.sent_discard)
        self.assertNotEqual(self.m.sent_discard.tile, "8s")

    def test_stale_pon_buttons_do_not_send_twice(self):
        self.setup_pon()
        with patch("play_read.buttons", return_value={"pon": (400, 410), "skip": (600, 410)}):
            self.t.response(self.m, board(HAND[:13]), self.m.zero+1.6, [True, True, False])
        self.assertIsNotNone(self.t.pending_call)
        self.w.click.assert_not_called()

    def test_pon_deadline_survives_lost_layout_dark_lamp_and_animation(self):
        self.setup_pon()
        for dt in (.1, .22, .5, 1, 1.3, 1.6, 2, 2.4):
            self.feed(lit(board(())) if dt in (.1, 1, 2) else board(()), dt)
        self.assertFalse(self.m.wait_hint)
        self.m.start_animation(self.m.zero + 2.45)
        self.feed(np.zeros_like(board()), 2.51)
        self.assertTrue(self.m.wait_hint)
        self.assertIn("post_call_timeout", (self.m.folder/"events.csv").read_text("utf-8-sig"))
        self.w.click.assert_not_called()

    def test_ordinary_turn_deadline_survives_dark_frames(self):
        for dt in (0, .2, .5, 1, 1.3, 1.6, 2, 2.4, 2.51):
            self.feed(lit(board(())) if dt in (0, 1, 2) else board(()), dt)
        self.assertTrue(self.m.wait_hint)
        self.w.click.assert_not_called()

    def test_deadline_includes_midgame_join_before_complete_layout(self):
        self.m.playing = False
        self.m.resume_after = self.m.zero + .3
        self.feed(lit(board(())), .4)
        self.feed(board(()), 1)
        self.feed(lit(board(())), 2.91)
        self.assertTrue(self.m.wait_hint)
        self.w.click.assert_not_called()

    def test_opponent_light_ends_ordinary_wait(self):
        self.feed(lit(board(())), .1)
        next_turn = board(HAND[:13])
        next_turn[211:239, 398:411] = (10, 230, 244)
        self.feed(next_turn, 1)
        self.feed(board(HAND[:13]), 3.5)
        self.assertFalse(self.m.wait_hint)
        self.assertIsNone(self.m.unread_since)
