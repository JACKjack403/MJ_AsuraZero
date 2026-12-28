"""友人场回归。实战原图仅从本地 out 读取，按下和松开均由 Mock 接收。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import end_text
import play_read
from countdown import Reading
from handlayout import layout
from series import Match
from strategy import DAGUO
from test_turn_safety import HAND, XS, board
from turn_guard import Discard
from web_window import WebWindow
from window import load


RUN = Path(__file__).resolve().parents[1] / "out" / "run_20261224_135114_811784"


class FriendMatch(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.mouse = Mock()
        browser = Mock(input_locked=True, last_position=None)
        browser.page.mouse = self.mouse
        self.w = WebWindow(browser, Event(), random_mouse=False)
        self.w._wait = Mock()
        with patch("main.OUT", Path(folder.name)):
            self.w.match = self.s = Match(self.w, False, Mock(), DAGUO)
        self.s.seen = self.s.playing = self.s.switched = True
        self.s.first_board = self.s.last_switch = self.s.zero
        self.s.index = 1

    def tick(self, frame, dt):
        t = self.s.zero + dt
        self.w.frame = Mock(return_value=frame)
        with patch("main.now", return_value=t):
            self.s.advance(frame, t, t-.1)

    def recovery_frame(self, start, grab, seconds, *, verify_delay=0, fresh=None):
        s = self.s
        t = s.zero + start
        s.grab = grab
        with patch("main.now", return_value=t+grab) as clock, \
                patch("countdown.read", return_value=Reading(seconds, None)), \
                patch("countdown._gold_digits", return_value=len(str(seconds))):
            def verify_frame():
                clock.return_value = t + grab + verify_delay
                return board() if fresh is None else fresh

            self.w.frame = Mock(side_effect=verify_frame)
            s.advance(board(), t, t-.15)

    def expired_discard(self):
        self.w.electron = True
        s = self.s
        s.turn = s.first = s.zero-5
        s.recovery.failed(Discard(XS, HAND, XS[2]), s.zero-2, True, unread=False)

    def test_electron_slow_capture_does_not_consume_the_recheck(self):
        self.expired_discard()
        self.recovery_frame(0, .353, 13)
        self.mouse.down.assert_not_called()
        self.recovery_frame(.52, .704, 12, verify_delay=.93)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_called_once()

    def test_electron_rejected_recheck_can_recover_from_two_new_reads(self):
        self.expired_discard()
        self.recovery_frame(0, .05, 13)
        self.recovery_frame(.4, .05, 12, fresh=board(HAND[:-1]+("1z",)))
        self.assertEqual(self.s.recovery.rejections, 2)
        self.recovery_frame(1.8, .05, 10)
        self.mouse.down.assert_not_called()
        self.recovery_frame(2.2, .05, 10)
        self.mouse.down.assert_called_once()
        self.assertIsNotNone(self.s.sent_discard)

    def test_electron_late_verification_requires_another_pair_before_press(self):
        self.expired_discard()
        self.recovery_frame(0, .05, 13)
        self.recovery_frame(.4, .05, 12, verify_delay=1.2)
        self.mouse.down.assert_not_called()
        self.assertEqual(self.s.recovery.rejections, 2)
        self.recovery_frame(1.9, .05, 10)
        self.recovery_frame(3, .05, 9)  # 间隔过长，不能复用前一次读牌
        self.mouse.down.assert_not_called()
        self.recovery_frame(3.3, .05, 9)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_called_once()

    def test_electron_recovery_keeps_the_turn_rejection_limit(self):
        self.expired_discard()
        changed = board(HAND[:-1]+("1z",))
        for i in range(4):
            self.recovery_frame(i, .05, 13-i)
            self.recovery_frame(i+.4, .05, 13-i, fresh=changed)
        self.assertEqual(self.s.recovery.rejections, 5)
        for t in (4, 4.4, 4.8):
            self.recovery_frame(t, .05, 8)
        self.mouse.down.assert_not_called()
        self.assertIsNone(self.s.sent_discard)

    def test_browser_still_stops_after_last_recheck(self):
        self.expired_discard()
        self.w.electron = False
        self.recovery_frame(0, .05, 13)
        self.recovery_frame(.4, .05, 12, fresh=board(HAND[:-1]+("1z",)))
        for t in (1.8, 2.2, 2.6):
            self.recovery_frame(t, .05, 10)
        self.assertEqual(self.s.recovery.rejections, 2)
        self.mouse.down.assert_not_called()

    # 灯恢复只能提示重新观察，仍需确认新手牌和对方回合状态。
    def test_lamp_recovery_requires_fresh_hand_and_no_opponent(self):
        self.s.turn = self.s.last_light = self.s.zero
        plan = Discard(XS, HAND, XS[2])
        bright = board(HAND, plan.pick)
        dark = bright.copy()
        dark[263:273, 420:497] = 0
        opponent = dark.copy()
        opponent[211:239, 398:411] = (15, 213, 250)
        changed = board(HAND[:-1] + ("1z",), plan.pick)
        for frames in ([opponent], [dark, changed], [dark]*7):
            self.w.frame = Mock(side_effect=frames)
            self.assertFalse(self.w.click(plan.pick, 502, discard=True, verify=plan.matches))
        self.s.recovery.deadline = self.s.zero
        self.w.frame = Mock(return_value=dark)
        self.assertFalse(self.w.click(plan.pick, 502, discard=True, verify=plan.matches))
        self.w.frame.assert_called_once()
        self.mouse.down.assert_not_called()
        self.s.recovery.deadline = None
        self.w.frame = Mock(side_effect=[dark, bright])
        self.mouse.move.reset_mock()
        self.assertTrue(self.w.click(plan.pick, 502, discard=True, verify=plan.matches))
        self.mouse.move.assert_called_once()
        self.mouse.down.assert_called_once()

    @skipUnless((RUN / "0526.13_waiting_screen.jpg").exists(), "缺少本地任务进度截图")
    def test_delayed_daily_confirm_before_target(self):
        self.s.ended = True
        for dt in (519.80, 521.62, 523.24):
            self.tick(load(RUN / f"{dt:07.2f}_frame.jpg"), dt)
        self.mouse.down.assert_not_called()
        self.tick(load(RUN / "0526.13_waiting_screen.jpg"), 526.13)
        self.mouse.down.assert_called_once()
        self.assertEqual(self.s.result_clicks, {end_text.PROGRESS_OK: 1})
        self.assertFalse(self.s.requeued)

    @skipUnless((RUN / "00163.427_reject_219_4.png").exists(), "缺少本地立直悬停裁片")
    def test_lifted_left_three_and_dark_tile(self):
        draw = load(RUN / "0162.40_riichi.jpg")
        xs = tuple(layout(draw))
        plan = Discard(xs, play_read.hand(draw, xs), 219, True)
        choice = load(RUN / "0163.30_riichi_choice.jpg")
        choice[433:541, 191:248] = load(RUN / "00163.427_reject_219_4.png")
        self.assertTrue(plan.matches(choice))
        choice[451:454, 204:235] = 110
        self.assertFalse(plan.matches(choice))

    @skipUnless((RUN / "0182.02_frame.jpg").exists(), "缺少本地立直等待截图")
    def test_automatic_riichi_wait_is_quiet_but_real_timeout_warns(self):
        self.s.riichi_active = True
        for dt in (62.39, 63.51, 177.54, 178.66, 179.78, 180.90, 182.02):
            frame = load(RUN / f"{dt:07.2f}_frame.jpg")
            self.s.own_at = self.s.zero + dt - 3
            self.tick(frame, dt)
            self.assertIsNone(self.s.own_at)
            self.assertFalse(self.s.wait_hint)
        self.s.short_turn.clock_seen = True
        self.s.own_at = self.s.zero + 179
        self.s.update_help(frame, self.s.zero + 182, False)
        self.assertTrue(self.s.wait_hint)

    @skipUnless((RUN / "0165.91_frame.jpg").exists(), "缺少本地取消立直截图")
    def test_return_to_normal_hand_starts_new_warning_timer(self):
        s = self.s
        s.own_at = s.turn = s.first = s.zero + 162
        draw = load(RUN / "0162.40_riichi.jpg")
        s.declared = s.tactics.xs = layout(draw)
        s.tactics.hand = play_read.hand(draw, s.declared)
        s.last_special = s.special_started = s.zero + 163
        s.riichi_cancelled = True
        ordinary = load(RUN / "0165.91_frame.jpg")
        self.tick(ordinary, 165.91)
        self.tick(ordinary, 166.18)
        self.assertIsNone(s.special_started)
        self.assertFalse(s.wait_hint)
        self.assertEqual(s.own_at, s.zero + 166.18)
