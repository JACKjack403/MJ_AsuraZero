"""点和后仍保留摸牌外观时，不能把和牌动画当作新一巡。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from countdown import Reading
from series import Match
from strategy import DAGUO
from tests import test_short_turn
from tests.test_turn_safety import board


WIN = (483, 414)
OPTIONS = {"win": WIN, "skip": (620, 414), "uncertain": (209, 414)}


class WinFeedback(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        w = Mock(web_mode=True, electron=True, random_mouse=False)
        with patch("main.OUT", Path(folder.name)):
            self.s = Match(w, False, Mock(), DAGUO)
        self.s.playing = self.s.seen = self.s.switched = True
        self.s.first_board = self.s.last_switch = self.s.zero
        self.pressed = []
        w.click.side_effect = self.click

    def click(self, x, y, *, verify, **kw):
        if not verify(self.frame):
            return False
        self.pressed.append((x, y))
        return True

    def tick(self, dt, frame, opts=None, clock=None):
        self.frame = frame
        t = self.s.zero + dt
        with (patch("main.now", return_value=t), patch("play_input.perf_counter", return_value=t),
              patch("main.buttons", return_value=opts or {}), patch("countdown.read", return_value=clock)):
            self.s.step(frame, t, t-.10)

    def test_win_animation_outlasts_short_turn_and_survives_turn_reset(self):
        a = test_short_turn.ShortTurns.meld_draw("0m 5m 4p 0p 6p 8p 8p 8p 2s 3s 1s")
        self.tick(0, a, OPTIONS, Reading(4, 20))
        for dt in (.15, .3, .756, 1.16, 2.5):
            self.tick(dt, a, clock=Reading(4, 20) if dt < .4 else None)
        self.s.drop_actions()
        for dt in (3., 3.4, 4.2, 4.94):
            self.tick(dt, a)
        self.assertEqual(self.pressed, [WIN])
        self.assertIsNone(self.s.sent_discard)
        self.assertTrue(self.s.action_overdue(a, self.s.zero + 4.94))
        self.assertFalse(self.s.wait_hint)

    def test_win_retry_still_needs_the_button_and_has_a_limit(self):
        a = board()
        for dt in (0, .14, .27, .34, .79, 1.6):
            self.tick(dt, a, None if dt in (.14, .27) else OPTIONS)
        self.assertEqual(self.pressed, [WIN, WIN])

    def test_failed_recheck_does_not_block_a_real_turn(self):
        a = board()
        self.frame = a
        with patch("main.buttons", return_value={}):
            self.s.win(WIN)
        for dt in (.1, .22, .65, 1.3, 1.6):
            self.tick(dt, a)
            if self.s.sent_discard:
                break
        self.assertEqual([y for _, y in self.pressed], [502])

    def test_new_discard_clock_allows_play_before_grace_expires(self):
        a = board()
        self.tick(0, a, OPTIONS)
        for dt in (.12, .22, .81, 1.1, 1.42):
            self.tick(dt, a, clock=Reading(3, 20) if dt > .7 else None)
            if self.s.sent_discard:
                break
        self.assertEqual([y for _, y in self.pressed], [414, 502])

    def test_opponent_offer_ends_wait_without_clicking_a_stale_win(self):
        self.tick(0, board(), OPTIONS)
        a = board(())
        offer = {"pon": (483, 414), "skip": (620, 414)}
        with patch.object(self.s.tactics, "response") as response:
            self.tick(.8, a, offer)
            response.assert_called_once()
        self.assertFalse(self.s.prompt_win)
        self.assertEqual(self.pressed, [WIN])

    def test_missing_retirement_and_clock_do_not_lock_the_hand_forever(self):
        a = board()
        self.tick(0, a, OPTIONS)
        for dt in (.7, 1.5, 3., 5., 6.99):
            self.tick(dt, a)
        self.assertEqual(self.pressed, [WIN])
        for dt in (7.1, 7.3, 7.7, 8.3):
            self.tick(dt, a)
            if self.s.sent_discard:
                break
        self.assertEqual([y for _, y in self.pressed], [414, 502])

    def test_next_exchange_clears_previous_win(self):
        a = board()
        self.tick(0, a, OPTIONS)
        self.s.begin_exchange(self.s.zero + .1)
        self.s.playing = True
        for dt in (.3, .7, 1.2, 1.6):
            self.tick(dt, a)
            if self.s.sent_discard:
                break
        self.assertEqual([y for _, y in self.pressed], [414, 502])
