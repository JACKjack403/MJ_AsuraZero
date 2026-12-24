"""实测续局次序的时钟回归。只模拟时间和取图，不启动游戏。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from series import Match
from tests.test_turn_safety import board, HAND
from window import Halt, Interrupted, ManualStop


class WaitingTable(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=True, electron=True, random_mouse=False)
        self.w.interval.return_value = .3
        with patch("main.OUT", Path(tmp.name)):
            self.m = Match(self.w, False, Mock())
        self.stop = Event()
        self.stop.wait = Mock(return_value=False)
        self.t = 0
        self.m.log = Mock()
        self.m.snapshot = Mock()

    def drive(self, position, times):
        ts = iter(times)
        def advance_time(_delay):
            self.t = next(ts)
        self.stop.wait.side_effect = advance_time
        now = lambda: self.m.zero + self.t
        with patch("series.perf_counter", now), patch("main.now", now):
            self.m._run_game(position, 10, self.stop, Mock())

    def test_77_second_stall_recovers_before_180_after_confirm(self):
        # 对应第六场后等待。确认弹窗用去 3 秒，180 秒从确认重新起算。
        def prompt(a, t):
            if self.t == 3:
                self.m.matching_at = t
                return True
            return False
        self.m.confirm_rematch = prompt
        self.w.frame.side_effect = [Interrupted("截图超时"), board(()), *[Interrupted("截图超时")]*3,
                                    board(HAND[:13]), board(HAND[:13]), ManualStop("接管")]
        with self.assertRaisesRegex(ManualStop, "接管"):
            self.drive(7, [3, 45, 77, 123, 181, 181.3, 181.6])
        self.assertTrue(self.m.seen)
        self.assertFalse(self.m.awaiting_next)
        self.assertIsNone(self.m.matching_at)
        self.assertEqual([c.args[0] for c in self.m.log.call_args_list
                          if c.args[0].startswith("wait_capture")],
                         ["wait_capture_retry", "wait_capture_resumed"] * 2)
        self.w.reload.assert_not_called()
        self.w.click.assert_not_called()

    def test_queue_deadline_survives_failures_and_successful_polls(self):
        self.w.frame.side_effect = [board(()), Interrupted("截图"), board(()), Interrupted("截图")]
        self.m.advance = Mock()
        with self.assertRaisesRegex(Halt, "匹配.*180"):
            self.drive(2, [45.7, 99, 179.9, 180])
        self.assertEqual(self.w.frame.call_count, 4)
        self.assertFalse(self.m.wait_hint)
        self.w.reload.assert_not_called()
        self.w.click.assert_not_called()

    def test_waiting_for_other_players_has_own_deadline(self):
        self.m.seen = self.m.exchange_submitted = self.m.exchange_active = True
        self.m.last_board = self.m.zero - 20
        self.w.frame.side_effect = Interrupted("截图")
        with self.assertRaisesRegex(Halt, "同桌.*180"):
            self.drive(1, [15, 91, 121, 179.9, 180])
        self.assertEqual(self.w.frame.call_count, 5)
        self.w.click.assert_not_called()
        self.w.reload.assert_not_called()

    def test_manual_stop_never_waits_for_timeout(self):
        self.w.frame.side_effect = [Interrupted("截图"), ManualStop("接管")]
        with self.assertRaisesRegex(ManualStop, "接管"):
            self.drive(3, [1])
        self.w.click.assert_not_called()

    def test_own_turn_and_unverified_first_table_have_no_wait_privilege(self):
        for seen in [False, True]:
            self.m.seen = self.m.playing = seen
            self.m.turn = self.m.zero if seen else None
            self.w.frame.side_effect = ManualStop("接管")
            with self.assertRaisesRegex(ManualStop, "接管"):
                self.drive(1, [])
            self.w.frame.assert_called_with()
