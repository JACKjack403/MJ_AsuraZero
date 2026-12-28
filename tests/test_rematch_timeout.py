"""用真实续局弹窗流程和模拟回执检查未下发的过期点击。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import rematch
from series import Match
from test_traditional import rematch_over_result
from test_turn_safety import board
from window import Halt
from web_window import WebWindow


class RematchTimeout(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.mouse = Mock()
        browser = SimpleNamespace(page=SimpleNamespace(mouse=self.mouse), check=Mock(),
                                  electron=True, input_locked=True)
        self.win = WebWindow(browser, Event(), random_mouse=False)
        self.win.move = Mock()
        self.win._wait = Mock()
        with patch("main.OUT", Path(folder.name)):
            self.m = self.win.match = Match(self.win, False, Mock())
        self.m.seen = True
        self.m.on_table = Mock(return_value=True)
        self.m.log = Mock()
        self.t = self.m.zero

    # 多次旧帧只代表没有取得新证据，测试恢复与否要看实际经过时间以及之后的新帧。
    def test_stale_for_more_than_five_frames_can_still_recover(self):
        self.m.awaiting_next = True
        self.m.seen = False
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.side_effect = [False] * 7 + [None]
        with patch("rematch.inspect", return_value=rematch.Check((373, 402), "text", True)), \
                patch("series.perf_counter") as now:
            for sec in (0, 1, 2, 3, 4, 5, 25):
                now.return_value = self.t + sec
                self.m.confirm_rematch(board(), now())
                self.assertIsNone(self.m.matching_at)
                self.assertEqual(self.m.rematch_clicks, 0)
                self.mouse.up.assert_not_called()
            now.return_value = self.t + 29
            self.m.confirm_rematch(board(), now())
            self.m.confirm_rematch(board(), now() + 1)
        self.assertEqual(self.m.rematch_clicks, 1)
        self.assertEqual(self.m.move_attempts["rematch"], 1)
        self.assertEqual(self.m.matching_at, self.t + 29)
        self.assertEqual(self.mouse.down.call_count, 8)
        self.mouse.up.assert_called_once()

    def test_continuous_expiry_stops_at_30_seconds_without_resetting_queue(self):
        self.m.ended = True
        self.m.matching_at = self.t - 4
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.return_value = False
        with patch("rematch.inspect", return_value=rematch.Check((373, 402), "text", True)), \
                patch("series.perf_counter") as now:
            for sec in (0, 10, 20, 29):
                now.return_value = self.t + sec
                self.m.confirm_rematch(board(), now())
            now.return_value = self.t + 30
            with self.assertRaisesRegex(Halt, "30 秒"):
                self.m.confirm_rematch(board(), now())
        self.assertEqual(self.m.matching_at, self.t - 4)
        self.assertEqual(self.mouse.down.call_count, 4)
        self.mouse.up.assert_not_called()

    def test_changed_or_disabled_dialog_is_not_a_continuous_timeout(self):
        self.m.ended = True
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.return_value = False
        with patch("rematch.inspect", return_value=rematch.Check((373, 402), "text", True)) as read:
            self.m.confirm_rematch(board(), self.t)
            read.return_value = rematch.Check(None, "disabled", True)
            with patch("series.perf_counter", return_value=self.t + 31):
                self.m.confirm_rematch(board(), self.t + 31)
            self.assertIsNone(self.m.rematch_deadline)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_not_called()

    def test_changed_mode_on_last_retry_frame_never_sends_input(self):
        self.m.awaiting_next = True
        self.m.seen = False
        east = rematch_over_result("修羅之戰·四人東")
        south = rematch_over_result("修羅之戰·四人南")
        self.win.frame = Mock(side_effect=[east.copy() for _ in range(4)] + [south])
        self.mouse.down.return_value = False
        self.m.confirm_rematch(east, self.t)
        self.m.confirm_rematch(east, self.t + 1)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_not_called()
        self.assertIsNone(self.m.matching_at)
        self.assertIsNone(self.m.rematch_deadline)

    def test_dialog_gone_clears_timeout_and_unrelated_rejections_keep_limit(self):
        self.m.ended = True
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.return_value = False
        with patch("rematch.inspect", return_value=rematch.Check((373, 402), "text", True)) as read:
            self.m.confirm_rematch(board(), self.t)
            self.assertIsNotNone(self.m.rematch_deadline)
            read.return_value = rematch.Check(None, "gone", False)
            self.assertFalse(self.m.confirm_rematch(board(), self.t + 1))
            self.assertIsNone(self.m.rematch_deadline)
            read.return_value = rematch.Check((373, 402), "text", True)
            self.m.actions.press = Mock(return_value=False)
            for i in range(10):
                self.m.confirm_rematch(board(), self.t + i + 2)
            self.assertEqual(self.m.actions.press.call_count, 5)
        self.mouse.up.assert_not_called()
