"""用真实换牌/弹窗流程和模拟回执检查未下发的过期点击。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np

import end_text
import rematch
from series import Match
from test_action_recovery import put
from test_traditional import rematch_over_result
from test_turn_safety import XS, board
from tools.check_web import stamp
from web_window import WebWindow
from window import Halt


class StageRecheck(TestCase):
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

    def exchange(self, count):
        a = board()
        stamp(a, "exchange", 373, 336)
        put(a, f"已選{count}張", 454, 366, 15)
        for x in self.m.tags[count:]:
            stamp(a, "tag", x-15, 451)
        if count == 3:
            stamp(a, "exchange_ok", 578, 391)
        return a

    def test_second_tile_rejected_only_missing_tiles_are_sent(self):
        self.m.begin_exchange(self.t)
        self.m.tags = list(XS[3:6])
        a, b, c, d = map(self.exchange, range(4))
        self.win.frame = Mock(side_effect=[a, b, b.copy(), c, d])
        self.mouse.down.side_effect = [None, False, None, None, None]
        self.m.swap(a, self.t + 1)
        self.assertEqual(self.mouse.up.call_count, 1)
        self.assertIsNone(self.m.pending_confirm)
        self.m.log.assert_any_call("exchange_recheck", (self.m.tags[1], 503))
        self.m.swap(b, self.t + 3)
        moves = [m.args[0] for m in self.win.move.call_args_list if m.args[1] == 503]
        self.assertEqual(moves, [XS[3], XS[4], XS[4], XS[5]])
        self.assertEqual(self.mouse.down.call_args_list, [call(button="left", stage="exchange")]*5)
        self.assertEqual(self.mouse.up.call_count, 4)
        self.assertEqual(self.m.confirm_attempts, 1)

    def test_unpressed_confirmation_cannot_advance_or_press_changed_frame(self):
        self.m.begin_exchange(self.t)
        three = self.exchange(3)
        self.win.frame = Mock(side_effect=[three, board(), three.copy()])
        self.mouse.down.side_effect = [False, None]
        self.m.swap(three, self.t + 1)
        self.m.swap(three, self.t + 2)
        self.assertEqual(self.mouse.down.call_count, 1)
        self.mouse.up.assert_not_called()
        self.assertIsNone(self.m.pending_confirm)
        self.assertEqual(self.m.confirm_attempts, 0)
        self.m.swap(three, self.t + 3)
        self.mouse.up.assert_called_once()
        self.assertEqual(self.m.confirm_attempts, 1)

    def test_third_tile_and_confirmation_recover_after_repeated_expiry(self):
        self.m.begin_exchange(self.t)
        self.m.tags = list(XS[3:6])
        a, b, c, d = map(self.exchange, range(4))
        self.win.frame = Mock(side_effect=[a, b] + [c]*6 + [d]*6)
        self.mouse.down.side_effect = [None, None] + [False]*5 + [None] + [False]*5 + [None]
        for i in range(5):
            self.m.swap(c if i else a, self.t + 1 + i)
            self.assertEqual(self.mouse.up.call_count, 2)
            self.assertEqual(self.m.selection_probes[XS[5]], 0)
        self.m.swap(c, self.t + 7)
        for i in range(4):
            self.m.swap(d, self.t + 8 + i)
        self.assertEqual(self.m.confirm_probes, 0)
        self.assertEqual(self.m.confirm_attempts, 0)
        self.assertIsNone(self.m.pending_confirm)
        self.m.swap(d, self.t + 13)
        self.assertEqual(self.mouse.up.call_count, 4)
        self.assertEqual(self.m.confirm_attempts, 1)
        self.assertEqual(self.m.selection_probes, {x: 1 for x in self.m.tags})
        self.assertEqual(self.m.confirm_probes, 1)

    def test_normal_failed_verification_keeps_caps(self):
        self.m.begin_exchange(self.t)
        self.m.tags = list(XS[3:6])
        self.win.frame = Mock(side_effect=board)
        for i in range(7):
            self.m.swap(self.exchange(0), self.t + i + 1)
        self.assertEqual(self.m.selection_probes[XS[3]], 3)
        for i in range(7):
            self.m.swap(self.exchange(3), self.t + 10 + i)
        self.assertEqual(self.m.confirm_probes, 4)
        self.mouse.down.assert_not_called()

    def test_stale_third_tile_never_reclicked_after_count_advances(self):
        self.m.begin_exchange(self.t)
        self.m.tags = list(XS[3:6])
        a, b, c, d = map(self.exchange, range(4))
        self.win.frame = Mock(side_effect=[a, b, c, d])
        self.mouse.down.side_effect = [None, None, False, None]
        self.m.swap(a, self.t + 1)
        self.m.swap(d, self.t + 2)
        self.assertEqual(self.mouse.up.call_count, 3)
        self.assertEqual(self.m.confirm_attempts, 1)
        self.assertEqual([m.args[0] for m in self.win.move.call_args_list if m.args[1] == 503],
                         list(XS[3:6]))

    def test_confirm_still_stale_at_30s_stops_before_down(self):
        self.m.begin_exchange(self.t)
        three = self.exchange(3)
        self.win.frame = Mock(side_effect=three.copy)
        self.mouse.down.return_value = False
        self.m.swap(three, self.t + 1)
        with patch("web_window.perf_counter", return_value=self.m.exchange_stale_until):
            with self.assertRaisesRegex(Halt, "30 秒"):
                self.m.swap(three, self.t + 32)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_not_called()

    def test_same_popup_rechecked_once_per_frame_and_only_sent_after_retry(self):
        self.m.seen = False
        self.m.awaiting_next = True
        popup = rematch_over_result("修羅之戰·四人東")
        self.win.frame = Mock(side_effect=popup.copy)
        self.mouse.down.side_effect = [False, None]
        with patch("rematch.inspect", wraps=rematch.inspect) as inspect:
            self.m.advance(popup, self.t, self.t)
            self.assertEqual(inspect.call_count, 3)  # 初读、独立复核、移动后
            self.assertEqual(self.m.rematch_clicks, 0)
            self.assertIsNone(self.m.matching_at)
            self.mouse.up.assert_not_called()
            self.m.advance(popup.copy(), self.t + 2, self.t)
            self.assertEqual(inspect.call_count, 6)
        self.assertEqual(self.m.rematch_clicks, 1)
        self.assertEqual(self.mouse.down.call_args_list, [call(button="left", stage="rematch")]*2)
        self.mouse.up.assert_called_once()

    def test_changed_mode_at_same_position_and_missing_popup_cannot_get_click(self):
        self.m.seen = False
        self.m.awaiting_next = True
        east = rematch_over_result("修羅之戰·四人東")
        south = rematch_over_result("修羅之戰·四人南")
        self.win.frame = Mock(side_effect=[east.copy(), east.copy(), east.copy(), south])
        self.mouse.down.return_value = False
        self.m.confirm_rematch(east, self.t)
        self.assertFalse(self.m.confirm_rematch(board(), self.t + 1))
        self.m.confirm_rematch(east, self.t + 2)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_not_called()
        self.assertEqual(self.m.rematch_clicks, 0)

    def test_stale_reward_requires_fresh_pair_then_only_one_click(self):
        self.m.ended = True
        gift = (end_text.REWARD, (459, 426))
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.side_effect = [False, None]
        with patch("web_window.v.controls", return_value=False), \
                patch("end_text.notice", return_value=gift), \
                patch("series.perf_counter", return_value=self.t + 6):
            for dt in (0, 1, 2):
                self.m.handle_notice(board(), self.t + dt)
            self.mouse.down.assert_called_once_with(button="left", stage="reward")
            self.mouse.up.assert_not_called()
            self.m.log.assert_any_call("reward_recheck", gift[1])
            self.assertEqual(self.m.notice_clicks[end_text.REWARD], 0)
            self.m.handle_notice(board(), self.t + 3)
            self.m.handle_notice(board(), self.t + 6.2)
        self.assertEqual(self.mouse.down.call_count, 2)
        self.mouse.up.assert_called_once()
        self.assertEqual(self.m.notice_clicks[end_text.REWARD], 1)

    def test_reward_recheck_never_clicks_next_page_or_changes_reconnect(self):
        self.m.ended = True
        gift = (end_text.REWARD, (459, 426))
        reconnect = (end_text.RECONNECT, (370, 410))
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.side_effect = [False, None]
        with patch("web_window.v.controls", return_value=False), \
                patch("end_text.notice", side_effect=[gift, gift, gift, gift, gift, None, reconnect]):
            for dt in range(4):
                self.m.handle_notice(board(), self.t + dt)
            self.mouse.up.assert_not_called()
            self.assertIsNone(self.m.notice)
            self.assertTrue(self.win.click(*reconnect[1], notice=reconnect[0]))
        self.assertEqual(self.mouse.down.call_args_list,
                         [call(button="left", stage="reward"), call(button="left")])
        self.mouse.up.assert_called_once()

    def test_slow_reward_read_still_needs_identical_frame_without_banner(self):
        self.m.ended = True
        gift = (end_text.REWARD, (459, 426))
        a = board()
        changed = a.copy()
        changed[426, 459] ^= 1
        self.win.frame = Mock(side_effect=[a, changed, a, a.copy()])
        with patch("end_text.notice", return_value=gift), \
                patch("web_window.perf_counter", side_effect=[0, 1.384, 2, 3.384]):
            self.assertFalse(self.win.click(*gift[1], notice=gift[0]))
            self.mouse.down.assert_not_called()
            self.assertTrue(self.win.click(*gift[1], notice=gift[0]))
        self.mouse.down.assert_called_once_with(button="left", stage="reward")
        self.mouse.up.assert_called_once()

    # 奖励动画局部变化可以接受，但横幅身份变化时旧的点击目标必须失效。
    def test_slow_reward_read_allows_animation_only_on_same_clear_banner(self):
        self.m.ended = True
        a = np.full((562, 918, 3), 45, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        stamp(a, "reward_title", 381, 119)
        a[210:275, 375:440] = (70, 120, 80)
        b = a.copy()
        b[90:415, 50:250] = 145  # 角色特效
        b[215:440:2, 342:555] -= 2  # 物品和落点的微小亮度变化
        with patch("end_text.labels", return_value=[]) as full_read, \
                patch("web_window.perf_counter", side_effect=[0, 1.384]):
            self.win.frame = Mock(side_effect=[a, b])
            self.assertTrue(self.win.click(459, 426, notice=end_text.REWARD))
        full_read.assert_called_once()
        self.mouse.down.assert_called_once_with(button="left", stage="reward")
        self.mouse.up.assert_called_once()

        self.mouse.reset_mock()
        self.assertFalse(end_text.same_reward_banner(a, b, (269, 405)))
        for region, color in (
            (np.s_[119:160, 381:537], 45), (np.s_[178:180], 45), (np.s_[372:374], 45),
            (np.s_[210:275, 375:440], 155), (np.s_[414:439, 416:503], (77, 210, 255)),
            (np.s_[465:512, 652:801], (245, 125, 35)), (np.s_[202:355, 245:681], (123, 170, 236)),
        ):
            changed = b.copy()
            changed[region] = color
            with self.subTest(region=region), patch("end_text.labels", return_value=[]), \
                    patch("web_window.perf_counter", side_effect=[0, 1.384]):
                self.win.frame = Mock(side_effect=[a, changed])
                self.assertFalse(self.win.click(459, 426, notice=end_text.REWARD))
        self.mouse.down.assert_not_called()
        self.mouse.up.assert_not_called()

    def test_reward_refresh_keeps_viewport_guard_and_other_notice_timing(self):
        self.m.ended = True
        a = board()

        def moved():
            if self.win.frame.call_count == 3:
                self.win.layout.uncertain = True
            return a

        self.win.frame = Mock(side_effect=moved)
        with patch("end_text.notice", side_effect=[(end_text.REWARD, (269, 405)),
                                                   (end_text.REWARD, (459, 426))]), \
                patch("web_window.perf_counter", side_effect=[0, .90, 1, 1.90]):
            self.assertTrue(self.win.click(269, 405, notice=end_text.REWARD))
            self.win.frame.assert_called_once()
            self.assertFalse(self.win.click(459, 426, notice=end_text.REWARD))
        self.assertEqual(self.win.frame.call_count, 3)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_called_once()

    def test_slow_verification_does_not_consume_post_click_cooldown(self):
        self.m.ended = True
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.return_value = None
        with patch("rematch.inspect", return_value=rematch.Check((373, 402), "text", True)), \
                patch("series.perf_counter", return_value=self.t + 2):
            self.m.confirm_rematch(board(), self.t)
            self.m.confirm_rematch(board(), self.t + 2.2)
            self.mouse.up.assert_called_once()
            self.m.confirm_rematch(board(), self.t + 3.6)
            self.assertEqual(self.mouse.up.call_count, 2)

    def test_failed_title_logged_once_without_clicking_or_saving_pixels(self):
        self.m.ended = True
        a = np.full((562, 918, 3), 45, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        with patch("end_text.labels", return_value=[]), patch("end_text._reward_title", return_value=False), \
                patch("end_text.room.score", return_value=0), patch("web_window.v.controls", return_value=False), \
                patch("end_text.v.exchange", return_value=False):
            for dt in (0, 2, 4):
                self.assertFalse(self.m.handle_notice(a, self.t + dt))
        self.m.log.assert_called_once_with("reward_wait", "title")
        self.mouse.down.assert_not_called()

    def test_stale_reward_can_recover_after_five_failed_downs(self):
        self.m.ended = True
        gift = (end_text.REWARD, end_text.REWARD_BLANK)
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.side_effect = [False]*6 + [None]
        with patch("web_window.v.controls", return_value=False), patch("end_text.notice", return_value=gift):
            for i in range(14):
                self.m.handle_notice(board(), self.t + i)
        self.assertEqual(self.m.move_attempts[end_text.REWARD], 1)
        self.assertEqual(self.m.notice_clicks[end_text.REWARD], 1)
        self.assertEqual(self.mouse.down.call_count, 7)
        self.mouse.up.assert_called_once()
        self.assertIsNone(self.m.reward_stale_until)

    def test_fast_reward_original_frame_and_expired_retry_deadline(self):
        self.m.ended = True
        gift = (end_text.REWARD, end_text.REWARD_BLANK)
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.return_value = False
        with patch("web_window.v.controls", return_value=False), patch("end_text.notice", return_value=gift):
            for i in range(2):
                self.m.handle_notice(board(), self.t + i)
            self.win.frame.assert_called_once()
            self.m.reward_stale_until = self.t - 1
            self.m.handle_notice(board(), self.t + 2)
            with self.assertRaisesRegex(Halt, "30 秒"):
                self.m.handle_notice(board(), self.t + 3)
        self.mouse.down.assert_called_once()
        self.mouse.up.assert_not_called()

    def test_ordinary_rejection_breaks_stale_chain_before_next_reward(self):
        self.m.ended = True
        gift = (end_text.REWARD, end_text.REWARD_BLANK)
        self.win.frame = Mock(side_effect=board)
        self.mouse.down.side_effect = [False, None]
        with patch("web_window.v.controls", return_value=False), \
                patch("end_text.notice", side_effect=[gift]*5 + [None] + [gift]*3), \
                patch("web_window.perf_counter", side_effect=[0, .1, 2, 33, 33.1]), \
                patch("series.perf_counter", return_value=0):
            for i in (0, 1, 2, 3):
                self.m.handle_notice(board(), self.t + i)
            self.assertIsNone(self.m.reward_stale_until)
            self.assertEqual(self.m.move_attempts[end_text.REWARD], 1)
            self.mouse.up.assert_not_called()
            for i in (34, 35):
                self.m.handle_notice(board(), self.t + i)
        self.mouse.up.assert_called_once()

    def test_small_reward_after_stale_rechecks_normally_when_fast(self):
        self.m.ended = True
        self.m.reward_stale_until = self.t + 30
        gift = (end_text.REWARD, (269, 405))
        self.win.frame = Mock(side_effect=board)
        with patch("end_text.notice", return_value=gift):
            self.assertTrue(self.win.click(*gift[1], notice=gift[0]))
        self.win.frame.assert_called_once()
        self.mouse.up.assert_called_once()
