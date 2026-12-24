"""用中文模拟画面验证识别、点击复核和原任务恢复。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, call, patch

import numpy as np
from playwright.sync_api import TimeoutError as CaptureTimeout

import end_text
import series
import vision
from tools.check_web import notification, stamp
from web_window import WebWindow, allowed
from window import SIZE, ClientClosed, Halt, Interrupted, SceneChanged, Window


def board():
    a = np.full((562, 918, 3), (60, 100, 30), np.uint8)
    stamp(a, "table", 17, 92)
    stamp(a, "toggle", 7, 271)
    for y in (315, 345):
        a[y - 5 : y + 6, 12:26] = a[279:290, 12:26]
    return a


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stop = Event()
        self.stop.wait = Mock(return_value=False)
        self.emit = Mock()
        self.w = Mock(web_mode=False)
        with patch("main.OUT", Path(tmp.name)):
            self.m = series.Match(self.w, False, self.emit)
        self.m.seen = self.m.playing = True
        self.m.grab = self.m.last_board = 0
        self.m.index = 3
        self.m.first_board = 1

    @patch("main.buttons", return_value={})
    def test_switch_never_blocks_turn_and_has_retry_limit(self, options):
        self.w.web_mode = True
        self.m.actions = Mock()
        state = [True, False, False, False]
        def adjust(t, own=False):
            return self.m.optional_switch(None, state, [1], own, t)
        self.assertFalse(adjust(1))
        self.assertFalse(adjust(2, True))
        options.return_value = {"pon": (512, 414)}
        self.assertFalse(adjust(3))
        options.return_value = {}
        self.m.actions.press.assert_not_called()
        self.assertTrue(adjust(4))
        self.assertFalse(adjust(4.2))
        self.assertTrue(adjust(6))
        self.assertFalse(adjust(8))
        self.assertFalse(adjust(10))
        self.assertEqual(self.m.actions.press.call_count, 2)
        self.assertTrue(self.m.playing)
        self.emit.assert_any_call("log", "未确认「和」开关变化，本小局不再调整，继续打牌")

    @patch("main.buttons", return_value={})
    def test_cancelled_switch_checks_leave_two_real_clicks(self, options):
        self.m.actions = Mock()
        self.m.actions.press.side_effect = [False, False, True, True]
        def adjust(t):
            return self.m.optional_switch(None, [True, False, False, False], [1], False, t)
        self.assertFalse(adjust(1))
        self.assertTrue(adjust(3))
        self.assertTrue(adjust(5))
        self.assertEqual(self.m.switch_attempts[1], 0)
        self.m.win_wait_until = 8
        self.assertFalse(adjust(7))
        self.assertTrue(adjust(9))
        self.assertTrue(adjust(11))
        self.assertFalse(adjust(13))
        self.assertEqual(self.m.switch_attempts[1], 2)
        self.assertEqual(self.m.actions.press.call_count, 4)

    @patch("main.buttons", return_value={})
    def test_cancelled_switch_checks_are_bounded(self, options):
        self.m.actions = Mock()
        self.m.actions.press.return_value = False
        for t in range(1, 18, 2):
            self.m.optional_switch(None, [True, False, False, False], [1], False, t)
        self.assertEqual(self.m.actions.press.call_count, 4)
        self.assertEqual(self.m.switch_attempts[1], 0)
        self.assertEqual(sum(c.args[0] == "log" and "本小局不再调整" in c.args[1]
                             for c in self.emit.call_args_list), 1)

    def test_exchange_title_disappearing_alone_is_not_confirmation(self):
        self.m.begin_exchange(1)
        self.m.pending_confirm = 1.5
        self.m.resume_after = 2
        self.m.advance(board(), 2.2, 2)
        self.assertFalse(self.m.playing)
        self.assertEqual(self.m.pending_confirm, 1.5)
        self.m.advance(board(), 4, 2.2)
        self.assertIsNotNone(self.m.pending_confirm)
        self.w.click.assert_not_called()
        with patch("series.layout", return_value=[1]*14):
            self.m.advance(board(), 4.1, 4)
        self.assertTrue(self.m.playing)
        self.assertIsNone(self.m.pending_confirm)

    def test_missing_confirmation_has_a_deadline_even_during_animation(self):
        self.m.begin_exchange(1)
        self.m.pending_confirm = 1.5
        self.m.resume_after = 2
        self.m.advance(board(), 4, 2)
        self.m.advance(board(), 9.6, 4)
        self.assertTrue(self.m.confirm_expired)
        self.assertFalse(self.m.playing)
        self.m.advance(board(), 10, 9.6)
        with patch("series.layout", return_value=[1]*14):
            self.m.advance(board(), 10.3, 10)
        self.assertTrue(self.m.playing)
        self.assertIsNone(self.m.pending_confirm)
        self.w.click.assert_not_called()

    def test_waiting_without_title_or_controls_prevents_reclick(self):
        self.m.begin_exchange(1)
        self.m.pending_confirm = 1.5
        a = board()
        a[260:406, :60] = 0
        mask = vision._web_strokes("waiting")[0]
        a[357:357+mask.shape[0], 425:425+mask.shape[1], 2] = mask * 15
        self.assertFalse(self.m.on_table(a))
        self.assertFalse(vision.exchange(a))
        for t in (2, 5, 11, 20):
            self.m.advance(a, t, t-.1)
        self.assertTrue(self.m.exchange_submitted)
        self.assertFalse(self.m.playing)
        self.w.click.assert_not_called()

    def test_traditional_title_wait_then_resume(self):
        frame = board()
        frame[77:140, :220] = 0
        title = vision._web_strokes("strokes")[0]
        frame[114:114+title.shape[0], 22:22+title.shape[1], 2] = title * 15
        self.assertTrue(vision.match_name(frame))
        hidden = frame.copy()
        hidden[260:406, :60] = 0
        self.assertFalse(self.m.on_table(hidden))
        self.assertTrue(self.m.on_table(frame))
        self.m.first_board = None
        self.m.playing = self.m.seen = False
        self.m.index = 0
        self.w.web_mode = True
        waiting = frame.copy()
        stamp(waiting, "exchange", 373, 336)
        mask = vision._web_strokes("waiting")[0]
        waiting[357:357+mask.shape[0], 425:425+mask.shape[1], 2] = mask * 15
        self.assertTrue(vision.exchange_waiting(waiting))
        self.m.tags = [128, 174, 732]
        with patch.object(self.m, "swap") as swap:
            for t in (1, 1.2, 2, 3):
                self.m.advance(waiting, t, t - 0.2)
            swap.assert_not_called()
        self.assertTrue(self.m.seen)
        self.assertFalse(self.m.playing)
        self.assertFalse(allowed(self.m, waiting, (128, 503)))
        self.w.click.assert_not_called()
        self.m.advance(frame, 3.2, 3)
        self.assertFalse(self.m.playing)
        self.m.advance(frame, 3.7, 3.2)
        self.assertTrue(self.m.playing)
        self.assertEqual(self.m.index, 1)
        self.assertFalse(self.m.exchange_submitted)

    def test_chinese_rewards_and_vetoes(self):
        for title, hint in [
            ("一姬的礼物盒", ""),
            ("获得物品", "点击空白处关闭"),
            ("对局礼物", ""),
            ("", "点击任意位置继续"),
        ]:
            with self.subTest(title=title):
                self.assertEqual(
                    end_text.notice(notification(title, hint)), (end_text.REWARD, (269, 405))
                )
        for a in [
            notification("请选择奖励", "点击任意位置继续"),
            notification("获得物品", "购买"),
            notification(""),
            board(),
            notification("获得奖励", button="确认"),
        ]:
            self.assertIsNone(end_text.notice(a))
        lobby = notification("获得物品")
        stamp(lobby, "friend", 566, 353)
        self.assertIsNone(end_text.notice(lobby))

    def test_network_dialog_and_account_guard(self):
        for text, button in [
            ("网络连接已断开", "确认"),
            ("网络异常，请重新连接", "重试"),
            ("对局尚未结束", "返回对局"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(
                    end_text.notice(notification(text, button=button)),
                    (end_text.RECONNECT, (459, 408)),
                )
        for text in ("账号在别处登录", "是否退出对局", "是否消耗铜币", "请重新登录"):
            self.assertIsNone(end_text.notice(notification(text, button="确认")))

    def test_mid_game_notification_does_not_finish_match(self):
        reward = notification("获得物品")
        self.m.advance(reward, 3, 2)
        self.w.click.assert_not_called()
        self.m.advance(reward, 3.6, 3)
        self.m.advance(reward, 4.2, 3.6)
        self.w.click.assert_called_once_with(269, 405, notice=end_text.REWARD)
        self.assertTrue(self.m.playing)
        self.assertFalse(self.m.ended)
        self.assertEqual(self.m.index, 3)
        self.assertNotIn(call("completed", 1), self.emit.call_args_list)

    def test_post_match_reward_then_replay_count_once(self):
        finish = np.zeros_like(board())
        stamp(finish, "view_record", 840, 76)
        gift = notification("一姬的礼物盒")
        replay = notification("", button="再来一局")
        self.w.frame.side_effect = [finish, finish, gift, gift, gift, replay, replay, replay]
        with patch(
            "series.perf_counter", side_effect=[0, 1, 1, 1.4, 1.4, 3, 3, 4, 4, 4.1, 4.1, 6, 6, 7, 7]
        ):
            self.assertTrue(self.m._run_game(1, 2, self.stop, Mock()))
        self.assertEqual(self.emit.call_args_list.count(call("completed", 1)), 1)
        self.assertTrue(self.m.requeued)
        self.assertEqual(self.w.click.call_count, 2)

    def test_no_input_if_notice_disappears_after_move(self):
        desktop = Mock(bounds=(0, 0, *SIZE), random_mouse=False)
        desktop.frame.return_value = board()
        self.assertFalse(Window.click(desktop, 269, 405, notice=end_text.REWARD))
        desktop.u.mouse_event.assert_not_called()
        web = WebWindow(Mock(), self.stop, random_mouse=False)
        web.match = self.m
        web.move = Mock()
        web.frame = Mock(return_value=board())
        self.assertFalse(web.click(269, 405, notice=end_text.REWARD))
        web.browser.page.mouse.down.assert_not_called()

    def test_reconnect_discards_old_plan_and_requires_two_frames(self):
        a = notification("网络连接已断开", button="确认")
        self.m.pick = 128
        self.m.advance(a, 3, 2)
        self.m.advance(a, 4, 3)
        self.w.click.assert_called_once_with(459, 408, notice=end_text.RECONNECT)
        self.assertIsNone(self.m.pick)
        self.m.advance(board(), 6, 4)
        self.assertIsNotNone(self.m.recovering)
        self.m.advance(board(), 7, 6)
        self.assertIsNone(self.m.recovering)
        self.assertEqual(self.m.index, 3)
        self.assertTrue(self.m.playing)

    def test_closed_client_rejoins_only_after_verification(self):
        self.w.focused.side_effect = [False, True]
        self.w.frame.side_effect = [ClientClosed("退出"), board(), board(), Halt("人工停止")]
        with (
            patch("series.perf_counter", side_effect=[0, 1, 2, 3, 3, 4, 4, 5]),
            self.assertRaisesRegex(Halt, "人工停止"),
        ):
            self.m._run_game(1, 2, self.stop, Mock())
        self.assertEqual(self.w.focused.call_count, 2)
        self.assertIsNone(self.m.recovering)
        self.w.activate.assert_not_called()
        self.w.click.assert_not_called()

    def test_stalled_browser_refresh_once_and_bounded_wait(self):
        self.w.web_mode = True
        self.w.frame.side_effect = Interrupted("超时")
        with (
            patch("series.perf_counter", side_effect=[0, 1, 6, 10, 25, 122]),
            self.assertRaisesRegex(Halt, "等待恢复超时"),
        ):
            self.m._run_game(1, 2, self.stop, Mock())
        self.w.reload.assert_called_once()
        self.w.click.assert_not_called()

    def test_timeout_then_manual_stop_never_reloads(self):
        browser = Mock()
        browser.capture.side_effect = CaptureTimeout("timeout")
        self.m.w = WebWindow(browser, self.stop)
        self.m.w.match = self.m
        self.stop.wait.side_effect = lambda _: self.stop.set()
        with patch("web_window.emergency", return_value=False):
            self.assertFalse(self.m._run_game(1, 2, self.stop, Mock()))
        browser.page.reload.assert_not_called()
        browser.page.mouse.down.assert_not_called()

    def test_static_desktop_holds_until_update(self):
        a = board()
        self.m.check_desktop(a, 1)
        with self.assertRaises(Interrupted):
            self.m.check_desktop(a, 17)
        a[240:264, 400:480] = 185
        self.m.check_desktop(a, 18)
        self.assertEqual(self.m.changed_at, 18)

    def test_long_animation_suspends_old_action_and_rechecks_table(self):
        self.m.pick = 128
        self.m.turn = 0.7
        flash = np.full_like(board(), (12, 105, 230))
        dim = np.full_like(flash, (68, 30, 22))
        self.w.frame.side_effect = [board(), flash, dim, flash, dim, board(), board(), Halt("停止")]
        times = [1, 2, 3, 12, 16, 17, 17.25, 18]
        with (
            patch("series.perf_counter", side_effect=[0] + [v for t in times for v in (t, t)]),
            patch("end_text.notice", return_value=None),
            self.assertRaisesRegex(Halt, "停止"),
        ):
            self.m._run_game(1, 2, self.stop, Mock())
        self.assertIsNone(self.m.pick)
        self.assertIsNone(self.m.animation_since)
        self.assertEqual(self.m.last_board, 17.25)
        self.w.click.assert_not_called()
        self.assertFalse(any(c.args[0] in ("attention", "completed") for c in self.emit.call_args_list))

    def test_recent_effect_then_result_is_not_a_disconnect(self):
        self.m.effect_at = 1
        unknown = notification("役满")
        self.m.advance(unknown, 1.5, 1)
        self.assertEqual(self.m.animation_since, 1.5)
        result = np.zeros_like(unknown)
        stamp(result, "view_record", 840, 76)
        self.m.advance(result, 13, 12)
        self.m.advance(result, 13.5, 13)
        self.assertTrue(self.m.ended)
        self.assertIsNone(self.m.recovering)
        self.w.click.assert_not_called()

    def test_animation_during_web_move_cancels_only_the_action(self):
        web = WebWindow(Mock(), self.stop, random_mouse=False)
        web.match = self.m
        self.m.scene = vision.scene_sample(board())
        web.move = Mock()
        web.frame = Mock(return_value=np.full_like(board(), (50, 50, 220)))
        with self.assertRaises(SceneChanged):
            web.click(128, 502, discard=True)
        web.browser.page.mouse.down.assert_not_called()

    def test_animation_wait_has_a_limit(self):
        self.m.start_animation(1)
        self.w.frame.side_effect = [notification("未知画面"), Halt("停止")]
        with (
            patch("series.perf_counter", side_effect=[0, 32, 32, 33]),
            self.assertRaisesRegex(Halt, "停止"),
        ):
            self.m._run_game(1, 2, self.stop, Mock())
        self.assertEqual(sum(c.args[0] == "attention" for c in self.emit.call_args_list), 1)

    def test_unknown_screen_alerts_once_then_recovers(self):
        unknown = notification("未知提示")
        self.w.frame.side_effect = [unknown, unknown, board(), Halt("人工停止")]
        with (
            patch("series.perf_counter", side_effect=[0, 11, 11, 12, 12, 13, 13, 14]),
            self.assertRaisesRegex(Halt, "人工停止"),
        ):
            self.m._run_game(1, 2, self.stop, Mock())
        kinds = [args[0] for args, _ in self.emit.call_args_list]
        self.assertEqual(kinds.count("attention"), 1)
        self.assertEqual(kinds.count("recovered"), 1)
        self.w.click.assert_not_called()

    def test_missing_layout_still_warns_before_time_runs_out(self):
        a = board()
        a[263:273, 439:478] = (10, 230, 244)
        for t in (1, 2, 3.6, 4):
            self.m.advance(a, t, t - .2)
        self.assertIsNone(self.m.turn)
        self.assertEqual(sum(c.args[0] == "attention" for c in self.emit.call_args_list), 1)
        self.w.click.assert_not_called()

    def test_discard_confirmation_has_its_own_deadline(self):
        a = board()
        a[263:273, 439:478] = (10, 230, 244)
        self.m.turn = 10
        self.m.update_help(a, 12.8, False)
        self.assertFalse(self.m.wait_hint)
        self.m.clicked = 12.9
        self.m.update_help(a, 14.5, False)
        self.assertFalse(self.m.wait_hint)
        self.m.update_help(a, 15.5, False)
        self.assertTrue(self.m.wait_hint)
        self.m.update_help(board(), 15.6, False)
        self.m.update_help(board(), 15.9, False)
        self.assertFalse(self.m.wait_hint)

    def test_repeated_clicks_cannot_postpone_help_forever(self):
        a = board()
        a[263:273, 439:478] = (10, 230, 244)
        self.m.turn = 1
        for t in (3, 5, 7):
            self.m.clicked = t
            self.m.update_help(a, t, False)
        self.assertTrue(self.m.wait_hint)

    def test_unconfirmed_turn_alert_does_not_repeat(self):
        a = board()
        a[263:273, 439:478] = (10, 230, 244)
        self.m.turn = 1
        with patch("series.Session.step"):
            self.m.advance(a, 7, 6)
            self.m.advance(a, 8, 7)
            self.m.advance(board(), 9, 8)
            self.assertTrue(self.m.wait_hint)
            self.m.advance(board(), 9.2, 9)
        self.assertEqual(
            [args[0] for args, _ in self.emit.call_args_list],
            ["attention", "room", "log", "recovered"],
        )

    def test_browser_guard_still_applies_before_refresh(self):
        browser = Mock()
        browser.check.side_effect = Halt("已切回专用网页")
        web = WebWindow(browser, self.stop)
        with patch("web_window.emergency", return_value=False), self.assertRaises(Halt):
            web.reload()
        browser.page.reload.assert_not_called()
