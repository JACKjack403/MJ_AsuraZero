"""局间和回合恢复。按下前的取图和鼠标均留在本地测试替身。"""

from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import end_text
import rematch
import strategy
from calls_ai import Call
from series import Match
from tests.test_electron_continuity import lit, no_title
from tests.test_turn_safety import HAND, XS, board
from tools.check_web import notification, stamp
from turn_guard import Discard
from window import Halt, Interrupted, load


class SeriesStability(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=True, random_mouse=False)
        with patch("main.OUT", Path(tmp.name)):
            self.s = Match(self.w, False, Mock(), strategy.SOUL)
        self.s.seen = self.s.playing = True
        self.s.first_board = self.s.zero
        self.s.index = 1

    def feed(self, frame, seconds):
        t = self.s.zero + seconds
        with patch("main.now", return_value=t), patch("play_input.perf_counter", return_value=t):
            self.s.advance(frame, t, t - .1)

    # 此处只允许收起普通提醒。额外检查没有实际点击，防止把确认余牌当成行动许可。
    def test_electron_lingering_light_only_suppresses_verified_rest_warning(self):
        s = self.s
        self.w.electron = True
        a = lit(board(HAND[:-1]))
        s.tactics.remember_rest(a, XS[:-1], HAND[:-1])
        s.own_at = s.unread_since = s.zero
        t = s.zero + 2.6
        with patch("series.read_hand") as read:
            self.assertFalse(s.verified_rest_only(a, s.zero + 2.4))
            read.assert_not_called()
        self.assertFalse(s.verified_rest_only(board(), t))
        with patch("series.read_hand", return_value=("?",) + HAND[1:-1]):
            self.assertFalse(s.verified_rest_only(a, t))
        for target, key, value in ((s.short_turn, "clock_seen", True), (s.timer, "deadline", t),
                                   (s, "clicked", t), (s, "turn", s.zero), (s, "declared", XS),
                                   (s, "kan_size", 14), (s.recovery, "deadline", t)):
            with patch.object(target, key, value):
                self.assertFalse(s.verified_rest_only(a, t))
        with patch("series.buttons", return_value={"win": (483, 414)}):
            self.assertFalse(s.verified_rest_only(a, t))
        self.assertTrue(s.action_overdue(a, t))
        self.assertIsNone(s.unread_since)
        self.assertIsNone(s.own_at)
        self.w.click.assert_not_called()

    def test_confirmed_rest_glare_only_affects_alert(self):
        from play_read import offer_layout, hand
        from window import BASE
        root = BASE / "out/run_20261228_212618_349500"
        alert = root / "0126.530_r1_anomaly_attention.png"
        previous = root / "0125.03_frame.jpg"
        if not alert.exists() or not previous.exists():
            self.skipTest("缺少本机反光余牌样本")
        frame, xs = offer_layout(load(previous))
        labels = hand(frame, xs, verify=True)
        self.assertEqual(labels[7], "6s")
        s = self.s
        self.w.electron = True
        s.tactics.remember_rest(frame, xs, labels)
        s.own_at = s.unread_since = s.zero
        image = load(alert)
        self.assertTrue(s.verified_rest_only(image, s.zero + 2.6))
        with patch("series.read_hand", return_value=("7m",) + labels[1:7] + ("?",) + labels[8:]):
            self.assertFalse(s.verified_rest_only(image, s.zero + 2.6))
        s.clicked = s.zero
        self.assertFalse(s.verified_rest_only(image, s.zero + 2.6))
        self.w.click.assert_not_called()

    def test_unread_turn_warns_once_then_plays_from_new_frame(self):
        s = self.s
        for dt in (0, .2, 1.1, 2.6, 3.1):
            self.feed(lit(board(())), dt)
        self.assertTrue(s.wait_hint)
        self.w.click.assert_not_called()
        self.w.random_mouse = True
        self.w.click.side_effect = lambda x, y, **kw: kw["verify"](board(hover=x))
        with patch("main.think_delay", return_value=1.1):
            # 首次亮灯后的等待已经耗尽。清晰布局恢复时不再追加随机思考。
            self.feed(board(), 3.3)
            self.assertFalse(s.wait_hint)
            self.assertTrue(s.urgent)
            self.feed(board(), 3.6)
        self.w.click.assert_called_once()
        self.assertIsNotNone(s.sent_discard)
        rest = list(HAND)
        rest.remove(s.sent_discard.tile)
        self.feed(board(rest), 4.2)
        self.assertIsNone(s.sent_discard)
        self.assertFalse(s.wait_hint)
        self.assertEqual([c.args[0] for c in s.emit.call_args_list
                          if c.args[0] in ("attention", "recovered")], ["attention", "recovered"])

    def test_late_pon_layout_survives_interruption_and_preserves_kuikae(self):
        s = self.s
        call = Call("pon", ("1m",) * 3, HAND[:11], (0,))
        s.tactics.pending_call = call
        s.tactics.call_sent_at = s.zero
        s.interrupt(s.zero + .1, "取图失败")
        for dt in (1, 1.2, 2.6, 3.2):
            self.feed(board(()), dt)
        self.assertIs(s.tactics.pending_call, call)
        self.assertTrue(s.wait_hint)
        self.w.click.assert_not_called()
        self.w.click.side_effect = lambda x, y, **kw: kw["verify"](lit(board(call.rest, x)))
        self.feed(lit(board(call.rest)), 3.4)
        self.w.click.assert_called_once()
        self.assertIsNotNone(s.sent_discard)
        self.assertNotEqual(s.sent_discard.tile, "1m")
        self.assertEqual(s.tactics.after_pon, 11)
        self.assertEqual(s.tactics.blocked, (0,))
        self.assertEqual(len(s.tactics.melds), 1)

    def test_animation_keeps_preclick_budget(self):
        s = self.s
        s.recovery.failed(Discard(XS, HAND, XS[2]), s.zero, True)
        deadline = s.recovery.deadline
        s.start_animation(s.zero + .1)
        self.assertEqual(s.recovery.deadline, deadline)
        self.assertEqual(s.recovery.excluded, {2})
        self.assertIsNone(s.pick)

    def test_recovery_budget_needs_two_opponent_frames_in_both_modes(self):
        s = self.s
        frame = board(HAND[:13])
        frame[211:239, 398:411] = (10, 230, 244)
        for i, web in enumerate((False, True)):
            with self.subTest(web=web):
                self.w.web_mode = web
                offset = 2 * i
                s.recovery.failed(Discard(XS, HAND, XS[2]), s.zero + offset, True)
                s.finish_turn(frame, verified=False)
                self.feed(frame, offset + 1.)
                self.feed(board(HAND[:13]), offset + 1.1)
                self.feed(frame, offset + 1.2)
                self.assertEqual(s.recovery.excluded, {2})
                self.feed(frame, offset + 1.4)
                self.assertFalse(s.recovery.excluded)
                self.assertIsNone(s.recovery.deadline)
        self.w.click.assert_not_called()

    def test_one_result_frame_does_not_destroy_identity(self):
        s = self.s
        s.identity.remember(board(HAND[:13]))
        result = np.zeros_like(board())
        stamp(result, "view_record", 840, 76)
        self.feed(result, .3)
        self.assertFalse(s.ended)
        hidden = no_title(board(HAND[:13]))
        self.assertTrue(s.on_table(hidden))
        self.feed(hidden, .7)
        self.assertIsNone(s.ending_since)
        self.assertTrue(s.playing)
        self.w.click.assert_not_called()

    def test_one_exchange_title_cannot_reset_pending_discard(self):
        s = self.s
        s.tactics.river.append("5m")
        s.sent_discard = plan = Discard(XS, HAND, XS[2])
        s.discard_limit = s.zero + 2
        frame = board()
        stamp(frame, "exchange", 373, 336)
        self.feed(frame, .1)
        self.assertIs(s.sent_discard, plan)
        self.assertEqual(s.tactics.river, ["5m"])
        self.assertEqual(s.index, 1)
        self.assertTrue(s.playing)
        self.w.click.assert_not_called()

    def test_reconnect_during_exchange_waits_for_dealer_draw(self):
        s = self.s
        s.begin_exchange(s.zero)
        s.confirm_response("等待中")
        s.interrupt(s.zero + .1, "重连")
        for dt in (.3, .6, 1., 1.5):
            self.feed(lit(board(HAND[:11])), dt)
            self.assertFalse(s.playing)
            self.assertTrue(s.exchange_submitted)
        self.feed(board(), 1.9)
        self.assertTrue(s.playing)
        self.assertEqual(s.index, 2)
        self.w.click.assert_not_called()

    def test_selected_counter_alone_vetoes_premature_play(self):
        s = self.s
        s.begin_exchange(s.zero)
        s.pending_confirm = s.zero + .1
        s.resume_after = s.zero + .5
        obscured = board()
        stamp(obscured, "chosen", 425, 357)
        self.feed(obscured, .9)
        self.assertIsNotNone(s.pending_confirm)
        self.assertFalse(s.playing)
        self.feed(board(), 1.3)
        self.assertTrue(s.playing)
        self.assertIsNone(s.pending_confirm)
        self.w.click.assert_not_called()

    def test_rematch_limit_counts_verified_presses_only(self):
        s = self.s
        s.awaiting_next = True
        frame = self.w.frame.return_value = board(())
        self.w.click.side_effect = [False, True, True, True]
        with patch("rematch.inspect", return_value=rematch.Check((366, 413), "ok", True)):
            for t in range(0, 45, 2):
                self.assertTrue(s.confirm_rematch(frame, t))
        self.assertEqual(s.rematch_clicks, 3)
        self.assertEqual(self.w.click.call_count, 4)

    def test_replay_retries_stop_when_page_does_not_change(self):
        s = self.s
        s.awaiting_next = True
        frame = self.w.frame.return_value = notification("", button="再来一局")
        self.w.click.side_effect = lambda x, y, **kw: kw["verify"](frame)
        for t in range(0, 90, 3):
            s.settle(frame, t)
        self.assertEqual(self.w.click.call_count, 3)
        self.assertFalse(s.requeued)

    def test_rematch_guard_rejection_cannot_cause_unlimited_moves(self):
        s = self.s
        s.awaiting_next = True
        frame = self.w.frame.return_value = board(())
        self.w.click.return_value = False
        with patch("rematch.inspect", return_value=rematch.Check((366, 413), "ok", True)):
            for t in range(60):
                s.confirm_rematch(frame, t)
        self.assertEqual(s.rematch_clicks, 0)
        self.assertEqual(self.w.click.call_count, 5)

    def test_explicit_rematch_popup_then_new_table_without_replay_page(self):
        self.s.ended = True
        frame = self.w.frame.return_value = board(())
        self.w.click.side_effect = lambda x, y, **kw: kw["verify"](frame)
        with patch("rematch.inspect", return_value=rematch.Check((366, 413), "ok", True)):
            self.feed(frame, 2.)
        self.assertFalse(self.s.requeued)
        self.feed(board(), 3.)
        self.assertTrue(self.s.requeued)
        self.w.click.assert_called_once()

    def test_same_confirm_at_same_point_cannot_survive_scene_change(self):
        self.s.ended = True
        frame = self.w.frame.return_value = np.zeros_like(board())
        stamp(frame, "view_record", 840, 76)
        self.w.click.side_effect = lambda x, y, **kw: kw["verify"](np.zeros_like(frame))
        with patch("end_text.button", return_value=("确认", (800, 490))):
            for t in (1, 2):
                self.s.settle(frame, t)
        self.w.click.assert_called_once()
        self.assertFalse(self.s.result_clicks)

    def test_rank_effect_before_move_is_ignored_only_in_electron(self):
        self.s.ended = True
        before = np.zeros_like(board())
        stamp(before, "view_record", 840, 76)
        before[478:514, 774:894] = 210
        glow = before.copy()
        glow[432:550, 390:610] = 170
        changed = glow.copy()
        changed[478:514, 639:759] = 180
        with patch("end_text.button", return_value=("确认", (834, 496))):
            for t, electron, latest in ((1, False, glow), (3, True, changed), (5, True, glow)):
                self.w.electron = electron
                self.w.frame.side_effect = [before, latest]
                self.s.settle(before, t)
                self.s.settle(before, t + .5)
                self.assertEqual(self.w.click.call_count, int(t == 5))

    def test_single_replay_misread_cannot_block_later_confirmation(self):
        s = self.s
        s.ended = True
        frame = self.w.frame.return_value = np.zeros_like(board())
        stamp(frame, "view_record", 840, 76)
        self.w.click.side_effect = lambda x, y, **kw: kw["verify"](frame)
        with patch("end_text.button", return_value=(end_text.REPLAY, (400, 490))):
            s.settle(frame, 1)
        with patch("end_text.button", return_value=("确认", (800, 490))):
            for t in range(2, 36):
                s.settle(frame, t)
        self.assertEqual(self.w.click.call_count, 3)
        self.assertTrue(all(c.args == (800, 490) for c in self.w.click.call_args_list))

    def test_initial_capture_timeout_requires_two_new_table_frames(self):
        s = self.s
        s.seen = s.playing = False
        s.first_board = None
        self.w.web_mode = False
        stop = Event()
        stop.wait = Mock(return_value=False)
        frame = board(HAND[:13])
        self.w.frame.side_effect = [frame, Interrupted("超时"), frame, frame, Halt("停止")]
        with patch("series.perf_counter", side_effect=count(s.zero, .1)), self.assertRaisesRegex(Halt, "停止"):
            s._run_game(1, 1, stop, Mock())
        self.assertTrue(s.seen)
        self.assertGreater(s.first_board, s.zero + .3)
        self.w.click.assert_not_called()

    def test_live_score_deal_exchange_and_draw(self):
        root = Path(__file__).resolve().parents[1] / "out" / "run_20261222_155111_433472"
        if not root.is_dir():
            self.skipTest("缺少网页对局 155111 计分和换牌实图")
        s = self.s
        seen = []
        with patch.object(s, "swap"):
            for path in sorted(root.glob("*.jpg")):
                t = float(path.name.split("_")[0])
                if not 58.79 <= t <= 85.90:
                    continue
                self.feed(load(path), t)
                seen.append(t)
                if t < 85.90:
                    self.assertIsNone(s.turn, path.name)
                    self.assertFalse(s.wait_hint, path.name)
        for t in (58.79, 67.98, 76.98, 77.61, 81.01, 84.72, 85.90):
            self.assertIn(t, seen)
        self.assertEqual(s.index, 2)
        self.assertEqual(s.turn, s.zero + 85.90)
        self.w.click.assert_not_called()
