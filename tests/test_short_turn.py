"""读不全、拿不到策略结果以及残余按钮时的限时保护。所有输入仅发给测试替身。"""

from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from countdown import Countdown, Reading
from series import Match
from short_turn import ShortTurn
import strategy
from tests.test_turn_safety import board, HAND, XS
import tiles
from window import BASE, load


EARLY = BASE / "out/run_20261222_182536_343706"
LATE = BASE / "out/run_20261222_194823_300953"


class ShortTurns(TestCase):
    @staticmethod
    def meld_draw(names):
        hand = names.split()
        frame = board(hand)
        frame[263:273, 439:478] = (10, 230, 244)
        last = XS[len(hand)-1]
        frame[460:, last-22:last+38] = frame[460:, last-37:last+23].copy()
        return frame

    def test_open_tsumo_waits_without_a_discard_or_retry(self):
        for level, hand in (
            (strategy.DAGUO, "4m 5m 6m 0p 6p 8p 8p 2z 2z 2z 4p"),
            (strategy.DAGUO, "3m 4m 5m 9m 9m 2p 3p 4p 0s 5s 5s"),
            (strategy.SOUL, "3m 3m 3m 4p 5p 6p 6p 7p 8p 8p 5p"),
            (strategy.SOUL, "6m 6m 1p 2p 6s 7s 8s 3p"),
            (strategy.SOUL, "1m 2m 3m 2z 2z"),
            (strategy.DAGUO, "2p 2p"),
        ):
            with self.subTest(hand=hand):
                s = self.session(level)
                frame = self.meld_draw(hand)
                for dt in (0, .2, .6, 1.4, 2.1):
                    self.step(s, frame, dt)
                self.assertIsNotNone(s.auto_win_at)
                self.assertIsNone(s.sent_discard)
                s.w.click.assert_not_called()

    def test_revealed_hand_after_win_effect_does_not_raise_a_false_turn_alert(self):
        for level in strategy.SOUL_LEVELS:
            s = self.session(level)
            s.auto_win_at = s.zero
            s.start_animation(s.zero+1.5)
            s.turn = s.zero+1.7
            a = board(())
            a[263:273, 439:478] = (10, 230, 244)
            for dt, frame, clock, warning in ((5.9, a, False, False), (6, board(), False, True),
                                               (6.2, a, True, True), (7.1, a, False, True)):
                with self.subTest(level=level, dt=dt):
                    s.wait_hint = False
                    s.own_at = s.unread_since = s.turn
                    s.short_turn.clock_seen = clock
                    if not s.action_overdue(frame, s.zero+dt):
                        s.update_help(frame, s.zero+dt, False)
                    self.assertEqual(s.wait_hint, warning)
            s.w.click.assert_not_called()

    def test_closed_win_before_score_update_keeps_recheck_deadline_but_no_false_alert(self):
        s = self.session(strategy.DAGUO)
        s.w.electron = True
        t = s.zero
        s.recovery.deadline = t + 1
        s.auto_win_at = t
        self.assertFalse(s.action_overdue(board(), t))
        s.finish_turn(board(()), verified=False)
        self.assertIsNone(s.auto_win_at)
        self.assertTrue(s.action_overdue(board(()), t + 2.998))
        self.assertFalse(s.wait_hint)
        self.assertEqual(s.recovery.deadline, t + 1)
        # 等待不续期，若始终没有进展，照常提醒。
        self.assertTrue(s.action_overdue(board(()), t + 7))
        self.assertTrue(s.wait_hint)
        s.w.click.assert_not_called()

    def test_reveal_between_opponent_lights_does_not_confirm_a_turn_change(self):
        s = self.session(strategy.DAGUO)
        s.w.electron = True
        t = s.zero
        s.win_hint_until = t + 7
        s.recovery.deadline = t + 1
        a = board(())
        with patch.object(s, "on_table", return_value=True), patch("series.lit_opponent") as lamp:
            for dt, seat in ((2, "left"), (2.1, None), (2.2, "left")):
                lamp.return_value = seat
                s.action_overdue(a, t + dt)
                self.assertEqual(s.recovery.deadline, t + 1)
            s.action_overdue(a, t + 2.3)
            self.assertIsNone(s.recovery.deadline)

    # 自摸等待提示可以跨过普通等待窗口，但不能挡住新出现的真实操作。
    def test_kan_win_hint_survives_expired_open_wait_but_never_masks_an_action(self):
        for case in ("reveal", "tiles", "timer", "clock", "button", "other_mode"):
            with self.subTest(case=case):
                s = self.session(strategy.DAGUO)
                s.w.electron = case != "other_mode"
                t = s.zero
                s.auto_win_at, s.open_win_until = t, t + 1
                s.action_overdue(board(()), t)
                s._clear_open_win()
                s.start_animation(t + 3.578)
                s.animation_since = None
                s.own_at = s.turn = s.unread_since = t - .3
                a = board() if case == "tiles" else board(())
                a[263:273, 439:478] = (10, 230, 244)
                if case == "timer":
                    s.timer.deadline = t + 6
                s.short_turn.clock_seen = case == "clock"
                opts = {"win": (483, 414)} if case == "button" else {}
                with patch("series.buttons", return_value=opts):
                    if not s.action_overdue(a, t + 3.89):
                        s.update_help(a, t + 3.89, False)
                self.assertEqual(s.wait_hint, case != "reveal")
                s.w.click.assert_not_called()

    def test_open_complete_shape_with_real_clock_still_discards(self):
        # 同一组牌普通巡无役，最后一巡可以海底自摸。不能只看牌形。
        frame = self.meld_draw("4m 5m 4p 0p 6p 8p 8p 2z 2z 2z 6m")
        for clock_at in (0, .5, None):
            with self.subTest(clock_at=clock_at):
                s = self.session(strategy.DAGUO)
                for dt in (0, .2, .5, .8, 1.1, 1.5, 2.3, 2.5, 2.8):
                    clock = Reading(4, 20) if clock_at is not None and dt >= clock_at else None
                    self.step(s, frame, dt, clock=clock)
                    if self.pressed:
                        break
                self.assertEqual(len(self.pressed), 1)
                self.assertIsNone(s.auto_win_at)
                self.assertLess(dt, 1.5 if clock_at is not None else 3.)

    def test_complete_packed_hand_after_pon_is_not_a_draw(self):
        s = self.session(strategy.SOUL)
        hand = "4m 5m 6m 4p 0p 6p 8p 8p 2z 2z 2z".split()
        frame = board(hand)
        frame[263:273, 439:478] = (10, 230, 244)
        s.tactics.after_pon = len(hand)
        for dt in (0, .2, .5, .9):
            self.step(s, frame, dt)
            if self.pressed:
                break
        self.assertIsNone(s.auto_win_at)
        self.assertEqual(len(self.pressed), 1)

    def session(self, level=strategy.SOUL):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        w = Mock(web_mode=True, random_mouse=False, electron=False)
        with patch("main.OUT", Path(tmp.name)):
            s = Match(w, False, Mock(), level)
        s.playing = s.seen = True
        s.first_board = s.last_switch = s.zero
        self.pressed = []

        def click(x, y, *, verify, **kwargs):
            if not verify(self.next_frame):
                return False
            self.pressed.append((x, y))
            return True
        w.click.side_effect = click
        return s

    def step(self, s, frame, dt, *, next_frame=None, clock=None):
        self.next_frame = frame if next_frame is None else next_frame
        t = s.zero+dt
        with (patch("main.now", return_value=t), patch("play_input.perf_counter", return_value=t),
              patch("countdown.read", return_value=clock)):
            s.step(frame, t, t-.03)

    def test_deadline_begins_before_layout_and_does_not_reopen_on_a_dark_lamp(self):
        local = ShortTurn()
        clock = Countdown()
        local.observe(1., 100., clock)
        self.assertEqual(local.seconds(100.), .42)
        clock.phase, clock.deadline = "discard", 2.9
        local.observe(1.2, 100.2, clock)
        self.assertAlmostEqual(local.seconds(100.2), .18)  # 普通读秒不足 3 秒，缩短搜索等待
        local.observe(1.55, 100.55, Countdown(), started=1.5)
        self.assertEqual(local.seconds(100.55), 0)
        fresh = ShortTurn()
        fresh.observe(3, 5, Countdown(), started=1.8)
        self.assertEqual(fresh.seconds(5), 0)

    def test_reserve_compute_time_when_light_precedes_draw(self):
        s = self.session(strategy.DAGUO)
        s.w.electron = True
        s.move_after = s.zero + .74
        s.short_turn.observe(s.zero - .19, s.zero - .19, Countdown())
        limit = s.short_turn.limit
        for dt, wait in ((.30, True), (.45, False), (.96, False)):
            with patch("main.now", return_value=s.zero + dt):
                self.assertEqual(s._wait_before_pick(s.zero + dt), wait)
            self.assertEqual(s.short_turn.limit, limit)
        s.w.electron = False
        self.assertTrue(s._wait_before_pick(s.zero + .45))
        self.assertFalse(s._wait_before_pick(s.zero + .75))

    def test_original_replaces_stalled_reader_and_ignores_late_result(self):
        s = self.session(strategy.ORIGINAL)
        a = board()
        slow = Future()
        self.assertTrue(slow.set_running_or_notify_cancel())
        with patch("discard_priority.prepare", return_value=(XS, slow)) as submit:
            for dt in (0, .16, .49, .83):
                self.step(s, a, dt)
            self.assertFalse(self.pressed)
            self.step(s, a, 1.18)
            self.assertEqual(len(self.pressed), 1)
            self.assertEqual(s.sent_discard.hand, HAND)
            slow.set_result(None)
            self.step(s, a, 1.28)
            self.assertEqual(len(self.pressed), 1)
            submit.assert_called_once()

    def test_blind_read_stays_blocked_and_recovery_does_not_wait_for_random_delay(self):
        s = self.session()
        s.w.random_mouse = True
        with patch("main.think_delay", return_value=3.), patch("play_read.hand", return_value=("?",)*14):
            for dt in (0, .35, .85, 1.2):
                self.step(s, board(), dt)
            self.assertFalse(self.pressed)
        self.step(s, board(), 1.32)
        self.assertEqual(len(self.pressed), 1)
        self.assertTrue(s.urgent)

    def test_same_turn_history_is_never_a_target_or_an_excuse_to_override_a_conflict(self):
        s = self.session()
        s.tactics.partial, s.tactics.partial_xs = HAND, XS
        s.tactics.blocked = (tiles._IDS["7m"],)
        s.recovery.excluded.add(2)
        current = ("?", *HAND[1:-1], "?")
        with patch("play_read.hand", return_value=current):
            x = s.short_turn.rescue(s, board(), XS, 1)
        self.assertEqual(s.tactics.hand, HAND)
        self.assertIn(x, XS)
        self.assertNotIn(x, (XS[0], XS[2], XS[5], XS[6], XS[-1]))
        with patch("play_read.hand", return_value=("9p", *HAND[1:])):
            self.assertIsNone(s.short_turn.rescue(s, board(), XS, 1.1))
        self.assertFalse(s.tactics.hand)
        self.assertFalse(s.tactics.partial)

    def test_low_clock_waits_for_a_real_target_not_a_guessed_coordinate(self):
        s = self.session()
        a = board()
        with patch("play_read.hand", return_value=("?",)*14):
            for dt in (0, .1, .21):
                self.step(s, a, dt, clock=Reading(1, 20))
            self.assertFalse(self.pressed)
        with patch.object(s.tactics, "_decision", side_effect=AssertionError):
            self.step(s, a, .34)
        self.assertEqual(len(self.pressed), 1)
        self.assertTrue(s.urgent)

    def test_history_only_hand_never_moves_or_starts_another_search(self):
        s = self.session()
        s.tactics.hand, s.tactics.xs = HAND, XS
        with patch("play_read.hand", return_value=("?",)*14), patch("decision_wait.evaluate") as search:
            for dt in (0, .1, .3, .6, .9):
                self.step(s, board(), dt, clock=Reading(1, 20))
        search.assert_not_called()
        s.w.click.assert_not_called()
        self.assertEqual(s.recovery.rejections, 0)

    def test_fresh_prompt_or_new_draw_vetoes_the_fast_discard(self):
        for fresh in (board(HAND[:-1]+("1z",)), board(HAND[:-1])):
            s = self.session()
            self.step(s, board(), 0, next_frame=fresh, clock=Reading(1, 20))
            self.assertIsNone(s.sent_discard)
            self.assertFalse(self.pressed)

    def test_optional_action_must_be_stable_and_cannot_hide_a_win(self):
        opts = {"riichi": (483, 414), "skip": (620, 414)}
        for changed in ({"skip": (620, 414)}, {**opts, "win": (410, 414)},
                        {**opts, "uncertain": (411, 420)}, {**opts, "riichi": (440, 414)}):
            s = self.session()
            s.on_table = Mock(return_value=True)
            self.next_frame = board()
            s.prompt_options = tuple(opts)
            with patch("main.buttons", return_value=changed):
                self.assertTrue(s.short_skip(opts))
            self.assertFalse(self.pressed)
            self.assertFalse(s.short_skip({"skip": (620, 414)}))

    @skipUnless((EARLY / "0031.17_draw.jpg").exists(), "本机缺少摸牌动画实战原图")
    def test_real_partial_draw_with_forced_short_clock_rechecks_next_image(self):
        for level in strategy.LEVELS:
            with self.subTest(level=level):
                s = self.session(level)
                a = load(EARLY/"0031.17_draw.jpg")
                b = load(EARLY/"0032.86_discard.jpg")
                self.step(s, a, 0, next_frame=b, clock=Reading(1, 20))
                self.assertEqual(len(self.pressed), 1)
                self.assertEqual(s.sent_discard.hand[-1], "?")
                self.assertNotIn(s.sent_discard.tile, ("?", "0p"))
                self.assertNotEqual(s.sent_discard.pick, s.sent_discard.xs[-1])

    @skipUnless((LATE / "0250.54_draw.jpg").exists(), "本机缺少立直提示实战原图")
    def test_real_riichi_prompt_under_forced_short_clock_checks_second_image_once(self):
        s = self.session()
        a, b = load(LATE/"0250.54_draw.jpg"), load(LATE/"0250.63_riichi.jpg")
        self.step(s, a, 0, next_frame=b, clock=Reading(1, 20))
        self.assertEqual(self.pressed, [(620, 411)])
        for dt in (.14, .5, .8):
            self.step(s, b, dt, clock=Reading(1, 20))
        self.assertEqual(len(self.pressed), 1)
        self.assertFalse(s.declared)
        self.assertTrue(s.tactics.declined)
