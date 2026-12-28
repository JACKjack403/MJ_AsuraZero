"""模拟局中换牌、悬停和点击后的手牌，不发送系统输入。"""

from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import ANY, Mock, patch

import numpy as np

import strategy
import vision
from discard_priority import Choices
from series import Match
from tools.check_web import stamp
from turn_guard import Discard, align_hover


HAND = tuple("1m 2m 3m 4m 5m 7m 7m 1p 2p 3p 6s 7s 9s 9s".split())
XS = tuple(vision.SLOTS)


def board(hand=HAND, hover=None):
    a = np.full((562, 918, 3), (60, 100, 30), np.uint8)
    stamp(a, "table", 17, 92)
    stamp(a, "toggle", 7, 271)
    a[310:321, 12:26] = a[279:290, 12:26]
    if len(hand) == 14:
        a[263:273, 439:478] = (10, 230, 244)
    for x, name in zip(XS, hand):
        y = 446 if x == hover else 469
        stamp(a, "tiles/" + name, x - 22, y)
        a[y-2:y, x-20:x+20] = 170
        a[y:y+71, x-22] = 60
    return a


class Safety(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=False)
        with patch("main.OUT", Path(tmp.name)):
            self.s = Match(self.w, False, Mock(), strategy.EXPERT)
        self.s.grab = 0
        self.s.playing = self.s.seen = True
        self.s.index = 1
        self.s.first_board = self.s.first = self.s.turn = self.s.zero
        self.s.tactics.hand = HAND
        self.s.tactics.xs = XS
        self.pick = XS[4]

    def test_recheck_hover_and_red_five(self):
        check = Discard(XS, HAND, self.pick)
        for hover in (None, self.pick):
            self.assertTrue(check.matches(board(hover=hover)))
            red = HAND[:4] + ("0m",) + HAND[5:]
            self.assertFalse(check.matches(board(red, hover)))
        self.assertFalse(check.matches(board((), None)))
        self.assertFalse(check.matches(board(HAND[:-1])))

    # 已发出的舍牌仍需回执。亮灯瞬间消失不能清空待确认状态并再发一次。
    def test_web_dark_lamp_does_not_reset_unanswered_discard(self):
        self.w.web_mode = True
        self.s.click_discard(XS, self.pick)
        t = self.s.clicked
        limit = self.s.discard_limit
        dark = board()
        dark[263:273] = 0
        for dt in (.1, .23, .35, .47, .58, .7, .82, .95, 1.1, 1.2, 1.4, 1.8):
            frame = dark if dt < .7 or 1.1 <= dt <= 1.4 else board()
            self.s.step(frame, t+dt, t+dt-.1)
        self.assertEqual(self.w.click.call_count, 2)
        self.assertEqual(self.s.discard_limit, limit)
        self.assertIsNotNone(self.s.pending_discard)
        for dt in (.01, .6, 1.2, 2.4):
            self.s.step(dark if dt < 1 else board(), limit+dt, limit+dt-.1)
        self.assertTrue(self.s.discard_expired)
        self.assertEqual(self.w.click.call_count, 2)
        self.assertFalse(self.s.tactics.river)
        self.s.step(board(HAND[:4]+HAND[5:]), limit+2.6, limit+2.4)
        self.assertEqual(self.s.tactics.river, ["5m"])
        self.assertIsNone(self.s.sent_discard)

    def test_web_animation_does_not_allow_fresh_discard_on_same_hand(self):
        self.w.web_mode = True
        self.s.click_discard(XS, self.pick)
        limit = self.s.discard_limit
        self.s.drop_actions()
        self.s.step(board(), limit-.8, limit-1)
        self.assertEqual(self.w.click.call_count, 1)
        self.s.step(board(HAND[:4]+HAND[5:]), limit-.5, limit-.8)
        self.assertIsNone(self.s.sent_discard)
        self.assertIsNone(self.s.discard_limit)

    def test_web_remaining_hand_after_lamp_pulse_records_once(self):
        self.w.web_mode = True
        self.s.click_discard(XS, self.pick)
        t = self.s.clicked
        dark = board()
        dark[263:273] = 0
        for dt in (.1, .2, .3, .4):
            self.s.step(dark, t+dt, t+dt-.1)
        self.s.step(board(), t+.5, t+.4)
        self.s.step(board(HAND[:4]+HAND[5:]), t+.68, t+.5)
        self.assertIsNone(self.s.sent_discard)
        self.assertEqual(self.w.click.call_count, 1)
        self.assertEqual(self.s.tactics.river, ['5m'])

    def test_web_retry_refuses_a_changed_draw_and_expires_when_urgent(self):
        self.w.web_mode = True
        self.s.urgent = True
        self.s.click_discard(XS, self.pick)
        t = self.s.clicked
        self.assertAlmostEqual(self.s.discard_limit-t, 1.45)
        changed = board(HAND[:-1]+("4z",))
        self.s.step(changed, t+.7, t+.5)
        self.s.step(changed, t+1.1, t+.7)
        for dt in (1.5, 1.7, 2.3, 3):
            self.s.step(changed, t+dt, t+dt-.1)
        self.assertTrue(self.s.discard_expired)
        self.assertIsNotNone(self.s.sent_discard)
        self.assertFalse(self.s.tactics.river)
        self.assertEqual(self.w.click.call_count, 1)

    def test_web_two_confirmed_turns_have_independent_budgets(self):
        self.w.web_mode = True
        for i in range(2):
            self.s.first = self.s.turn = self.s.zero
            self.s.tactics.hand = HAND
            self.s.tactics.xs = XS
            self.assertTrue(self.s.click_discard(XS, self.pick))
            self.assertEqual(self.s.discard_sends, 1)
            t = self.s.clicked
            self.s.step(board(HAND[:4]+HAND[5:]), t+.3, t+.1)
            self.assertEqual(self.s.discard_sends, 0)
            self.assertEqual(self.s.tactics.river, ['5m']*(i+1))

    def test_web_hover_uses_outer_edge_for_north(self):
        hand = HAND[:12] + ("4z", "1z")
        x = XS[12]
        frame = board(hand, x)
        frame[444:449, x-20:x+20] = 176
        aligned = align_hover(frame, x)
        np.testing.assert_array_equal(aligned[469:540, x-22:x+23], frame[446:517, x-22:x+23])
        self.assertTrue(Discard(XS, hand, x).matches(frame))
        self.assertFalse(Discard(XS, HAND, x).matches(frame))

    def test_hover_top_beats_high_contrast_stroke_inside_west(self):
        hand = HAND[:-1] + ("3z",)
        x = XS[-1]
        frame = board(hand, x)
        frame[442:444, x-20:x+20] = 120
        frame[444:449, x-20:x+20] = 176
        frame[470:472, x-20:x+20] = 20
        frame[472:474, x-20:x+20] = 220
        aligned = align_hover(frame, x)
        np.testing.assert_array_equal(aligned[469:540, x-22:x+23], frame[446:517, x-22:x+23])

    def test_discard_rejects_new_prompt_or_changed_draw(self):
        plan = Discard(XS, HAND, self.pick)
        self.assertFalse(plan.matches(board(HAND[:-1] + ("4z",))))
        with patch("turn_guard.buttons", return_value={"riichi": (483, 414), "skip": (620, 414)}):
            self.assertFalse(plan.matches(board()))

    def test_only_confirmed_discard_is_recorded(self):
        for _ in range(2):
            self.s.click_discard(XS, self.pick)
            self.assertEqual(self.s.tactics.river, [])
        self.s.finish_turn(board(HAND[:4] + HAND[5:]))
        self.assertEqual(self.s.tactics.river, ["5m"])
        self.s.finish_turn()
        self.assertEqual(self.s.tactics.river, ["5m"])

    def test_original_excludes_unknown_and_waits_for_confirmation(self):
        self.s.tactics = None
        job = Future()
        self.s.discard_plan = XS, job
        job.set_result(Choices((0,), hand=("?",) + HAND[1:]))
        self.assertEqual(self.s.original_pick(None, XS, XS[:2]), XS[1])
        with patch("discard_priority.after_discard", return_value=(frozenset(["5m"]), None)) as update:
            self.s.click_discard(XS, self.pick)
            update.assert_not_called()
            self.s.finish_turn(board(HAND[:4] + HAND[5:]))
            update.assert_called_once()
            self.assertIn("5m", self.s.discarded)

    def test_interrupt_drops_pending_discard(self):
        self.s.click_discard(XS, self.pick)
        self.s.interrupt(self.s.zero + 1, "连接中断")
        self.assertIsNone(self.s.pending_discard)
        self.s.finish_turn(board(HAND[:4] + HAND[5:]))
        self.assertEqual(self.s.tactics.river, [])

    def test_wrong_remaining_hand_does_not_commit_riichi(self):
        self.s.riichi_choice = self.pick
        self.s.click_discard(XS, self.pick)
        self.s.finish_turn(board(HAND[:-1]))
        self.assertFalse(self.s.riichi_active)
        self.assertEqual(self.s.tactics.river, [])

    def test_failed_recheck_does_not_count_as_click(self):
        self.w.click.return_value = False
        self.assertFalse(self.s.click_discard(XS, self.pick))
        self.assertIsNone(self.s.clicked)
        self.assertEqual(self.s.tactics.river, [])

    def test_skip_rechecks_before_mouse_down(self):
        def click(*args, verify, **kwargs):
            with patch("main.buttons", return_value={"skip": (600, 414), "win": (460, 414)}):
                return verify(board())
        self.w.click.side_effect = click
        for right in (False, True):
            self.assertFalse(self.s.skip((600, 414), right=right))

    def test_sticky_win_has_one_retry_and_survives_a_missing_frame(self):
        opts = {"win": (470, 414), "skip": (610, 414)}
        self.w.click.return_value = True
        a = board()
        for n in range(8):
            with patch("main.now", return_value=self.s.zero + n*.4):
                self.s.report_options(opts, a)
                self.s.win(opts["win"])
        self.assertEqual(self.w.click.call_count, 2)
        self.s.report_options({}, a)
        self.s.report_options({"pon": (470, 414), "skip": (610, 414)}, a)
        self.assertFalse(self.s.skip(opts["skip"]))
        self.assertEqual(self.w.click.call_count, 2)
        self.s.report_options({}, a)
        self.s.report_options({}, a)
        self.assertTrue(self.s.prompt_available("skip"))

    def test_unknown_options_cannot_skip_even_in_reserve(self):
        a = board()
        skip = {"skip": (610, 414)}
        with patch("main.reserve_active", return_value=True):
            for opts in (skip, {**skip, "uncertain": (470, 414)}, {**skip, "win": (470, 414)}):
                self.assertFalse(self.s.reserve_skip(a, opts))
        self.w.click.assert_not_called()

    def test_cancelled_button_probes_stop_and_sent_skip_blocks_a_call(self):
        a = board()
        self.w.click.return_value = False
        for _ in range(12):
            self.s.skip((600, 414))
        self.assertEqual(self.w.click.call_count, 4)
        self.s.report_options({}, a)
        self.s.report_options({}, a)
        self.w.click.return_value = True
        self.assertTrue(self.s.skip((600, 414)))
        self.assertFalse(self.s.prompt_available("call"))
        self.assertFalse(self.s.prompt_available("riichi"))
        self.assertTrue(self.s.prompt_available("win"))

    def test_riichi_needs_two_equal_bright_selections_after_timeout(self):
        s = self.s
        s.declared = XS
        s.riichi_choice = self.pick
        s.recovery.shorten(s.zero+.1)
        self.w.click.return_value = True
        a = board()
        choices = [self.pick, XS[3]]
        with patch("vision.choosing_discard", return_value=True), \
                patch("main.bright_tiles", side_effect=[[self.pick], choices, choices]), \
                patch("turn_guard.bright_tiles", return_value=[self.pick]):
            for dt in (.3, .5, .7):
                with patch("main.now", return_value=s.zero + dt):
                    s.declare(a, s.zero+dt, {})
                    self.assertEqual(self.w.click.call_count, int(dt == .7))
        self.assertTrue(s.sent_discard.riichi)
        self.assertTrue(s.recovery.final_attempt)

    def test_skip_rejects_changed_offer_even_at_same_point(self):
        self.s.prompt_options = ("riichi", "skip")
        self.w.click.side_effect = lambda *args, verify, **kw: verify(board())
        with patch("main.buttons", return_value={"skip": (620, 414), "kan": (483, 414)}):
            self.assertFalse(self.s.skip((620, 414)))

    def test_waiting_enters_new_round_only_once(self):
        self.s.riichi_active = True
        self.s.tactics.river.append("5m")
        self.s.tactics.shown.extend(["1p"] * 3)
        self.s.discarded = frozenset(["5m"])
        a = board()
        stamp(a, "exchange", 373, 336)
        with patch("vision.exchange_waiting", return_value=True):
            for t in (10, 11, 25):
                self.s.advance(a, t, t - .2)
        self.assertEqual(self.s.index, 2)
        self.assertFalse(self.s.riichi_active or self.s.tactics.river or self.s.tactics.shown)
        self.assertFalse(self.s.discarded)
        self.w.click.assert_not_called()

    def test_already_selected_entering_round(self):
        a = board()
        stamp(a, "exchange", 373, 336)
        stamp(a, "chosen", 425, 357)
        stamp(a, "exchange_ok", 578, 391)
        self.s.tactics.river.append("5m")
        self.s.advance(a, 10, 9.8)
        self.assertEqual(self.s.index, 2)
        self.assertFalse(self.s.tactics.river)
        self.w.click.assert_called_once_with(618, 414, verify=ANY)
