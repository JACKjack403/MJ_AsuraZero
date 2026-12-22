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
