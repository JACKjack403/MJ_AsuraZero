"""出牌复核前的有限重选、失效保护及局部证据。"""

from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
from countdown import Reading
from discard_recovery import DiscardRecovery
from discard_priority import Choices
from series import Match
from strategy import SOUL
from tests.test_turn_safety import HAND, XS, board
from turn_guard import Discard, hover_lifts
import tiles
import web_window


class Recovery(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=True, electron=True, random_mouse=False)
        with patch("main.OUT", Path(tmp.name)):
            self.s = Match(self.w, False, Mock(), SOUL)
        self.s.seen = self.s.playing = True
        self.s.index = 1
        self.s.turn = self.s.first = self.s.first_board = self.s.zero
        self.s.tactics.xs = XS
        self.s.tactics.hand = HAND
        self.pressed = []

    def click(self, x, y, *, discard, verify):
        frame = board(HAND, x)
        if x == self.failed_x:
            frame[458:504, x-18:x+19] = 65
        ok = verify(frame)
        if ok:
            self.pressed.append(x)
        return ok

    def attempt(self, pick):
        self.s.tactics.hand = HAND
        self.s.tactics.xs = XS
        self.s.pick = pick
        return self.s.click_discard(XS, pick)

    # 刚跳过提示的残余光效可能盖住目标牌。检查重读时是否沿用旧巡中已经失败的位置。
    def post_skip_glare(self, next_frame, *, budget=2, declined=True):
        self.s.tactics.declined = declined
        self.s.timer.phase = "discard"
        self.s.timer.deadline = self.s.zero + budget
        self.s.urgent = self.w.urgent = True
        x = XS[-1]
        glare = board(HAND, x)
        glare[458:504, x-18:x+19] = 65
        frames = iter((glare, next_frame))

        def click(px, py, *, discard, verify):
            self.assertEqual((px, py, discard), (x, 502, True))
            ok = verify(next(frames))
            if ok:
                self.pressed.append(px)
            return ok

        self.w.click.side_effect = click
        with patch("main.now", return_value=self.s.zero):
            return self.attempt(x)

    def test_post_skip_glare_rechecks_same_slot_before_one_press(self):
        self.assertTrue(self.post_skip_glare(board(HAND, XS[-1])))
        self.assertEqual(self.w.click.call_count, 2)
        self.assertEqual(self.pressed, [XS[-1]])
        self.assertEqual(self.s.discard_sends, 1)
        self.assertEqual(self.s.sent_discard.hand, HAND)

    def test_post_skip_recheck_requires_strictly_identical_hand(self):
        different = board(("6p",) + HAND[1:], XS[-1])
        self.assertFalse(self.post_skip_glare(different))
        self.assertEqual(self.w.click.call_count, 2)
        self.assertFalse(self.pressed)

    def test_post_skip_recheck_rejects_one_unknown_neighbor(self):
        partial = board(HAND, XS[-1])
        partial[472:527, XS[2]-18:XS[2]+19] = 65
        self.assertFalse(self.post_skip_glare(partial))
        self.assertEqual(self.w.click.call_count, 2)
        self.assertFalse(self.pressed)

    def test_post_skip_dark_recheck_does_not_lock_out_clear_frame(self):
        dark = board(HAND, XS[-1])
        dark[263:273, 439:478] = 0
        self.assertFalse(self.post_skip_glare(dark))
        self.assertEqual(self.w.click.call_count, 2)
        self.assertFalse(self.pressed)
        self.assertEqual(self.s.recovery.rejections, 2)
        self.failed_x = None
        self.w.click.side_effect = self.click
        with patch("main.now", return_value=self.s.zero+.4):
            self.assertTrue(self.attempt(XS[-1]))
        self.assertEqual(self.pressed, [XS[-1]])

    def test_no_extra_glare_check_without_decline(self):
        self.assertFalse(self.post_skip_glare(board(HAND, XS[-1]), declined=False))
        self.assertEqual(self.w.click.call_count, 1)
        self.assertFalse(self.pressed)

    def test_no_extra_glare_check_at_deadline(self):
        self.assertFalse(self.post_skip_glare(board(HAND, XS[-1]), budget=.3))
        self.assertEqual(self.w.click.call_count, 1)
        self.assertFalse(self.pressed)

    def test_same_tile_moves_slot_before_mouse_down(self):
        self.w.click.side_effect = self.click
        self.failed_x = XS[5]
        self.assertFalse(self.attempt(XS[5]))
        self.assertTrue(self.attempt(XS[0]))
        self.assertEqual(self.pressed, [XS[6]])
        self.assertEqual(self.s.sent_discard.pick, XS[6])
        self.assertEqual(self.s.sent_discard.tile, "7m")
        self.assertFalse(self.attempt(XS[4]))
        self.assertEqual(self.pressed, [XS[6]])
        self.s.finish_turn(verified=True)
        self.assertEqual(self.s.tactics.river, ["7m"])
        self.assertFalse(self.s.recovery.excluded)
        paths = list(self.s.folder.glob("*_reject_*.png"))
        self.assertEqual(len(paths), 1)
        self.assertEqual(cv2.imread(str(paths[0])).shape, (108, 57, 3))
        text = (self.s.folder/"events.csv").read_text("utf-8-sig")
        for event in ("discard_probe", "target_unread", "lifts", "reads", "discard_alternate"):
            self.assertIn(event, text)

    def test_other_legal_tile_when_no_identical_copy(self):
        self.w.click.side_effect = self.click
        self.failed_x = XS[2]
        self.s.urgent = True
        self.s.tactics.blocked = (tiles._IDS["1m"], tiles._IDS["9s"])
        self.assertFalse(self.attempt(XS[2]))
        self.assertTrue(self.attempt(XS[2]))
        self.assertEqual(len(self.pressed), 1)
        self.assertNotIn(self.s.sent_discard.tile, ("3m", "1m", "9s", "?"))

    def test_regular_retry_then_change_to_other_type(self):
        self.failed_x = XS[2]
        self.w.click.side_effect = self.click
        self.assertFalse(self.attempt(XS[2]))
        self.assertFalse(self.attempt(XS[2]))
        self.assertTrue(self.attempt(XS[2]))
        self.assertNotIn(self.failed_x, self.pressed)
        self.assertEqual(len(self.pressed), 1)

    def test_original_strategy_respects_exclusion(self):
        task = Future()
        task.set_result(Choices((2,), hand=HAND))
        plan = Discard(XS, HAND, XS[2])
        self.s.recovery.failed(plan, 1, True)
        new = self.s.recovery.alternate(plan, None, (XS, task))
        self.assertIn(new, XS)
        self.assertNotEqual(new, XS[2])

    def test_dark_frames_cannot_extend_deadline(self):
        self.s.recovery.failed(Discard(XS, HAND, XS[2]), self.s.zero, True)
        self.s.finish_turn(board(()), verified=False)
        self.assertTrue(self.s.action_overdue(board(()), self.s.zero+1.2))
        self.w.click.assert_not_called()

    def test_unverified_title_and_wrong_hover_cannot_authorize_click(self):
        wrong = board(HAND, XS[3])
        clear = board(HAND)
        clear[66:141, :234] = 0
        self.assertIsNotNone(web_window.discard_gate(self.s, clear, (219, 502), False))
        self.assertFalse(Discard(XS, HAND, XS[2]).matches(wrong))

    def test_changed_hand_and_riichi_do_not_allow_arbitrary_alternatives(self):
        p = Discard(XS, HAND, XS[5], True)
        r = DiscardRecovery()
        r.failed(p, 0, True)
        self.assertEqual(r.alternate(p, self.s.tactics, None, [XS[5], XS[6]]), XS[6])
        self.assertIsNone(r.alternate(p, self.s.tactics, None, [XS[5]]))
        self.assertIsNone(r.alternate(Discard(XS, HAND[:-1]+("1p",), XS[5]), self.s.tactics, None))
        self.assertFalse(p.matches(board(HAND)))

    def test_preserves_red_and_normal_five(self):
        hand = HAND[:4]+("5m", "0m")+HAND[6:]
        self.s.tactics.hand = hand
        p = Discard(XS, hand, XS[4])
        self.s.recovery.failed(p, 0, True)
        with patch("play_policy.TurnPolicy.decide", side_effect=AssertionError("重开策略搜索")):
            alternate = self.s.recovery.alternate(p, self.s.tactics, None)
        self.assertIn(alternate, XS)
        self.assertNotIn(alternate, (XS[4], XS[5]))  # 普通五失败，不能把赤五当作同牌
        self.assertEqual(self.s.recovery.excluded, {4})

    def test_no_switch_on_conflicting_read_or_lamp_loss(self):
        p = Discard(XS, HAND, XS[2])
        different = HAND[:2]+("4p",)+HAND[3:]
        for frame in (board(different, XS[2]), board(HAND[:13])):
            info = {}
            self.assertIsNotNone(p.mismatch(frame, info))
            self.assertFalse(info.get("target_unread"))
        frame = board(HAND[:13])
        self.assertEqual(web_window.discard_gate(self.s, frame, (219, 502), False),
                         "移动后自家回合灯未亮")

    def test_resume_in_reserve_shortens_budget(self):
        with patch("countdown.read", return_value=Reading(1, None)), patch("countdown._gold_digits", return_value=1):
            self.s.read_clock(board(), self.s.zero, "discard")
        self.assertAlmostEqual(self.s.recovery.deadline, self.s.zero+.5)
        self.s.read_clock(None, self.s.zero+.1, None)
        self.assertTrue(self.s.action_overdue(board(), self.s.zero+.6))
        self.w.click.assert_not_called()

    def test_budget_and_attempt_caps(self):
        p = Discard(XS, HAND, XS[0])
        r = self.s.recovery
        r.failed(p, 10, False)
        r.failed(p, 10.3, False)
        self.assertEqual(r.deadline, 11.8)
        self.assertTrue(r.check(11.79))
        self.assertFalse(r.check(11.8))
        r.failed(Discard(XS, HAND, XS[1]), 10.4, True)
        r.failed(Discard(XS, HAND, XS[2]), 10.5, True)
        self.assertTrue(r.exhausted)
        self.assertFalse(r.check(10.6))
        self.assertFalse(r.observe(11, XS, HAND))
        self.assertFalse(r.observe(11.4, XS, HAND))

    def test_unknown_only_can_try_neighboring_heights(self):
        frame = board(HAND, XS[2])
        plan = Discard(XS, HAND, XS[2])
        unknown = HAND[:2]+("?",)+HAND[3:]
        with patch("turn_guard.reader") as reader:
            reader.return_value.read.side_effect = [unknown, HAND]
            self.assertTrue(plan.matches(frame))
        with patch("turn_guard.reader") as reader:
            reader.return_value.read.side_effect = [HAND[:2]+("8p",)+HAND[3:], HAND]
            self.assertFalse(plan.matches(frame))
            reader.return_value.read.assert_called_once()

    def test_badge_covered_tile_on_bright_table(self):
        x = XS[2]
        for level in (12, 104, 105, 128, 159, 210, 250):
            a = board(HAND, x)
            a[436:450, x-22:x+23] = (27, 48, 82)
            a[514:537, x-21:x+22] = level
            self.assertEqual(hover_lifts(a, x)[0], 23)
            self.assertTrue(Discard(XS, HAND, x).matches(a))

    def test_write_error_does_not_disable_recheck(self):
        self.w.click.side_effect = self.click
        self.failed_x = XS[2]
        with patch("main.save", side_effect=OSError):
            self.assertFalse(self.attempt(XS[2]))
        self.assertFalse(self.pressed)
        self.assertIn("save_error", (self.s.folder/"events.csv").read_text("utf-8-sig"))

    def test_chrome_keeps_debug_images_opt_in_and_uses_same_search_deadline(self):
        self.w.electron = False
        self.w.click.side_effect = self.click
        self.failed_x = XS[2]
        self.s.urgent = True
        deadline = self.s.tactics.search_deadline = self.s.zero + .1
        self.assertFalse(self.attempt(self.failed_x))
        self.assertEqual(self.s.tactics.search_deadline, deadline)
        self.assertTrue(self.attempt(self.failed_x))
        self.assertEqual(self.s.tactics.search_deadline, deadline)
        self.assertNotEqual(self.pressed, [self.failed_x])
        self.assertFalse(list(self.s.folder.glob("*reject*.png")))
