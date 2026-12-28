"""鸣牌后的计时边界。真实时序回归另见 tools/replay_meld_turn.py。"""

from unittest import TestCase
from unittest.mock import patch

from calls_ai import Call, CallPlan
from turn_guard import Discard, reread_blocked
import strategy
from countdown import Countdown, Reading
from handlayout import DRAWS
from short_turn import ShortTurn
from tests import test_short_turn
from tests.test_call_plan import PLAN, PON_2P, REST
from tests.test_electron_continuity import lit
from tests.test_turn_safety import XS, board
import tiles


def replacement():
    """第十一张为独立的岭上牌。"""
    a = lit(board(REST))
    start, end = XS[10]-23, DRAWS[1]-23
    tile = a[460:551, start:start+46].copy()
    a[460:551, start:start+46] = (60, 100, 30)
    a[460:551, end:end+46] = tile
    return a


class MeldTiming(TestCase):
    session = test_short_turn.ShortTurns.session
    step = test_short_turn.ShortTurns.step

    def offered(self, call=PON_2P):
        s = self.session()
        s.tactics.pending_call = call
        s.tactics.call_sent_at = s.zero
        return s

    def test_long_animation_does_not_spend_the_turn_or_defer_the_plan(self):
        chi = Call("chi", ("2p", "3p", "4p"), REST, (10,), PLAN)
        for call in (PON_2P, chi):
            for reading in (Reading(5, 20), None):
                with self.subTest(kind=call.kind, reading=reading):
                    s = self.offered(call)
                    s.w.random_mouse = True
                    for dt in (.05, .75, 1.7, 2.6):
                        self.step(s, lit(board(())), dt, clock=Reading(1, 20))
                        self.assertIsNone(s.short_turn.cutoff)
                        self.assertIsNone(s.turn)
                    with (patch("decision_wait.evaluate", side_effect=AssertionError("重复决策")),
                          patch("main.think_delay", side_effect=AssertionError("额外等待"))):
                        self.step(s, lit(board(REST)), 3.2, clock=reading)
                    self.assertEqual(s.first, s.zero+3.2)
                    self.assertFalse(s.urgent or s.short_turn.reported)
                    self.assertEqual(s.sent_discard.tile, "6s")
                    self.assertEqual(len(self.pressed), 1)

    def test_chi_dark_forbidden_fives_are_read_but_never_discarded(self):
        rest = tuple("0m 5m 7m 9m 2p 2p 3p 4p 8s 8s 8s".split())
        call = Call("chi", ("3m", "4m", "2m"), rest, (1, 4), CallPlan("2p", 0, (7,), 4))
        a = lit(board(rest))
        a[469:540, XS[0]-22:XS[1]+23] = a[469:540, XS[0]-22:XS[1]+23] * .60
        for level in strategy.SOUL_LEVELS:
            s = self.session(level)
            s.tactics.pending_call = call
            s.tactics.call_sent_at = s.zero
            self.step(s, a, 1.2, clock=Reading(4, 20))
            self.assertEqual(s.sent_discard.hand, rest)
            self.assertEqual(s.sent_discard.tile, "2p")
            self.assertTrue(s.sent_discard.matches(a, strict=True))
            for x in s.sent_discard.xs[:2]:
                plan = Discard(s.sent_discard.xs, rest, x, forbidden=call.forbidden)
                self.assertFalse(plan.matches(a))

    def test_dark_retry_rejects_non_forbidden_or_missing_ink(self):
        a = lit(board(REST))
        a[469:540, XS[0]-22:XS[0]+23] = a[469:540, XS[0]-22:XS[0]+23] * .60
        self.assertEqual(reread_blocked(a, XS[:1], ("?",), (4,)), ("?",))
        a[469:540, XS[0]-22:XS[0]+23] = 0
        self.assertEqual(reread_blocked(a, XS[:1], ("?",), (1, 4)), ("?",))

    def test_low_clock_forces_same_frame_rescue_without_breaking_tenpai(self):
        s = self.offered()
        with patch("decision_wait.evaluate", side_effect=AssertionError("剩一秒不等后台")):
            self.step(s, lit(board(REST)), 2, clock=Reading(1, 20))
        self.assertTrue(s.urgent and s.short_turn.reported)
        self.assertEqual(s.sent_discard.tile, "6s")

    def test_visible_clock_budget_does_not_reopen_or_expire_at_1150_ms(self):
        clock, local = Countdown(), ShortTurn(after_meld=True)
        clock.phase, clock.deadline = "discard", 6
        local.observe(1, 20, clock, grab=.02)
        self.assertEqual(local.seconds(21.3), .42)
        self.assertEqual(local.seconds(22.4), .18)
        local.observe(4.2, 23.2, clock, grab=.04)
        self.assertEqual(local.seconds(23.57), 0)
        local.observe(4.6, 23.6, Countdown())
        self.assertEqual(local.seconds(23.6), 0)

    # 杠的按钮回执早于实际补张。把两者分开才能检查出牌时限是否提前启动。
    def test_kan_must_verify_new_draw_before_restarting_clock(self):
        for kind in ("kan", "ankan", "kakan"):
            with self.subTest(kind=kind):
                s = self.session()
                t = s.tactics
                s.timer.phase, s.timer.deadline = "discard", s.zero+.1
                s.short_turn.observe(s.zero, s.zero, s.timer)
                call = Call(kind, ("2p",) * (1 if kind == "kakan" else 4), REST[:-1])
                if kind == "kan":
                    t.pending_call = call
                    t.call_sent_at = s.zero
                else:
                    s.kan_size = 14 if kind == "ankan" else 11
                    s.special_started = s.turn = s.zero
                    t.kan = call
                    if kind == "kakan":
                        t.melds = [("pon", ("2p",)*3)]
                        t.pons = {tiles._IDS["2p"]}
                        t.shown = ["2p"]*3
                self.step(s, board(()), .2)
                self.step(s, board(()), .5)
                s.drop_actions()
                self.assertTrue(s.meld_pending)
                a = replacement()
                with patch("play_read.hand", return_value=REST[:-1]+("2p",)):
                    self.step(s, a, 1.0, clock=Reading(1, 20))
                self.assertTrue(s.meld_pending)
                self.assertFalse(self.pressed)
                self.step(s, a, 2.8, clock=Reading(4, 20))
                self.assertEqual(t.melds, [(kind, ("2p",)*4)])
                self.assertIsNone(t.call_plan)
                self.assertFalse(s.meld_pending)
                self.assertFalse(s.urgent or s.short_turn.reported)
                self.assertEqual(s.timer.last, Reading(4, 20))
                self.assertEqual(s.first, s.zero+2.8)
                self.assertIn(s.sent_discard.tile, ("6s", "7s"))
                self.assertEqual(len(self.pressed), 1)

    def test_lamp_rejection_keeps_the_plan(self):
        s = self.offered()
        a = lit(board(REST))
        with patch("decision_wait.evaluate", side_effect=AssertionError("不应二次搜索")):
            self.step(s, a, 2.4, next_frame=board(REST), clock=Reading(5, 20))
            self.assertFalse(self.pressed)
            first_limit = s.short_turn.limit
            s.drop_actions()
            self.assertEqual(s.tactics.call_plan, PLAN)
            self.step(s, a, 2.6, clock=Reading(4, 20))
        self.assertLessEqual(s.short_turn.limit, first_limit)
        self.assertEqual(s.sent_discard.tile, "6s")
        self.assertEqual(len(self.pressed), 1)

    def test_guard_when_a_wait_is_temporarily_hidden(self):
        s = self.offered()
        self.assertTrue(s.tactics.accept_call(REST))
        t = s.short_turn
        xs = XS[:11]
        self.assertEqual(t.protect(s, xs, REST, xs[0]), xs[8])
        s.recovery.excluded.add(8)
        self.assertEqual(t.protect(s, xs, REST, xs[0]), xs[9])
        s.tactics.hand, s.tactics.xs = REST, xs
        t.remember(s.tactics)
        obscured = REST[:9] + ("?", "?")
        self.assertIsNone(t.protect(s, xs, obscured, xs[0]))
        with patch("play_read.hand", return_value=obscured):
            self.assertIsNone(t.rescue(s, lit(board(REST)), xs, 1.))
        self.assertFalse(self.pressed)
        s.recovery.excluded.update((9, 10))
        self.assertIsNone(t.protect(s, xs, REST, xs[0]))
