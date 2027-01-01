"""修罗避四判断，包括已退场者、实际付款人、同点、听口和残局。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from mortal_soul import aggression
from soul_exit import ExitPolicy, last_share
from table_state import Position, Rival

DUEL = Position(
    (Rival("left"), Rival("top"), Rival("right")),
    retired=("left", "top"), count=2, dealer="self",
    scores=(32000, 27500, 19500, 21000),
)


class ExitTests(TestCase):
    def test_tie_and_missing_scores(self):
        self.assertEqual(last_share((25000,) * 4), .25)
        self.assertEqual(last_share((32000, 28000, 20000, 20000)), .5)
        p = ExitPolicy(replace(DUEL, scores=()))
        self.assertEqual(p.danger((("right", .1, 400.),)), 0)
        self.assertEqual(p.draw_edge(()), 0)
        self.assertEqual(p.reach_cost(1.), 0)

    def test_only_active_payers_can_help_overtake(self):
        last = replace(DUEL, scores=(32000, 26500, 21500, 20000))
        for tsumo in (False, True):
            self.assertEqual(ExitPolicy(last).clears(1000, tsumo=tsumo), 1)
            retired = replace(last, retired=("left", "right"))
            self.assertEqual(ExitPolicy(retired).clears(1000, tsumo=tsumo), 0)
        full = ExitPolicy(replace(last, retired=(), count=0))
        self.assertAlmostEqual(full.clears(1000), 1 / 3)
        self.assertEqual(full.clears(2000), 1)

    def test_draw_penalty_can_drop_third_to_fourth(self):
        rivals = (SimpleNamespace(seat="right", ready=1.),)
        close = ExitPolicy(DUEL)
        self.assertEqual(close.draw_edge(rivals), close.LAST_COST)
        safe = ExitPolicy(replace(DUEL, scores=(32000, 27000, 17500, 23500)))
        self.assertEqual(safe.draw_edge(rivals), 0)
        unknown = ExitPolicy(replace(DUEL, retired=()))
        seats = tuple(SimpleNamespace(seat=r.seat, ready=1.) for r in DUEL.rivals)
        self.assertAlmostEqual(unknown.draw_edge(seats), close.LAST_COST / 3)

    def test_direct_hit_on_fourth_and_reach_deposit(self):
        policy = ExitPolicy(DUEL)
        self.assertGreater(policy.danger((("right", .1, 100.),)), 0)
        self.assertEqual(policy.danger((("right", .005, 5.),)), 0)
        self.assertEqual(policy.reach_cost(1.), 0)
        close = ExitPolicy(replace(DUEL, scores=(32000, 27500, 20000, 20500)))
        self.assertGreater(close.reach_cost(.5), 0)
        self.assertEqual(close.reach_cost(0), 0)

    def test_live_waits_only_and_insufficient_win_gets_no_extra_credit(self):
        policy = ExitPolicy(replace(DUEL, scores=(32000, 26000, 23000, 19000)))
        def evaluate(ron, tsumo):
            return policy.waits((("2m", 4, 3, ron, tsumo),), 60, 4, 1.)
        self.assertEqual(evaluate(0, 0), (0., 0.))
        win, useful = evaluate(1000, 1000)
        self.assertGreater(win, 0.)
        self.assertAlmostEqual(useful, 0.)
        self.assertAlmostEqual(evaluate(3000, 3000)[1], win)
        self.assertGreater(evaluate(3000, 0)[1], 0)
        self.assertLess(evaluate(0, 3000)[1], win)

    def test_retired_riichi_does_not_reduce_speed(self):
        p = replace(DUEL, rivals=tuple(replace(r, sideways=True) for r in DUEL.rivals))
        self.assertEqual(aggression(p), .85)
        self.assertAlmostEqual(aggression(replace(p, count=0, retired=())), .55)
