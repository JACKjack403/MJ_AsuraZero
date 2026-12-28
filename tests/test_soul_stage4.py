"""魂天第四阶段，固定牌池和流局点数回归。"""

from collections import Counter
from dataclasses import replace
from itertools import combinations
from random import Random
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch

import soul_opponents
import soul_sim
import strategy as ai
import tiles
from decision_core import Engine, Request, Table, engine_for
from soul_endgame import (
    draw_values,
    placement,
    rank,
    ready_chance,
    settlement,
    wall_left,
)
from table_state import Position, Rival

HAND = ("1m", "3m", "1p", "2p", "3p", "4p", "5p", "6p", "4s", "5s", "6s", "1z", "1z", "5m")
CHI = ("4m", "5m", "1p", "2p", "3p", "4s", "5s", "6s", "7s", "8s", "1z", "1z", "9p")
KAN = ("1m", "1m", "1m", "1m", "2p", "3p", "4p", "3s", "4s", "5s", "9s", "9s", "6p", "7p")


def table(wall, hand=HAND, retired=()):
    pool = list(ai.NAMES) * 4
    for x in (*hand, "1z"):
        pool.remove(x)
    pool = [x for x in pool if x not in ("1m", "3m", "5m", "1z")]
    Random(17).shuffle(pool)
    a, b, c, d = [tuple(pool[i : 68 - wall : 4]) for i in range(4)]
    rivals = (Rival("left", a + ("1z",), True), Rival("top", b), Rival("right", c))
    p = Position(rivals, own=d, count=len(retired), retired=retired, dealer="left")
    return Table(ai.SOUL, hand, position=p, riichi_offer=True)


def resolve(t, kind="discard", **kwargs):
    result = engine_for(t.level).resolve(Request(t, kind, **kwargs))
    if result.fallback:
        raise AssertionError(result.fallback)
    return result.action


class Draw(TestCase):
    def test_payments_are_zero_sum_and_only_active_players_pay(self):
        self.assertEqual(settlement(range(4), [0, 1]), (1500, 1500, -1500, -1500))
        self.assertEqual(settlement([0, 1, 3], [1, 2]), (-1000, 2000, 0, -1000))
        self.assertEqual(settlement([0, 3], [0]), (1000, 0, 0, -1000))
        for size in (2, 3, 4):
            for active in combinations(range(4), size):
                for n in range(size + 1):
                    for ready in combinations(active, n):
                        delta = settlement(active, ready)
                        self.assertEqual(sum(delta), 0)
                        self.assertEqual(
                            sum(max(0, x) for x in delta), 1000 * (size - 1) if 0 < n < size else 0
                        )
                        self.assertTrue(all(delta[i] == 0 for i in set(range(4)) - set(active)))

    def test_uncertain_retirement_averages_possible_seats(self):
        p = table(2).position
        rivals = [
            replace(soul_opponents.read(r, p), ready=float(i == 0)) for i, r in enumerate(p.active)
        ]
        points, places = draw_values(rivals, 1, ())
        self.assertAlmostEqual(points[0], -1000 / 3)
        self.assertAlmostEqual(points[1], 2000 / 3)
        self.assertEqual(places, (0, 0))

    def test_furiten_and_empty_wait_are_tenpai_but_no_fifth_copy(self):
        d = ai.Decision(0, 0, (3,), 0, True, 0)
        empty = (0,) * 34
        base = tiles._parse(("4m",))[1]
        self.assertEqual(ready_chance(d, 0, empty, base, empty), 1)
        self.assertEqual(ready_chance(d, 0, empty, base, tiles._parse(("4m",) * 3)[1]), 0)
        self.assertEqual(ready_chance(replace(d, shanten=1), 0, empty, base, empty), 0)

    def test_rank_uses_retired_scores_too(self):
        scores = (23500, 40000, 12500, 24000)
        self.assertEqual(rank(scores), 2)
        self.assertLess(placement(scores, settlement((0, 3), (0,))), 0)
        self.assertEqual(rank((25000,) * 4), 2.5)
        self.assertIsNone(rank(()))
        t = table(2, retired=("top", "right"))
        choice = resolve(replace(t, position=replace(t.position, scores=scores))).decision
        context = dict(choice.plan.context)
        self.assertEqual(context["rank"], 2)
        self.assertNotEqual(context["rank_bonus"], 0)

    def test_same_threat_fold_early_preserve_tenpai_late(self):
        self.assertTrue(resolve(table(64)).decision.fold)
        t = table(0)
        self.assertTrue(Engine().resolve(Request(t, "discard")).action.decision.fold)
        d = resolve(t).decision
        self.assertFalse(d.fold)
        self.assertEqual(d.shanten, 0)
        self.assertEqual(d.plan.chosen.gain, 0)
        self.assertEqual(d.plan.chosen.tsumo_loss, 0)
        self.assertGreater(dict(d.plan.context)["draw_ev"], 0)
        self.assertFalse(d.plan.declare)

    def test_heads_up_uses_wall_and_only_one_payer(self):
        t = table(10, retired=("top", "right"))
        self.assertEqual(wall_left(t.position), 10)
        self.assertEqual(wall_left(t.position, melds=(("pon", ("2z",) * 3),)), 11)
        d = resolve(t).decision
        self.assertEqual(dict(d.plan.context)["own_draws"], 5)
        self.assertEqual([r.seat for r in d.plan.rivals], ["left"])
        self.assertEqual(dict(resolve(table(10)).decision.plan.context)["own_draws"], 2)
        self.assertFalse(resolve(table(2, retired=("top", "right"))).decision.fold)

    def test_expired_recheck_still_values_tenpai_without_simulation(self):
        request = Request(table(0), "discard", deep=True)
        with patch("soul_sim.paths", side_effect=AssertionError) as paths:
            result = engine_for(ai.SOUL).resolve(request, deadline=0)
        paths.assert_not_called()
        self.assertEqual(result.budget_ms, 0)
        self.assertIsNone(result.fallback)
        self.assertEqual(result.action.decision.shanten, 0)
        self.assertGreater(dict(result.action.decision.plan.context)["draw_ev"], 0)

    def test_large_deal_in_loss_can_still_outweigh_draw_payment(self):
        t = table(0, retired=("top", "right"))
        p = replace(t.position, scores=(19000, 19000, 21000, 41000), dora=(0, 0, 0, 0))
        d = resolve(replace(t, position=p)).decision
        self.assertTrue(d.fold)
        self.assertLess(dict(d.plan.context)["draw_ev"], 0)

    def test_count_only_duel_keeps_all_candidate_seats(self):
        t = table(8)
        p = replace(t.position, count=2)
        d = resolve(replace(t, position=p)).decision
        self.assertEqual(len(d.plan.rivals), 3)
        self.assertEqual(dict(d.plan.context)["opponents"], 1)
        self.assertEqual(dict(d.plan.context)["own_draws"], 4)


class Sampling(TestCase):
    # 模拟分配后逐种核对总数，换出的牌也要有去向，不能重新出现在可摸库存中。
    def test_sampling_conserves_tiles_and_sent_group(self):
        p = Position(
            (Rival("left", groups=(("5z",) * 3,)), Rival("top"), Rival("right")),
            retired=("top",),
            count=1,
        )
        left = ai._stock(tiles._parse(HAND)[1], (), (), p)
        stock = tiles._remove(left, 10, 10, 11)
        w = soul_sim.sample(p, left, stock, 69, Random(92))
        self.assertEqual(tuple(map(len, w.hands)), (10, 13, 13))
        self.assertEqual(w.active, (0, 2))
        total = Counter(x for row in (*w.hands, w.wall) for x in row)
        self.assertTrue(all(total[i] <= n for i, n in enumerate(left)))
        self.assertTrue(any(h.count(10) >= 2 and 11 in h for h in w.hands))
        self.assertEqual(w, soul_sim.sample(p, left, stock, 69, Random(92)))
        self.assertIsNone(soul_sim.sample(p, (0,) * 34, (0,) * 34, 8, Random(0)))

    def test_short_simulation_stops_when_third_player_wins(self):
        waiting = tuple(
            tiles._parse(
                ("1m", "2m", "3m", "4m", "5m", "6m", "1s", "2s", "3s", "1p", "2p", "3p", "1z")
            )[0]
        )
        world = soul_sim.World((waiting, (), ()), (27, 8, 9), (0,))
        path = soul_sim.simulate(world, perf_counter() + 1)
        self.assertEqual(path.retired, (0,))
        self.assertFalse(path.draws or path.discards)
        with self.assertRaises(TimeoutError):
            soul_sim.simulate(world, 0)

    def test_deep_only_and_no_extra_clock(self):
        t = table(10)
        self.assertEqual(dict(resolve(t, deep=False).decision.plan.context)["paths"], 0)
        d = resolve(t, deep=True).decision
        self.assertIn(dict(d.plan.context)["paths"], range(1, soul_sim.SAMPLES + 1))
        with patch("soul_sim.sample", side_effect=RuntimeError):
            result = engine_for(ai.SOUL).resolve(Request(t, "discard", deep=True))
        self.assertEqual((result.version, result.fallback), ("v1", "RuntimeError"))
        for level in (ai.STANDARD, ai.EXPERT):
            self.assertEqual(engine_for(level).algorithm.version, "v1")


class Openings(TestCase):
    def test_exchange_protects_red_and_official_threshold(self):
        hand = ("2m", "3m", "4m", "4p", "0p", "6p", "6s", "7s", "8s", "5z", "5z", "3z", "4z", "9p")
        t = Table(ai.SOUL, hand)
        for rec in ((), (0, 1, 2)):
            self.assertEqual(resolve(t, "exchange", recommended=rec).picks, (11, 12, 13))
        self.assertEqual(resolve(t, "exchange", recommended=(10, 11, 13)).picks, (10, 11, 13))

    def test_formal_tenpai_call_only_near_draw(self):
        for wall, expected in ((60, "pass"), (2, "chi")):
            t = table(wall, CHI)
            p = t.position
            left = Rival("left", p.rivals[0].river + ("6m",))
            p = replace(p, rivals=(left, *p.rivals[1:]), last=("left", "6m", 1.0))
            action = resolve(replace(t, position=p), "response", options=("chi", "skip"))
            self.assertEqual(action.kind, expected)
            if action.call:
                self.assertEqual(action.call.forbidden, (5, 2))

    def test_avoid_late_kan(self):
        for wall, expected in ((50, "ankan"), (3, "pass")):
            t = table(wall, KAN)
            p = t.position
            t = replace(
                t, position=replace(p, rivals=(replace(p.rivals[0], sideways=False), *p.rivals[1:]))
            )
            self.assertEqual(resolve(t, "own_kan").kind, expected)

    def test_value_pon_requires_confirmed_tile(self):
        hand = ("1m", "2m", "3m", "4p", "5p", "6p", "6s", "7s", "8s", "1s", "5z", "5z", "9m")
        p = Position((Rival("left", ("5z",)), Rival("top"), Rival("right")), count=0)
        t = Table(ai.SOUL, hand, position=p)
        self.assertEqual(resolve(t, "response", options=("pon", "skip")).kind, "wait")
        confirmed = replace(t, position=replace(p, last=("left", "5z", 1.0)))
        pon = resolve(confirmed, "response", options=("pon", "skip"))
        self.assertEqual(pon.kind, "pon")
        self.assertEqual(pon.call.forbidden, (31,))
