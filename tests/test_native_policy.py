"""对决策进程的规则路径做同条件对照。离线固定时间下保留动作、预案、评分的类型和顺序。"""

import ctypes
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import calls_ai
import daguo_exchange
import daguo_kan
import rust_policy as native
import rust_tiles
import soul_defense
import soul_stage4
import strategy as ai
import tiles
from decision_core import Current, Ready, Request, Table, engine_for
from table_state import Position, Rival
from tests.test_position_ai import CHI, KAN, PON, offered
from tests.test_soul_stage4 import HAND, table
from tools.verify_native_policy import compare, verify


class Compatibility(TestCase):
    def test_old_library_or_disabled_worker_does_not_select_a_tile(self):
        old = SimpleNamespace(lib=object())
        with patch.object(rust_tiles, "backend", old), \
                patch.object(rust_tiles, "decision_enabled", return_value=True):
            self.assertIsNone(native._call("rank", (1,)))
        with patch.object(rust_tiles, "decision_enabled", return_value=False), \
                patch.object(native, "_bind", side_effect=AssertionError):
            self.assertIsNone(native._call("rank", (1,)))

    def test_bad_return_is_rejected(self):
        reply = native._Output()
        with patch.object(rust_tiles, "backend", SimpleNamespace(lib=object())), \
                patch.object(native, "enabled", return_value=True), \
                patch.object(native, "_bind", return_value=lambda _: reply):
            for size in (-1, 0, 145):
                reply.n = size
                self.assertIsNone(native._call("x", (0,)))
            reply.n = 1
            reply.data[0] = float("nan")
            self.assertIsNone(native._call("x", (0,)))
            reply.data[0] = 123.
            self.assertIsNone(native._call("x", (0,), 2))
            self.assertIsNone(native.exchange(1, HAND, tiles._parse(HAND)[0], (), (), ()))
            self.assertIsNone(native._call("x", (0,) * 321))

    def test_no_permissions_or_unknown_tile_never_reaches_native_code(self):
        with patch.object(native, "rank", side_effect=AssertionError):
            self.assertIsNone(ai.decide(HAND, ai.EXPERT, allowed=()))
            self.assertIsNone(ai.decide((*HAND[:-1], "?"), ai.DAGUO))


@skipUnless(rust_tiles.backend and native._bind(rust_tiles.backend.lib, "rank"),
            "未构建原生策略库")
class NativePolicy(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(rust_tiles, "decision_enabled", lambda: True))
        self.calls = set()
        original = native._call

        def checked(name, data, size=None):
            result = original(name, data, size)
            self.assertIsNotNone(result, name)
            self.calls.add(name)
            return result

        stack.enter_context(patch.object(native, "_call", checked))

    def test_struct_boundaries_and_nonfinite_payload(self):
        self.assertEqual(ctypes.sizeof(native._Input), 2568)
        self.assertEqual(ctypes.sizeof(native._Output), 1160)
        fn = native._bind(rust_tiles.backend.lib, "rank")
        data = native._Input()
        data.n = 321
        self.assertEqual(fn(data).n, -1)
        data.n = 1
        data.data[0] = float("nan")
        self.assertEqual(fn(data).n, -1)

    def test_random_shapes_restricted_slots_and_exchange(self):
        seen = verify(45, 6)
        for name in ("positions", "rank", "second", "deeper", "sample", "exchange", "kan", "candidates"):
            self.assertGreater(seen[name], 0, name)

    def test_passing_and_ambiguous_chi_preserve_the_source_and_red_five(self):
        red = ("4m", "5m", "0m", "1z")
        p = offered("3m")
        self.assertTrue(calls_ai.matches_offer(red, ("chi",), p))
        self.assertEqual(list(calls_ai.offers(red, ("chi",), p)), [])
        for h in (CHI, red, ("4m", "0m", "6m", "2z"), ("4m", "5m", "1m", "2m")):
            for seat in ("left", "top"):
                for name in ("3m", "6m", "1z", "9m"):
                    p = offered(name, seat)
                    compare(calls_ai.matches_offer, h, ("chi",), p)
                    compare(lambda: tuple(calls_ai.offers(h, ("chi",), p)))
        self.assertIn("offers", self.calls)

    def test_riichi_points_threat_and_existing_plan(self):
        ready = Ready(3, (23, 26), 3, .73, None)
        for level in ai.LEVELS[1:]:
            for points in (999, 1000, 33000):
                p = Position((Rival("left", ("1z",), True),), scores=(20000,)*3 + (points,))
                for planned in (None, True, False):
                    compare(Current().declare, Table(level, HAND, position=p),
                            replace(ready, planned=planned))
        self.assertIn("declare", self.calls)

    def test_income_preserves_python_power_and_kan_bonus(self):
        waits = (("3p", 3, 0, 7435, 15436, 12, 39, 11, 11),
                 ("8m", 4, 0, 3393, 15008, 11, 47, 1, 25),
                 ("4s", 0, 1, 7908, 11828, 6, 46, 9, 24),
                 ("3z", 1, 3, 9147, 4889, 6, 32, 10, 58))
        for extra in (0, 1, 2, 3):
            compare(soul_defense.wait_income, waits, 28, 3, 2, (3, 12, 23, 24),
                    .5498874381204252, extra)
        stock = (3,) * 34
        base = tiles._parse(HAND[:-1])[1]
        for flag in (True, False):
            compare(lambda: tuple(daguo_kan._bonus_waits(waits, base, (), stock,
                                                          replacement=flag)))
        self.assertTrue({"income", "wait_mass", "kan_bonus"} <= self.calls)

    def test_discard_and_call_plan_match_exactly(self):
        from importlib import import_module

        def resolve(req):
            result = engine_for(req.table.level).resolve(req)
            self.assertIsNone(result.fallback)
            return json.dumps(asdict(result.action), sort_keys=True, default=sorted)

        with ExitStack() as stack:
            for name in ("decision_core", "strategy", "soul", "soul_calls", "soul_endgame",
                         "soul_sim", "soul_stage4", "daguo_exchange", "daguo_kan", "daguo_search"):
                stack.enter_context(patch.object(import_module(name), "perf_counter", lambda: 1.))
            for level in ai.LEVELS[1:]:
                for wall in (0, 10, 64):
                    t = replace(table(wall), level=level)
                    compare(resolve, Request(t, "discard", deep=True))
                for hand, code, kind in ((CHI, "3m", "chi"), (PON, "5z", "pon"), (KAN, "5z", "kan")):
                    t = Table(level, hand, position=offered(code))
                    compare(resolve, Request(t, "response", options=(kind, "skip")))
        self.assertTrue({"open_kan", "can_call", "battle", "call_cost", "call_best",
                         "retreats", "choose"} <= self.calls)

    def test_stable_order_and_retreat_only_after_full_layer(self):
        ctx = SimpleNamespace(depth=0, pressure=.8, threat=.3, stressed=True, locked=False,
                              positions={0: 0}, scores={0: 1}, stock=(3,)*34,
                              counts=tiles._parse(HAND)[1],
                              cuts={0: SimpleNamespace(loss=10.)})
        d = ai.Decision(0, 0, (), 0, False, 0.)
        c = soul_defense.Choice(HAND[0], "默听", .1, 150., 0., 0., 0., 0., 7.)
        rows = [(d, c), (replace(d, index=1), c)]
        self.assertEqual(native.choose(ctx, rows, False), (rows, "听牌保底"))
        self.assertEqual(native.retreats(ctx, rows, False), (c, []))
        best, retreats = native.retreats(ctx, rows, True)
        self.assertIs(best, c)
        self.assertEqual(len(retreats), 1)
        self.assertTrue(retreats[0].fold)
        ctx.locked = True
        self.assertEqual(native.retreats(ctx, rows, True), (c, []))
        ctx.locked = False
        ctx.cuts[0].loss = 10.001
        self.assertEqual(native.retreats(ctx, rows, True), (c, []))

    def test_allowed_order_and_red_preference(self):
        hand = ("0s", "5s", "1m", "5s", "4p")
        ids, counts = tiles._parse(hand)
        positions, scores = native.positions(hand, ids, counts, (4, 0, 3, 1, 4))
        self.assertEqual(tuple(positions.items()), ((12, 4), (22, 3)))
        self.assertEqual(tuple(positions), tuple(scores))
        self.assertEqual(native.positions(hand, ids, counts, (0,))[0], {22: 0})
        self.assertEqual(native.positions(hand, ids, counts, (-1, 5)), ({}, {}))

    def test_kan_and_late_exchange(self):
        h = tuple("1m 2m 3m 4p 5p 6p 6s 7s 8s 1s 5z".split())
        compare(calls_ai.own_kan, h, (), ("5z",)*3, (31,), Position(), True)
        self.assertIn("kan", self.calls)
        with patch.object(daguo_exchange, "perf_counter", return_value=2.):
            self.assertEqual(daguo_exchange.exchange(Table(ai.DAGUO, HAND), (4, 3, 1), 1.),
                             (1, 3, 4))
        with patch.object(soul_stage4, "perf_counter", side_effect=(1., 3.)):
            with self.assertRaises(TimeoutError):
                soul_stage4.exchange(Table(ai.SOUL, HAND), (3, 4, 5), 2.)
