"""大果模式的独立决策、同向听避一发和鸣牌中断。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import strategy as ai
from decision_core import Request, Table, engine_for
from fast_shape import fallback_index
from play_state import RoundState
from position_ai import PassHistory, snapshot
from river import Tile
from table_state import Position, Rival, SEATS
from tests.test_decision_core import HAND
from tests.test_position_ai import CHI, KAN, PON, offered
from tests.test_soul import VALUE


CHEAP = tuple("1m 3m 1p 2p 3p 4p 5p 6p 4s 5s 1z 1z 5m 4s".split())
FRESH = Position((Rival("left", ("1m",), True, declaration="1m"), Rival("top"), Rival("right")),
                 count=0, dealer="left", ippatsu=("left",))


class Daguo(TestCase):
    def discard(self, hand, pos, deep=True):
        t = Table(ai.DAGUO, tuple(hand), position=pos, riichi_offer=True)
        r = engine_for(ai.DAGUO).resolve(Request(t, "discard", deep=deep))
        self.assertIsNone(r.fallback)
        self.assertEqual(r.version, "daguo-v1")
        self.assertFalse(r.action.decision.fold)
        return r.action.decision

    def test_only_new_riichi_changes_a_close_decision(self):
        normal = replace(FRESH, ippatsu=())
        calm = replace(normal, rivals=tuple(replace(r, sideways=False) for r in normal.rivals))
        first = self.discard(CHEAP, FRESH)
        later = self.discard(CHEAP, normal)
        self.assertEqual(later, self.discard(CHEAP, calm))
        self.assertEqual((first.shanten, first.copies), (1, 16))
        self.assertEqual((later.shanten, later.copies), (1, 16))
        self.assertEqual((CHEAP[first.index], CHEAP[later.index]), ("1m", "4s"))
        self.assertEqual(first.plan.mode, "避一发")
        self.assertEqual(first.danger, 0.)

    def test_ready_ignores_multiple_declarations_and_lead(self):
        p = replace(FRESH, rivals=(Rival("left", ("1z",), True, declaration="1z"),
                                  Rival("top", ("2z",), True, declaration="2z"), Rival("right")),
                    scores=(10000, 10000, 10000, 70000), ippatsu=("left", "top"))
        calm = replace(p, rivals=tuple(replace(r, sideways=False) for r in p.rivals),
                       ippatsu=(), scores=())
        for deep in (True, False):
            d = self.discard(HAND, p, deep)
            self.assertEqual(d, self.discard(HAND, calm, deep))
            self.assertEqual((d.shanten, d.danger, d.plan.break_tenpai), (0, 0., False))
            self.assertTrue(d.plan.declare)

    def test_points_break_equal_width_tie(self):
        p = replace(FRESH, rivals=(Rival("left", ("1z",), True, declaration="1z"),
                                   Rival("top"), Rival("right")))
        d = self.discard(VALUE, p)
        self.assertEqual((VALUE[d.index], d.copies), ("5m", 6))
        self.assertEqual(d.plan.mode, "大果进攻")

    def test_mangan_pushes_including_fast_estimate(self):
        for dealer in ("left", "self"):
            p = replace(FRESH, dealer=dealer, dora=(27, 27))
            for deep in (True, False):
                d = self.discard(CHEAP, p, deep)
                self.assertEqual(d.shanten, 1)
                self.assertEqual(d, self.discard(CHEAP, replace(p, ippatsu=()), deep))
                self.assertEqual(d.plan.mode, "大果进攻")

    # 分开检查立直下的进攻偏好和鸣牌后是否合法，防止进攻权重绕过禁打条件。
    def test_calls_keep_legal_offensive_plan_under_riichi(self):
        for kind, hand, tile in (("pon", PON, "5z"), ("chi", CHI, "6m"), ("kan", KAN, "5z")):
            p = offered(tile)
            p = replace(p, rivals=(*p.rivals, Rival("top", ("7z",), True, declaration="7z")),
                        ippatsu=("top",))
            t = Table(ai.DAGUO, hand, position=p)
            r = engine_for(ai.DAGUO).resolve(Request(t, "response", options=(kind, "skip")))
            self.assertIsNone(r.fallback)
            self.assertEqual(r.action.kind, kind)
            state = RoundState(ai.DAGUO)
            state.position = p
            state.pending_call = call = r.action.call
            self.assertTrue(state.accept_call(call.rest + (("3m",) if kind == "kan" else ())))
            self.assertFalse(state.position.ippatsu)
            state.update_position(p, 1.1, locked=False)
            self.assertFalse(state.position.ippatsu)

    def test_urgent_discard_does_not_use_regular_defense(self):
        with patch.object(Position, "danger", side_effect=AssertionError):
            i = fallback_index(HAND, range(14), (), position=FRESH, level=ai.DAGUO)
        self.assertIn(HAND[i], ("1m", "5m"))


class Ippatsu(TestCase):
    def setUp(self):
        self.rows = {s: [] for s in SEATS}
        self.journal = SimpleNamespace(stable=self.rows, table=SimpleNamespace(confirmed={}))
        self.history = PassHistory(track_ippatsu=True)
        self.read()

    def read(self):
        p = snapshot(self.journal, "left", None)
        return self.history.update(self.journal, p).ippatsu

    def test_two_declarations_expire_separately_even_on_identical_tile(self):
        self.rows["left"].append(Tile("1m", .99, True))
        self.assertEqual(self.read(), ("left",))
        self.rows["top"].append(Tile("2m", .99, True))
        self.assertEqual(self.read(), ("left", "top"))
        self.rows["left"].append(Tile("1m", .99))
        self.assertEqual(self.read(), ("top",))
        self.rows["self"].append(Tile("1z", .99))
        self.assertFalse(self.read())

    def test_call_breaks_window_and_first_snapshot_never_infers_it(self):
        self.rows["left"].append(Tile("1m", .99, True))
        self.assertEqual(self.read(), ("left",))
        self.journal.table.confirmed["melds"] = {"top": {"groups": [{"tiles": ("5s",) * 3}]}}
        self.assertFalse(self.read())
        self.history = PassHistory(track_ippatsu=True)
        self.assertFalse(self.read())

    def test_uncertain_declaration_is_ignored(self):
        self.rows["left"].append(Tile("1m", .75, True))
        self.assertFalse(self.read())
