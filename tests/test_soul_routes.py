"""魂天进听、改良和吃碰收益。只使用固定手牌和公开信息。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch
import json

import calls_ai
from decision_core import Request, Table, engine_for
from decision_log import DecisionLog
from fast_shape import tenpai_indices
import soul
from soul_score import Table as ScoreTable
import strategy as ai
from table_state import Position, Rival
from tests import test_short_turn
from tests.test_turn_safety import XS
import tiles


CALM = Position((Rival("left"), Rival("top"), Rival("right")), count=0, dealer="left")
UPGRADE = tuple("2m 3m 4m 5m 6m 7m 3p 4p 5p 4s 5s 6s 1z 9p".split())
REBUILD = tuple("3m 4m 5m 6m 8m 4p 4p 5p 5p 6p 6p 9p 9p 1s".split())
CLOSED = tuple("1m 2m 3m 4p 5p 6p 6s 7s 5z 5z 3m 3m 9m".split())
OPEN = tuple("2m 3m 4m 3s 4s 5s 5s 7s 8s 8s".split())
MELDS = (("pon", ("5z",) * 3),)


def request(hand, tile, kind, melds=(), **kwargs):
    rivals = (Rival("left", (tile,)), *CALM.rivals[1:])
    p = replace(CALM, rivals=rivals, last=("left", tile, 1.))
    t = Table(ai.SOUL, hand, shown=tuple(x for _, group in melds for x in group),
              melds=melds, opened=bool(melds), position=replace(p, **kwargs))
    return Request(t, "response", options=(kind, "skip"))


class Routes(TestCase):
    session = test_short_turn.ShortTurns.session

    def resolve(self, req):
        result = engine_for(ai.SOUL).resolve(req)
        self.assertIsNone(result.fallback)
        return result.action

    def test_exact_entry_counts_survive_improvement_layer(self):
        base = tiles._parse("1m 2m 3m 4m 5m 7m 7m 1p 2p 3p 6s 7s 9s".split())[1]
        past = frozenset((tiles._IDS["8s"], tiles._IDS["9s"]))
        stock = ai._available(base, ("8s", "9s"), ())
        root = soul.State(base, stock, stock, past, frozenset(), 1)
        search = soul.Search(ScoreTable.read(CALM, ()), 4, perf_counter() + 2, True)
        direct = search.project(root, 1, False)
        improved = search.project(root, 32, True)
        self.assertEqual(direct.entry, improved.entry)
        e = direct.entry
        self.assertEqual((e.total, e.wide, e.yaku, e.furiten), (14, 14, 7, 7))
        self.assertEqual((e.dead, e.thin), (0, 0))
        self.assertGreater(e.tsumo, 0)
        self.assertGreater(e.ron, 0)
        self.assertTrue(improved.upgrades)
        self.assertLessEqual(improved.tsumo5, 1.)

    def test_first_riichi_offer_accounts_for_improvements(self):
        t = Table(ai.SOUL, UPGRADE, position=CALM, riichi_offer=True)
        quick = self.resolve(Request(t, "discard")).decision
        full = self.resolve(Request(t, "discard", deep=True)).decision
        self.assertTrue(quick.plan.declare)
        self.assertFalse(full.plan.declare)
        self.assertGreater(full.forecast.upgrade_gain, 0)
        self.assertTrue(full.forecast.upgrades)
        self.assertTrue(any(x.action == "立直" for x in full.plan.alternatives))
        with patch.object(soul.Search, "silent", side_effect=TimeoutError):
            d = self.resolve(Request(t, "discard", deep=True)).decision
        self.assertTrue(d.plan.waits_scored and d.plan.declare)
        self.assertFalse(d.forecast.upgrades)

    def test_depleted_wait_is_distinct_from_one_live_copy(self):
        # 只让白板可摸。丢九筒听嵌二万，二万分别为已见尽、剩一张只能荣和。
        base = tiles._parse("1m 3m 1p 2p 3p 4p 5p 6p 4s 5s 6s 5z 9p".split())[1]
        stock = tuple(int(i == 31) for i in range(34))
        for copies in (0, 1):
            live = tuple(copies if i == 1 else stock[i] for i in range(34))
            root = soul.State(base, live, stock, frozenset(), frozenset(), 1)
            search = soul.Search(ScoreTable.read(CALM, ()), 4, perf_counter() + 1, True)
            e = search.project(root, 1, False).entry
            self.assertEqual((e.total, e.dead, e.thin), (1, 1 - copies, copies))

    # 改走另一条路线需要足够的剩余巡数和完整比较。锁定或超时都不能采用未完成的结果。
    def test_rebuild_requires_early_unlocked_complete_comparison(self):
        s = self.session()
        t = s.tactics
        s.first = s.turn = perf_counter()
        t.hand, t.xs = REBUILD, XS
        t.position = replace(CALM, own=("7m",))
        t.riichi_offer = True
        pick = t.choose(s, XS)
        self.assertEqual(t.decision.plan.mode, "改良退听")
        self.assertFalse(t.decision.fold or t.decision.plan.declare)
        self.assertEqual(s.short_turn.protect(s, XS, REBUILD, pick), pick)
        ready = tenpai_indices(REBUILD, range(14))
        self.assertNotIn(XS.index(pick), ready)
        s.urgent = True
        self.assertIn(XS.index(s.short_turn.protect(s, XS, REBUILD, pick)), ready)
        table = Table(ai.SOUL, REBUILD, position=t.position, riichi_offer=True)
        late = replace(table, position=replace(t.position, own=tuple(ai.NAMES[:10])))
        for req in (Request(table, "discard", deep=False), Request(late, "discard", deep=True),
                    Request(table, "discard", tuple(ready), locked=True, deep=True)):
            with patch.object(soul.Search, "rebuild", side_effect=AssertionError):
                d = self.resolve(req).decision
            self.assertFalse(d.plan.break_tenpai)
            self.assertIn(d.index, ready)

    def test_already_tenpai_chi_for_two_sided_wait_or_pass_under_pressure(self):
        req = request(OPEN, "2s", "chi", MELDS)
        a = self.resolve(req)
        self.assertEqual(a.kind, "chi")
        self.assertEqual(a.call.plan.tile, "8s")
        self.assertEqual(a.call.plan.copies, 8)
        self.assertNotIn(tiles._IDS[a.call.plan.tile], a.call.forbidden)
        detail = dict(a.comparison)
        self.assertEqual(detail["pass"][:3], (0, 4, 4))
        self.assertGreater(detail["margin"], 0)
        left = req.table.position.rivals[0]
        p = replace(CALM, rivals=(left, Rival("top", sideways=True), Rival("right", sideways=True)),
                    last=req.table.position.last)
        risk = self.resolve(replace(req, table=replace(req.table, position=p)))
        self.assertEqual(risk.kind, "pass")
        self.assertLess(dict(risk.comparison)["margin"], 0)
        self.assertEqual(self.resolve(replace(req, locked=True)).kind, "pass")

    def test_seven_pairs_to_all_triplets_and_log(self):
        hand = tuple("1m 1m 3m 3m 4p 4p 6p 6p 6s 6s 6s 9s 7z".split())
        req = request(hand, "1m", "pon")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "decision.jsonl"
            result = engine_for(ai.SOUL, DecisionLog(path)).resolve(req)
            report = json.loads(path.read_text("utf-8"))["call_comparison"]
        self.assertEqual(result.action.kind, "pon")
        self.assertEqual((report["pass"][0], report["after"][0]), (1, 1))
        self.assertIn("七对子", report["pass"][3])
        self.assertIn("对对和", report["after"][3])
        self.assertIsNone(calls_ai.response(hand, req.options, req.table.position, (), ()))
        expert = replace(req, table=replace(req.table, level=ai.EXPERT))
        self.assertEqual(engine_for(ai.EXPERT).resolve(expert).action.kind, "pass")

    def test_atozuke_counts_only_live_yaku_and_checks_all_waits_for_furiten(self):
        req = request(CLOSED, "5s", "chi", dora=(31,))
        a = self.resolve(req)
        self.assertEqual(a.kind, "chi")
        self.assertEqual(a.call.plan.tile, "9m")
        self.assertEqual(a.call.plan.copies, 2)
        self.assertEqual(set(a.call.plan.outs), {2, 31})
        # 三万无役，仍会引起振听。白板两枚都已可见时不能只靠宝牌和牌。
        left = req.table.position.rivals[0]
        for p in (replace(req.table.position, own=("3m",)),
                  replace(req.table.position, rivals=(left, Rival("top", ("5z",)), Rival("right", ("5z",))))):
            self.assertEqual(self.resolve(replace(req, table=replace(req.table, position=p))).kind, "pass")
        t = Table(ai.SOUL, a.call.rest, shown=a.call.meld, melds=(("chi", a.call.meld),),
                  blocked=a.call.forbidden, opened=True, position=req.table.position.without_last())
        d = self.resolve(Request(t, "discard", deep=True)).decision
        self.assertEqual(t.hand[d.index], "9m")
        self.assertEqual(d.copies, 2)

    def test_ambiguous_calls_and_incomplete_comparison_cannot_commit(self):
        self.assertEqual(self.resolve(request(OPEN, "6s", "chi", MELDS)).kind, "pass")
        req = request(CLOSED, "5s", "chi", dora=(31,))
        with patch.object(soul.Search, "check", side_effect=TimeoutError):
            a = self.resolve(req)
        self.assertEqual(a.kind, "pass")
        self.assertEqual(dict(a.comparison)["reason"], "比较未完成")
        self.assertEqual(self.resolve(replace(req, table=replace(req.table, position=CALM))).kind, "wait")
        expired = engine_for(ai.SOUL).resolve(request(OPEN, "2s", "chi", MELDS), deadline=0.)
        self.assertEqual((expired.action.kind, expired.fallback), ("pass", "timeout"))
