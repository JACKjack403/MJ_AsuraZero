"""大果的进攻取舍、推演预算及可选的本机实牌回归。"""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import daguo_search as search
from daguo import Attack
from daguo_calls import CallComparison
from daguo_table import Flow, endgame_safe
from daguo_wait import AttackSearch, WaitModel
import decision_core
from decision_log import restore
from fast_shape import fallback_index
import soul
import soul_calls
from soul_score import Table
import soul_stage4
import strategy as ai
import tiles
from table_state import Position, Rival


POS = Position(dealer="left", count=0)
FAR = tuple("1m 3m 6m 7m 1p 2p 4s 5s 6s 8s 8s 1z 1z 3z".split())
OPEN = tuple("1m 2m 4m 5m 6m 8m 9m 9s 9s 6z 4p".split())
CHI = ("1p", "2p", "3p")
READY = tuple("2m 3m 4m 4m 5m 7m 8m 9m 5z 5z 5z 7p 8p 9p".split())


class TestSearch(TestCase):
    def setUp(self):
        # 用同一时钟控制各层完成情况。慢机器也应覆盖精算和中途退出两条路径。
        self.now = 100.
        for mod in (ai, soul, search, decision_core, soul_calls, soul_stage4):
            timer = patch.object(mod, "perf_counter", lambda: self.now)
            timer.start()
            self.addCleanup(timer.stop)

    def test_suit_cache_matches_full_shape_including_special_hands(self):
        for hand in (FAR, OPEN, READY,
                     "1m 1m 3m 3m 4p 4p 5s 5s 6s 6s 7z 7z 1z 9m".split(),
                     "1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z 1m".split(),
                     "1m 1m 1m 1m 1p 2p 3p 4s 5s 6s 1z 1z 1z 9m".split()):
            need = (len(hand) - 2) // 3
            ids, full = tiles._parse(hand)
            depths = {}
            for cut in set(ids):
                base = tiles._remove(full, cut)
                depth = ai.distance(base, need)
                depths.setdefault(depth, []).append(cut)
                self.assertEqual(search._kinds(base, need, depth), soul._outs(base, need, depth))
            for depth, cuts in depths.items():
                self.assertEqual(search._cuts(full, need, depth), tuple(sorted(cuts)))

    def test_improved_draws_exact_when_small_and_bounded_when_wide(self):
        child = SimpleNamespace(stock=(1, 3, 2, 4))
        table = Table.read(POS, ())
        model = WaitModel(table, 4, Flow(POS, 40))
        engine = search.DiscardSearch(table, 4, 101., True, model=model, started=self.now)
        self.assertEqual(list(engine.followups(child, (0, 1), 4)), [(0, .25), (1, .75)])
        samples = list(engine.followups(child, range(4), 10))
        self.assertEqual([i for i, _ in samples], [1, 2, 3])
        self.assertAlmostEqual(sum(p for _, p in samples), 1.)

    def test_direct_entry_compares_both_draws_before_and_after_refinement(self):
        # 同一底牌分别摸入两张。比较的是第一摸已选好的听口，第二摸不能反过来选切牌。
        base = tuple("3s 4s 4m 6m 7m 7m 8m 0p 5p 6p 6p 7p 7p".split())
        prev = ("?",) * 5
        pos = Position(tuple(Rival(s, prev) for s in ("left", "top", "right")),
                       own=prev, dealer="self", count=0, indicators=("1m",), dora=(1,))
        original = search.DiscardSearch.project

        def expire(obj, root, n, upgrade):
            if upgrade:
                self.now = obj.deadline
                obj.check()
            return original(obj, root, n, upgrade)

        for drawn, cut, width, pairs, points in (
                ("3m", "7m", 28, 144, 2376000), ("4p", "4p", 17, 104, 1680000)):
            hand = base + (drawn,)
            with self.subTest(draw=drawn):
                self.now = 100.
                full = ai.decide(hand, ai.DAGUO, position=pos)
                with patch.object(search.DiscardSearch, "project", expire):
                    direct = ai.decide(hand, ai.DAGUO, position=pos)
                for d in (direct, full):
                    self.assertEqual((hand[d.index], d.shanten, d.copies), (cut, 1, width))
                    self.assertEqual(d.plan.mode, "进张优先")
                    self.assertFalse(d.fold)
                    e = d.forecast.entry
                    self.assertEqual((e.draw_pairs, e.ron_pairs, e.draw_points),
                                     (pairs, pairs, points))
                self.assertEqual(full.forecast.entry, direct.forecast.entry)
                self.assertLess(direct.forecast.paths, full.forecast.paths)

    def test_real_wide_wait_beats_more_but_weaker_entries(self):
        hand = tuple("2m 3m 0m 6m 2p 4p 2s 3s 4s 5s 6s 7s 8s 7m".split())
        prev = ("?",) * 4
        pos = replace(POS, rivals=tuple(Rival(s, prev) for s in ("left", "top", "right")),
                      own=prev, indicators=("8p",), dora=(17,))
        best = ai.decide(hand, ai.DAGUO, position=pos)
        widest = ai.decide(hand, ai.DAGUO, position=pos, allowed=(hand.index("8s"),))
        self.assertEqual((hand[best.index], best.copies, widest.copies), ("2p", 20, 24))
        a, b = best.forecast.entry, widest.forecast.entry
        self.assertEqual((a.draw_pairs, b.draw_pairs), (168, 108))
        self.assertGreater(a.draw_points, b.draw_points)
        self.assertEqual(best.plan.mode, "大果进攻")

    def test_keep_triplet_preserves_a_second_route_without_losing_shanten(self):
        for names, depth, triplet in (
                ("7m 7m 4p 4p 7p 7p 3s 5s 7s 4z 4z 4z 6z 3s", 1, "4z"),
                ("2m 2m 4m 0p 5p 7p 2s 2s 2s 7s 6z 7z 7z 7m", 2, "2s")):
            hand = tuple(names.split())
            ids, full = tiles._parse(hand)
            pos = replace(POS, rivals=(Rival("left", ("1z",)), Rival("top"), Rival("right")))
            with self.subTest(depth=depth):
                with patch.object(search, "keep_triplet", return_value=None):
                    old = ai.decide(hand, ai.DAGUO, position=pos)
                kept = ai.decide(hand, ai.DAGUO, position=pos)
                self.assertEqual(hand[old.index], triplet)
                self.assertEqual(kept.plan.mode, "保留暗刻")
                self.assertEqual((old.shanten, kept.shanten), (depth, depth))
                self.assertEqual(search._ordinary(tiles._remove(full, ids[old.index])), depth + 2)
                self.assertEqual(search._ordinary(tiles._remove(full, ids[kept.index])), depth + 1)
                self.assertGreaterEqual(3 * kept.copies, 2 * old.copies)
                self.assertEqual(kept.plan.chosen.tile, hand[kept.index])
                self.assertIn(triplet, [a.tile for a in kept.plan.alternatives])

    def test_triplet_review_respects_pressure_budget_and_legal_cuts(self):
        hand = tuple("7m 7m 4p 4p 7p 7p 3s 5s 7s 4z 4z 4z 6z 3s".split())
        declared = Rival("left", ("1z", "2z"), True, declaration="2z")
        for pos, opts in (
                (replace(POS, rivals=(declared,)), {}),
                (replace(POS, own=("?",) * 40), {}),
                (POS, {"deep": False}),
                (POS, {"locked": True}),
                (POS, {"allowed": (hand.index("4z"),)})):
            with self.subTest(pos=pos, opts=opts):
                result = ai.decide(hand, ai.DAGUO, position=pos, **opts)
                with patch.object(search, "keep_triplet", return_value=None):
                    old = ai.decide(hand, ai.DAGUO, position=pos, **opts)
                self.assertEqual(result, old)

    def test_more_entries_cannot_bypass_value_pressure_or_legality(self):
        # 使用与决策器相同的数值范围，逐一改变一项证据。
        entry = soul.Entry(12, 12, 8, 0, 0, 0, 5200, 6000, 72, 68, 432000)
        wider = replace(entry, total=16, wide=8)
        hand = tuple("3p 5p 2m 3m 4m 6m 7m 8m 1s 2s 3s 8s 8s 4p".split())
        stock = ai._available(tiles._parse(hand)[1], (), ())
        guard = Attack(POS, hand, {11: 0, 13: 1}, {11: 1, 13: 1}, stock, stock, False,
                       shown=(), melds=(), model=None)

        def prefer(change=wider, gain=900, net=940):
            top = SimpleNamespace(index=0, copies=12, forecast=SimpleNamespace(entry=entry))
            other = SimpleNamespace(index=1, copies=change.total, shanten=1,
                                    forecast=SimpleNamespace(entry=change))
            return guard._prefer_entry([
                (top, SimpleNamespace(net=1000, gain=1000)),
                (other, SimpleNamespace(net=net, gain=gain))])

        self.assertEqual(prefer(), 1)
        for field, value in (("draw_pairs", 71), ("ron_pairs", 67), ("draw_points", 431999),
                             ("furiten", 1), ("dead", 1), ("total", 12)):
            with self.subTest(field=field):
                self.assertIsNone(prefer(replace(wider, **{field: value})))
        self.assertIsNone(prefer(gain=849))
        self.assertIsNone(prefer(net=919))
        threat = replace(POS, rivals=(Rival("left", ("1m",), True, declaration="1m"),))
        for field, value in (("locked", True), ("turns", 1), ("flow", Flow(threat, 40)),
                             ("hand", ("3p", "0p") + hand[2:]),
                             ("table", replace(guard.table, indicators=(12,)))):
            with self.subTest(field=field), patch.object(guard, field, value):
                self.assertIsNone(prefer())

    def test_one_away_preserves_legal_ron_and_draw_stock_across_cached_layers(self):
        base = tiles._parse("1m 3m 1p 2p 3p 4p 5p 6p 4s 5s 6s 5z 9p".split())[1]
        table = Table.read(POS, ())
        engine = search.DiscardSearch(table, 4, 101., True, started=self.now,
                                      model=WaitModel(table, 4, Flow(POS, 40)))
        white, win = tiles._IDS["5z"], tiles._IDS["2m"]
        live = tuple(int(i in (white, win)) for i in range(34))
        stock = tuple(int(i == white) for i in range(34))
        root = soul.State(base, live, stock, frozenset(), frozenset(), 1)
        # 二万送到他家手中，白进听后只能荣和。自己曾切二万则两种和法都没有。
        for past, ron in ((frozenset(), 1), (frozenset((win,)), 0)):
            state = replace(root, past=past)
            a = engine.project(state, 8, False).entry
            b = engine.project(state, 32, True).entry
            self.assertIs(a, b)
            self.assertEqual((a.draw_pairs, a.ron_pairs, a.draw_points), (0, ron, 0))
            self.assertEqual((a.dead, a.furiten), (1 - ron, 1 - ron))

    def test_abort_partway_keeps_only_the_last_complete_layer(self):
        project = search.DiscardSearch.project

        def interrupted(stop):
            calls = []

            def partial(obj, root, samples, upgrade):
                if upgrade:
                    calls.append(root)
                    if len(calls) == stop:
                        self.now = obj.deadline
                        obj.check()
                return project(obj, root, samples, upgrade)

            self.now = 100.
            with patch.object(search.DiscardSearch, "project", partial):
                result = ai.decide(FAR, ai.DAGUO, position=POS)
            self.assertEqual(len(calls), stop)
            return result

        full = ai.decide(FAR, ai.DAGUO, position=POS)
        self.assertEqual((FAR[full.index], full.copies, full.forecast.paths), ("3z", 20, 24))
        direct = interrupted(1)
        self.assertEqual(direct.forecast.paths, 8)
        self.assertEqual(interrupted(2), direct)

    def test_tight_deadline_never_restarts_search_or_expands_allowed(self):
        self.assertAlmostEqual(search._search_limit(100., 101.), 100.115)
        self.assertAlmostEqual(search._search_limit(100., 100.04), 100.04)
        with patch.object(search.DiscardSearch, "project", side_effect=AssertionError):
            for until in (100., 100.02, 100.04):
                d = ai.decide(FAR, ai.DAGUO, position=POS, allowed=(0, 1),
                              deadline=until, modules=soul.Modules(reserve_seconds=.024))
                self.assertIn(d.index, (0, 1))
                self.assertIsNone(d.forecast)
            d = ai.decide(READY, ai.DAGUO, position=replace(POS, own_called=("1m",)),
                          allowed=(0, 4), deadline=100.)
            self.assertFalse(d.furiten)
            self.assertFalse(d.plan.waits_scored)

    def test_called_tile_blocks_ron_even_if_all_four_are_visible(self):
        p = replace(POS, own_called=("1m",))
        for pos in (p, replace(p, rivals=(Rival("left", ("1m",), groups=(("1m",)*3,)),))):
            d = ai.decide(READY, ai.DAGUO, position=pos, allowed=(0, 4), riichi=False, deep=False)
            self.assertEqual((READY[d.index], d.copies, d.furiten), ("2m", 2, False))
            single = ai.decide(READY, ai.DAGUO, position=pos, allowed=(4,), riichi=True)
            self.assertTrue(single.furiten)
            self.assertFalse(single.plan.declare)
            self.assertTrue(single.copies)
            self.assertFalse(any(w[3] for w in single.forecast.waits))

    def test_open_shanpon_counts_only_the_scoring_side(self):
        melds = (("chi", ("1s", "2s", "3s")), ("chi", ("4m", "5m", "6m")))
        table = Table.read(POS, melds)
        shown = tuple(x for _, group in melds for x in group)
        model = WaitModel(table, 2, Flow(POS, 40))
        engine = AttackSearch(table, 2, 101., False, model=model)
        draw = tiles._IDS["5p"]
        for pair, live in (("7z", 2), ("9s", 0)):
            hand = ("8m", "8m", "3p", "4p", "6s", pair, pair)
            base = tiles._parse(hand)[1]
            stock = ai._stock(base, (), shown, POS)
            root = soul.State(base, stock, stock, frozenset(), frozenset(), 1)
            w = engine.wait(engine.next_state(root, draw, 0))
            self.assertEqual(sum(row[1] for row in w.details), 4)
            self.assertEqual(w.live, live)
            self.assertEqual(CallComparison._open_speed(engine, root, (draw,)), live)
            if not live:
                self.assertEqual(w.outcome([4], sum(stock)), (0.,)*5)

    def test_only_confirmed_common_safe_tile_breaks_close_tie(self):
        left = Rival("left", ("1z", "6z"), True, declaration="1z")

        def discard(rival, top=Rival("top"), dora=(), **kw):
            p = replace(POS, rivals=(rival, top, Rival("right")), dora=dora)
            d = ai.decide(OPEN, ai.DAGUO, position=p, shown=CHI, melds=(("chi", CHI),), **kw)
            self.assertFalse(d.fold)
            self.assertEqual((d.shanten, d.copies), (1, 8))
            return OPEN[d.index], d.plan.mode

        self.assertEqual(discard(left), ("6z", "现物优先"))
        self.assertEqual(discard(left, dora=(26, 26)), ("4p", "大果进攻"))
        self.assertEqual(discard(replace(left, declaration=None)), ("4p", "大果进攻"))
        self.assertEqual(discard(left, Rival("top", ("2z", "3z"), True, declaration="2z")),
                         ("4p", "大果进攻"))
        self.assertEqual(discard(left, allowed=(10,)), ("4p", "大果进攻"))

    def test_close_attacks_recheck_waits_and_keep_complete_layer_on_timeout(self):
        hand = tuple("7m 9m 1p 1p 2p 3p 8p 9p 3s 4s 5s 6s 7s 8s".split())
        pos = replace(POS, rivals=tuple(Rival(s) for s in ("left", "top", "right")))
        with patch.object(search, "_review", lambda s, b, z, layer: layer):
            sampled = ai.decide(hand, ai.DAGUO, position=pos)
        checked = ai.decide(hand, ai.DAGUO, position=pos)
        self.assertEqual((hand[sampled.index], sampled.copies), ("9p", 13))
        self.assertEqual((hand[checked.index], checked.copies), ("1p", 20))
        project = search.DiscardSearch.project

        def expire(obj, root, n, upgrade):
            value = project(obj, root, n, upgrade)
            if obj.exact:
                self.now = obj.deadline
            return value

        with patch.object(search.DiscardSearch, "project", expire):
            self.assertEqual(ai.decide(hand, ai.DAGUO, position=pos), sampled)

    def test_equal_immediate_width_compares_following_draws(self):
        hand = tuple("2m 4m 7m 8m 3p 3p 5p 8p 8p 3s 4s 5s 7s 2s".split())
        pos = replace(POS, rivals=tuple(Rival(s) for s in ("left", "top", "right")))
        with patch.object(search, "_review", lambda s, b, z, layer: layer):
            sampled = ai.decide(hand, ai.DAGUO, position=pos)
        checked = ai.decide(hand, ai.DAGUO, position=pos)
        self.assertEqual((hand[sampled.index], sampled.copies), ("3p", 20))
        self.assertEqual((hand[checked.index], checked.copies), ("2m", 20))

    def test_keep_actual_seat_wind(self):
        hand = tuple("1m 3m 5m 5p 7p 8p 1s 1s 4s 6s 8s 4z 5z 2z".split())
        for dealer, cut in (("left", "4z"), ("right", "2z")):
            pos = Position(tuple(Rival(s) for s in ("left", "top", "right")),
                           dealer=dealer, count=0)
            self.assertEqual(hand[ai.decide(hand, ai.DAGUO, position=pos).index], cut)

    def test_red_and_dora_can_push_with_two_live_honors(self):
        hand = tuple("5m 7m 7m 3p 0p 7p 3s 4s 7s 7s 8s 5z 5z".split())
        for tile, cut in (("4p", "7p"), ("6p", "3p")):
            for river in ((), ("5z",)):
                pos = Position((Rival("left", (tile,)), Rival("top", river), Rival("right")),
                               count=0, indicators=("3s",), dora=(tiles._IDS["4s"],),
                               last=("left", tile, 1.))
                table = decision_core.Table(ai.DAGUO, hand, position=pos)
                action = self.resolve(decision_core.Request(table, "response", options=("chi", "skip")))
                if river:
                    self.assertEqual(action.kind, "pass")
                else:
                    self.assertEqual(action.kind, "chi")
                    self.assertEqual((action.call.plan.tile, action.call.plan.shanten), (cut, 2))

    def test_local_development_and_riichi(self):
        for run, row, tile, copies, declare in (
                ("211555_592895", 34, "1z", 64, False),
                ("212618_349500", 3, "3z", 20, False),
                ("214321_048023", 57, "6z", 6, False),
                ("200114_973618", 41, "8m", 11, False),
                ("211555_592895", 13, "3p", 3, True),
                ("194351_099392", 48, "9s", 1, True)):
            with self.subTest(run=run, row=row):
                req = self.local_request("20261228_" + run, row)
                d = self.resolve(req).decision
                self.assertEqual((req.table.hand[d.index], d.copies, d.plan.declare),
                                 (tile, copies, declare))
                self.assertFalse(d.fold or d.furiten)

    def test_local_endgame_only_on_the_critical_turn_and_without_research(self):
        for run, row, tile, width, mode in (
                ("193202_376957", 51, "0m", 8, "末巡现物"),
                ("214321_048023", 32, "7z", 15, "大果进攻"),
                ("214321_048023", 34, "6m", 10, "防直击掉位"),
                ("214321_048023", 36, "6z", 14, "大果进攻")):
            with self.subTest(row=row):
                req = self.local_request("20261228_" + run, row)
                d = self.resolve(req).decision
                self.assertEqual((req.table.hand[d.index], d.copies, d.plan.mode), (tile, width, mode))
                self.assertEqual(d.shanten, 1)
                self.assertFalse(d.fold or d.furiten)

        req = self.local_request("20261228_214321_048023", 34)
        t = req.table
        allowed = tuple(i for i in req.allowed if t.hand[i] != "6m")
        for changed in (replace(req, allowed=allowed), replace(req, locked=True),
                        replace(req, table=replace(t, position=replace(t.position, scores=()))),
                        replace(req, table=replace(t, position=replace(t.position,
                                scores=(38000, 28000, 31900, 1100))))):
            d = self.resolve(changed).decision
            self.assertEqual((t.hand[d.index], d.plan.mode), ("2z", "大果进攻"))
        with patch.object(Attack, "_large", return_value=True):
            d = self.resolve(req).decision
            self.assertEqual((t.hand[d.index], d.plan.mode), ("2z", "大果进攻"))
        # 深算未纳入唯一保向听的现物时，仍可使用已核实的初选，不追加搜索。
        with patch.object(search, "_shortlist", lambda b, opt: [d for d in opt if t.hand[d.index] == "2z"]):
            d = self.resolve(req).decision
            self.assertEqual((t.hand[d.index], d.plan.mode), ("6m", "防直击掉位"))
        with patch.object(search.DiscardSearch, "project", side_effect=AssertionError("重开搜索")):
            d = self.resolve(replace(req, deep=False)).decision
            self.assertEqual(t.hand[d.index], "6m")
            for choices, cut in ((req.allowed, "6m"), (allowed, "2z")):
                i = fallback_index(t.hand, choices, t.position.dora, river=t.river,
                                   position=t.position, level=ai.DAGUO)
                self.assertEqual(t.hand[i], cut)

    def test_missed_chi_changes_dora_tie_into_safe_tile(self):
        req = self.local_request("20261228_200114_973618", 16)
        t = req.table
        d = self.resolve(req).decision
        self.assertEqual((t.hand[d.index], d.plan.mode), ("4m", "保留宝牌"))
        a, b, c = t.position.rivals
        p = replace(t.position, rivals=(a, replace(b, groups=(("8m", "7m", "9m"),)),
                                       replace(c, called=("8m",))))
        d = self.resolve(replace(req, table=replace(t, position=p))).decision
        self.assertEqual((t.hand[d.index], d.copies, d.plan.mode), ("8m", 6, "现物优先"))

    def test_pass_weak_delayed_honor_but_keep_valuable_call_and_straight(self):
        for run, row, action in (("20261224_135114_811784", 53, "pass"),
                                 ("20261228_180115_157356", 46, "pass"),
                                 ("20261228_201500_559508", 15, "pon"),
                                 ("20261228_214321_048023", 50, "chi")):
            with self.subTest(run=run, row=row):
                self.assertEqual(self.resolve(self.local_request(run, row)).kind, action)

    def local_request(self, run, row):
        path = Path(__file__).resolve().parents[1] / "out" / ("run_" + run) / "decisions.jsonl"
        if not path.is_file():
            self.skipTest("本机没有该场离线决策记录")
        return restore(json.loads(path.read_text(encoding="utf-8").splitlines()[row-1]))

    def resolve(self, req):
        result = decision_core.engine_for(ai.DAGUO).resolve(req)
        self.assertIsNone(result.fallback)
        return result.action


class TestEndgame(TestCase):
    rival = Rival("left", ("6m", "2m"), True, declaration="2m")
    pos = Position((rival, Rival("top"), Rival("right")), retired=("top", "right"),
                   count=2, dealer="left", scores=(13000, 38300, 32700, 16000),
                   dora=(tiles._IDS["2z"],), indicators=("1z",))

    def test_minimum_direct_hit_must_strictly_overtake(self):
        # 庄家立直，普通牌按 1500 只打平。宝牌或赤五按 2900 至少逆转 5700 点差。
        p = self.pos
        self.assertFalse(endgame_safe(p, 5, "1s"))
        for tile in ("2z", "0m"):
            self.assertEqual(endgame_safe(p, 5, tile), self.rival.safe)
            self.assertFalse(endgame_safe(replace(p, scores=(10200, 41100, 32700, 16000)), 5, tile))
            self.assertTrue(endgame_safe(replace(p, scores=(10300, 41000, 32700, 16000)), 5, tile))
        self.assertFalse(endgame_safe(p, 6, "2z"))
        self.assertFalse(endgame_safe(p, 5, "6m"))
        self.assertTrue(endgame_safe(replace(p, scores=(35000, 16500, 11500, 36000)), 5, "1s"))

    def test_no_automatic_defense_on_incomplete_or_chasing_positions(self):
        p = self.pos
        for change in (dict(scores=()), dict(dealer=None), dict(retired=()), dict(count=1),
                       dict(own=("?",)), dict(rivals=p.rivals[:2]), dict(retired=("top",), count=1),
                       dict(scores=(16000, 38300, 32700, 13000)),
                       dict(scores=(13000, 46000, 24000, 16000))):
            with self.subTest(change=change):
                self.assertFalse(endgame_safe(replace(p, **change), 4, "2z"))
        for change in (dict(sideways=False), dict(declaration=None), dict(declaration="1z"),
                       dict(groups=(CHI,)), dict(passed=("2z",))):
            pos = replace(p, rivals=(replace(self.rival, **change), *p.rivals[1:]))
            self.assertFalse(endgame_safe(pos, 4, "2z"))

    def test_last_discard_needs_real_common_safe_tile_and_preserves_tenpai(self):
        left = Rival("left", ("4p", "5m"))
        top = Rival("top", ("4s", "0m"))
        p = Position((left, top, Rival("right")), retired=("right",), count=1)
        self.assertEqual(endgame_safe(p, 1, "1z"), {tiles._IDS["5m"]})
        self.assertFalse(endgame_safe(p, 1, "0m"))
        self.assertFalse(endgame_safe(p, 2, "1z"))
        self.assertFalse(endgame_safe(replace(p, retired=(), count=0), 0, "1z"))
        with patch("daguo.remaining", return_value=1):
            d = ai.decide(READY, ai.DAGUO, position=p)
            self.assertEqual(d.shanten, 0)
            self.assertNotEqual(d.plan.mode, "末巡现物")
