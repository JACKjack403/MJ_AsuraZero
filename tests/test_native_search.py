"""隔离进程内比较完整搜索结构，包括听口、原始下标、赤牌、振听和未完成层。"""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from random import Random
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import daguo_search
import daguo_shape
from daguo_reads import Reads
from daguo_table import Flow
from daguo_value import DiscardValue
from daguo_wait import WaitModel
import rust_search as rs
import rust_tiles
import soul
import soul_score
import strategy
from table_state import OTHERS, Position, Rival
import tiles


BINDINGS = ("_progress", "_expand", "_width", "_value", "_path", "_distribution",
            "_outcome", "_routes", "_development", "_wait", "_ready", "_continue",
            "_shortlist", "_follow")


@contextmanager
def python_search():
    with ExitStack() as stack:
        for name in BINDINGS:
            stack.enter_context(patch.object(rs, name, None))
        yield


class SearchRecovery(TestCase):
    def test_missing_export_and_bad_replies(self):
        with patch.object(rust_tiles, "backend", SimpleNamespace(lib=object())), \
                patch.object(rust_tiles, "decision_enabled", lambda: True):
            self.assertIsNone(rs._bind("absent", int))
        with patch.object(rs, "_progress", lambda *_: rs._Progress(9, 2, float("nan"), 0)):
            self.assertIsNone(rs.progress((0,)*34, (1,)*34, 4, 2, (27,)))
        bad = rs._Wait()
        bad.valid, bad.count = 1, 15
        self.assertIsNone(rs._decode(bad))
        self.assertIsNone(rs.scorer(soul_score.Table(), 3))

    def test_custom_score_still_observes_each_tile(self):
        calls = []

        def stub(*args):
            calls.append(args)
            return soul_score.Payment()

        base = tiles._parse("1m 2m 3m 4p 5p 6p 3s 4s 5s 6s 7s 8s 5z".split())[1]
        stock = tuple(4-n for n in base)
        state = soul.State(base, stock, stock, frozenset(), frozenset(), 0)
        search = soul.Search(soul_score.Table(), 4, float("inf"), True, score=stub)
        self.assertEqual(search.wait(state).live, 0)
        self.assertTrue(calls)
        self.assertIsNone(search._native_score)


@skipUnless(rs._follow, "使用新版 DLL 和 ASURA_DECISION_WORKER=1 验证搜索")
class NativeSearch(TestCase):
    def setUp(self):
        self.random = Random(37149)
        self.position = Position(tuple(Rival(s, ("1p", "2z")) for s in OTHERS),
                                 indicators=("3m", "4p", "4p", "9s", "1z"),
                                 dealer="left", count=1, own=("9p", "6s"))
        for module in (strategy, soul, daguo_search):
            timer = patch.object(module, "perf_counter", lambda: 1.)
            timer.start()
            self.addCleanup(timer.stop)

    def test_all_exports_and_shapes(self):
        for name in BINDINGS:
            self.assertIsNotNone(getattr(rs, name), name)
        for i in range(150):
            need = i % 5
            deck = self.random.sample(range(136), 3*need+1)
            base = tiles._parse(strategy.NAMES[j//4] for j in deck)[1]
            stock = tuple(self.random.randrange(5-n) for n in base)
            depth = strategy.distance(base, need)
            honors = (27, 31, 32, 33, 30)
            count = sum(stock[t] for t in soul._outs(base, need, depth))
            expected = (count, *daguo_shape.progress_features(base, stock, need, honors))
            self.assertEqual(rs.progress(base, stock, need, depth, honors), expected)
            sizes = [self.random.randrange(32) for _ in range(1+i%6)]
            actual = rs.distribution(sizes, sum(stock), i%8)
            with python_search():
                self.assertEqual(soul.distribution(sizes, sum(stock), i%8), actual)

    def test_exchange_and_discard_development(self):
        table = soul_score.Table.read(self.position, ())
        for i in range(120):
            hand = tuple(strategy.NAMES[x//4] for x in self.random.sample(range(136), 14))
            base = tiles._parse(hand[:10+i%4])[1]
            stock = tuple(4-n for n in tiles._parse(hand)[1])
            pricing = DiscardValue(table, self.position, stock, hand, (), (), ()) if i%2 else None
            model = daguo_shape.Development(hand, table, stock, i%5, self.position,
                                             early=.64, late=.13, value=pricing)
            args = base, False, (2, 3, 4, 13, 22)
            self.assertIsNotNone(model._model)
            raw = rs.development(model._model, *args)
            routes = rs.routes(base, table, i%5)
            with python_search():
                self.assertEqual(model.value(*args), raw)
                self.assertEqual(soul.routes(base, table, i%5), routes)

    def test_waits_red_fives_furiten_melds_and_ura(self):
        cases = (
            ("1m 1m 2s 2s 3m 3m 4s 4s 0p 5p 6z 6z 5m", ()),
            ("1m 2m 3m 4p 5p 6p 3s 4s 5s 6s 7s 8s 5z", ()),
            ("1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z", ()),
            ("3m 4m 1p 1p 3s 4s 5s 6s 7s 8s", (("chi", ("4p", "0p", "6p")),)),
            ("2m 3m 4m 6p 8p 5z 5z", (("pon", ("1z",)*3), ("ankan", ("4s",)*4))),
        )
        for j, (names, groups) in enumerate(cases):
            hand = tuple(names.split())
            shown = tuple(x for _, g in groups for x in g)
            base = tiles._parse(hand)[1]
            need = 4-len(groups)
            pos = replace(self.position, dealer=(None, "self", "left", "top", "right")[j])
            table = soul_score.Table.read(pos, groups)
            live = strategy._available(base, (), shown)
            stock = tuple(max(0, n-int(i == 4)) for i, n in enumerate(live))
            v = DiscardValue(table, pos, stock, hand, (), shown, ("0m",))
            model = WaitModel(table, need, Flow(pos, 60), v, Reads(pos, (), stock, live, base))
            search = soul.Search(table, need, 2., True)
            for declare in (False, True):
                for past in (frozenset(), frozenset(range(34))):
                    state = soul.State(base, live, stock, past, soul_score.red_tiles(hand), 0)
                    native = rs.wait(search, state, declare)
                    self.assertIsNotNone(native, names)
                    with python_search():
                        expected = search._wait(state, declare)
                    self.assertEqual(native, expected)
                    args = base, live, stock, past, expected.details, declare
                    self.assertEqual(rs.evaluate(model._valuation, *args),
                                     model._parts(*args, max(1, sum(stock))))

    def test_full_search_including_rank_and_sampled_improvements(self):
        hands = (
            "3s 4s 4m 6m 7m 7m 8m 0p 5p 6p 6p 7p 7p 3m",
            "1m 3m 6m 7m 1p 2p 4s 5s 6s 8s 8s 1z 1z 3z",
            "2m 3m 4m 4m 5m 7m 8m 9m 5z 5z 5z 7p 8p 9p",
            "1m 1m 2m 2m 6m 7m 6p 6p 0s 5s 7s 7s 4s 8s",
        )
        for level in (strategy.DAGUO, strategy.SOUL):
            for pattern in hands:
                hand = tuple(pattern.split())
                data = dict(position=self.position, sent=("0m", "1z", "2z"), deadline=1.24)
                actual = strategy.decide(hand, level, **data)
                with python_search():
                    expected = strategy.decide(hand, level, **data)
                self.assertEqual(asdict(actual), asdict(expected))

    def test_no_late_result_enters_cache(self):
        table = soul_score.Table.read(self.position, ())
        base = tiles._parse("1m 3m 1p 2p 3p 4p 5p 6p 4s 5s 6s 5z 9p".split())[1]
        stock = tuple(4-n for n in base)
        root = soul.State(base, stock, stock, frozenset(), frozenset(), 1)
        search = soul.Search(table, 4, 2., True)
        with patch.object(soul, "perf_counter", side_effect=(1., 1., 2.1)):
            with self.assertRaises(TimeoutError):
                search.next_state(root, 1, 0)
        self.assertFalse(search.cache)
        self.assertFalse(search.waits)
