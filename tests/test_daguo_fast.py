"""大果搜索独立对照，不接入窗口或实战时钟。"""

import os
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import patch

import daguo_search as search
import daguo_shape as shape
from daguo_table import Flow
from daguo_wait import WaitModel
import rust_tiles
import soul
from soul_score import Table
import strategy as ai
from table_state import Position
import tiles


class Features(TestCase):
    def test_feature_cache_respects_stock_honors_and_meld_count(self):
        for hand in ("0m 5m 6m 7m 2s 2s 3s 4s 5s 6s 1z 4z 4z", "3m 4m 2p 4p 6z 6z 6z"):
            base = tiles._parse(hand.split())[1]
            for stock in ((0,) * 34, tuple(4 - n for n in base), (1,) * 34):
                for honors in ((27, 31, 32, 33), (27, 31, 32, 33, 30)):
                    for need in (2, 4):
                        expected = (ai._shape(base, honors), shape.flexibility(base, stock),
                                    shape.structure(base, stock, need))
                        self.assertEqual(shape.progress_features(base, stock, need, honors), expected)

    def test_loading(self):
        expected = (os.getenv("ASURA_DAGUO_FAST", "1") == "1" and rust_tiles.backend is not None
                    and rust_tiles.backend.supports_cuts)
        self.assertEqual(search.FAST, expected)
        self.assertEqual(search.DiscardSearch.defer_children, expected)

    def test_default_requires_supported_backend_and_can_be_disabled(self):
        with patch.dict(os.environ), patch.object(rust_tiles, "backend") as backend:
            os.environ.pop("ASURA_DAGUO_FAST", None)
            backend.supports_cuts = True
            self.assertTrue(search._fast_enabled())
            os.environ["ASURA_DAGUO_FAST"] = "0"
            self.assertFalse(search._fast_enabled())
            os.environ["ASURA_DAGUO_FAST"] = "1"
            backend.supports_cuts = False
            self.assertFalse(search._fast_enabled())
            rust_tiles.backend = None
            self.assertFalse(search._fast_enabled())


@skipUnless(rust_tiles.LIBRARY.is_file(), "未构建本地牌形库")
class SearchParity(TestCase):
    def setUp(self):
        self.backend = rust_tiles.Native()
        if not self.backend.supports_cuts:
            self.skipTest("旧版库不支持批量筛选")
        self.enter_patch(rust_tiles, "backend", self.backend)
        self.enter_patch(search, "FAST", True)
        for fn in (search._cuts, search._kinds):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)

    def enter_patch(self, module, name, value):
        ctx = patch.object(module, name, value)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_invalid_result_or_old_dll_falls_back(self):
        full = tiles._parse("1m 2m 3m 5m 6z".split())[1]
        base = tiles._remove(full, 4)
        for fn in (None, lambda *_: -2, lambda *_: 1 << 34, lambda *_: 1 << 33):
            with patch.object(self.backend, "_cuts", fn):
                self.assertIsNone(self.backend.cuts(full, 1, 0))
                search._cuts.cache_clear()
                self.assertEqual(search._cuts(full, 1, 0), search._original_cuts(full, 1, 0))
        with patch.object(self.backend, "outs", return_value=None):
            self.assertEqual(search._kinds(base, 1, 0), search._original_kinds(base, 1, 0))
        self.assertIsNone(self.backend.cuts(base, 1, 0))
        self.assertIsNone(self.backend.cuts(full, 1, -1))
        self.assertIsNone(self.backend.cuts((5,) + (0,) * 33, 1, 0))

    def test_all_waits_keep_exhausted_tiles_and_reject_fifth_copy(self):
        for hand in ("1m 2m 3m 7z", "1z 1z 1z 1z", "1m 1m 2m 2m 3s 3s 5s 5s 6z 6z 7z 7z 2p",
                     "1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z"):
            base = tiles._parse(hand.split())[1]
            need = (sum(base) - 1) // 3
            depth = ai.distance(base, need)
            self.assertEqual(search._kinds(base, need, depth),
                             search._original_kinds(base, need, depth))
            if not depth:
                self.assertEqual(search._kinds(base, need, 0), ai._outs(base, need, 0, (0,) * 34))

    def test_deferred_state_keeps_stock_red_fives_and_discard_history(self):
        pos = Position(dealer="right", count=0)
        table = Table.read(pos, ())
        model = WaitModel(table, 4, Flow(pos, 40))
        base = tiles._parse("0m 5m 9m 2p 3p 6p 8p 2s 2s 6s 8s 1z 2z".split())[1]
        live = tuple(4 - n for n in base)
        stock = tuple(max(0, n - 1) for n in live)
        state = soul.State(base, live, stock, frozenset((0, 9)), frozenset((4,)), ai.distance(base, 4))
        now = perf_counter()
        searches = []
        for defer in (False, True):
            s = search.DiscardSearch(table, 4, now + 1, True, model=model, started=now)
            s.defer_children = defer
            searches.append(s)
        # 只固定时钟，不为每个搜索节点积累 Mock 调用记录。
        with patch.object(soul, "perf_counter", lambda: now):
            for draw in range(34):
                for depth in (1, 2, 3):
                    a, b = [s.next_state(state, draw, depth) for s in searches]
                    self.assertEqual(a, b)
                    if b is not None:
                        self.assertEqual(b.stock[draw], stock[draw] - 1)
                        self.assertEqual(b.live[draw], live[draw] - 1)
                        self.assertTrue(state.past <= b.past)
                        self.assertEqual(4 in b.reds, b.base[4] > 0)
        self.assertTrue(any(x is not None for x in searches[1].cache.values()))
        self.assertEqual(searches[0].cache, searches[1].cache)
        self.assertEqual(searches[0].progress_cache, searches[1].progress_cache)
