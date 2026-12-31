"""本地后端必须可独立关闭。用生成的 DLL 跑第二遍时必须实际加载成功。"""

from concurrent.futures import ThreadPoolExecutor
import os
import unittest
from unittest.mock import patch

import efficiency
import rust_tiles
import strategy
import tiles


def counts(hand):
    return tiles._parse(hand.split())[1]


class BackendSelection(unittest.TestCase):
    def test_requested_backend_is_active(self):
        mode = os.getenv("ASURA_RUST_TILES")
        expected = rust_tiles.LIBRARY.is_file() if mode is None else mode == "1"
        self.assertEqual(rust_tiles.backend is not None, expected)

    def test_default_only_loads_an_existing_library_and_respects_opt_out(self):
        with patch.dict(os.environ), patch.object(rust_tiles, "LIBRARY") as path, \
                patch.object(rust_tiles, "Native") as native:
            os.environ.pop("ASURA_RUST_TILES", None)
            path.is_file.return_value = False
            self.assertIsNone(rust_tiles._load())
            path.is_file.return_value = True
            os.environ["ASURA_RUST_TILES"] = "0"
            self.assertIsNone(rust_tiles._load())
            native.assert_not_called()
            del os.environ["ASURA_RUST_TILES"]
            self.assertIs(rust_tiles._load(), native.return_value)

    def test_failed_self_check_keeps_python(self):
        with patch.dict(os.environ, ASURA_RUST_TILES="1"), patch.object(
                rust_tiles, "Native", side_effect=RuntimeError("self-check")):
            with self.assertWarns(RuntimeWarning):
                self.assertIsNone(rust_tiles._load())

    def test_missing_library_keeps_python(self):
        with patch.dict(os.environ, ASURA_RUST_TILES="1"), patch.object(
                rust_tiles, "Native", side_effect=OSError("test")):
            with self.assertWarns(RuntimeWarning):
                self.assertIsNone(rust_tiles._load())

    def test_unknown_tile_does_not_enter_native_code(self):
        with patch.object(rust_tiles, "backend") as backend:
            self.assertIsNone(strategy.decide(["?", "1s"], strategy.STANDARD))
            self.assertFalse(backend.mock_calls)


@unittest.skipUnless(rust_tiles.LIBRARY.is_file(), "未构建可选的 Rust 牌形库")
class NativeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = rust_tiles.Native()

    def test_furiten_includes_exhausted_waits(self):
        base = counts("1m 2m 3m 4p")
        self.assertEqual(self.native.outs(base, 1, 0, (0,) * 34), (12,))
        self.assertEqual(self.native.outs(base, 1, 0, ()), (12,))
        self.assertEqual(self.native.outs(counts("1m 2m 4p 5z"), 1, 1, (0,) * 34), ())

    def test_out_of_domain_uses_original_algorithm(self):
        c = counts("1m 3m 4s 1p 6z 6z 6z 5m 0p 1s")
        self.assertIsNone(self.native.shanten(c, 4))
        self.assertIsNone(self.native.shanten((0,) * 33, 4))
        self.assertIsNone(self.native.complete((5,) + (0,) * 33, 1))
        self.assertIsNone(self.native.melds((-1,) + (0,) * 33))
        with patch.object(rust_tiles, "backend", None):
            value = efficiency.shanten(c, 4)
        efficiency.shanten.cache_clear()
        with patch.object(rust_tiles, "backend", self.native):
            self.assertEqual(efficiency.shanten(c, 4), value)

    def test_red_five_and_restricted_positions(self):
        hand = "1m 2m 3m 4m 0m 5m 6m 2p 3p 4p 6s 7s 8s 1z".split()
        for allowed in ((4, 5), (4,), (5,), None):
            def decide(backend):
                efficiency.shanten.cache_clear()
                with patch.object(rust_tiles, "backend", backend):
                    return strategy.decide(hand, strategy.STANDARD, allowed=allowed)
            self.assertEqual(decide(None), decide(self.native))
        efficiency.shanten.cache_clear()

    def test_parallel_calls_keep_independent_results(self):
        cases = [(counts("1m 2m 3m 4p"), 1), (counts("1z 1z 1z 1z"), 1),
                 (counts("1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z"), 4)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda pair: self.native.shanten(*pair), cases * 100))
        self.assertEqual(results, [0, 1, 0] * 100)
