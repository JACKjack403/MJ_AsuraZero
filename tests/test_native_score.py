"""计分 ABI、旧库回退、全部可达役名、特殊拆分及修罗退场分摊。"""

import ctypes
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import rust_tiles
import soul_score as score
import tiles
from tools.verify_native_score import hands


def parse(compact):
    return [n + group[-1] for group in compact.split() for n in group[:-1]]


# 普通和牌、边嵌单骑、七对与二盃口竞争、九莲/国士双倍、役满叠加及无役。
CLOSED = (
    "123406m 12322p 456s", "234234m 234p 23466s", "123456789m 45666p",
    "11122233388899m", "11223344556677m", "123789m 123p 789s 11z",
    "123789m 123p 78999s", "1122m 3344p 5566s 77z", "111999m 111p 999s 11z",
    "555m 555p 555s 123m 22z", "111m 123p 55566677z", "123p 11122233344z",
    "11122233344455z", "111m 22p 555666777z", "234234666888s 66z",
    "11223344556677z", "111999m 111999p 11s", "11123456789995m",
    "19m 19p 19s 12345677z", "111222333m 444p 55s", "234m 456p 678s 77755z",
    "123m 456p 789s 11122z", "123m 456p 789s 22233z", "123m 456p 789s 33344z",
    "123m 456p 789s 44411z", "11123456777m 333p", "123456789m 234p 11s",
    "123456789m 55511z",
)
OPEN = (
    ("123m 123p 123s 55z", (("chi", "789m"),)),
    ("123m 456p 456s 22z", (("chi", "123m"),)),
    ("456m 123p 456s 22p", (("chi", "234m"),)),
    ("234m 234p 23455s", (("chi", "406m"),)),
    ("123p 123s 78999m", (("pon", "111z"),)),
    ("123p 123s 78999m", (("ankan", "1111z"),)),
    ("123p 11s", (("kan", "1111m"), ("ankan", "2222s"), ("kakan", "5555z"))),
    ("11s", (("kan", "1111m"), ("ankan", "2222s"), ("kakan", "5555z"), ("kan", "3333p"))),
)


def requests(pattern, groups=()):
    names = parse(pattern)
    melds = tuple((kind, tuple(parse(hand))) for kind, hand in groups)
    for win in sorted(set(names)):
        base = names.copy()
        base.remove(win)
        yield tiles._parse(base)[1], tiles._IDS[win], score.red_tiles(base), melds


def has_score():
    return rust_tiles.backend is not None and score._score_function(rust_tiles.backend.lib) is not None


class ScoreCompatibility(TestCase):
    def test_missing_export_keeps_original_payment(self):
        base, win, reds, _ = next(requests(CLOSED[0]))
        table = score.Table(dealer="left")
        expected = score._python_payment(score._material(base, win, reds, ()), table, True, True)
        self.assertTrue(expected.points)
        with patch.object(rust_tiles, "backend", SimpleNamespace(lib=object())), \
                patch.object(rust_tiles, "decision_enabled", return_value=True):
            self.assertEqual(score.payment.__wrapped__(base, win, reds, table, True, True), expected)

    def test_disabled_worker_does_not_use_native(self):
        base, win, reds, _ = next(requests(CLOSED[0]))
        with patch.object(rust_tiles, "decision_enabled", return_value=False), \
                patch.object(score, "_native_payment") as native:
            self.assertTrue(score.payment.__wrapped__(base, win, reds, score.Table(), True, True).points)
            native.assert_not_called()


@skipUnless(has_score(), "未构建原生番符计分库")
class NativeScore(TestCase):
    def compare(self, base, win, reds, table, tsumo, riichi):
        hand = score._material(base, win, reds, table.melds)
        self.assertIsNotNone(hand)
        expected = score._python_payment(hand, table, tsumo, riichi)
        self.assertEqual(score._native_payment(hand, table, tsumo, riichi), expected,
                         (base, win, reds, table, tsumo, riichi))
        return expected

    def test_all_reachable_yaku_and_ordering(self):
        seen = set()
        for pattern, calls in (*((p, ()) for p in CLOSED), *OPEN):
            for base, win, reds, melds in requests(pattern, calls):
                for dealer in (None, "left", "top", "right", "self"):
                    table = score.Table(melds, (3, 3, 12, 21, 30), dealer)
                    for tsumo, riichi in ((False, False), (True, True), (True, False)):
                        result = self.compare(base, win, reds, table, tsumo, riichi)
                        seen.update(result.yaku)
        self.assertEqual(set(score._YAKU), seen)

    def test_non_winning_and_excess_indicators(self):
        base, win, reds, _ = next(requests("123m 456p 779s 22m 567s"))
        self.assertEqual(self.compare(base, win, reds, score.Table(), True, False), score.Payment())
        base, win, reds, _ = next(requests(CLOSED[0]))
        table = score.Table(indicators=(3,) * 6)
        hand = score._material(base, win, reds, ())
        self.assertIsNone(score._native_payment(hand, table, False, True))
        with patch.object(rust_tiles, "decision_enabled", return_value=True):
            self.assertEqual(score.payment.__wrapped__(base, win, reds, table, False, True),
                             score._python_payment(hand, table, False, True))

    def test_native_backend_is_used_and_invalid_input_is_rejected(self):
        self.assertEqual((ctypes.sizeof(score._ScoreInput), ctypes.sizeof(score._Score)), (36, 24))
        fn = score._score_function(rust_tiles.backend.lib)
        self.assertEqual(fn(score._ScoreInput()).mask, (1 << 64) - 1)
        base, win, reds, _ = next(requests(CLOSED[0]))
        with patch.object(rust_tiles, "decision_enabled", return_value=True), \
                patch.object(score, "_python_payment", side_effect=AssertionError("应当由原生计分")):
            self.assertTrue(score.payment.__wrapped__(base, win, reds, score.Table(), True, True).points)

    def test_sampled_hands_with_retired_seats(self):
        for base, win, reds, table in hands(300, 302):
            for tsumo in (False, True):
                self.compare(base, win, reds, table, tsumo, False)
