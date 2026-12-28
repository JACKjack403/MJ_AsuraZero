"""对照实战反光帧、截断动画和不同明暗牌背，不接触桌面或游戏。"""

from pathlib import Path
from unittest import TestCase

import numpy as np

from discard_priority import reader
from handlayout import layout, tile_height
from play_read import drawn_layout, hand
from tests.test_turn_safety import HAND, XS, board
from turn_guard import Discard
import vision
from window import load


OUT = Path(__file__).resolve().parents[1] / "out"


def appearance(back, cloth, hover):
    a = board(hover=hover)
    original = a[446:464].copy()
    a[433:464] = cloth
    for x in XS:
        col = slice(x-22, x+23)
        if x == hover:
            a[446:464, col] = original[:, col]
            a[517:541, col] = cloth
        y = 446 if x == hover else 469
        a[y-5:y+4, col] = back
    return a


class HandStability(TestCase):
    # 皮肤变化可能让边框看起来像牌缝。先核对牌位数，避免整手读数错位。
    def test_skin_cannot_hide_or_add_a_slot(self):
        rng = np.random.default_rng(1701)
        patterned = rng.integers(90, 255, (9, 45, 3), dtype=np.uint8)
        for back, cloth in ((250, 252), ((22, 167, 247), 145), (patterned, 217), (219, 40)):
            for x in (None, *XS):
                with self.subTest(cloth=cloth, hover=x):
                    a = appearance(back, cloth, x)
                    self.assertEqual(vision.exchange_raised(a), [x] if x else [])
                    if x:
                        self.assertEqual(tile_height(a, x), 23)
                        self.assertTrue(Discard(XS, HAND, x).matches(a))
                    frame, xs = drawn_layout(a)
                    self.assertEqual(hand(frame, xs), HAND)

    def test_hovered_last_card_is_not_a_discard_even_when_lamp_is_dark(self):
        for size in (14, 11, 8, 5, 2):
            with self.subTest(size=size):
                xs = XS[:size]
                plan = Discard(xs, HAND[:size], xs[-1])
                frame = board(plan.hand, plan.pick)
                frame[263:273] = 0
                self.assertFalse(plan.remaining_matches(frame))
                self.assertFalse(plan.confirmed(frame))
                self.assertTrue(plan.remaining_matches(board(plan.hand[:-1])))

    def test_cursor_flare_over_right_seam_cannot_hide_a_hovered_draw(self):
        x = XS[-1]
        a = board(hover=x)
        # 录像 11248 帧的指针闪光沿牌身遮住右边，上方两侧仍可见。
        a[478:502, x+9:x+32] = 255
        self.assertIsNone(tile_height(a, x))
        self.assertFalse(layout(a, packed=(13,)))

    def test_textured_empty_draw_is_distinct_from_obscured_exchange_tile(self):
        a = appearance(222, 180, XS[4])
        rng = np.random.default_rng(421)
        a[433:541, 700:770] = rng.integers(170, 255, (108, 70, 3), dtype=np.uint8)
        self.assertEqual(vision.exchange_raised(a), [XS[4]])
        # 抹去两侧仍留下了落下的牌面，不能把它当作空位。
        x = XS[-1]
        a[469:540, x-19:x+20] = board()[469:540, x-19:x+20]
        self.assertIsNone(vision.exchange_raised(a))

    def test_left_occlusion_cannot_create_a_short_hand(self):
        a = board()
        a[460:540, :XS[2]+23] = 120
        self.assertFalse(layout(a))
        self.assertFalse(layout(a, packed=(10, 11)))
        self.assertFalse(drawn_layout(a, packed=(7, 10, 11, 13))[1])

    def test_unknown_or_covered_face_cannot_become_a_white_dragon(self):
        white = load(OUT.parent / "samples/tiles/5z.png")
        glare = np.full_like(white, 255)
        sleeve = np.full_like(white, (242, 232, 219))
        self.assertEqual(reader().read([glare, sleeve, white]), ["?", "?", "5z"])


class RealHands(TestCase):
    def shot(self, pattern):
        path = next(OUT.glob(pattern), None)
        if path is None:
            self.skipTest("本机未安装该组实战截图")
        return load(path)

    def test_red_five_reflection_never_changes_to_regular_five(self):
        a = self.shot("run_20261222_182536_*/0025.47_frame.jpg")
        self.assertEqual(hand(a, layout(a, packed=(13,))),
                         tuple("8m 9m 0p 7p 8p 9p 9p 4s 5s 9s 1z 3z 6z".split()))

    def test_both_sevens_under_a_diagonal_reflection(self):
        a = self.shot("run_20261222_154651_*/0002.85_frame.jpg")
        self.assertEqual(hand(a, layout(a, packed=(13,))),
                         tuple("2m 3m 4m 7m 7m 2p 4p 5p 6p 7p 7p 4s 4s".split()))

    def test_cursor_occlusion_preserves_slots_without_guessing(self):
        a = self.shot("replay/4320.jpg")
        self.assertFalse(layout(a, packed=(11,)))
        self.assertEqual(hand(a, layout(a, packed=(13,))),
                         tuple("? 6m 7m 7m 3p 4p 5p 4s 5s 6s 7s 8s 9s".split()))
