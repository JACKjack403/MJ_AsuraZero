"""只检查离线牌理和合法位置。实战牌例来自 21:17 对局 361.414 秒碰二筒。"""

from unittest import TestCase
from unittest.mock import patch

from decision_core import Engine, Table
from decision_wait import fallback, fallback_index, protect_tenpai, tenpai_indices
from play_policy import NoCandidate, TurnPolicy
from table_state import Position, Rival
import strategy
import tiles


def hand(s):
    return tuple(s.split())


REST = hand("2m 3m 4m 6m 7m 8m 0p 5p 6s 6s 7s")
SHOWN = ("2p",) * 3
ALL = range(len(REST))
RIVER = hand("2z 3z 5z 6z 7z 9s 7s 1m 9m 1p 1z 7z 6m")
AFTER = Position((
    Rival("left", hand("4z 4s 5z 9p 1m 9m 6m 1s 3p 1s 5m 3z 8p"), called=("2p",)),
    Rival("top", hand("9p 8p 2z 3s 7z 2z 1z 8s 6z 4z 9m 1p 6z")),
    Rival("right", hand("4s 4z 5z 4p 9p 7z 1z 7m 3p 2m 8s 3z 7s"),
          groups=(hand("7s 6s 8s"),)),
), own=RIVER[:6] + RIVER[7:], own_called=("7s",), dealer="left", indicators=("4m",), dora=(4,))


class FastShape(TestCase):
    # 模拟碰牌后需要马上舍牌，核对快速分支仍保留有实际剩余张数的两面听。
    def test_pon_two_pin_keeps_live_two_sided_tenpai(self):
        args = dict(shown=SHOWN, river=RIVER, position=AFTER)
        with (patch("strategy.decide", side_effect=AssertionError),
              patch("strategy._second", side_effect=AssertionError)):
            # 舍六索听五八索（4+1），舍七索听五筒和六索（2+1）。二万不听。
            self.assertEqual(tenpai_indices(REST, ALL), {8, 9, 10})
            self.assertEqual(fallback_index(REST, ALL, AFTER.dora, **args), 8)
            self.assertEqual(protect_tenpai(REST, ALL, 0, **args), 8)
            self.assertEqual(fallback_index(REST, ALL, (), preferred=0, **args), 8)
            self.assertEqual(protect_tenpai(REST, ALL, 10, **args), 10)
            self.assertEqual(fallback_index(REST, ALL, (), preferred=9, **args), 9)
            policy = TurnPolicy(Table(strategy.SOUL, REST, **args), Engine())
            self.assertEqual(fallback(policy), 8)

    def test_exclusions_brightness_and_kuikae_are_hard_constraints(self):
        policy = TurnPolicy(Table(strategy.SOUL, REST, shown=SHOWN, blocked=(tiles._IDS["6s"],)),
                            Engine())
        self.assertEqual(fallback(policy), 10)
        self.assertEqual(fallback(policy, bright=(0, 8)), 0)
        with self.assertRaises(NoCandidate):
            fallback(policy, bright=(8, 9, 10), excluded={10})
        self.assertEqual(protect_tenpai(REST, (0, 9), 8), 9)
        self.assertIsNone(protect_tenpai(REST, (), 8))
        self.assertTrue(tenpai_indices(REST, ALL).isdisjoint(range(8)))
        self.assertFalse(tenpai_indices(REST, range(8)))

    def test_furiten_includes_called_and_exhausted_waits(self):
        for position in (Position(own=("5s",)), Position(own_called=("5s",)),
                         Position((Rival("right", ("5s",)*3),), own=("5s",))):
            with self.subTest(position=position):
                self.assertEqual(fallback_index(REST, ALL, (), shown=SHOWN, position=position), 10)
        self.assertEqual(fallback_index(REST, ALL, (), shown=SHOWN, river=("5s",)), 10)

    def test_two_sided_tie_unseen_copies_and_high_risk(self):
        def choose(rival):
            return fallback_index(REST, ALL, (), shown=SHOWN, position=Position((rival,)))
        # 都剩四张时选两面，少一张后改选双碰。对手立直时另有现物可听则保安全。
        self.assertEqual(choose(Rival("top", ("5s",)*2 + ("8s",)*2)), 8)
        self.assertEqual(choose(Rival("top", ("5s",)*3 + ("8s",)*2)), 10)
        self.assertEqual(choose(Rival("left", ("7s",), True)), 10)

    def test_only_one_wait_has_yaku_and_it_is_exhausted(self):
        h = hand("2m 3m 4m 6m 7m 8m 0p 5p 2s 2s 3s")
        # 一四索只有四索有断幺。赤五与宝牌都不能使一索有役。
        p = Position((Rival("top", ("4s",)*4),), dora=(tiles._IDS["1s"],))
        self.assertEqual(fallback_index(h, ALL, p.dora, shown=SHOWN, position=p), 10)

    def test_value_honor_can_give_one_side_of_a_shanpon_yaku(self):
        h = hand("2m 3m 4m 6m 7m 8m 2z 2z 6s 6s 7s")
        # 南为自风时舍七索的双碰仅南有役，比无役两面好。
        p = Position(dealer="left")
        self.assertEqual(fallback_index(h, ALL, (), shown=hand("1p 2p 3p"), position=p), 10)

    def test_open_added_and_concealed_kans_give_different_yaku(self):
        h = hand("2m 2m 2m 7p 7p 8p 4s 4s 4s 6s 6s")
        quad = ("1p",)*4
        # 明杠和加杠需打八筒保对对和。暗杠使六九筒两面也有三暗刻。
        for kind, index in (("kan", 5), ("kakan", 5), ("ankan", 3)):
            with self.subTest(kind=kind):
                groups = ((kind, quad),)
                self.assertEqual(fallback_index(h, ALL, (), melds=groups), index)
                self.assertEqual(protect_tenpai(h, ALL, 0, shown=quad, melds=groups), index)
                table = Table(strategy.SOUL, h, shown=quad, melds=groups)
                self.assertEqual(fallback(TurnPolicy(table, Engine())), index)

    def test_added_kan_can_be_recorded_after_another_meld(self):
        h = hand("7p 7p 8p 4s 4s 4s 6s 6s")
        # 第四张一筒在第二次碰牌之后才加杠，不能把它误切进另一组。
        shown = hand("1p 1p 1p 2m 2m 2m 1p")
        groups = (("kakan", ("1p",)*4), ("pon", ("2m",)*3))
        self.assertEqual(fallback_index(h, range(8), (), shown=shown, melds=groups), 2)

    def test_red_dora_and_tied_indices(self):
        h = hand("1m 2m 3m 0m 5m 7m 8m 9m 1s 2s 3s 6s 7s 8s")
        self.assertEqual(fallback_index(h, (3, 4), ()), 4)
        self.assertEqual(fallback_index(h, (3,), ()), 3)
        h = hand("1m 2m 3m 1p 2p 3p 1s 2s 3s 7s 8s 9s 1z 2z")
        self.assertEqual(fallback_index(h, range(14), (tiles._IDS["2z"],)), 12)

    def test_minimum_distance_unless_preserving_an_existing_defensive_plan(self):
        h = hand("1m 2m 3m 4m 5m 6m 7m 8m 9s 1s 5p 5p 6s 9p")
        self.assertFalse(tenpai_indices(h, range(14)))
        self.assertIn(fallback_index(h, range(14), ()), (8, 9, 12, 13))
        self.assertEqual(fallback_index(h, range(14), (), preferred=0), 0)
        self.assertEqual(protect_tenpai(h, range(14), 0), 0)
        self.assertEqual(fallback_index(h, (0, 8), (tiles._IDS["9s"],)), 8)

    def test_one_away_prefers_more_improving_tiles_without_deep_search(self):
        h = hand("5m 7m 9m 5p 6p 7p 9p 2s 3s 4s 5s 6s 7s 9s")
        # 同为一向听，打五万或九万剩 10 枚进张，打九筒或九索剩 17 枚。
        with (patch("strategy.decide", side_effect=AssertionError),
              patch("strategy._second", side_effect=AssertionError)):
            self.assertIn(fallback_index(h, range(14), ()), (6, 13))
        with patch("fast_shape._draws", side_effect=AssertionError):
            self.assertEqual(fallback_index(h, range(14), (), preferred=2), 2)
            self.assertEqual(fallback_index(h, (2,), ()), 2)

    def test_cached_draw_types_still_count_current_visible_copies(self):
        h = hand("2m 3m 6m 7m 8m 0p 5p 6s 6s 7s 9p")
        # 限定合法舍牌为六索、七索。六索剩一四万、五八索共 16 枚；
        # 七索剩一四万、五筒、六索共 12 枚。再见六张五八索后选七索。
        allowed = (7, 8, 9)
        p = Position((Rival("top", ("5s",)*3 + ("8s",)*3),))
        self.assertEqual(fallback_index(h, allowed, (), shown=SHOWN), 7)
        self.assertEqual(fallback_index(h, allowed, (), shown=SHOWN, position=p), 9)
        self.assertEqual(fallback_index(h, allowed, (), shown=SHOWN), 7)

    def test_partial_read_never_infers_tenpai_or_selects_unknown(self):
        h = ("?", "0m", "1z", "1z", "1z", "6m", "7z", "7z")
        with patch("efficiency.shanten", side_effect=AssertionError):
            self.assertFalse(tenpai_indices(h, range(8)))
            self.assertEqual(fallback_index(h, range(8), ()), 5)
            self.assertEqual(protect_tenpai(h, range(8), 0), 5)
            self.assertIsNone(fallback_index(h, (0,), ()))

    def test_seven_pairs_orphans_and_last_meld(self):
        for h in (hand("1m 1m 5m 5m 3p 3p 6p 6p 2s 2s 9s 9s 2z 4z"),
                  hand("1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z 5m"),
                  hand("3s 4s 7z 7z 1p"), hand("6z 7z")):
            with self.subTest(h=h):
                candidates = range(len(h))
                ready = frozenset(tiles.riichi_discards(h))
                self.assertEqual(tenpai_indices(h, candidates), ready)
                self.assertIn(fallback_index(h, candidates, ()), ready)
