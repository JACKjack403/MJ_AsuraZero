"""保留座位次序、概率累加次序、原牌位和随机同分候选。"""
from dataclasses import replace
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

from daguo_table import Flow
import rust_table
import rust_tiles
import soul_endgame
import soul_opponents
import soul_sim
import tiles
from table_state import OTHERS, Position, Rival


def compare_order(count):
    if rust_tiles._order is None:
        raise AssertionError("昏天原生分组不可用")
    rng = Random(626)
    names = tuple(tiles._IDS)[:34]
    for j in range(count):
        size = tiles._HAND_SIZES[j % 5]
        choices = (names, names[:9], names[27:])[j // 5 % 3] * 4
        hand = rng.sample(choices, size)
        for k, tile in enumerate(hand):
            if tile.startswith("5") and tile[1] != "z" and rng.random() < .5:
                hand[k] = "0" + tile[1]
        for k in range(min(size - 1, j % 10 if j % 10 <= 2 else 0)):
            hand[k] = "?"
        discards = rng.sample(names, j % 19)
        ids, _ = tiles._parse(hand)
        actual = rust_tiles.order(hand, ids, {tiles._IDS[t] for t in discards})
        with patch.object(rust_tiles, "_order", None):
            expected = tiles.discard_order(hand, discards)
        if expected != actual:
            raise AssertionError((j, hand, expected, actual))


class Original(TestCase):
    @skipUnless(rust_tiles._order, "未开启原生分组")
    def test_ordered_groups(self):
        compare_order(400)

    def test_out_of_range_or_repeated_index_falls_back(self):
        for masks in ((1, 1), (1, 4), (0, 2)):
            with patch.object(rust_tiles, "_order", lambda _: rust_tiles._Groups(2, masks)):
                self.assertIsNone(rust_tiles.order(("1m", "2m"), (0, 1), set()))


@skipUnless(rust_table._risks, "使用 ASURA_DECISION_WORKER=1 验证隔离计算")
class TableParity(TestCase):
    def setUp(self):
        self.rng = Random(7260)
        self.pos = Position((Rival("left", ("1z", "2s", "3p"), True, declaration="3p",
                                   passed=("5p", "1s")),
                             Rival("top", ("2p",), groups=(("5z",)*3, ("6z",)*3)),
                             Rival("right", ("1s",)*8, groups=(("1m", "2m", "3m"),)*2)),
                            dealer="right", dora=(13, 13, 33, 27), scores=(0, 30100, 29900, 30000))
        self.rivals = tuple(soul_opponents.read(r, self.pos) for r in self.pos.active)

    def test_all_seats_and_ron_premiums(self):
        for _ in range(40):
            seen = tuple(self.rng.randrange(5) for _ in range(34))
            for red in (False, True):
                actual = rust_table.risk_batch(self.rivals, seen, self.pos.dora, "right", red)
                with patch.object(rust_table, "_risks", None):
                    for i, row in enumerate(actual):
                        self.assertEqual(soul_opponents.Risk(*row),
                                         soul_opponents.risk(i, self.rivals, seen, self.pos, red))
            visible = (0,) * 34
            with patch.object(rust_table, "_risks", None):
                expected = self.pos.danger(seen, visible)
            self.assertEqual(self.pos.danger(seen, visible), expected)

    def test_wall_and_tsumo_paths(self):
        for n in range(4):
            model = Flow(replace(self.pos, count=n), 57)
            for flow in (model, model.after_draw(), model.after_draw(same_window=True)):
                outs = [(7, 2.7, 3000, 1.), (12, .9, 5600, 2.), (14, 1.8, 7800, 3.)]
                actual = rust_table.income(flow, outs, 2.53, 7456., 77)
                with patch.object(flow, "_native", None):
                    self.assertEqual(actual, flow.income(outs, 2.53, 7456., 77))

    def test_retirement_combinations(self):
        for n in range(4):
            for count in range(n+1):
                for scores in ((), self.pos.scores):
                    args = self.rivals[:n], count, scores
                    with patch.object(rust_table, "_draw", None):
                        expected = soul_endgame.draw_values(*args)
                    self.assertEqual(rust_table.draw(*args, (*OTHERS, "self")), expected)

    def test_two_rounds(self):
        for i in range(150):
            pool = self.rng.sample(list(range(34))*4, 47)
            seats = tuple(j for j in range(3) if (i+1) & (1<<j))
            world = soul_sim.World(tuple(tuple(pool[j*13:(j+1)*13]) for j in range(3)),
                                   tuple(pool[39:39+i%9]), seats)
            with patch.object(rust_table, "_sim", None):
                expected = soul_sim.simulate(world, float("inf"))
            self.assertEqual(soul_sim.simulate(world, float("inf")), expected)
