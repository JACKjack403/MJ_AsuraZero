"""用同一候选与桌面输入核对大果原生最终排序、山读、末巡和回退。"""

from dataclasses import replace
from importlib import util
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

from daguo import Attack
import daguo_reads
import daguo_table
import rust_attack
import rust_tiles
from soul import Entry, Forecast
from soul_defense import Choice
import soul_opponents
from soul_score import Table
from strategy import Decision, NAMES
from table_state import OTHERS, Position, Rival
import tiles


def binding():
    # 不改变主进程已选的计算路径，独立绑定一份接口用于对照。
    spec = util.spec_from_file_location("check_attack", rust_attack.__file__)
    module = util.module_from_spec(spec)
    with patch.object(rust_tiles, "decision_enabled", return_value=True):
        spec.loader.exec_module(module)
    return module


def battle(position, depth=1):
    hand = "0m 4m 8m 1z 5z 4p 5p 6p 2s 3s 4s 8s 8s 4s".split()
    ids, counts = tiles._parse(hand)
    slots = {t: i for i, t in enumerate(ids)}
    stock = tuple(4 - n for n in counts)
    return Attack(position, hand, slots, dict.fromkeys(slots, depth), stock, stock, False,
                  shown=(), melds=(), model=soul_opponents)


@skipUnless(rust_tiles.backend and hasattr(rust_tiles.backend.lib, "asura_attack_order"),
            "未构建原生大果计算库")
class NativeAttack(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rs = binding()

    def test_reads_and_remaining(self):
        rng = Random(1427)
        for i in range(100):
            def river():
                return tuple(rng.choices(NAMES, k=rng.randrange(24)))

            rivals = tuple(Rival(s, river(), groups=(("1m", "2m", "3m"), ("5m",) * 4))
                           for s in OTHERS)
            p = Position(rivals, river(), retired=OTHERS[:i % 3], own_called=("3z",) * (i % 6))
            held = tuple(rng.randrange(5) for _ in range(34))
            left = tuple(rng.randrange(5 - n) for n in held)
            stock = tuple(rng.randrange(n + 1) for n in left)
            local = river()
            melds = (("ankan", ("2z",) * 4),) if i % 2 else ()
            with patch.object(rust_attack, "_reads", None), patch.object(rust_attack, "_wall", None):
                old = daguo_reads.Reads(p, local, stock, left, held)
                expected = daguo_table.remaining(p, local, melds, discarding=bool(i % 2))
            self.assertEqual(self.rs.reads(p, local, stock, left, held),
                             (old.draw, old.ron, old.exposed))
            self.assertEqual(self.rs.remaining(p, local, melds, bool(i % 2)), expected)
        old.seat = 28
        old.exposed = True
        with patch.object(rust_attack, "_single", None):
            for i in range(34):
                for live in range(5):
                    self.assertEqual(self.rs.single(i, live, 28, True, True), old.single(i, live, True))

    def test_late_thresholds_and_mangan_hint(self):
        r = Rival("left", ("2m", "0m"), sideways=True, declaration="2m", passed=("6m",))
        pos = Position((Rival("right"), r, Rival("top")), dealer="left",
                       retired=("top", "right"), dora=(4, 6, 31, 31))
        hand = tuple("0m 4m 5m 8m 1z 5z 5z 5z 2s 3s 4s 8s 8s 4s".split())
        with patch.object(rust_attack, "_safe", None), patch.object(rust_attack, "_large", None):
            for gap in (0, 100, 2999, 3000, 5700, 5800, 9000):
                p = replace(pos, scores=(16000-gap, 40000, 31000, 16000))
                for wall in range(6):
                    for tile in ("5m", "0m", "6m", "7m", "5z", "3p"):
                        self.assertEqual(self.rs.endgame_safe(p, wall, tile),
                                         daguo_table.endgame_safe(p, wall, tile))
                table = Table.read(p, ())
                for i in range(len(hand)):
                    kept = hand[:i] + hand[i+1:]
                    self.assertEqual(self.rs.large_hint(table, p.scores, tiles._parse(kept)[1], kept, 14),
                                     daguo_table.large_hint(table, p.scores, hand, i, ()))

    def test_nonready_value_and_sorted_choices(self):
        rng = Random(2609)
        for index in range(160):
            rival = Rival("left", ("1z", "8m", "8s"), True, declaration="1z")
            pos = Position((rival,) if index % 2 else (), dealer="right", count=0, dora=(4,))
            depth = index % 5 + 1
            model = battle(pos, depth)
            options = []
            rows = []
            for i in range(10):
                entry = Entry(10, 5, 3, 0, 0, 1, 2800, 3600, 2*i, i, 3000*i)
                f = Forecast((), .2 + i/500, .07, rng.random() * 12, rng.random(), (),
                             index % 33, ron5=50., entry=entry if depth == 1 else None)
                d = Decision(i, depth, (), rng.randrange(5, 9), False, 60. + rng.random(),
                             forecast=f if index % 3 else None)
                options.append((d, False))
                with patch.object(rust_attack, "_value", None):
                    c = model._attack(d, False)
                self.assertEqual(self.rs.value(model, d), (c.gain, c.value, c.net))
                rows.append((d, c))
            self.check_order(model, rows, options)

    def check_order(self, model, rows, candidates):
        reference = rows[:]
        mode = model._rank(reference, candidates, ())
        got = self.rs.order(model, rows, candidates, False)
        self.assertEqual(got, (reference, mode))
        self.assertEqual(got, self.rs.order(model, rows, candidates, False))
        self.assertIsNone(self.rs.order(model, rows * 29, candidates, False))

    def test_stable_ready_order_and_original_slot(self):
        model = battle(Position(dealer="self", dora=(10,)), 0)
        rows, options = [], []
        for i in (0, 1, 2, 1, 3, 4, 5):
            for declare in (True, False):
                wait = ("4m", i + 1, 1, 2400, 3300, 2, 40, 3, 40,
                        ("Iipeiko",) if i == 1 else ("Chiitoitsu",))
                f = Forecast((), 1., .2, 300., 0., (), 1, waits=(wait,))
                d = Decision(i, 0, (), 7, False, 111., forecast=f)
                c = Choice(model.hand[i], "立直" if declare else "默听", 0., 0., 100.,
                           0., 0., 0., 100.)
                options.append((d, declare))
                rows.append((d, c))
        self.check_order(model, rows, options)
        model.locked = True
        self.check_order(model, rows, options)
        model.endgame_options = (replace(rows[0][0], index=7, copies=0),)
        self.assertEqual(self.rs.final(model, rows, {model.ids[7]}, 1), len(rows))
        self.assertEqual(self.rs.final(model, rows, {model.ids[7]}, 2), -1)
