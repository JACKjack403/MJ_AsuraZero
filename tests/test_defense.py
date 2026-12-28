"""魂天攻守、逐家估值、跨玩家过牌时间关系与操作层。全程离线。"""

from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import soul_opponents as model
import strategy as ai
from position_ai import Feed, Position, Rival
from river import SEATS, Tile
from river_log import Journal
from tactics import Tactics

CHEAP = [
    "1m",
    "3m",
    "1p",
    "2p",
    "3p",
    "4p",
    "5p",
    "6p",
    "4s",
    "5s",
    "6s",
    "1z",
    "1z",
    "5m",
]
RICH = [
    "2m",
    "3m",
    "2p",
    "3p",
    "4p",
    "2s",
    "3s",
    "4s",
    "5s",
    "6s",
    "7s",
    "1z",
    "1z",
    "5m",
]
PIN = [
    "2m",
    "3m",
    "4m",
    "4m",
    "5m",
    "7m",
    "8m",
    "9m",
    "3p",
    "4p",
    "5p",
    "7p",
    "8p",
    "9p",
]
FAR = [
    "1m",
    "3m",
    "4m",
    "1p",
    "4p",
    "6p",
    "7p",
    "1s",
    "4s",
    "6s",
    "8s",
    "1z",
    "1z",
    "4z",
]
TABLE = Position(
    (Rival("left", ("1z",), True), Rival("top"), Rival("right")), count=0, dealer="left"
)
CALM = replace(TABLE, rivals=(Rival("left"), *TABLE.rivals[1:]))


class Opponents(TestCase):
    def test_timing_dealer_and_melds(self):
        early = Rival("left")
        late = Rival("left", ("2s", "3s", "4m", "3m") * 3)
        opened = replace(late, groups=(("4p", "0p", "6p"), ("5z",) * 3))
        self.assertLess(model.read(early, TABLE).ready, model.read(late, TABLE).ready)
        hand = model.read(opened, TABLE)
        self.assertGreater(hand.ready, model.read(late, TABLE).ready)
        self.assertEqual(hand.flush, 1)
        self.assertIn("明宝牌1枚", hand.signals)
        self.assertGreater(
            hand.points, model.read(opened, replace(TABLE, dealer="self")).points
        )
        self.assertGreater(
            model.read(opened, replace(TABLE, dora=(13,))).points, hand.points
        )
        east = model.read(Rival("left", groups=(("1z",) * 3,)), TABLE)
        self.assertIn("役牌2番", east.signals)

    def test_single_double_suji_wall_and_declaration(self):
        seen = [1] * 34

        def risk(row, declaration=None):
            r = model.read(Rival("left", row, True, declaration=declaration), TABLE)
            return model.conditional(4, r, seen)

        self.assertLess(risk(("2m", "8m")), risk(("2m",)))
        self.assertLess(risk(("2m",)), risk(()))
        self.assertGreater(risk(("4m",), "4m"), risk(("1p",), "1p"))
        before = risk(())
        seen[3] = 4
        self.assertTrue(0 < risk(()) < before)
        self.assertEqual(risk(("0m",)), 0)

    def test_risk_is_per_player(self):
        r = model.read(Rival("left", ("0m",), True), TABLE)
        other = model.read(Rival("top", ("3m",), True), TABLE)
        seen = [1] * 34
        v = model.risk(4, (r, other), seen, TABLE)
        self.assertEqual(v.by_seat[0][1], 0)
        self.assertGreater(v.by_seat[1][1], 0)
        self.assertAlmostEqual(v.chance, v.by_seat[1][1])
        self.assertGreater(model.risk(4, (r, other), seen, TABLE, True).loss, v.loss)
        self.assertGreater(
            model.risk(1, (r, other), seen, TABLE).loss,
            model.risk(1, (r,), seen, TABLE).loss,
        )

    def test_dragon_and_flush(self):
        dragons = model.read(Rival("left", groups=(("5z",) * 3, ("6z",) * 3)), TABLE)
        self.assertTrue(dragons.triplets)
        seen = [1] * 34
        self.assertGreater(
            model.risk(33, (dragons,), seen, TABLE).loss,
            model.risk(28, (dragons,), seen, TABLE).loss,
        )
        flush = model.read(
            Rival("top", groups=(("2m", "3m", "4m"), ("5z",) * 3)), TABLE
        )
        self.assertGreater(
            model.conditional(4, flush, seen), model.conditional(13, flush, seen)
        )

    # 未鸣牌的推断依赖弃牌顺序。只比较最后一张截图无法证明某家曾有机会通过。
    @patch("position_ai.dealer", return_value=None)
    def test_cross_player_pass_requires_order_and_next_discard(self, _):
        with TemporaryDirectory() as folder:
            journal = Journal(folder)
            feed = Feed(track_passes=True)
            reader = SimpleNamespace(board=None, status="visible")
            rows = {s: [] for s in SEATS}
            tick = 0

            def publish(number=1):
                nonlocal tick
                for _ in range(2):
                    tick += 0.25
                    journal.update(number, tick, rows)
                    feed.publish(journal, None, reader, tick)
                return feed.read(number, tick).rivals[0]

            rows["left"] = [Tile("3p", 0.98, True)]
            rows["top"] = [Tile("6p", 0.99)]
            self.assertFalse(publish().passed)
            rows["right"] = [Tile("0m", 0.98)]
            self.assertFalse(publish().passed)
            rows["self"] = [Tile("7z", 0.97)]
            result = publish()
            self.assertEqual(result.passed, ("0m",))
            self.assertEqual(result.declaration, "3p")
            self.assertNotIn(4, result.safe)
            self.assertLess(
                model.conditional(4, model.read(result, TABLE), [1] * 34), 0.02
            )
            rows["top"] += [Tile("7p", 0.98)]
            rows["self"] += [Tile("4z", 0.98)]
            self.assertFalse(publish().passed)
            rows["top"] += [Tile("8p", 0.99)]
            publish()
            rows["right"] += [Tile("9p", 0.99)]
            self.assertTrue(publish().passed)
            self.assertFalse(publish(2).passed)


class Decisions(TestCase):
    def test_tenpai_can_fold_then_push_with_value(self):
        low = ai.decide(CHEAP, ai.SOUL, position=TABLE, riichi=True)
        self.assertTrue(low.fold)
        self.assertEqual(CHEAP[low.index], "1z")
        self.assertEqual(low.plan.mode, "迂回防守")
        self.assertEqual(low.plan.reserve, 1)
        high = ai.decide(
            CHEAP, ai.SOUL, position=replace(TABLE, dora=(9, 10, 11, 12)), riichi=True
        )
        self.assertFalse(high.fold)
        self.assertEqual(high.plan.mode, "进攻")
        self.assertGreater(high.plan.chosen.gain, high.plan.chosen.loss)
        self.assertFalse(ai.decide(RICH, ai.SOUL, position=TABLE, riichi=True).fold)
        self.assertEqual(ai.decide(FAR, ai.SOUL, position=TABLE).plan.mode, "弃和")
        for level in (ai.EXPERT, ai.STANDARD):
            d = ai.decide(CHEAP, level, position=TABLE)
            self.assertFalse(d.fold)
            self.assertIsNone(d.plan)

    def test_compare_dama_and_riichi(self):
        d = ai.decide(PIN, ai.SOUL, position=TABLE, riichi=True)
        self.assertFalse(d.plan.declare)
        self.assertEqual(d.plan.chosen.action, "默听")
        self.assertTrue(
            any(c.action == "立直" and c.lock_cost > 0 for c in d.plan.alternatives)
        )
        self.assertTrue(
            ai.decide(PIN, ai.SOUL, position=CALM, riichi=True).plan.declare
        )
        poor = replace(CALM, scores=(20000, 20000, 20000, 800))
        self.assertFalse(
            ai.decide(PIN, ai.SOUL, position=poor, riichi=True).plan.declare
        )
        d = ai.decide(
            PIN, ai.SOUL, position=CALM, river=("1m",), allowed=[4], riichi=True
        )
        self.assertTrue(d.furiten)
        self.assertFalse(d.plan.declare)
        self.assertFalse(
            ai.decide(PIN, ai.SOUL, position=CALM, riichi=False).plan.declare
        )

    def test_confirmed_riichi_and_legal_discards(self):
        d = ai.decide(
            CHEAP, ai.SOUL, position=TABLE, allowed=[13], riichi=True, locked=True
        )
        self.assertTrue(d.plan.declare)
        self.assertFalse(d.fold)
        self.assertEqual(d.index, 13)
        d = ai.decide(CHEAP, ai.SOUL, position=TABLE, allowed=[0, 13], riichi=True)
        self.assertIn(d.index, (0, 13))
        self.assertFalse(d.fold)

    def test_retirement_and_lost_snapshot(self):
        p = replace(TABLE, retired=("left",), count=1)
        d = ai.decide(CHEAP, ai.SOUL, position=p, riichi=True)
        self.assertFalse(d.fold)
        self.assertEqual({r.seat for r in d.plan.rivals}, {"top", "right"})
        self.assertIsNone(ai.decide(CHEAP, ai.SOUL).plan)
        self.assertFalse(ai.decide(CHEAP, ai.SOUL).fold)

    def test_integration_decline_then_discard_and_log(self):
        t = Tactics(ai.SOUL)
        t.hand, t.xs = tuple(CHEAP), tuple(range(14))
        t.position = TABLE
        s = Mock(turn=0, first=0, riichi_active=False)
        opts = {"riichi": (1, 2), "skip": (3, 4)}
        self.assertTrue(t.prepare(s, None, 1, t.xs, opts))
        s.skip.assert_called_once_with((3, 4))
        self.assertEqual([call.args[0] for call in s.log.call_args_list], ["soul_riichi", "skip"])
        with patch("play_read.hand", return_value=tuple(CHEAP)):
            self.assertFalse(t.prepare(s, None, 2, tuple(range(14)), {}))
        picked = t.choose(s, t.xs)
        self.assertEqual(CHEAP[picked], "1z")
        rows = dict(call.args for call in s.log.call_args_list)
        self.assertEqual(rows["soul_defense"]["mode"], "迂回防守")
