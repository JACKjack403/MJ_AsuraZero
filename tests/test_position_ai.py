"""离线测牌桌接入、攻守和鸣牌。所有操作都用模拟窗口。"""

from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import ImageFont

import buttons
import calls_ai
import strategy as ai
from position_ai import Feed, Position, Rival
from river import SEATS, Board, Tile
from river_log import Journal, Observer
from tactics import Tactics

CHI = ("4m", "5m", "2p", "3p", "4p", "5s", "6s", "7s", "5z", "5z", "5z", "2s", "8m")
PON = ("1m", "2m", "3m", "4p", "5p", "6p", "6s", "7s", "8s", "1s", "5z", "5z", "9m")
KAN = ("1m", "2m", "3m", "4p", "5p", "6p", "6s", "7s", "1s", "1s", "5z", "5z", "5z")


def offered(code, seat="left"):
    return Position((Rival(seat, (code,)),), last=(seat, code, 1.0), count=0)


class TablePolicy(TestCase):
    def test_unseen_and_own_river_are_not_counted_twice(self):
        p = Position(
            (Rival("left", ("0m",), groups=(("5p", "5p", "0p"),)),),
            own=("5m",),
            own_called=("5p",),
            indicators=("5p",),
        )
        v = p.visible(["5m", "5p"], [])
        self.assertEqual((v[4], v[13]), (2, 4))
        self.assertEqual(ai._stock((0,) * 34, ["5m", "5p"], [], p)[13], 0)

    def test_effective_wait(self):
        hand = ["5z", "6z"]
        pos = Position((Rival("right", ("5z", "5z")),), indicators=("5z",))
        for level in (ai.STANDARD, ai.EXPERT):
            d = ai.decide(hand, level, position=pos)
            self.assertEqual((d.index, d.copies), (0, 3))
            self.assertFalse(d.furiten)

    def test_dora_retained(self):
        p = Position(dora=(31,))
        decision = ai.decide(["5z", "6z"], ai.EXPERT, position=p)
        self.assertEqual(decision.index, 1)

    def test_multi_threat_safety_and_retirement(self):
        left = Rival("left", ("1m", "8s", "5z"), True)
        other = Rival("top", ("1m", "6z"), True)
        p = Position((left, other))
        risk = p.danger((0,) * 34, p.visible([], []))
        self.assertEqual(risk[0], 0)
        self.assertGreater(risk[31], 0)
        retired = replace(p, retired=("top",), count=1)
        self.assertEqual(retired.danger((0,) * 34, retired.visible([], []))[31], 0)
        self.assertEqual(retired.visible([], []), p.visible([], []))
        estimated = replace(p, count=1)
        self.assertEqual(estimated.active, p.active)

    def test_suji_wall_and_open_threat(self):
        p = Position((Rival("left", ("4m",), True),))
        visible = p.visible([], [])
        danger = p.danger((0,) * 34, visible)
        self.assertLess(danger[0], danger[9])
        wall = p.danger((0,) * 34, visible[:10] + (4,) + visible[11:])
        self.assertLess(wall[9], danger[9])
        flush = Position((Rival("top", groups=(("3p", "4p", "5p"), ("5z",) * 3, ("8p",) * 3)),))
        self.assertGreater(flush.threat, 0.77)
        danger = flush.danger((0,) * 34, flush.visible([], []))
        self.assertGreater(danger[13], danger[4])

    def test_fold_can_trade_shanten_for_genbutsu(self):
        hand = ["1m", "3m", "4m", "1p", "4p", "6p", "7p", "1s", "4s", "6s", "8s", "1z", "1z", "4z"]
        p = Position((Rival("left", ("1z",), True),))
        d = ai.decide(hand, ai.EXPERT, position=p)
        self.assertTrue(d.fold)
        self.assertEqual(hand[d.index], "1z")
        self.assertFalse(ai.decide(hand, ai.EXPERT, position=replace(p, retired=("left",))).fold)
        self.assertFalse(ai.decide(hand, ai.STANDARD, position=p).fold)

    def test_shura_dealer_share_and_ron(self):
        p = Position(count=2, dealer="right", retired=("left", "right"))
        self.assertEqual(p.tsumo, 0.25)
        self.assertEqual(replace(p, retired=("left", "top")).tsumo, 0.5)
        self.assertAlmostEqual(replace(p, dealer="self").tsumo, 1 / 3)
        self.assertEqual(ai._wait_score(4, False, p) - ai._wait_score(4, True, p), 2)
        self.assertIn(30, p.honors)


class Calls(TestCase):
    def test_chi_only_from_left_unique_and_with_yaku(self):
        p = offered("6m")
        plan = calls_ai.response(CHI, {"chi"}, p, (), ())
        self.assertEqual(plan.forbidden, (5, 2))
        self.assertEqual(plan.meld, ("4m", "5m", "6m"))
        self.assertIsNone(calls_ai.response(CHI, {"chi"}, offered("6m", "top"), (), ()))
        self.assertIsNone(calls_ai.response(CHI, {"chi"}, replace(p, retired=("left",)), (), ()))
        self.assertIsNone(calls_ai.response(CHI[:-1] + ("7m",), {"chi"}, p, (), ()))
        no_yaku = ("4m", "5m", "1p", "2p", "3p", "5s", "6s", "7s", "1z", "2z", "3z", "2s", "8m")
        self.assertIsNone(calls_ai.response(no_yaku, {"chi"}, p, (), ()))

    def test_pon_and_kan(self):
        p = offered("5z")
        self.assertEqual(calls_ai.response(PON, {"pon"}, p, (), ()).kind, "pon")
        self.assertEqual(calls_ai.response(KAN, {"kan"}, p, (), ()).kind, "kan")
        threat = replace(p, rivals=p.rivals + (Rival("top", ("1z",), True),))
        self.assertIsNone(calls_ai.response(KAN, {"kan"}, threat, (), ()))
        self.assertIsNone(calls_ai.response(KAN, {"kan"}, p, ("5s",), ()))

    def test_added_kan_requires_real_replacement(self):
        t = Tactics(ai.EXPERT)
        t.shown = ["5z"] * 3
        t.pons = {31}
        h = KAN[:-2]
        t.kan = calls_ai.own_kan(h, [], t.shown, t.pons, Position(), True)
        self.assertEqual(t.kan.kind, "kakan")
        with patch("tactics._read", side_effect=[h, h[:-1] + ("9p",)]):
            self.assertFalse(t.commit_kan(None, list(range(11))))
            self.assertTrue(t.commit_kan(None, list(range(11))))
        self.assertEqual(t.shown, ["5z"] * 4)
        self.assertFalse(t.pons)

    def test_font_chi_is_opt_in(self):
        font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 34)
        mask = font.getmask("吃", mode="L", stroke_width=1)
        w, h = mask.size
        region = np.zeros((50, 100, 3), np.uint8)
        region[25 - h // 2 : 25 - h // 2 + h, 50 - w // 2 : 50 - w // 2 + w] = np.array(
            mask
        ).reshape(h, w, 1)
        self.assertEqual(buttons._read(region, calls=True), "chi")
        self.assertEqual(buttons._read(region), "other")

    def test_chi_commit_and_skip_unconfirmed(self):
        t = Tactics(ai.EXPERT)
        s = Mock(turn=None, zero=0, riichi_active=False)
        t.feed = Feed()
        opts = {"chi": (325, 414), "skip": (620, 414)}
        with (
            patch("tactics.buttons", return_value=opts),
            patch("tactics.layout", return_value=list(range(13))),
            patch("tactics._read", return_value=CHI),
        ):
            t.response(s, None, 1, [True, True, False])
            s.act.assert_not_called()
            t.position = offered("6m")
            t.response(s, None, 1.4, [True, True, False])
            s.act.assert_called_once_with(325, 414)
        self.assertFalse(t.shown)
        with (
            patch("tactics.layout", return_value=list(range(11))),
            patch("tactics._read", return_value=CHI[2:]),
        ):
            self.assertEqual(t.layout(None), list(range(11)))
        self.assertEqual(t.shown, ["4m", "5m", "6m"])
        self.assertEqual(t.blocked, (5, 2))
        t.new_round()
        with (
            patch("tactics.buttons", return_value=opts),
            patch("tactics.layout", return_value=list(range(13))),
        ):
            for time in (2.0, 3.2):
                t.response(s, None, time, [True, True, False])
        s.w.click.assert_called_once_with(620, 414)


class LiveFeed(TestCase):
    def test_snapshot_age_multiframe_and_round(self):
        with TemporaryDirectory() as d:
            journal = Journal(d)
            reader = SimpleNamespace(board=Board(459, 222, 0.717, 0.717), status="visible")
            frame = np.zeros((562, 918, 3), np.uint8)
            feed = Feed()

            def update(t, rows, number=1):
                journal.update(number, t, rows, status=reader.status)
                feed.publish(journal, frame, reader, t)
                return feed.read(number, t)

            rows = {s: [] for s in SEATS}
            self.assertIsNone(update(0, rows).last)
            rows = {**rows, "left": [Tile("5z", 0.98)]}
            self.assertIsNone(update(0.25, rows).last)
            self.assertEqual(update(0.5, rows).last, ("left", "5z", 0.25))
            self.assertIsNone(feed.read(1, 2))
            self.assertIsNone(feed.read(2, 0.5))
            reader.status = "effect"
            self.assertIsNone(update(0.75, None))
            reader.status = "visible"
            self.assertIsNone(update(1, rows).last)
            self.assertIsNone(update(1.25, rows, 2).last)

    def test_original_never_connects(self):
        with TemporaryDirectory() as d:
            observer = Observer(d, Mock())
            try:
                observer.connect(None)
                self.assertIsNone(observer.feed)
                tactics = Tactics(ai.EXPERT)
                observer.connect(tactics)
                self.assertIs(observer.feed, tactics.feed)
            finally:
                observer.close()
