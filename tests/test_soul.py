"""魂天第一阶段的固定牌例。离线测试，无游戏窗口。"""

from math import comb
from unittest import TestCase
from unittest.mock import Mock, patch

import calls_ai
import soul
import strategy as ai
import tiles
from position_ai import Position, Rival
from soul_score import Table, payment, red_tiles
from tactics import Tactics

PIN = "1m 2m 3m 4m 5m 6m 1p 2p 3p 4s 5s 2p 2p"
VALUE = [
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
CLOSE = [
    "1m",
    "2m",
    "3m",
    "4m",
    "5m",
    "7m",
    "7m",
    "1p",
    "2p",
    "3p",
    "6s",
    "7s",
    "9s",
    "9s",
]
POS = Position(dealer="left", count=0)


DEFAULT_TABLE = Table(dealer="left")


def score(hand, win="6s", table=DEFAULT_TABLE, tsumo=False, riichi=False):
    h = hand.split()
    return payment(
        tiles._parse(h)[1], tiles._IDS[win], red_tiles(h), table, tsumo, riichi
    )


class Scoring(TestCase):
    def test_pinfu_tsumo_ron_and_red(self):
        r = score(PIN)
        t = score(PIN, tsumo=True)
        self.assertEqual((r.han, r.fu, r.points), (1, 30, 1000))
        self.assertEqual((t.han, t.fu, t.points), (2, 20, 1500))
        d = score(PIN.replace("5m", "0m"), table=Table(indicators=(3,), dealer="left"))
        self.assertEqual((d.han, d.fu, d.points), (3, 30, 3900))
        self.assertEqual(score(PIN, riichi=True).points, 2000)
        self.assertEqual(score(PIN, table=Table(dealer="self")).points, 1500)
        self.assertEqual(
            score(PIN, table=Table(dealer="self"), tsumo=True).points, 2100
        )

    def test_shura_uses_rounded_payments_per_seat(self):
        for retired, expected in [(("right", "top"), 700), (("left", "top"), 400)]:
            table = Table(dealer="left", retired=retired, opponents=1)
            self.assertEqual(score(PIN, table=table, tsumo=True).points, expected)
            self.assertEqual(score(PIN, table=table).points, 1000)

    def test_special_hands(self):
        seven = score("1m 1m 3m 3m 2s 2s 6p 6p 2z 2z 5z 5z 7z", "7z")
        self.assertEqual((seven.han, seven.fu, seven.points), (2, 25, 1600))
        kokushi = score("1m 9m 1s 9s 1p 9p 1z 2z 3z 4z 5z 6z 6z", "7z")
        self.assertEqual(kokushi.points, 32000)

    def test_open_melds_and_no_yaku(self):
        h = "4m 5m 6m 1p 2p 3p 4s 5s 2p 2p"
        table = Table((("chi", ("3m", "1m", "2m")),), (3,), "left")
        self.assertFalse(score(h, table=table).points)  # 宝牌不提供役
        for kind, fu in (("ankan", 70), ("kan", 40), ("kakan", 40), ("pon", 30)):
            group = ("1z",) * (3 if kind == "pon" else 4)
            table = Table(((kind, group),), dealer="left")
            self.assertEqual(score(h, table=table).fu, fu)
            self.assertEqual(table.closed, kind == "ankan")
        table = Table((("chi", ("4m", "0m", "6m")),), dealer="left")
        self.assertEqual(score("2m 3m 4m 2p 3p 4p 4s 5s 2p 2p", table=table).han, 2)

    def test_seat_wind_only_when_confirmed(self):
        h = "4m 5m 6m 1p 2p 3p 4s 5s 2p 2p"
        melds = (("pon", ("2z",) * 3),)
        self.assertEqual(score(h, table=Table(melds)).points, 0)
        self.assertEqual(score(h, table=Table(melds, dealer="left")).points, 1000)


class Planning(TestCase):
    def test_old_levels_keep_their_decisions(self):
        self.assertEqual(ai.LEVELS, ("昏天", "浑天", "混天", "魂天", "大果模式"))
        self.assertEqual(CLOSE[tiles.shape_discards(CLOSE)[0]], "6s")
        self.assertEqual(CLOSE[ai.decide(CLOSE, "浑天").index], "1m")
        with patch.object(ai, "SEARCH_SECONDS", 5):
            self.assertIn(CLOSE[ai.decide(CLOSE, "混天").index], ("7m", "9s"))

    def test_better_value_on_equal_width(self):
        old = ai.decide(VALUE, ai.EXPERT, position=POS)
        d = ai.decide(VALUE, ai.SOUL, position=POS, riichi=True)
        self.assertEqual((VALUE[old.index], VALUE[d.index]), ("4m", "5m"))
        self.assertEqual((old.copies, d.copies), (6, 6))
        self.assertEqual({w[3] for w in d.forecast.waits}, {2000})
        forced = ai.decide(
            VALUE, ai.SOUL, allowed=[old.index], position=POS, riichi=True
        )
        self.assertEqual({w[3] for w in forced.forecast.waits}, {1300})

    def test_furiten_and_sent(self):
        d = ai.decide(
            VALUE, ai.SOUL, allowed=[4], river=["1m"], sent=["4m"], position=POS
        )
        self.assertTrue(d.furiten)
        self.assertTrue(all(not w[3] for w in d.forecast.waits))
        self.assertEqual(d.copies, 4)
        e = ai.decide(VALUE, ai.SOUL, allowed=[4], sent=["4m"], position=POS)
        self.assertFalse(e.furiten)
        self.assertEqual(e.copies, 6)
        self.assertEqual(sum(w[2] for w in e.forecast.waits), 5)

    def test_kanchan_upgrade_when_silent(self):
        hand = [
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
            "7s",
            "7s",
            "1z",
        ]
        silent = ai.decide(hand, ai.SOUL, position=POS, riichi=False)
        declared = ai.decide(hand, ai.SOUL, position=POS, riichi=True)
        self.assertIn("4m", silent.forecast.upgrades)
        self.assertFalse(declared.forecast.upgrades)
        self.assertGreater(silent.forecast.tsumo5, declared.forecast.tsumo5)

    # 将多步推进与直接和牌分开核算，防止同一条路径被重复累计。
    def test_probability_and_multistep(self):
        ready, win = soul.distribution([6], 122)
        self.assertAlmostEqual(ready, 1)
        self.assertAlmostEqual(win, 1 - comb(116, 5) / comb(122, 5))
        self.assertEqual(soul.distribution([0], 0), (1, 0))
        with patch.object(soul, "BUDGET", 5):
            d = ai.decide(CLOSE, ai.SOUL, position=POS)
            f = d.forecast
            self.assertTrue(0 < f.tsumo5 < f.ready3 < 1)
            self.assertTrue(f.upgrades)
            self.assertGreater(f.gain5, 0)
            self.assertIn(CLOSE[d.index], ("7m", "9s"))
            self.assertEqual(d, ai.decide(CLOSE, ai.SOUL, position=POS))
            far = [
                "7z",
                "4m",
                "6m",
                "1m",
                "6z",
                "7m",
                "1m",
                "5p",
                "3z",
                "1z",
                "5p",
                "3m",
                "7z",
                "5m",
            ]
            f = ai.decide(far, ai.SOUL, position=POS).forecast
            self.assertIn("七对子", f.routes)
            self.assertIn("混一色", f.routes)
            self.assertGreater(f.tsumo5, 0)

    def test_whole_layer_timeout_and_fold(self):
        with patch.object(soul, "BUDGET", 0):
            d = ai.decide(CLOSE, ai.SOUL)
            self.assertEqual(d, ai.decide(CLOSE, ai.SOUL, deep=False))
        p = Position((Rival("left", ("1z",), True),))
        h = [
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
        d = ai.decide(h, ai.SOUL, position=p)
        self.assertTrue(d.fold)
        self.assertEqual(h[d.index], "1z")

    def test_timeout_halfway_through_second_layer(self):
        original = soul.Search.project

        def interrupted(search, root, samples, upgrade):
            if not upgrade:
                return original(search, root, samples, upgrade)
            if getattr(search, "partial", False):
                raise TimeoutError
            search.partial = True
            return soul.Forecast(("未完成",), 1, 1, 999999, 100, (), 32)

        with (
            patch.object(soul, "BUDGET", 5),
            patch.object(soul.Search, "project", interrupted),
        ):
            d = ai.decide(CLOSE, ai.SOUL, position=POS)
        self.assertNotIn("未完成", d.forecast.routes)
        self.assertIn(CLOSE[d.index], ("7m", "9s"))

    def test_soul_riichi_restricted_to_bright_tiles(self):
        t = Tactics(ai.SOUL)
        t.hand = tuple(VALUE)
        t.xs = tuple(range(14))
        t.position = POS
        t.riichi_offer = True
        self.assertEqual(t.choose(Mock(first=0), t.xs, [2]), 2)

    def test_kakan_record_and_round_reset(self):
        t = Tactics(ai.SOUL)
        t.shown = ["1z"] * 3
        t.melds = [("pon", tuple(t.shown))]
        rest = ["4m", "5m", "6m", "1p", "2p", "3p", "4s", "5s", "2p", "2p"]
        t.kan = calls_ai.Call("kakan", ("1z",), tuple(rest))
        t.hand = tuple(rest + ["3z"])
        t.xs = tuple(range(11))
        with patch("play_read.hand", return_value=t.hand):
            self.assertTrue(t.commit_kan(None, t.xs))
        self.assertEqual(t.melds, [("kakan", ("1z",) * 4)])
        t.opened = True
        t.position = POS
        s = Mock(first=0)
        t.choose(s, t.xs)
        self.assertIsNotNone(t.decision.forecast)
        self.assertEqual(s.log.call_args.args[0], "soul")
        t.new_round()
        self.assertFalse(t.melds)
