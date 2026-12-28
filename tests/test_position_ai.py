"""离线测牌桌接入、攻守和鸣牌。所有操作都用模拟窗口。"""

from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import ANY, Mock, patch

import numpy as np
from PIL import ImageFont

import buttons
import calls_ai
import strategy as ai
from position_ai import Feed, Position, Rival, same_discard
from play_state import CallPrompt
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
        with patch("play_read.hand", side_effect=[h, h[:-1] + ("9p",)]):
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

    # 把选择鸣牌和确认副露分开验证，缺少来源证据时不能提前提交本地记录。
    def test_chi_commit_and_skip_unconfirmed(self):
        t = Tactics(ai.EXPERT)
        s = Mock(turn=None, zero=0, riichi_active=False)
        t.feed = Feed()
        opts = {"chi": (325, 414), "skip": (620, 414)}
        with (
            patch("play_read.buttons", return_value=opts),
            patch("play_read.layout", return_value=list(range(13))),
            patch("play_read.hand", return_value=CHI),
        ):
            t.position = offered("6m")
            t.response(s, None, 1.0, [True, True, False])
            s.act.assert_called_once_with(325, 414, verify=ANY)
            s.skip.assert_not_called()
        self.assertFalse(t.shown)
        with (
            patch("play_read.layout", return_value=list(range(11))),
            patch("play_read.hand", return_value=CHI[2:]),
        ):
            self.assertEqual(t.layout(None), list(range(11)))
        self.assertEqual(t.shown, ["4m", "5m", "6m"])
        self.assertEqual(t.blocked, (5, 2))
        t.new_round()
        with (
            patch("play_read.buttons", return_value=opts),
            patch("play_read.layout", return_value=list(range(13))),
        ):
            t.response(s, None, 2.0, [True, True, False])
        s.skip.assert_not_called()
        s.read_clock.assert_not_called()
        s.log.assert_called_with("call_pending", "对手最新舍牌尚未确认")

    def test_delayed_offer_is_not_declined_and_later_calls(self):
        for key, code, hand in (("pon", "5z", PON), ("chi", "6m", CHI), ("kan", "5z", KAN)):
            t = Tactics(ai.SOUL)
            s = Mock(turn=None, zero=0, riichi_active=False)
            t.feed = Feed()
            opts = {key: (483, 414), "skip": (620, 414)}
            with (
                patch("play_read.buttons", return_value=opts),
                patch("play_read.layout", side_effect=[[], list(range(13)), list(range(13))]),
                patch("play_read.hand", side_effect=[hand[:-1]+("?",), hand]),
            ):
                t.response(s, None, 1, [True, True, False])
                t.position = offered(code)
                for time in (1.6, 1.9):
                    t.response(s, None, time, [True, True, False])
                s.act.assert_not_called()
                t.response(s, None, 2.1, [True, True, False])
            s.skip.assert_not_called()
            s.act.assert_called_once_with(483, 414, verify=ANY)
            self.assertEqual(t.pending_call.kind, key)

    def test_missed_event_requires_two_consistent_turns(self):
        p = Position((Rival("left", ("6m",)), Rival("top", ()), Rival("right", ())))
        rows = {s: [] for s in SEATS}
        rows["left"] = [Tile("6m", .99)]
        for keys in ({"chi", "skip"}, {"pon", "skip"}, {"chi", "skip", "win"}):
            prompt = CallPrompt(0, frozenset(keys), p)
            self.assertIsNone(prompt.recover_call(p, 1, rows, "left"))
            self.assertIsNone(prompt.recover_call(p, 1.2, rows, None))
            self.assertIsNone(prompt.recover_call(p, 1.4, rows, "left"))
            self.assertIsNone(prompt.recover_call(p, 1.6, dict(rows, top=[Tile("1p", .99)]), "left"))
            self.assertIsNone(prompt.recover_call(p, 1.8, rows, "left"))
            self.assertIsNone(prompt.recover_call(p, 4.0, rows, "left"))
            found = prompt.recover_call(p, 4.2, rows, "left")
            if keys in ({"chi", "skip"}, {"pon", "skip"}):
                self.assertEqual(found.last, ("left", "6m", 4.2))
            else:
                self.assertIsNone(found)

    def test_missed_pon_rejects_lamp_change_and_unclear_target(self):
        p = Position((Rival("left", ("6m",)), Rival("top", ()), Rival("right", ("7p",))))
        rows = {"left": [Tile("6m", .99)], "top": [], "right": [Tile("7p", .99)], "self": []}
        prompt = CallPrompt(0, frozenset({"pon", "skip"}), p)
        self.assertIsNone(prompt.recover_call(p, 1, rows, "left"))
        self.assertIsNone(prompt.recover_call(p, 1.2, rows, "right"))
        unclear = dict(rows, right=[Tile("7p", .72)])
        self.assertIsNone(prompt.recover_call(p, 1.4, unclear, "right"))
        self.assertIsNone(prompt.recover_call(p, 1.6, rows, "right"))
        self.assertEqual(prompt.recover_call(p, 1.8, rows, "right").last, ("right", "7p", 1.8))

    def test_expired_event_stays_bound_to_same_prompt_only(self):
        t = Tactics(ai.SOUL)
        t.feed = Feed()
        s = Mock(turn=None, zero=0)
        opts = {"chi": (483, 414), "skip": (620, 414)}
        rows = {seat: [] for seat in SEATS}
        rows["left"] = [Tile("6m", .99)]
        s.act.side_effect = lambda x, y, verify: verify(None)
        with (patch("play_read.buttons", return_value=opts),
              patch("position_ai.Reader.read", return_value=rows),
              patch("play_read.layout", return_value=list(range(13))),
              patch("play_read.hand", side_effect=[CHI[:-1]+("?",), CHI, CHI])):
            t.position = offered("6m")
            t.response(s, None, 1.1, [True, True, False])
            t.position = replace(t.position, last=None)
            t.response(s, None, 4.0, [True, True, False])
            self.assertEqual(t.pending_call.kind, "chi")
            t.pending_call = None
            t.response(s, None, 6.0, [True, True, False])
            s.act.assert_called_once()
            s.skip.assert_not_called()

    def test_unreadable_and_inconsistent_offers_never_auto_skip(self):
        t = Tactics(ai.SOUL)
        s = Mock(turn=None, zero=0, riichi_active=False)
        t.feed = Feed()
        opts = {"pon": (483, 414), "skip": (620, 414)}
        with patch("play_read.buttons", return_value=opts), patch("play_read.layout", return_value=list(range(13))), \
                patch("play_read.hand", return_value=PON):
            for when in (1, 1.5, 5, 9):
                t.response(s, None, when, [True, True, False])
            s.log.assert_called_once_with("call_pending", "对手最新舍牌尚未确认")
            t.position = offered("3z")
            t.response(s, None, 9.5, [True, True, False])
            s.skip.assert_not_called()
            s.act.assert_not_called()
            opts["win"] = (346, 414)
            t.response(s, None, 9.6, [True, True, False])
            s.win.assert_called_once_with((346, 414))

    def test_unknown_recheck_never_authorizes_skip(self):
        p = offered("5z")
        rows = {seat: [] for seat in SEATS}
        with patch("position_ai.Reader.read", return_value=rows):
            rows["left"] = [Tile("?", .7)]
            self.assertFalse(same_discard(None, p))
            self.assertTrue(same_discard(None, p, confirmed_call=True))
            for row in ([], [Tile("1z", .99)], [Tile("1z", .99), Tile("?", .7)]):
                rows["left"] = row
                self.assertFalse(same_discard(None, p, confirmed_call=True))

    def test_first_frame_call_checks_new_discard_before_press(self):
        for changed in (False, True):
            t = Tactics(ai.EXPERT)
            t.feed = Feed()
            t.position = Position(tuple(Rival(s) for s in SEATS[:3]), count=0)
            s = Mock(turn=None, zero=0, riichi_active=False)
            s.act.side_effect = lambda x, y, verify: verify(None)
            rows = {seat: [] for seat in SEATS}
            first = {**rows, "left": [Tile("6m", .99)]}
            second = {**rows, "left": [Tile("2m", .99)]} if changed else first
            opts = {"chi": (483, 414), "skip": (620, 414)}
            with (
                patch("position_ai.Reader.read", side_effect=[first, second]),
                patch("play_read.buttons", return_value=opts),
                patch("play_read.layout", return_value=list(range(13))),
                patch("play_read.hand", return_value=CHI),
            ):
                t.response(s, None, 1, [True, True, False])
            s.act.assert_called_once()
            s.skip.assert_not_called()
            s.read_clock.assert_not_called()
            self.assertEqual(t.pending_call is None, changed)
            self.assertEqual(t.pending_claim is None, changed)
            self.assertEqual(s.log.call_args.args[0], "call_cancelled" if changed else "call")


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
