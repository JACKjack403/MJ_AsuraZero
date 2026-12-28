"""新策略和操作层的离线回归，不创建游戏窗口。"""

from contextlib import ExitStack, nullcontext
from pathlib import Path
from queue import Queue
from random import Random
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import ANY, Mock, patch

import numpy as np

import buttons
import efficiency
import handlayout
import main
import panel
import runner
import strategy as ai
import tiles
from tactics import Tactics
from window import BASE, load

ORPHANS = "1m 5m 6m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z".split()
TWO = "1m 2m 3m 1p 2p 3p 1s 2s 3s 7s 8s 9s 5z 6z".split()
CLOSE = "1m 2m 3m 4m 5m 7m 7m 1p 2p 3p 6s 7s 9s 9s".split()
PON = "1m 2m 3m 4p 5p 6p 6s 7s 8s 1s 5z 5z 9m".split()
KAN = "1m 1m 1m 1m 2p 3p 4p 3s 4s 5s 9s 9s 6p 7p".split()


class Decisions(TestCase):
    # 用独立的向听算法核对花色缓存，避免用优化后的算法给自己生成期望值。
    def test_cached_suit_distance_matches_reference(self):
        rng = Random(425)
        for needed in range(5):
            for j in range(80):
                pool = list(range(34 if j % 2 else 9)) * 4
                hand = rng.sample(pool, needed * 3 + 1)
                c = tuple(hand.count(i) for i in range(34))
                self.assertEqual(efficiency.shanten(c, needed), tiles._shanten(c, needed))

    def test_two_shanten_search(self):
        hand = "7z 4m 6m 1m 6z 7m 1m 5p 3z 1z 5p 3m 7z 5m".split()
        with patch.object(ai, "SEARCH_SECONDS", 5):
            d = ai.decide(hand, ai.EXPERT)
        self.assertEqual(d.shanten, 2)
        self.assertGreater(d.future, 0)
        self.assertEqual(ai.decide(hand, ai.STANDARD).future, 0)

    def test_strong_official_preference_with_clear_exception(self):
        hand = "2m 3m 4m 4p 0p 6p 6s 7s 8s 5z 5z 3z 4z 9p".split()
        self.assertEqual(ai.exchange(hand), (11, 12, 13))
        self.assertEqual(ai.exchange(hand, (2, 12, 13)), (2, 12, 13))
        self.assertEqual(ai.exchange(hand, (0, 3, 6)), (11, 12, 13))
        self.assertEqual(ai.exchange(hand, (1, 1, 3)), ai.exchange(hand))

    def test_swap_from_real_tile_crops(self):
        hand = "2m 3m 4m 4p 0p 6p 6s 7s 8s 5z 5z 3z 4z 9p".split()
        for size in (13, 14):
            frame = np.zeros((562, 918, 3), np.uint8)
            for x, label in zip(main.v.SLOTS, hand[:size]):
                frame[469:540, x - 22 : x + 23] = load(
                    BASE / "samples" / "tiles" / (label + ".png")
                )
            if size == 13:
                self.assertFalse(handlayout.layout(frame))
            tactics = Tactics(ai.EXPERT)
            selected = tactics.swap(frame, main.v.SLOTS[:3])
            self.assertEqual(len(tactics.custom_swap), 3)
            self.assertEqual(tactics.pending(frame, selected), selected)
            self.assertEqual(Tactics(ai.STANDARD).swap(frame, main.v.SLOTS[:3]), main.v.SLOTS[:3])

    def test_orphans_does_not_drop_a_unique_honor(self):
        self.assertTrue(all(ORPHANS[i].endswith("z") for i in tiles.shape_discards(ORPHANS)))
        for mode in ai.LEVELS[1:]:
            d = ai.decide(ORPHANS, mode)
            self.assertEqual(d.shanten, 1)
            self.assertIn(ORPHANS[d.index], ["5m", "6m"])

    def test_compare_next_wait(self):
        first = ai.decide(CLOSE, ai.STANDARD)
        with patch.object(ai, "SEARCH_SECONDS", 5):
            second = ai.decide(CLOSE, ai.EXPERT)
        self.assertEqual(CLOSE[first.index], "1m")
        # 拆七万或九索的对子都能保留相同的两组两面。
        self.assertIn(CLOSE[second.index], ("7m", "9s"))
        self.assertEqual(second.outs, (2, 5, 22, 25))
        self.assertGreater(first.copies, second.copies)
        self.assertGreater(second.future, 0)
        with patch.object(ai, "SEARCH_SECONDS", 0):
            self.assertEqual(ai.decide(CLOSE, ai.EXPERT).future, 0)

    def test_furiten_and_bright_restriction(self):
        for mode in ai.LEVELS[1:]:
            d = ai.decide(TWO, mode, ["5z"])
            self.assertEqual(d.index, 12)
            self.assertFalse(d.furiten)
            d = ai.decide(TWO, mode, ["5z", "5z"], allowed=[13])
            self.assertEqual((d.index, d.copies, d.furiten), (13, 1, True))
            self.assertIsNone(ai.decide(TWO, mode, allowed=[]))

    def test_red_five_and_unreadable(self):
        hand = TWO[:-2] + ["0p", "5p"]
        for mode in ai.LEVELS[1:]:
            self.assertEqual(ai.decide(hand, mode, allowed=(12, 13)).index, 13)
            self.assertIsNone(ai.decide(["?"] + hand[1:], mode))
            self.assertIsNone(ai.decide(["3m"] * 14, mode))
            self.assertEqual(ai.decide(["0m", "7p"], mode, ["5m", "0m"], allowed=[1]).copies, 1)

    def test_shura_tsumo_and_sent_tiles(self):
        for n in (1, 2, 3):
            self.assertEqual(ai.shura_wait(6, False, n) - ai.shura_wait(6, True, n), 3)
            self.assertEqual(ai.shura_wait(6, True, n), n)
        d = ai.decide(ORPHANS, ai.EXPERT, sent=["1z", "2z", "3z"])
        self.assertEqual(d.copies, 37)
        # 送给别人的白板仍可荣和，也不算自己打过。
        white = ai.decide(TWO, ai.EXPERT, allowed=[13], sent=["5z"])
        self.assertFalse(white.furiten)
        self.assertEqual(white.copies, 3)
        self.assertLess(white.score, ai.decide(TWO, ai.EXPERT, allowed=[13]).score)

    def test_swap_keeps_groups(self):
        hand = "2m 3m 4m 4p 0p 6p 6s 7s 8s 5z 5z 3z 4z 9p".split()
        self.assertEqual(set(ai.exchange(hand)), {11, 12, 13})
        self.assertEqual(ai.exchange(["?"] + hand[1:]), ())

    def test_kan_preserves_waits(self):
        self.assertEqual(ai.concealed_kan(KAN), "1m")
        self.assertIsNone(ai.concealed_kan([x + "m" for x in "11112345678999"]))
        self.assertIsNone(ai.concealed_kan(["?"] + KAN[1:]))

    def test_pon_needs_yaku_and_progress(self):
        self.assertTrue(ai.pon_options(PON))
        self.assertFalse(ai.pon_options(["2z" if x == "5z" else x for x in PON]))
        self.assertFalse(ai.pon_options(PON[:-1] + ["1s"]))
        self.assertFalse(ai.pon_options("1m 2m 3m 4p 5p 6p 6s 7s 8s 5z 5z 6z 6z".split()))


class Integration(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.patch = self.stack.enter_context
        self.patch(patch.object(main, "OUT", Path(self.stack.enter_context(TemporaryDirectory()))))
        self.patch(patch.object(runner, "OUT", main.OUT))
        self.patch(patch("builtins.print"))
        self.patch(patch.object(main, "sleep"))
        self.w = Mock()
        self.s = main.Session(self.w, level=ai.EXPERT)
        self.s.seen = self.s.playing = True
        self.s.grab = 0
        self.s.on_table = Mock(return_value=True)
        for name in ("exchange", "final_ok", "round_ok"):
            self.patch(patch.object(main.v, name, return_value=False))
        self.patch(patch.object(main.v, "switches", return_value=[True, True, False, False]))
        self.own = self.patch(patch.object(main.v, "own", return_value=True))
        self.xs = list(range(100, 730, 45))
        self.layout = self.patch(patch("play_read.layout", return_value=self.xs))
        self.read = self.patch(patch("play_read.hand", return_value=tuple(ORPHANS)))
        self.buttons = self.patch(patch.object(main, "buttons", return_value={}))

    def test_panel_to_match(self):
        for level in ai.LEVELS:
            with (
                patch.object(runner, "exclusive", nullcontext),
                patch.object(runner, "Window") as win,
                patch.object(runner, "Match") as match,
                patch.object(runner, "warmup"),
            ):
                panel._worker(1, False, Event(), Queue(), False, level)
                self.assertEqual(match.call_args.args[-1], level)
                self.assertFalse(win.call_args.kwargs["random_mouse"])
        with patch.object(main, "OUT", main.OUT / "default"):
            self.assertIsNone(main.Session(self.w).tactics)
        with self.assertRaises(ValueError):
            runner.run(1, False, Event(), Mock(), level="bad")

    def test_low_clock_avoids_normal_delay(self):
        from countdown import Reading

        t = main.now()
        with patch("countdown.read", return_value=Reading(1, 20)):
            self.s.step(None, t, t - 0.03)
        self.assertTrue(self.s.urgent)
        self.assertIsNotNone(self.s.pending_discard)
        main.sleep.assert_not_called()

    def test_normal_discard_no_forecast_once_per_turn(self):
        with (
            patch("discard_priority.prepare") as original,
            patch("discard_priority.after_discard") as forecast,
        ):
            for t in (10, 10.18, 10.5):
                self.s.step(None, t, t - 0.1)
            original.assert_not_called()
            forecast.assert_not_called()
            self.read.assert_called_once()
            self.assertIn(self.w.click.call_args.args[0], self.xs[1:3])
            self.assertEqual(self.s.tactics.river, [])
            self.assertIsNotNone(self.s.pending_discard)
            with patch("turn_guard.Discard.confirmed", return_value=True):
                self.s.finish_turn()
            self.assertEqual(len(self.s.tactics.river), 1)
            self.s.clear_forecast(new_round=True)
            self.assertFalse(self.s.tactics.river)

    def test_switches_per_level(self):
        self.own.return_value = False
        for level in ai.LEVELS:
            with patch.object(main, "OUT", main.OUT / level):
                s = main.Session(self.w, level=level)
            s.seen = s.playing = True
            s.grab = 0
            s.on_table = Mock(return_value=True)
            main.v.switches.return_value = [True, True, level in ai.CALL_LEVELS, False]
            self.w.reset_mock()
            s.step(None, 10, 9.9)
            self.w.click.assert_not_called()
            s.step(None, 10.2, 10)
            self.w.click.assert_called_once_with(19, 345, verify=ANY)

    def test_kan_commit_after_replacement_draw(self):
        self.read.return_value = tuple(KAN)
        self.buttons.return_value = {"kan": (400, 410)}
        self.s.step(None, 10, 9.9)
        self.s.step(None, 10.2, 10)
        self.assertFalse(self.s.tactics.shown)
        self.w.click.assert_called_once_with(400, 410, verify=ANY)
        self.buttons.return_value = {}
        self.layout.return_value = self.xs[:11]
        self.s.step(None, main.now() + 1, 10.2)
        self.assertFalse(self.s.tactics.shown)  # 张数正确，旧手牌尚未换成岭上补张。
        self.read.return_value = (*KAN[4:], "4p")
        self.s.step(None, main.now() + 1.1, 10.3)
        self.assertEqual(self.s.tactics.shown, ["1m"] * 4)

    def test_riichi_bright_only(self):
        self.read.return_value = tuple(TWO)
        self.buttons.return_value = {"riichi": (400, 414)}
        self.s.step(None, 10, 9.9)
        self.s.step(None, 10.2, 10)
        self.buttons.return_value = {}
        with patch("main.bright_tiles", return_value=[self.xs[-1]]):
            self.s.step(None, main.now() + 1, 10.2)
        self.w.click.assert_called_with(self.xs[-1], 502, discard=True, verify=ANY)

    def test_failed_riichi_resumes(self):
        self.s.riichi_active = True
        self.s.step(None, 10, 9.9)
        self.s.step(None, 10.6, 10)
        self.w.click.assert_not_called()
        self.s.step(None, 11.4, 11.3)
        self.assertFalse(self.s.riichi_active)
        self.w.click.assert_called_once()

    def test_pon_verified_after_call(self):
        self.own.return_value = False
        self.layout.return_value = self.xs[:13]
        self.read.return_value = tuple(PON)
        with patch("play_read.buttons", return_value={"skip": (600, 410), "pon": (470, 410)}):
            self.s.step(None, 10, 9.9)
        self.w.click.assert_called_once_with(470, 410, verify=ANY)
        self.own.return_value = True
        self.layout.return_value = self.xs[:11]
        self.read.return_value = tuple(x for x in PON if x != "5z")
        self.s.step(None, 11, 10.9)
        self.s.step(None, 11.5, 11.4)
        self.assertEqual(self.s.tactics.shown, ["5z"] * 3)
        self.assertEqual(self.w.click.call_count, 2)

    def test_failed_reads_do_not_click(self):
        self.read.return_value = ("?",) * 14
        self.s.step(None, 10, 9.9)
        self.s.step(None, 10.4, 10.3)
        self.s.step(None, 11.7, 11.6)
        self.w.click.assert_not_called()
        self.read.return_value = tuple(ORPHANS)
        self.s.step(None, 12, 11.7)
        self.w.click.assert_called_once()

    def test_template_pon_opt_in(self):
        frame = np.zeros((562, 918, 3), np.uint8)
        for name, x in (("skip", 620), ("pon", 483)):
            b = load(BASE / "samples" / (name + ".png"))
            h, w = b.shape[:2]
            frame[414 - h // 2 : 414 - h // 2 + h, x - w // 2 : x - w // 2 + w] = b
        self.assertNotIn("pon", buttons.buttons(frame))
        self.assertEqual(buttons.buttons(frame, include_pon=True)["pon"], (483, 414))
