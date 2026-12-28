"""Electron 友人场故障回归。实战截图和日志只在本地读取。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import end_text
import play_read
import series
from tests.test_traditional import result
from window import load


RUNS = tuple(Path("out") / f"run_20261228_{stamp}" for stamp in ("180115_157356", "181035_306930"))


class ProgressCheck(TestCase):
    @skipUnless(all(len(list(run.glob("05*_result_button.jpg"))) == 5 for run in RUNS),
                "缺少本地友人场结算连续截图")
    def test_confirm_across_animation(self):
        for run in RUNS:
            frames = [load(path) for path in sorted(run.glob("05*_result_button.jpg"))]
            for before, latest in zip(frames, frames[1:]):
                check = end_text.ResultCheck(lambda _, target: target == (end_text.PROGRESS_OK, (833, 497)))
                self.assertTrue(check(before))
                self.assertTrue(check.unchanged(latest))
                check.verify = lambda *_: False
                self.assertFalse(check.unchanged(latest))

    def test_preserve_choices_progress_and_blank_guards(self):
        before = result(replay=False)
        check = end_text.ResultCheck(lambda *_: True)
        self.assertEqual(check.read(before)[0], end_text.PROGRESS_OK)
        animated = before.copy()
        animated[300:380, 555:600] = 170
        self.assertTrue(check.unchanged(animated))
        self.assertFalse(check.unchanged(result(replay=True)))
        for area in ((slice(200, 212), slice(420, 465)), (slice(195, 216), slice(490, 535)),
                     (slice(478, 518), slice(800, 870))):
            changed = animated.copy()
            changed[area] = 0
            self.assertFalse(check.unchanged(changed))
        check.result = end_text.PROGRESS_BLANK, (550, 455)
        self.assertFalse(check.unchanged(animated))


@skipUnless((RUNS[1] / "0182.55_frame.jpg").exists(), "缺少本地友人场立直截图")
class RiichiTurn(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.w = Mock(web_mode=True, electron=True, random_mouse=False)
        self.w.click.return_value = False
        with patch("main.OUT", Path(temp.name)):
            s = self.s = series.Match(self.w, False, Mock(), series.DAGUO)
        s.seen = s.playing = s.riichi_active = True
        s.first_board, s.index = s.zero, 1
        s.log = Mock()
        a, xs = play_read.offer_layout(load(RUNS[1] / "0173.70_frame.jpg"))
        s.tactics.remember_rest(a, xs, play_read.hand(a, xs, verify=True))
        self.assertNotIn("?", s.tactics.rest_image.labels)

    def feed(self, name, seconds=None):
        frame = load(RUNS[1] / name)
        t = self.s.zero + (float(name[:7]) if seconds is None else seconds)
        self.w.frame.return_value = frame
        with patch("main.now", return_value=t), patch("play_input.perf_counter", return_value=t):
            self.s.advance(frame, t, t - .1)

    def test_auto_discards_do_not_carry_over(self):
        s = self.s
        for name in ("0174.78_frame.jpg", "0175.76_draw.jpg", "0176.89_frame.jpg"):
            self.feed(name)
        self.assertIsNotNone(s.turn)
        self.feed("0178.00_frame.jpg")
        self.assertIsNone(s.turn)
        self.feed("0179.13_frame.jpg")
        self.feed("0180.36_discard.jpg")
        self.assertEqual(s.turn, s.zero + 180.36)
        self.feed("0181.43_frame.jpg")
        self.feed("0182.55_frame.jpg")
        self.assertIsNone(s.turn)
        self.assertTrue(s.riichi_active)
        self.assertFalse(s.wait_hint)
        self.w.click.assert_not_called()
        self.assertFalse({"manual_attention", "riichi_recheck", "decision_timeout"}.intersection(
            call.args[0] for call in s.log.call_args_list))

    def test_no_reset_with_clock_or_unread_rest(self):
        self.feed("0175.76_draw.jpg")
        self.s.short_turn.clock_seen = True
        self.feed("0176.89_frame.jpg")
        self.feed("0178.00_frame.jpg")
        self.s.short_turn.clock_seen = False
        with patch("series.read_hand", return_value=("?",) * 13):
            self.feed("0179.13_frame.jpg")
            self.feed("0179.13_frame.jpg", 179.3)
        self.assertEqual(self.s.turn, self.s.zero + 175.76)

    def test_continuous_draw_still_rechecks_manual_discard(self):
        self.feed("0175.76_draw.jpg")
        self.feed("0175.76_draw.jpg", 176.7)
        self.assertFalse(self.s.riichi_active)
        self.s.log.assert_any_call("riichi_recheck", "仍需手动出牌")
