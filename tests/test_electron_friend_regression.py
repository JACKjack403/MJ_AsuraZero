"""Electron 友人场故障回归。实战截图和日志只在本地读取。"""

import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import end_text
import play_read
import series
from decision_log import restore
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

    # 即使历史余牌吻合，只要倒计时还在或本帧读数不完整，就不能据此清除等待状态。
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


@skipUnless(all((RUNS[1] / name).is_file() for name in
                ("events.csv", "decisions.jsonl", "0058.45_riichi.jpg")), "缺少本地立直复核记录")
class RiichiRetry(TestCase):
    def setUp(self):
        run = RUNS[1]
        with (run / "events.csv").open(encoding="utf-8-sig") as events:
            actions = [(row["event"], row["info"]) for row in csv.DictReader(events)
                       if 58 < float(row["elapsed_s"]) < 59]
        self.assertIn(("options", "识别到立直、跳过"), actions)
        self.assertIn(("special_cancelled", "riichi"), actions)
        with (run / "decisions.jsonl").open(encoding="utf-8-sig") as records:
            before, self.after = [restore(d).table for d in map(json.loads, records)
                                  if d["request"]["kind"] == "discard" and 58 < d["elapsed_s"] < 59]
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        w = Mock(web_mode=True, electron=True, random_mouse=False)
        with patch("main.OUT", Path(temp.name)):
            s = self.s = series.Match(w, False, Mock(), series.DAGUO)
        s.seen = s.playing = True
        s.first = s.turn = perf_counter() - .25
        t = self.t = s.tactics
        t.river, t.position = list(before.river), before.position
        self.frame, self.xs = play_read.drawn_layout(load(run / "0058.45_riichi.jpg"))
        self.assertEqual(play_read.hand(self.frame, self.xs, verify=True), before.hand)
        # 按钮事件来自原始帧日志。压缩存图只用于复读手牌，不能据此授权点击。
        self.opts = {"riichi": (483, 414), "skip": (620, 414)}
        s.prompt_options = tuple(self.opts)
        s.skip = Mock(return_value=True)
        self.assertFalse(self.prepare(.15))
        self.original = t.decision
        self.assertTrue(self.original.plan.declare)
        s.act = lambda *args, verify: verify(self.frame)
        with patch("main.buttons", return_value=dict(self.opts, uncertain=(209, 414))):
            self.assertFalse(s.special("riichi", self.opts["riichi"]))
        self.assertFalse(s.prompt_sent("riichi"))
        t.update_position(self.after.position, 58.846, locked=False)
        t.search_deadline = 0.

    def prepare(self, elapsed):
        return self.t.prepare(self.s, self.frame, self.s.turn + elapsed, self.xs, self.opts.copy())

    def test_fresh_result_and_mandatory_recheck(self):
        s, t = self.s, self.t
        self.assertFalse(self.prepare(.55))
        self.assertIsNot(t.decision, self.original)
        self.assertEqual(t._soul_cache[0], self.after)
        self.assertTrue(t.decision.plan.declare and t.decision.plan.waits_scored)
        self.assertEqual(t.hand[t.decision.index], "6m")
        self.assertEqual(t.search_deadline, 0.)
        s.skip.assert_not_called()
        with patch("main.buttons", return_value=dict(self.opts, kan=(346, 414))):
            self.assertFalse(s.special("riichi", self.opts["riichi"]))
        self.assertFalse(s.prompt_sent("riichi"))
        self.assertFalse(t._riichi_retry)

    def test_matching_recheck_accepts_only_one_send(self):
        self.assertFalse(self.prepare(.55))
        with patch("main.buttons", return_value=self.opts):
            self.assertTrue(self.s.special("riichi", self.opts["riichi"]))
            self.assertFalse(self.s.special("riichi", self.opts["riichi"]))
        self.assertEqual(self.s.prompt_probes["riichi"][:2], (2, 1))

    def test_short_budget_keeps_fallback(self):
        self.s.short_turn.limit = perf_counter() + .08
        self.assertTrue(self.prepare(.55))
        self.s.skip.assert_called_once()
        self.assertEqual(self.t.search_deadline, 0.)

    def test_changed_declaration_is_not_an_ordinary_append(self):
        left, *others = self.after.position.rivals
        self.t.position = replace(self.after.position, rivals=(replace(left, sideways=True), *others))
        self.assertTrue(self.prepare(.55))
        self.s.skip.assert_called_once()
        self.assertFalse(self.t._riichi_retry)
