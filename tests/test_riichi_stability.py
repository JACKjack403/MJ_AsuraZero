"""立直按钮、选牌、按下前复核和余牌确认。离线读取留档，所有输入只发给替身。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import play_read
import strategy
import tiles
import vision
from handlayout import bright_tiles, layout
from series import Match
from test_turn_safety import XS, board
from tools.check_web import stamp
from turn_guard import Discard
from window import load


RUN = Path(__file__).resolve().parents[1] / "out" / "run_20261222_194823_300953"
HAND = tuple("1m 2m 3m 3m 4m 0m 6m 7m 8p 9p 1s 1s 1s 4m".split())


class OfflineMatch(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.w = Mock(web_mode=True, random_mouse=False)
        with patch("main.OUT", Path(folder.name)):
            self.s = Match(self.w, False, Mock(), strategy.SOUL)
        self.s.playing = self.s.seen = True
        self.s.first_board = self.s.zero
        self.s.index = 5

    def tick(self, frame, dt):
        now = self.s.zero + dt
        with patch("main.now", return_value=now), patch("play_input.perf_counter", return_value=now):
            self.s.advance(frame, now, now - .08)


class RiichiTransitions(OfflineMatch):
    def setUp(self):
        super().setUp()
        s = self.s
        s.declared = XS
        s.turn = s.first = s.last_light = s.zero
        s.last_special = s.special_started = s.zero + .7
        s.recovery.shorten(s.special_started + 2.5)
        s.tactics.hand, s.tactics.xs = HAND, XS
        s.riichi_choice = XS[2]

    def test_transition_may_hide_both_arrow_and_tiles(self):
        a = board(())
        for dt in (.76, .84, 1.24):
            self.tick(a, dt)
        self.assertEqual(self.s.declared, XS)
        self.assertEqual(self.s.turn, self.s.zero)
        self.assertEqual(self.s.tactics.hand, HAND)
        self.w.click.assert_not_called()

    def test_faded_return_or_dark_target_vetoes_discard(self):
        plan = Discard(XS, HAND, XS[2], True)
        a = board(HAND)
        with patch("turn_guard.bright_tiles", return_value=[XS[2]]):
            self.assertFalse(plan.matches(a))
            stamp(a, "bright_return", 663, 405)
            self.assertTrue(plan.matches(a))
            self.assertFalse(Discard(XS, HAND, XS[2]).matches(a))
        with patch("turn_guard.bright_tiles", return_value=[XS[3]]):
            self.assertFalse(plan.matches(a))

    def test_spurious_highlight_cannot_authorize_non_tenpai_discard(self):
        a = board(HAND)
        stamp(a, "bright_return", 663, 405)
        self.w.click.side_effect = lambda *args, verify, **kw: verify(a)
        with patch("turn_guard.bright_tiles", return_value=[XS[5]]):
            self.assertFalse(self.s.click_discard(XS, XS[5], bright=[XS[5]]))
        self.assertIsNone(self.s.sent_discard)

    def test_no_back_for_a_single_unread_frame_or_retry_after_cancellation(self):
        a = board(HAND)
        stamp(a, "bright_return", 663, 405)
        self.w.click.side_effect = lambda *args, verify, **kw: verify(a)
        with patch("main.bright_tiles", return_value=[]):
            for dt in (2.1, 2.6, 3.4):
                self.tick(a, dt)
                self.assertFalse(self.s.wait_hint)
            self.w.click.assert_not_called()
            self.tick(a, 4.1)
        with patch("main.bright_tiles", return_value=[XS[2]]):
            for dt in (4.3, 4.9, 5.7, 6.5):
                self.tick(a, dt)
        self.w.click.assert_called_once()
        self.assertEqual(self.w.click.call_args.args, (689, 427))
        self.assertTrue(self.s.riichi_cancelled)
        self.assertIsNone(self.s.sent_discard)


@skipUnless((RUN / "0519.04_frame.jpg").is_file(), "本机未保留 19:48 对局立直现场")
class RecordedRiichi(OfflineMatch):
    def test_all_recorded_selection_frames(self):
        draw = load(RUN / "0493.73_riichi.jpg")
        xs = tuple(layout(draw))
        self.assertEqual(play_read.hand(draw, xs), HAND)
        legal = [xs[i] for i in tiles.riichi_discards(HAND)]
        self.assertEqual(legal, [219, 264])
        seen, dark = 0, []
        for path in sorted(RUN.glob("*_frame.jpg")):
            if not "0494.88" <= path.name[:7] <= "0517.19":
                continue
            with self.subTest(path=path.name):
                a = load(path)
                self.assertTrue(vision.choosing_discard(a))
                self.assertEqual(bright_tiles(a, xs), legal)
                seen += 1
                lit = vision.own(a)
                if not lit:
                    dark.append(path.name[:7])
                for x in legal:
                    self.assertEqual(Discard(xs, HAND, x, True).matches(a), lit)
        self.assertEqual(seen, 21)
        self.assertEqual(dark, ["0498.23", "0499.34", "0507.16", "0508.29", "0517.19"])
        fading = load(RUN / "0517.89_draw.jpg")
        self.assertFalse(vision.choosing_discard(fading))
        self.assertFalse(Discard(xs, HAND, legal[0], True).matches(fading))

    # 宣言后的灯光变化可能早于亮牌显示。检查选牌和余牌回执是否仍对应同一巡。
    def test_pulsing_lamp_then_guarded_choice_and_feedback(self):
        def press(x, y, *, verify, **kwargs):
            self.assertIn((x, y), ((483, 414), (219, 502)))
            if y == 414:
                return verify(load(RUN / "0493.73_riichi.jpg"))
            self.assertTrue(kwargs["discard"])
            return verify(load(RUN / "0496.00_frame.jpg"))

        self.w.click.side_effect = press
        self.tick(load(RUN / "0493.54_draw.jpg"), 0)
        self.tick(load(RUN / "0493.73_riichi.jpg"), .19)
        self.assertTrue(self.s.declared)
        # 494.324 秒没有留图，在原来的间隔插入同一选牌界面的两张真实暗帧。
        for dt, name in ((.70, "0498.23"), (.78, "0499.34")):
            self.tick(load(RUN / (name + "_frame.jpg")), dt)
            self.assertEqual(self.s.tactics.hand, HAND)
            self.assertEqual(self.w.click.call_count, 1)
        self.tick(load(RUN / "0494.88_frame.jpg"), 1.34)
        self.assertTrue(self.s.sent_discard.riichi)
        self.assertEqual(self.s.sent_discard.tile, "3m")
        self.assertFalse(self.s.tactics.river)
        self.assertFalse(self.s.wait_hint)
        self.tick(load(RUN / "0519.04_frame.jpg"), 2.1)
        self.assertEqual(self.s.tactics.river, ["3m"])
        self.assertTrue(self.s.riichi_active)
        self.assertIsNone(self.s.sent_discard)
        self.assertEqual(self.w.click.call_count, 2)

    def test_manual_selection_is_never_adopted_or_reported_as_unread(self):
        for dt, key in ((0, "0494.88"), (2.7, "0496.00"), (4.1, "0498.23"), (5, "0500.46")):
            self.tick(load(RUN / (key + "_frame.jpg")), dt)
            self.assertFalse(self.s.wait_hint)
            self.assertFalse(self.s.declared)
        self.w.click.assert_not_called()

    def test_dark_at_press_keeps_original_hand_and_limits_retries(self):
        self.s.declared = layout(load(RUN / "0493.73_riichi.jpg"))
        self.s.turn = self.s.first = self.s.special_started = self.s.zero
        self.s.tactics.hand, self.s.tactics.xs = HAND, tuple(self.s.declared)
        self.s.riichi_choice = self.s.declared[2]
        dark = load(RUN / "0498.23_frame.jpg")
        lit = load(RUN / "0494.88_frame.jpg")
        self.w.click.side_effect = lambda *args, verify, **kw: verify(dark)
        self.tick(lit, .4)
        self.assertIsNone(self.s.sent_discard)
        self.assertEqual(self.s.recovery.rejections, 1)
        self.tick(dark, .5)
        self.tick(dark, .6)
        self.assertEqual(self.s.tactics.hand, HAND)
        self.assertEqual(self.w.click.call_count, 1)
        self.w.click.side_effect = lambda *args, verify, **kw: verify(lit)
        self.tick(lit, .7)
        self.assertEqual(self.s.sent_discard.tile, "3m")
        for dt in (1.4, 2, 3, 3.8):
            self.tick(lit, dt)
        self.assertEqual(self.w.click.call_count, 2)
        self.assertFalse(self.s.tactics.river)

    def test_abandoned_selection_releases_only_after_confirmed_opponent_turn(self):
        self.s.declared = XS
        self.s.turn = self.s.first = self.s.special_started = self.s.zero
        self.s.tactics.hand, self.s.tactics.xs = HAND, XS
        self.s.recovery.shorten(self.s.zero + .1)
        self.s.recovery.rejections = 5
        other = load(RUN / "0519.04_frame.jpg")
        self.tick(other, .2)
        self.assertTrue(self.s.declared)
        self.tick(load(RUN / "0498.23_frame.jpg"), .3)
        self.tick(other, .4)
        self.assertTrue(self.s.declared)
        self.tick(other, .5)
        self.assertFalse(self.s.declared)
        self.assertTrue(self.s.recovery.check(self.s.zero + 1))
        self.assertFalse(self.s.tactics.river)
        self.w.click.assert_not_called()
