"""对手鸣牌转自摸立直。用实战的手牌和间隔重建，点击只发给测试替身。"""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from calls_ai import Call
from countdown import Reading
from position_ai import Feed
from river import SEATS, Tile
from river_log import Journal
from series import Match
from strategy import DAGUO, SOUL
from table_state import Position, Rival
from tests.test_turn_safety import board
from web_window import allowed


HAND = tuple("3m 3m 4m 7m 7m 4p 5p 6p 8p 9p 7z 7z 7z 7m".split())
SKIP, READY = (620, 414), (483, 414)
CALL = {"pon": READY, "kan": (346, 414), "skip": SKIP}
DRAW = {"riichi": READY, "skip": SKIP}
KAN_DRAW = dict(DRAW, kan=(346, 414))
QUAD = tuple("7m 2p 3p 3p 3p 3p 4p 5p 7p 8p 9p 4s 5s 6s".split())


class CallToRiichi(TestCase):
    def session(self, level=DAGUO, *, electron=True):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        w = Mock(web_mode=True, electron=electron, random_mouse=False)
        with patch("main.OUT", Path(tmp.name)):
            s = Match(w, False, Mock(), level)
        s.playing = s.seen = True
        s.first_board = s.zero
        s.tactics.feed = Feed()
        self.pressed = []

        def click(x, y, *, verify, **kw):
            if not allowed(s, self.fresh, (x, y), verify=verify) or not verify(self.fresh):
                return False
            self.pressed.append((x, y))
            return True
        w.click.side_effect = click
        self.call, self.draw = board(HAND[:-1]), board(HAND)
        self.call[211:239, 398:411] = (10, 230, 244)
        return s

    def step(self, s, dt, frame, opts, *, fresh=None, gold=None, declare=True, kan=None):
        t = s.zero + dt
        self.fresh = frame if fresh is None else fresh
        clock = Reading(gold, None) if gold else Reading(1 if frame is self.call else 4, 20)
        with (patch("main.now", return_value=t), patch("reserve_guard.perf_counter", return_value=t),
              patch("countdown.read", return_value=clock), patch("reserve_guard._gold", return_value=gold),
              patch("countdown._gold_digits", return_value=len(str(gold)) if gold else 0),
              patch("play_read.buttons", return_value=opts),
              patch("main.buttons", side_effect=lambda *a, **kw: opts.copy()),
              patch("reserve_guard.buttons", return_value=opts), patch("web_window.buttons", return_value=opts),
              patch("tactics.Tactics._bounded", side_effect=lambda session, kind, *a, **kw:
                    kan if kind == "kan" else declare) as policy):
            s.step(frame, t, t-.03)
        return [call.args[1] for call in policy.call_args_list]

    def publish_counts(self, s, times, *, quad="2s", discard="2s", raw=False, transient=None):
        journal = Journal(s.folder)
        reader = SimpleNamespace(board=None, status="visible")
        rows = {seat: [] for seat in SEATS}
        rows["self"] = [Tile(discard, 1.)] * (5 if raw else 1)
        with patch("position_ai.dealer", return_value=None):
            for i, dt in enumerate(times):
                current = dict(rows, self=[]) if transient == "shorter" and i >= 2 else rows
                journal.update(s.index, dt, current)
                journal.table.confirmed["melds"] = {"top": {"groups": [
                    {"tiles": [quad] * 4, "kind": "kakan", "base": quad}]}}
                if transient == "covered":
                    journal.obscured.add("self")
                s.tactics.feed.publish(journal, self.call, reader, dt)

    # 本例只给两帧纠正且没有完整桌面，不能提前解除保护。
    # 完整恢复条件另见 test_count_recovery。
    def test_fifth_tile_skips_only_calls_until_next_round(self):
        s = self.session()
        s.index = 1
        self.publish_counts(s, (0, .25, .51, .77, 1.01))
        self.assertIsNone(s.tactics.feed.read(1, 1.02))
        # 牌名随后又变回东风，当前小局的保护仍须保留。
        self.publish_counts(s, (1.25, 1.51), quad="1z")
        self.assertIsNotNone(s.tactics.feed.read(1, 1.52))
        with patch("decision_wait.evaluate") as policy:
            for i, key in enumerate(("chi", "pon", "kan")):
                opts = {key: READY, "skip": SKIP}
                self.step(s, 2+i, self.call, opts)
                self.step(s, 2.7+i, self.call, opts)
                self.assertEqual(self.pressed, [SKIP] * (i+1))
                if i < 2:
                    for _ in range(2):
                        s.report_options({}, self.call)
            policy.assert_not_called()
        self.step(s, 5.1, self.draw, DRAW)
        self.step(s, 5.5, self.draw, DRAW)
        self.assertEqual(self.pressed, [SKIP, SKIP, SKIP, READY])
        self.assertTrue(s.declared)
        events = (s.folder / "events.csv").read_text(encoding="utf-8-sig")
        self.assertEqual(events.count(",tile_count_anomaly,"), 1)
        self.assertIn("2s", events)
        s.tactics.new_round()
        s.index = 2
        s.tactics.refresh(s, s.zero + 6)
        self.assertFalse(s.tactics.skip_calls)

    def test_count_error_preserves_win_and_never_guesses_changed_or_unknown_buttons(self):
        s = self.session()
        self.publish_counts(s, (0, .25, .50, .75), raw=True)
        won = {"win": READY, "skip": SKIP}
        self.step(s, 1, self.call, {"uncertain": READY, "skip": SKIP})
        self.assertTrue(s.tactics.skip_calls)
        self.step(s, 2, self.call, CALL, fresh=self.draw)
        self.assertEqual(self.pressed, [])
        self.step(s, 3, self.call, won)
        self.assertEqual(self.pressed, [READY])
        self.assertTrue(s.prompt_sent("win"))

    def test_count_error_skips_own_kan_but_keeps_riichi_policy(self):
        for declare in (True, False):
            with self.subTest(declare=declare):
                s = self.session()
                self.publish_counts(s, (0, .25, .50, .75, 1.0), quad="5p", discard="0p")
                order = self.step(s, 2, self.draw, KAN_DRAW, declare=declare)
                order += self.step(s, 2.4, self.draw, KAN_DRAW, declare=declare)
                self.assertEqual(order, ["riichi"])
                self.assertEqual(self.pressed, [READY if declare else SKIP])

    def test_count_error_skips_lone_own_kan_and_releases_on_new_hand(self):
        s = self.session()
        s.index = 1
        self.publish_counts(s, (0, .25, .50, .75, 1.0))
        opts = {"kan": READY, "skip": SKIP}
        self.assertEqual(self.step(s, 2, board(QUAD), opts), [])
        self.assertEqual(self.pressed, [SKIP])
        s.tactics.new_round()
        s.index = 2
        s.report_options({}, self.call)
        s.report_options({}, self.call)
        with patch.object(s.tactics, "_respond_call") as respond:
            self.step(s, 3, self.call, CALL)
            respond.assert_called_once()

    def test_obscured_or_shrinking_river_cannot_lock_out_calls(self):
        for transient in ("covered", "shorter"):
            with self.subTest(transient=transient):
                s = self.session()
                self.publish_counts(s, (0, .25, .5, .75, 1., 1.25), transient=transient)
                self.assertIsNone(s.tactics.feed.count_error)

    def test_short_overlap_different_tile_and_opaque_gap_do_not_disable_calls(self):
        s = self.session()
        self.publish_counts(s, (0, .25, .52, .81))
        self.publish_counts(s, (1., 1.25), quad="1z")
        self.publish_counts(s, (1.5, 1.75, 2., 2.25))
        self.publish_counts(s, (2.3, 2.55, 2.83), quad="5s", discard="5s")
        self.publish_counts(s, (6., 6.3, 6.6))
        s.tactics.refresh(s, s.zero + 6.7)
        self.assertFalse(s.tactics.skip_calls)

    def test_skipped_call_does_not_block_riichi_with_zero_one_or_two_empty_frames(self):
        for gap in range(3):
            with self.subTest(gap=gap):
                s = self.session()
                left = Position((Rival("left", ("7z",)),), last=("left", "7z", 78.9))
                with (patch.object(s.tactics.feed, "read", return_value=left),
                      patch("play_read.same_discard", return_value=True),
                      patch("decision_wait.evaluate", return_value=(True, None)) as policy):
                    self.step(s, 78.941, self.call, CALL)
                    policy.assert_called_once()
                self.assertEqual(self.pressed, [SKIP])
                for i in range(gap):
                    s.report_options({}, self.call)
                self.step(s, 79.641, self.draw, DRAW)
                self.step(s, 80.057, self.draw, DRAW)
                self.assertEqual(self.pressed, [SKIP, READY])
                self.assertTrue(s.declared)
                self.assertFalse(s.prompt_sent("skip"))

    def test_riichi_with_a_verified_quad_preserves_the_kan_decision_first(self):
        red = tuple("7m 4p 5p 5p 0p 5p 6p 7p 4s 5s 7s 8s 9s 6s".split())
        for hand, take_kan in ((QUAD, False), (red, False), (QUAD, True)):
            with self.subTest(hand=hand, take_kan=take_kan):
                s = self.session()
                self.call, self.draw = board(hand[:-1]), board(hand)
                self.call[211:239, 398:411] = (10, 230, 244)
                self.step(s, 728.264, self.call, {"chi": READY, "skip": SKIP})
                order = self.step(s, 728.671, self.draw, KAN_DRAW, kan=take_kan)
                self.assertEqual(order, ["kan"] if take_kan else ["kan", "riichi"])
                self.assertEqual(self.pressed, [SKIP, KAN_DRAW["kan"] if take_kan else READY])

    def test_kan_alone_after_opponent_skip_still_requires_a_real_draw_and_quad(self):
        # 摸到第四张但未听牌，仍须由原策略决定是否暗杠。
        hand = tuple("1m 4m 8m 3p 3p 3p 5p 8p 1s 4s 8s 2z 4z 3p".split())
        quad = Call("ankan", ("3p",) * 4, tuple(x for x in hand if x != "3p"))
        for plan in (quad, None):
            with self.subTest(kan=plan):
                s = self.session()
                self.call, self.draw = board(hand[:-1]), board(hand)
                self.call[211:239, 398:411] = (10, 230, 244)
                self.step(s, 0, self.call, {"chi": READY, "skip": SKIP})
                old = s.prompt_probes["skip"]
                opts = {"kan": READY, "skip": SKIP}
                self.step(s, .4, self.draw, dict(opts, kan=(346, 414)))
                self.assertIs(s.prompt_probes["skip"], old)
                self.step(s, .5, board(HAND), opts)
                self.assertIs(s.prompt_probes["skip"], old)
                for dt in (.7, 1.1):
                    self.step(s, dt, self.draw, opts, kan=plan)
                self.assertEqual(self.pressed, [SKIP, READY if plan else SKIP])

    def test_stale_kan_or_unknown_option_does_not_release_skip(self):
        for hand, opts in ((HAND, KAN_DRAW), (QUAD, dict(KAN_DRAW, uncertain=(209, 414)))):
            with self.subTest(hand=hand):
                s = self.session()
                self.step(s, 0, self.call, CALL)
                old = s.prompt_probes["skip"]
                self.step(s, .7, board(hand), opts)
                self.assertIs(s.prompt_probes["skip"], old)
                self.assertEqual(self.pressed, [SKIP])

    def test_old_button_dim_lamp_unknown_or_incomplete_hand_cannot_release_skip(self):
        s = self.session()
        self.step(s, 0, self.call, CALL)
        old = s.prompt_probes["skip"]
        self.step(s, .6, self.call, CALL)
        self.step(s, .8, self.call, DRAW)
        self.step(s, 1, self.draw, dict(DRAW, uncertain=(346, 414)))
        self.step(s, 1.1, self.draw, dict(DRAW, pon=(346, 414)))
        self.step(s, 1.2, board(HAND[:-1]+("1z",)), DRAW)
        self.assertIs(s.prompt_probes["skip"], old)
        self.assertEqual(self.pressed, [SKIP])

    def test_own_pass_and_changed_receipt_are_not_an_opponent_skip(self):
        for previous in (False, True):
            with self.subTest(previous=previous):
                s = self.session()
                if previous:
                    self.step(s, 0, self.call, CALL)
                self.step(s, 1, self.draw, DRAW, declare=False)
                self.step(s, 1.3, self.draw, DRAW, declare=False)
                self.assertEqual(self.pressed, [SKIP] * (1 + previous))
                own = s.prompt_probes["skip"]
                self.step(s, 1.6, self.draw, DRAW)
                self.assertIs(s.prompt_probes["skip"], own)
                self.assertFalse(s.prompt_available("riichi"))

    def test_rejected_skip_or_different_mode_does_not_reset_probes(self):
        for level, electron, rejected in ((SOUL, True, False), (DAGUO, False, False), (DAGUO, True, True)):
            with self.subTest(level=level, electron=electron, rejected=rejected):
                s = self.session(level, electron=electron)
                self.step(s, 0, self.call, CALL, fresh=self.draw if rejected else None)
                old = s.prompt_probes["skip"]
                self.assertEqual(old[1], int(not rejected))
                self.step(s, .7, self.draw, DRAW)
                self.assertIs(s.prompt_probes["skip"], old)

    def test_other_receipt_or_open_hand_keeps_the_guard(self):
        for reason in ("changed", "pending", "opened"):
            with self.subTest(reason=reason):
                s = self.session()
                self.step(s, 0, self.call, {"chi": READY, "skip": SKIP})
                if reason == "changed":
                    s.prompt_probes["skip"] = tuple(list(s.prompt_probes["skip"]))
                elif reason == "pending":
                    s.prompt_probes["kan"] = (1, 1, s.zero)
                else:
                    s.tactics.opened = True
                old = s.prompt_probes["skip"]
                self.step(s, .7, self.draw, DRAW)
                self.assertIs(s.prompt_probes["skip"], old)
                self.assertEqual(self.pressed, [SKIP])

    def test_win_is_sticky_and_new_hand_must_still_pass_mouse_down_verification(self):
        s = self.session()
        self.step(s, 0, self.call, CALL)
        self.step(s, .7, self.draw, DRAW)
        self.step(s, 1, self.draw, DRAW, fresh=board(HAND[:-1]+("1z",)))
        self.assertEqual(s.prompt_probes["riichi"][:2], (1, 0))
        self.assertEqual(self.pressed, [SKIP])
        self.step(s, 3.5, self.draw, DRAW)
        self.assertEqual(self.pressed, [SKIP, SKIP])
        self.assertFalse(s.declared)

        s = self.session()
        self.step(s, 0, self.call, CALL)
        old = s.prompt_probes["skip"]
        win = (346, 414)
        self.step(s, .7, self.draw, dict(DRAW, win=win))
        self.step(s, 1.2, self.draw, DRAW)
        self.assertEqual(self.pressed, [SKIP, win])
        self.assertIs(s.prompt_probes["skip"], old)

    def test_reserve_skip_alias_removed_once_and_gold_clock_starts_over(self):
        s = self.session()
        for i in range(6):
            with patch("reserve_guard._gold", return_value=20-i):
                s.reserve_watch.due(self.call, s.zero+i)
        self.step(s, 6, self.call, CALL, gold=14)
        self.assertIs(s.prompt_probes["skip"], s.prompt_probes["reserve"])
        # 模拟普通处理未能推进，单独验证从本次金色读秒开始的保底。
        with patch.object(s, "short_skip", return_value=True):
            for i in range(6):
                self.step(s, 6.7+i, self.draw, DRAW, gold=13-i)
                self.assertNotIn("reserve", s.prompt_probes)
                self.assertFalse(s.reserve_due)
                self.assertEqual(self.pressed, [SKIP])
            self.step(s, 12.7, self.draw, DRAW, gold=7)
            self.assertTrue(s.prompt_sent("reserve"))
            self.assertEqual(self.pressed, [SKIP, READY])
