"""鸣牌提示读不清时的短考保护。所有按键仅在测试替身上调用复核。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from countdown import Reading
from play_read import Offer
from play_state import CallPrompt
from position_ai import Feed
from series import Match
from strategy import SOUL
from table_state import Position, Rival
from test_turn_safety import HAND, XS, board
from window import BASE, load


RUN = BASE / "out" / "run_20261222_194823_300953"
SKIP = (620, 414)
CHI = {"chi": (483, 414), "skip": SKIP}


class CallDeadline(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=True, random_mouse=False, electron=False)
        with patch("main.OUT", Path(tmp.name)):
            self.s = Match(self.w, False, Mock(), SOUL)
        self.s.playing = self.s.seen = True
        self.s.index = 1
        self.s.first_board = self.s.zero
        self.s.tactics.feed = Feed()
        self.frame = board(HAND[:-1])
        self.frame[211:239, 398:411] = (10, 230, 244)
        self.fresh = self.frame.copy()
        self.w.click.side_effect = lambda *args, verify, **kw: verify(self.fresh)

    def respond(self, dt):
        t = self.s.zero + dt
        with patch("main.now", return_value=t):
            self.s.tactics.response(self.s, self.frame, t, [True, True, False])

    def tick(self, dt, opts=CHI, *, seconds=2, fresh=None):
        with (patch("play_read.buttons", return_value=opts),
              patch("main.buttons", return_value=opts if fresh is None else fresh),
              patch("countdown.read", return_value=Reading(seconds, 20))):
            self.respond(dt)

    def test_late_join_with_missing_hand_stops_before_long_think(self):
        self.s.tactics.position = Position((Rival("left", ("6m",)),), last=("left", "6m", 0))
        unread = Offer(tuple(CHI.items()), XS[:-1], HAND[:-2] + ("?",))
        with patch("play_read.Offer.read", return_value=unread) as read:
            self.tick(0)
            self.assertEqual(self.s.tactics.prompt.issue, "手牌未读清")
            self.w.click.assert_not_called()
            self.tick(.51)
            read.assert_called_once()
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 1))
        self.assertIsNone(self.s.tactics.prompt)
        with patch("main.reserve_active", return_value=True):
            self.tick(1.5)
        self.w.click.assert_called_once()

    def test_wait_for_complete_buttons_then_try_policy_before_fallback(self):
        self.tick(0, {"skip": SKIP}, seconds=1)
        self.tick(.1, dict(CHI, uncertain=(346, 414)), seconds=1)
        self.w.click.assert_not_called()
        with patch.object(self.s.tactics, "_pending", wraps=self.s.tactics._pending) as pending:
            self.tick(.2, seconds=1)
            pending.assert_called_once()
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 1))

    def test_first_unread_offer_at_one_second_uses_fresh_buttons_immediately(self):
        self.tick(0, seconds=1)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 1))

    def test_button_flicker_keeps_local_limit_but_discards_old_event(self):
        p = Position((Rival("left", ("6m",)),), last=("left", "6m", 0))
        prompt = CallPrompt(0, frozenset(CHI), p)
        for t in (0, .2):
            self.assertEqual(prompt.poll(t, CHI, "left"), "read")
        new = prompt.reset_evidence(.9, frozenset(CHI), p)
        self.assertEqual(new.resolve(p, 1, lambda: None), (None, False))
        self.assertEqual(new.poll(1.36, CHI, "left"), "expired")

    def test_failed_policy_checks_leave_room_for_button_recheck(self):
        self.s.tactics.position = Position((Rival("left", ("6m",)),), last=("left", "6m", 0))
        offer = Offer(tuple(CHI.items()), XS[:-1], HAND[:-1])
        with (patch("play_read.Offer.read", return_value=offer),
              patch("play_policy.TurnPolicy.response", return_value=(True, None)) as policy,
              patch("play_read.Offer.matches", return_value=False)):
            for dt in (0, .16, .36):
                self.tick(dt, seconds=4)
        self.assertEqual(policy.call_count, 2)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (3, 1))

    def test_same_prompt_shares_policy_time_and_clock_only_shortens_it(self):
        self.s.tactics.position = Position((Rival("left", ("6m",)),), last=("left", "6m", 0))
        offer = Offer(tuple(CHI.items()), XS[:-1], HAND[:-1])
        with (patch("play_read.Offer.read", return_value=offer),
              patch("decision_wait.evaluate", return_value=(False, None)) as evaluate,
              patch("tactics.perf_counter", side_effect=[100., 100.08, 100.16, 100.16, 100.2,
                                                        100.36, 100.36, 100.39])):
            for dt in (0, .16, .36):
                self.tick(dt)
        # 第一次用去 .08 秒，第二次只剩 .27，第三次按主秒预留 1.5 秒后只剩 .14。
        limits = [round(c.args[2], 3) for c in evaluate.call_args_list]
        self.assertEqual(limits, [100.35, 100.43, 100.5])
        self.w.click.assert_not_called()

    # 让旧计算跨过提示期限。后续可见的同名按钮不能接收迟到结果，也不能让搜索反复重开。
    def test_stuck_policy_cannot_restart_or_authorize_a_late_call(self):
        self.s.tactics.position = Position((Rival("left", ("6m",)),), last=("left", "6m", 0))
        offer = Offer(tuple(CHI.items()), XS[:-1], HAND[:-1])
        release, workers = Event(), []

        def stalled(options):
            workers.append(current_thread())
            release.wait(2)
            return True, Mock(kind="chi")

        unclear = {"skip": SKIP, "uncertain": (483, 414)}
        with (patch("play_read.Offer.read", return_value=offer),
              patch("play_policy.TurnPolicy.response", side_effect=stalled) as policy):
            try:
                start = perf_counter()
                self.tick(0, seconds=4, fresh=unclear)
                self.assertLess(perf_counter() - start, 1.5)
                self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 0))
            finally:
                release.set()
                for worker in workers:
                    worker.join(2)
            self.tick(.5, {}, seconds=4)
            self.tick(.6, unclear, seconds=4)
            self.tick(.7, seconds=4)
            policy.assert_called_once_with(frozenset(CHI))
        self.assertEqual(self.s.prompt_probes["skip"][:2], (2, 1))
        self.assertIsNone(self.s.tactics.pending_call)
        self.assertNotIn("call", self.s.prompt_probes)

    def test_unrecognized_or_moving_options_cannot_pass_recheck(self):
        self.tick(0)
        self.tick(.51, fresh=dict(CHI, chi=(490, 414)))
        self.tick(.54)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 0))
        self.tick(.75, fresh=dict(CHI, uncertain=(346, 414)))
        self.fresh = board()
        self.tick(.98)
        self.fresh = board(HAND[:-1])
        self.fresh[211:239, 507:521] = (10, 230, 244)
        self.tick(1.2)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (4, 0))

    def test_win_during_motion_vetoes_all_later_passes(self):
        win = {"skip": SKIP, "win": (483, 414)}
        self.tick(0)
        self.tick(.52, fresh=win)
        self.tick(.9)
        self.assertTrue(self.s.prompt_win)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 0))
        self.tick(1, win)
        self.assertTrue(self.s.prompt_sent("win"))

    def test_kan_needs_opponent_and_cannot_repeat_after_send(self):
        opts = {"kan": (483, 414), "skip": SKIP}
        self.frame = board(HAND[:-1])
        self.tick(0, opts)
        self.tick(.52, opts)
        self.w.click.assert_not_called()
        self.frame = self.fresh.copy()
        self.tick(.76, opts)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 1))
        self.s.reset_feedback()
        self.s.prompt_action("call", lambda: True)
        with patch("main.reserve_active", return_value=True):
            self.tick(2, opts)
        self.w.click.assert_called_once()

    @skipUnless((RUN / "0084.43_frame.jpg").is_file(), "本机未保留 19:48 对局")
    def test_late_real_chi_checks_next_saved_frame_before_long_think(self):
        # 模拟 2+20 时才看见提示，牌河观察器一直没有快照。轮询复用这张图，
        # 移动后复核独立使用下一张 1+20 原图，禁止用发起动作的图授权。
        self.frame = load(RUN / "0083.33_frame.jpg")
        self.fresh = load(RUN / "0084.43_frame.jpg")
        self.respond(0)
        self.assertEqual(self.s.timer.last, Reading(2, 20))
        self.w.click.assert_not_called()
        self.respond(.51)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 1))
        self.assertEqual(self.w.click.call_args.args, SKIP)
