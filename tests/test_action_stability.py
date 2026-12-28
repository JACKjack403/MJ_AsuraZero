"""回放整巡，按下前用新帧调用真实复核函数，不发送鼠标事件。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import play_read
from series import Match
from strategy import SOUL
from tests.test_turn_safety import HAND, XS, board
from tools.check_web import stamp
from turn_guard import Discard
import web_window
from window import Halt, SceneChanged, load


class ActionStability(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=True, random_mouse=False, electron=False)
        with patch("main.OUT", Path(tmp.name)):
            self.s = Match(self.w, False, Mock(), SOUL)
        self.s.seen = self.s.playing = self.s.switched = True
        self.s.index = 1
        self.s.first_board = self.s.last_switch = self.s.zero

    def feed(self, a, seconds):
        t = self.s.zero + seconds
        with patch("main.now", return_value=t), patch("play_input.perf_counter", return_value=t):
            self.s.advance(a, t, t-.1)

    def send(self):
        s = self.s
        s.first = s.turn = s.zero
        s.tactics.hand, s.tactics.xs = HAND, XS
        self.w.click.side_effect = lambda x, y, **kw: kw["verify"](board(hover=x))
        with patch("play_input.perf_counter", return_value=s.zero):
            self.assertTrue(s.click_discard(XS, XS[4]))

    # 阻塞图和缺少回执是连续发生的。单独测试最后一帧会丢掉前面已累计的等待时间。
    def test_154121_all_blocked_frames_and_missing_feedback(self):
        folder = Path(__file__).resolve().parents[1] / "out" / "run_20261222_154121_485022"
        times = ("0305.53", "0307.39", "0310.35", "0311.38", "0312.43", "0313.45",
                 "0316.43", "0317.44", "0320.37", "0323.57", "0325.14", "0326.57")
        paths = [folder / f"{stamp}_discard_blocked.jpg" for stamp in times]
        draw = folder / "0306.25_draw.jpg"
        if not all(p.is_file() for p in [draw, *paths]):
            self.skipTest("缺少本机 15:41:21 网页实战悬停序列")
        a = load(draw)
        frames = [load(path) for path in paths]
        labels = tuple("2m 3m 4m 7m 7m 2p 4p 5p 6p 7p 7p 4s 4s 4m".split())
        xs = play_read.layout(a)
        self.assertEqual(play_read.hand(a, xs), labels)
        xs[2] = 218  # 原日志中的目标。网页缩放可能令实测牌心左右偏移一像素。
        plan = Discard(tuple(xs), labels, 218)
        for name, frame in zip(times, frames):
            with self.subTest(time=name):
                self.assertTrue(plan.matches(frame, strict=True))

        # 按日志选择第三个牌位的四万。重设帧间隔，故意一直不给余牌反馈。
        pressed = []

        def check(x, y, *, verify, discard):
            self.assertTrue(discard)
            self.assertLessEqual(abs(x-218), 2)
            fresh = frames[1+len(pressed)]
            self.assertTrue(web_window.allowed(self.s, fresh, (x, y), discard=True, verify=verify))
            pressed.append((x, y))
            return True

        self.w.click.side_effect = check
        with patch.object(self.s, "pick_random", side_effect=lambda frame, xs: xs[2]):
            for dt in (0, .15, .35):
                self.feed(a, dt)
            for i, frame in enumerate(frames[1:]):
                self.feed(frame, 1.1 + i*.6)
        self.assertEqual(len(pressed), 2)
        self.assertEqual(pressed[0], pressed[1])
        self.assertEqual(pressed[0][1], 502)
        self.assertTrue(self.s.discard_expired)
        self.assertEqual(self.s.sent_discard.tile, "4m")
        self.assertFalse(self.s.tactics.river)

    def test_alternating_dark_lamp_and_wrong_face_share_five_attempts(self):
        dark = board()
        dark[263:273] = 0
        changed = board(HAND[:2]+("8p",)+HAND[3:])

        def reject(x, y, *, verify, discard):
            if self.w.click.call_count % 2:
                self.w.discard_rejection = "移动后自家回合灯未亮", dark
            else:
                self.assertFalse(verify(changed))
            return False

        self.w.click.side_effect = reject
        with patch.object(self.s, "pick_random", side_effect=lambda frame, xs: xs[2]):
            self.feed(board(), 0)
            for i in range(9):
                self.feed(board(), .3 + i*.2)
                self.feed(dark, .4 + i*.2)
            for dt in (2.4, 2.6, 3, 3.2):
                self.feed(board(), dt)
        self.assertEqual(self.w.click.call_count, 5)
        self.assertEqual(self.s.recovery.rejections, 5)
        self.assertIsNone(self.s.sent_discard)
        self.assertFalse(self.s.tactics.river)

    def test_expired_plan_needs_two_consistent_reads_and_gets_one_last_probe(self):
        s = self.s
        s.recovery.shorten(s.zero+.1)
        s.first = s.turn = s.zero
        self.w.click.return_value = False
        other = HAND[:-1]+("1z",)
        with patch.object(s, "pick_random", side_effect=lambda frame, xs: xs[2]):
            self.feed(board(), .3)
            self.feed(board(other), .5)
            with patch("main.read_hand", return_value=HAND[:-1]+("?",)):
                self.feed(board(), .7)
            self.feed(board(), .9)
            self.w.click.assert_not_called()
            self.feed(board(), 1.1)
            self.w.click.assert_called_once()
            self.assertTrue(s.recovery.final_attempt)
            for dt in (1.3, 1.5, 2.5, 2.8):
                self.feed(board(), dt)
        self.w.click.assert_called_once()
        self.assertIsNone(s.sent_discard)

    def test_late_feedback_after_animation_unlocks_without_fabricating_discard(self):
        self.send()
        self.s.drop_actions()
        for dt in (2.25, 2.4, 2.7, 3.5):
            self.feed(board(), dt)
        self.w.click.assert_called_once()
        self.assertTrue(self.s.discard_expired)
        self.feed(board(HAND[:4]+HAND[5:]), 3.6)
        self.assertIsNone(self.s.sent_discard)
        self.assertFalse(self.s.tactics.river)

    def test_next_draw_needs_stable_compatible_rest_even_at_high_capture_rate(self):
        self.send()
        next_draw = board(HAND[:4]+HAND[5:]+("4z",))
        unrelated = board(HAND[:-1]+("4z",))
        for a, dt in ((next_draw, 2.2), (unrelated, 2.3), (unrelated, 2.4),
                      (next_draw, 2.5), (next_draw, 2.52), (next_draw, 2.54)):
            self.feed(a, dt)
            self.assertIsNotNone(self.s.sent_discard)
        self.feed(next_draw, 2.57)
        self.assertIsNone(self.s.sent_discard)
        self.assertFalse(self.s.tactics.river)
        self.w.click.assert_called_once()

    def test_single_lobby_frame_blocks_input_then_table_resumes(self):
        browser = Mock(input_locked=True)
        window = web_window.WebWindow(browser, Event())
        window.match = self.s
        lobby = board(())
        stamp(lobby, "friend", 566, 353)
        table = board()
        with patch("web_window.normalize", side_effect=[lobby, table, lobby, lobby]), \
                patch("web_window.monotonic", side_effect=[1, 1.1, 2, 2.6]):
            with self.assertRaises(SceneChanged):
                window.frame()
            self.assertIs(window.frame(), table)
            with self.assertRaises(SceneChanged):
                window.frame()
            with self.assertRaisesRegex(Halt, "大厅"):
                window.frame()
        browser.page.mouse.down.assert_not_called()
