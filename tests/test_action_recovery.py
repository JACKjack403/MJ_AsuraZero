"""断线、读牌延迟、异常和简繁体按钮回归，所有鼠标操作使用 Mock。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import buttons
import discard_priority
import end_text
import main
import river
import strategy
import vision
from calls_ai import Call
from countdown import Reading
from river_log import Journal
from series import Match
from test_turn_safety import HAND, XS, board
from tools.check_web import notification, stamp
from window import click_plan


def put(frame, text, x, y, size=27, bg=(38, 51, 72)):
    font = ImageFont.truetype("msyhbd.ttc", size)
    im = Image.new("RGB", (size*len(text)+6, size+9), bg)
    ImageDraw.Draw(im).text((im.width//2, im.height//2), text, "white", font=font, anchor="mm")
    x, y = x-im.width//2, y-im.height//2
    frame[y:y+im.height, x:x+im.width] = np.asarray(im)[:, :, ::-1]


class Chinese(TestCase):
    def test_skip_and_win(self):
        for skip, other, key in [
            ("跳过", "荣和", "win"), ("跳過", "榮和", "win"),
            ("跳過", "自摸", "win"), ("跳過", "槓", "kan"), ("跳过", "杠", "kan"),
            ("跳過", "未知", "uncertain"),
        ]:
            with self.subTest(other=other):
                a = board()
                put(a, skip, 620, 414)
                put(a, other, 483, 414)
                opts = buttons.buttons(a, include_pon=True)
                self.assertIn(key, opts)
                self.assertIn("skip", opts)
                self.assertEqual(buttons.safe_to_skip(opts), key == "kan")
        self.assertFalse(buttons.safe_to_skip({"skip": (620, 414)}))

    def test_exchange_both_scripts(self):
        for title, count, ok in [
            ("請選擇三張手牌進行交換", "已選{}張", "確認"),
            ("请选择三张手牌进行交换", "已选{}张", "确认"),
        ]:
            for n in range(4):
                with self.subTest(title=title, n=n):
                    a = board()
                    put(a, title, 459, 344, 16)
                    put(a, count.format(n), 454, 366, 15)
                    put(a, ok, 618, 412, 28, (205, 114, 20))
                    self.assertTrue(vision.exchange(a))
                    self.assertEqual(vision.exchange_count(a), n)
                    self.assertEqual(vision.selected(a), n == 3)

    def test_traditional_dialog_veto(self):
        for title in ("帳號在別處登入", "是否購買禮物", "是否退出對局"):
            self.assertIsNone(end_text.notice(notification(title, button="確認")))
        for title, button in (("網絡連接已斷開", "重試"), ("網路連線已中斷", "確認")):
            self.assertEqual(end_text.notice(notification(title, button=button)),
                             (end_text.RECONNECT, (459, 408)))
        self.assertEqual(end_text.notice(notification("獲得物品"))[0], end_text.REWARD)


class Recovery(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.w = Mock(web_mode=False)
        with patch("main.OUT", self.folder):
            self.s = Match(self.w, False, Mock(), strategy.EXPERT)
        self.s.playing = self.s.seen = True
        self.s.index = 1
        self.s.first = self.s.turn = self.s.special_started = self.t = self.s.zero
        self.s.tactics.hand = HAND
        self.s.tactics.xs = XS
        self.a = board()

    def step(self, a, dt):
        t = self.t + dt
        self.s.step(a, t, t-.1)

    def test_riichi_failed_back_to_ordinary_layout(self):
        self.s.declared = XS
        self.s.riichi_attempts = 3
        self.step(self.a, 1.5)
        self.assertTrue(self.s.declared)
        self.step(self.a, 1.7)
        self.assertFalse(self.s.declared)
        self.w.click.assert_not_called()
        with patch("main.sleep"):
            self.step(self.a, 1.9)
            self.step(self.a, 2.3)
        self.assertIsNotNone(self.s.pending_discard)

    def test_riichi_still_highlighted(self):
        self.s.declared = XS
        self.s.riichi_attempts = 3
        with patch("action_recovery.bright_tiles", return_value=[XS[0]]):
            self.step(self.a, 1.7)
            self.step(self.a, 2.0)
        self.assertTrue(self.s.declared)
        self.w.click.assert_not_called()

    def test_kan_missed_without_phantom_meld(self):
        self.s.tactics.kan = Call("ankan", ("1m",)*4, HAND[:10])
        self.s.kan_size = 14
        self.step(self.a, 1.5)
        self.step(self.a, 1.8)
        self.assertIsNone(self.s.tactics.kan)
        self.assertFalse(self.s.tactics.shown)
        self.assertFalse(self.s.kan_size)
        self.w.click.assert_not_called()

    def test_partial_swap_resumes_and_retries(self):
        self.s.begin_exchange(self.t)
        a = board()
        stamp(a, "exchange", 373, 336)
        put(a, "已選2張", 454, 366, 15)
        stamp(a, "tag", XS[2]-15, 451)
        self.w.web_mode = True
        self.w.click.side_effect = lambda *args, verify=None, **kw: verify(a) if verify else False
        for dt in (.1, .5, .9, 1.2, 2.1):
            self.s.swap(a, self.t+dt)
        picked = [c.args[0] for c in self.w.click.call_args_list if c.args[1] == 503]
        self.assertEqual(picked, [XS[2]]*4)
        self.s.drop_actions()
        self.assertEqual(self.s.tags, [XS[2]])

    def test_win_preempts_a_stale_kan(self):
        self.s.tactics.kan = Call("ankan", ("1m",)*4, HAND[:10])
        put(self.a, "跳過", 620, 414)
        put(self.a, "自摸", 483, 414)
        self.step(self.a, .5)
        verify = self.w.click.call_args.kwargs["verify"]
        self.assertTrue(verify(self.a))
        self.assertFalse(verify(board()))

    def test_return_arrow_rechecked_before_abandoning_riichi(self):
        self.s.declared = XS
        self.s.riichi_attempts = 3
        stamp(self.a, "bright_return", 663, 405)
        self.step(self.a, 1.6)
        verify = self.w.click.call_args.kwargs["verify"]
        self.assertTrue(verify(self.a))
        self.assertFalse(verify(board()))
        self.step(board(), 1.9)
        self.step(board(), 2.1)
        self.assertFalse(self.s.declared)

    def test_verify_another_frame_before_dropping(self):
        self.s.click_discard(XS, XS[4])
        for dt in (.2, .4):
            self.step(board(()), dt)
        self.assertIsNotNone(self.s.pending_discard)
        self.step(board(HAND[:4]+HAND[5:]), .6)
        self.assertEqual(self.s.tactics.river, ["5m"])
        self.assertIsNone(self.s.pending_discard)
        self.assertIn("timing_ms", (self.s.folder / "events.csv").read_text(encoding="utf-8-sig"))

    def test_unconfirmed_move_releases_restriction(self):
        self.s.tactics.blocked = (1, 4)
        self.s.tactics.after_pon = 11
        self.s.click_discard(XS, XS[4])
        for dt in (.2, .4, .6, .8):
            self.step(board(()), dt)
        self.assertFalse(self.s.tactics.blocked)
        self.assertFalse(self.s.tactics.after_pon)
        self.assertFalse(self.s.tactics.river)

    def test_skip_unknown_and_ambiguous(self):
        def click(*args, verify, **kwargs):
            return verify(self.a)
        self.w.click.side_effect = click
        target = (620, 414)
        for other in ({}, {"pon": (483, 414), "uncertain": (346, 414)}):
            with patch("main.buttons", return_value={"skip": target, **other}):
                self.assertFalse(self.s.skip(target))

    def test_clock_recovers_after_backoff(self):
        with patch("countdown.read", side_effect=[RuntimeError(), Reading(1, 20)]) as read:
            for dt in (0, .5, 2.2):
                self.s.read_clock(self.a, self.t + dt, "discard")
        self.assertEqual(read.call_count, 2)
        self.assertTrue(self.w.urgent)
        self.assertLess(sum(click_plan(200, 502, True, False, urgent=True)[2:]),
                        sum(click_plan(200, 502, True, False)[2:]))
        self.s.finish_turn()
        self.assertFalse(self.w.urgent)

    def test_new_round_resets_timer_backoff(self):
        with patch("countdown.read", side_effect=[RuntimeError(), Reading(2, None)]):
            self.s.read_clock(self.a, self.t, "discard")
            self.s.begin_exchange(self.t + .3)
            self.s.read_clock(self.a, self.t + .4, "exchange")
        self.assertTrue(self.s.urgent)

    def test_new_disconnect_gets_own_retry_budget(self):
        self.s.reloaded = True
        self.s.recovering = self.t
        self.s.notice_clicks[end_text.RECONNECT] = 3
        self.s.retry_notice[end_text.RECONNECT] = self.t + 5
        self.s.resumed(self.t+1)
        self.assertFalse(self.s.reloaded)
        self.assertNotIn(end_text.RECONNECT, self.s.retry_notice)
        self.assertFalse(self.s.notice_clicks[end_text.RECONNECT])

    def test_background_failure_saved_even_when_no_result_requested(self):
        with patch("discard_priority.crops", side_effect=ValueError("private")):
            _, job = discard_priority.prepare(self.a, XS, folder=self.folder)
            self.assertIsInstance(job.exception(timeout=5), ValueError)
        raw = (self.folder / "diagnostics.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("private", raw)
        self.assertEqual(json.loads(raw)["component"], "hand_read")

    def test_corrections_do_not_wait_for_whole_row(self):
        journal = Journal(self.folder)
        for t, row in enumerate([("1m",), ("1m",), ("2m", "3m"), ("2m", "4m"),
                                 ("2m", "5m"), ("2m", "6m")]):
            data = {seat: [] for seat in river.SEATS}
            data["left"] = [river.Tile(name, .99) for name in row]
            journal.update(1, t, data)
        self.assertEqual([tile.name for tile in journal.stable["left"]], ["2m"])
