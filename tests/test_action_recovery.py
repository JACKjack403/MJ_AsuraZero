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
from position_ai import Position, Rival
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

    def test_traditional_counter_uses_prefix_and_matching_suffixes(self):
        a = board()
        stamp(a, "exchange", 373, 336)
        stamp(a, "zero", 425, 358)
        a[358:376, 455:482] = 0
        wrong = ["已遥0张", "已送0张", "已遥0张"]
        with patch("vision.exchange_waiting", return_value=False):
            for n in range(4):
                with patch("vision._text", side_effect=wrong + [f"{n}张", f"{n}张"]):
                    self.assertEqual(vision.exchange_count(a), n)
            with patch("vision._text", side_effect=wrong + ["0张", "3张"]):
                self.assertIsNone(vision.exchange_count(a))
            a[358:376, 425:455] = 0
            with patch("vision._text", side_effect=wrong + ["0张", "0张"]):
                self.assertIsNone(vision.exchange_count(a))

    def test_joined_counter_glyph_requires_both_anchors(self):
        a = board()
        stamp(a, "exchange", 373, 336)
        stamp(a, "zero", 425, 358)
        a[358:376, 455:467] = 33
        for i in range(3, 16):
            x = 463 - i//5
            a[358+i, x:x+2] = 246
        a[363:365, 460:463] = 238
        with patch("vision._text", return_value="限"), patch("vision.exchange_waiting", return_value=False):
            self.assertEqual(vision.exchange_count(a), 1)
            a[358:376, 467:482] = 0
            self.assertIsNone(vision.exchange_count(a))

    def test_unreadable_digit_counts_complete_lifted_tiles_not_hover(self):
        a = board()
        stamp(a, "exchange", 373, 336)
        stamp(a, "zero", 425, 358)
        a[358:376, 455:467] = 33
        a[361:374, 460:464] = 235
        with (
            patch("vision._text", return_value="限"),
            patch("vision._counter_digit", return_value=None),
            patch("vision.exchange_waiting", return_value=False),
        ):
            self.assertIsNone(vision.exchange_count(a))
            for n, x in enumerate(XS[:3], 1):
                a[444:517, x-22:x+23] = a[467:540, x-22:x+23].copy()
                a[517:540, x-22:x+23] = 35
                self.assertEqual(vision.exchange_count(a), n)
                self.assertEqual(vision.exchange_count(a, hover=x), n-1 or None)
            self.assertFalse(vision.selected(a))
            a[449:537, XS[5]-15:XS[5]+15] = 100
            self.assertIsNone(vision.exchange_count(a))

    def test_traditional_confirm_requires_lit_button_and_three(self):
        a = board()
        stamp(a, "exchange", 373, 336)
        stamp(a, "chosen", 425, 357)
        with patch("vision._confirm", return_value=False), patch("vision._text", return_value="确定"):
            self.assertFalse(vision.selected(a))
            a[403:438, 575:674] = (30, 120, 220)
            self.assertTrue(vision.selected(a))
            stamp(a, "zero", 425, 357)
            self.assertFalse(vision.selected(a))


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

    def test_lamp_flicker_does_not_repeat_attention(self):
        s = self.s
        s.first_board = self.t
        s.clicked = self.t + .2
        s.attempts = 4
        dark = board(HAND[:-1])
        for dt in (0, 2.6, 2.8, 3., 3.2, 3.4):
            s.advance(dark if dt in (2.8, 3.2) else self.a, self.t+dt, self.t+dt-.2)
        events = [c.args[0] for c in s.emit.call_args_list if c.args[0] in ("attention", "recovered")]
        self.assertEqual(events, ["attention"])
        self.assertEqual(s.turn, self.t)

    def test_stalled_prompt_alerts_once_then_clears(self):
        s = self.s
        s.first_board = self.t
        s.turn = None
        a = board(HAND[:-1])
        put(a, "跳過", 620, 414)
        put(a, "吃", 483, 414)
        for dt in (0, 3, 9.9, 10.2, 11):
            s.advance(a, self.t+dt, self.t+dt-.2)
        s.advance(board(HAND[:-1]), self.t+12, self.t+11)
        events = [c.args[0] for c in s.emit.call_args_list if c.args[0] in ("attention", "recovered")]
        self.assertEqual(events, ["attention", "recovered"])
        self.w.click.assert_not_called()

    def test_win_without_skip_preempts_call(self):
        with patch("play_read.buttons", return_value={"win": (483, 414)}), patch.object(self.s, "win") as win:
            self.s.tactics.response(self.s, self.a, self.t, [True, True, False])
            win.assert_called_once_with((483, 414))
            self.assertIsNone(self.s.tactics.prompt)

    def test_first_prompt_skips_without_timer_and_reports_why(self):
        s = self.s
        s.turn = None
        waiting = board(HAND[:-1])
        s.tactics.feed = Mock()
        s.tactics.position = Position((Rival("left", ("7m",)),), last=("left", "7m", 0))
        opts = {"pon": (483, 414), "skip": (620, 414)}

        def click(x, y, *, right, verify):
            self.assertTrue(self.w.urgent)
            self.assertFalse(right)
            self.assertFalse(verify(self.a))  # 摸牌后已经是自家回合。
            return verify(waiting)

        self.w.click.side_effect = click
        with (
            patch("play_read.buttons", return_value=opts), patch("main.buttons", return_value=opts),
            patch("play_read.layout", return_value=XS[:13]), patch("play_read.hand", return_value=HAND[:-1]),
            patch("play_read.same_discard", return_value=True), patch("calls_ai.response", return_value=None),
            patch.object(s, "read_clock") as clock,
        ):
            s.tactics.response(s, waiting, self.t, [True, True, False])
            clock.assert_not_called()
        self.w.click.assert_called_once()
        self.assertFalse(self.w.urgent)
        s.emit.assert_any_call("log", "识别到碰、跳过")
        s.emit.assert_any_call("log", "已点击跳过（策略不鸣牌）")

    def test_uncertain_prompt_explained_once_and_not_clicked(self):
        opts = {"uncertain": (483, 414), "skip": (620, 414)}
        self.s.turn = None
        with patch("play_read.buttons", return_value=opts), patch.object(self.s, "read_clock"):
            for dt in (0, .2, 1):
                self.s.tactics.response(self.s, self.a, self.t+dt, [True, True, False])
        self.w.click.assert_not_called()
        self.s.emit.assert_called_once_with("log", "识别到跳过、未识别按钮，其他选项未读清，暂不跳过")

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
        for dt in (.1, .5, .9, 1.2, 2.1, 3, 5, 9):
            self.s.swap(a, self.t+dt)
        self.assertIn("没有进展", self.s.exchange_issue)
        picked = [c.args[0] for c in self.w.click.call_args_list if c.args[1] == 503]
        self.assertEqual(picked, [XS[2]]*3)
        self.s.drop_actions()
        self.assertEqual(self.s.tags, [XS[2]])

    # 断开时可能已经选中零至三张。逐个数量恢复，核对最终提交次数，才能发现重复选牌。
    def test_resume_each_count_in_both_scripts(self):
        for label in ("已選{}張", "已选{}张"):
            for count in (1, 2, 3):
                with self.subTest(label=label, count=count):
                    self.w.reset_mock()
                    self.w.web_mode = True
                    self.s.exchange_active = False
                    self.s.begin_exchange(self.t)
                    self.s.emit.reset_mock()
                    selected = list(XS[:count])

                    def frame():
                        a = board()
                        stamp(a, "exchange", 373, 336)
                        put(a, label.format(len(selected)), 454, 366, 15)
                        for x in selected:
                            a[444:517, x-22:x+23] = a[467:540, x-22:x+23].copy()
                            a[517:540, x-22:x+23] = 35
                        for x in XS[3:6]:
                            if x not in selected:
                                stamp(a, "tag", x-15, 451)
                        if len(selected) == 3:
                            stamp(a, "exchange_ok", 578, 391)
                        return a

                    def click(x, y, *, exchange=False, verify=None):
                        if exchange:
                            self.assertTrue(vision.selected(frame()))
                            return True
                        self.assertNotIn(x, selected)
                        self.assertTrue(verify(frame()))
                        selected.append(x)
                        return True

                    self.w.click.side_effect = click
                    self.s.swap(frame(), self.t)
                    self.assertEqual(len(set(selected)), 3)
                    self.assertEqual(self.w.click.call_count, 4-count)
                    self.assertFalse(self.s.playing)
                    self.assertIsNotNone(self.s.pending_confirm)
                    self.assertEqual(self.s.confirm_attempts, 1)
                    self.s.emit.assert_any_call("log", "牌桌显示已选 3/3 张")

    def test_full_hand_can_exchange_without_tags_and_checks_progress(self):
        self.w.web_mode = True
        self.s.begin_exchange(self.t)
        self.s.urgent = True

        def frame(n, hover=None):
            a = board(hover=hover)
            stamp(a, "exchange", 373, 336)
            put(a, f"已選{n}張", 454, 366, 15)
            return a

        clicked = []
        def click(x, y, verify=None, **kwargs):
            if kwargs.get("exchange"):
                return len(clicked) == 3
            n = len(clicked)
            self.assertFalse(verify(frame((n+1) % 3, x)))
            self.assertTrue(verify(frame(n, x)))
            clicked.append(x)
            return True

        self.w.click.side_effect = click
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        # Electron 可在一次 swap 内选完三张，不会再经过外层的换牌观察。
        self.s.swap(frame(0), self.t)
        self.assertTrue(check.unchanged(frame(0)))
        self.assertEqual(len(set(clicked)), 3)
        self.assertEqual(clicked, list(self.s.tactics.custom_swap))
        self.assertFalse(self.s.playing)
        self.assertIsNotNone(self.s.pending_confirm)
        self.assertFalse(self.s.exchange_submitted)

    def test_exchange_ambiguous_counter_alerts_once_without_input(self):
        a = board()
        stamp(a, "exchange", 373, 336)
        self.s.first_board = self.t - 1
        with patch("vision.exchange_count", return_value=None):
            for dt in (0, 1, 2.6, 3, 3.5):
                self.s.advance(a, self.t+dt, self.t+dt-.2)
        self.w.click.assert_not_called()
        alerts = [c.args[1] for c in self.s.emit.call_args_list if c.args[0] == "attention"]
        self.assertEqual(len(alerts), 1)
        self.assertIn("未读清已选张数", alerts[0])

    def test_exchange_counter_retries_bad_text_and_tag_can_lift(self):
        with patch("vision._text", side_effect=["已选张", "已选2张"]):
            self.assertEqual(vision.exchange_count(self.a), 2)
        stamp(self.a, "tag", XS[0]-15, 428)
        self.assertFalse(vision.tagged(self.a, XS[0]))
        self.assertTrue(vision.tagged(self.a, XS[0], hover=True))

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

    def test_unconfirmed_move_waits_for_opponent_before_releasing_restriction(self):
        self.s.tactics.blocked = (1, 4)
        self.s.tactics.after_pon = 11
        self.s.click_discard(XS, XS[4])
        for dt in (.2, .4, .6, .8):
            self.step(board(()), dt)
        self.assertTrue(self.s.tactics.blocked)
        other = board(HAND[:-1])
        other[211:239, 398:411] = (10, 230, 244)
        self.step(other, 2.5)
        self.assertIsNotNone(self.s.sent_discard)
        self.step(other, 2.7)
        self.assertIsNone(self.s.sent_discard)
        self.w.click.assert_called_once()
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
