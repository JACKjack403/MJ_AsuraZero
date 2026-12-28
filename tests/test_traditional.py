"""简繁体用字、网页缩放和局末按钮分流。仅使用本地生成的画面和模拟输入。"""

from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import buttons
import end_text
import rematch
import vision
from series import Match
from strategy import LEVELS, SOUL_LEVELS
from tools.check_web import notification, stamp
from web_window import WebWindow, allowed
from window import Interrupted
from test_turn_safety import board


def blank():
    return np.full((562, 918, 3), (60, 100, 30), np.uint8)


def put(a, word, x, y, size, font="msyhbd.ttc", *, box=None, fg="white", bg=(38, 51, 72)):
    im = Image.new("RGB", box or (size*len(word)+10, size+12), bg)
    pos = im.width//2, im.height//2
    ImageDraw.Draw(im).text(pos, word, fg, font=ImageFont.truetype(font, size), anchor="mm")
    x, y = x-pos[0], y-pos[1]
    a[y:y+im.height, x:x+im.width] = np.asarray(im)[:, :, ::-1]


def scaled(a):
    return cv2.resize(cv2.resize(a, (1152, 702)), (918, 562))


def result(progress=True, confirm="確認", replay=True):
    a = blank()
    stamp(a, "view_record", 840, 76)
    put(a, "終局", 457, 64, 27)
    if progress:
        a[200:212, 363:463] = (94, 207, 80)
        put(a, "3/4", 512, 206, 14)
    if replay:
        put(a, "再來一場", 704, 497, 21, bg=(48, 89, 174), box=(120, 40))
    put(a, confirm, 840, 497, 22, fg="#743622", bg=(248, 208, 97), box=(120, 40))
    return scaled(a)


def rematch_over_result(mode):
    a = np.uint8(result() * .6)
    a[96:468, 170:748] = (54, 40, 25)
    put(a, "再來一場", 459, 128, 23)
    put(a, mode, 449, 265, 23)
    put(a, "的匹配對局嗎？", 461, 301, 18)
    put(a, "確認", 366, 413, 22, fg="#b34d10", bg=(250, 213, 91), box=(132, 42))
    put(a, "取消", 550, 413, 22, bg=(62, 115, 185), box=(132, 42))
    return scaled(a)


class Traditional(TestCase):
    def test_action_fonts_and_mixed_scripts(self):
        labels = {
            "吃": "chi", "碰": "pon", "杠": "kan", "槓": "kan", "加槓": "kan",
            "暗槓": "kan", "明槓": "kan", "立直": "riichi", "和": "win", "和牌": "win",
            "榮和": "win", "自摸": "win", "荣和": "win", "未知": "uncertain",
        }
        for font, size in (("msyhbd.ttc", 27), ("simkai.ttf", 24), ("simsun.ttc", 30)):
            for title, key in labels.items():
                with self.subTest(font=font, title=title):
                    a = blank()
                    put(a, "跳過", 620, 414, size, font)
                    put(a, title, 483, 414, size, font)
                    opts = buttons.buttons(scaled(a), include_pon=True)
                    self.assertEqual(set(opts), {"skip", key})
                    self.assertEqual(buttons.safe_to_skip(opts), key not in ("win", "uncertain"))

    def test_avatar_and_name_do_not_form_an_extra_button(self):
        a = blank()
        put(a, "跳過", 620, 414, 28)
        put(a, "吃", 483, 414, 28)
        a[397:402, 200:214] = 230
        a[426:431, 204:222] = 230
        self.assertEqual(set(buttons.buttons(a, include_pon=True)), {"skip", "chi"})
        put(a, "未知", 209, 414, 28)
        self.assertFalse(buttons.safe_to_skip(buttons.buttons(a, include_pon=True)))

    def test_second_chi_requires_two_clear_inner_readings(self):
        crop = blank()[:50, :100].copy()
        for active, second, expected in (
            (True, ("吃", .93), "chi"), (False, ("吃", .97), None),
            (True, ("和", .98), None), (True, ("吃", .89), None),
        ):
            with patch("end_text._read", side_effect=[[("吃菜", .76)], [("吃", .95), second]]):
                self.assertEqual(buttons._word(crop, beside_pon=active), expected)

    def test_blue_pon_requires_consistent_red_channel_readings(self):
        crop = blank()[:50, :100].copy()
        stamp(crop, "pon", 25, 6)
        crop[:, :, :2] = (235, 165)
        with patch("end_text._read", side_effect=[[("碰", .52)], [("碰", .95), ("碰", .93)]]):
            self.assertEqual(buttons._word(crop), "pon")
        with patch("end_text._read", side_effect=[[("碰", .52)], [("碰", .95), ("和", .93)]]):
            self.assertIsNone(buttons._word(crop))

    def test_win_vetoes_skip_with_multiple_calls(self):
        a = blank()
        for x, word in zip((620, 483, 346, 209), ("跳过", "碰", "槓", "榮和")):
            put(a, word, x, 414, 28)
        opts = buttons.buttons(scaled(a), include_pon=True)
        self.assertEqual(set(opts), {"skip", "pon", "kan", "win"})
        self.assertFalse(buttons.safe_to_skip(opts))

    def test_round_end_and_final_confirmation_are_distinct(self):
        for text in ("確認", "確定", "取消"):
            a = blank()
            put(a, text, 836, 497, 22, bg=(48, 89, 174), box=(122, 40))
            self.assertEqual(vision.round_ok(scaled(a)), None if text == "取消" else (836, 497))
            page = result(confirm=text)
            self.assertTrue(vision.ending(page))
            self.assertEqual(vision.yellow_confirm(page), text != "取消")
            self.assertIsNone(vision.round_ok(page))

    def test_dialog_requires_complete_glyphs_and_safe_context(self):
        for label in ("確認", "確定", "繼續", "下一步"):
            self.assertEqual(end_text.button(notification("對局結束", button=label)),
                             (end_text.POPUP_OK, (459, 408)))
        for label in ("確", "續", "取消"):
            self.assertIsNone(end_text.button(notification("對局結束", button=label)))
        for title in ("是否購買禮物", "是否離開", "是否退出對局", "選擇獎勵", "是否兌換物品",
                      "是否放棄", "是否放棄獎勵", "無法辨識"):
            self.assertIsNone(end_text.button(notification(title, button="確認")))

    def test_traditional_rematch_requires_correct_mode(self):
        for mode in ("修羅之戰·四人東", "修羅之戰·四人南", "修羅之戰·三人東"):
            frame = rematch_over_result(mode)
            expected = (366, 413) if mode.endswith("四人東") else None
            self.assertEqual(rematch.confirm(frame), expected)
            if expected is None:
                self.assertIsNone(end_text.button(frame))


class Progress(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stop = Event()
        self.stop.wait = Mock(return_value=False)
        self.page = Mock()
        browser = SimpleNamespace(page=self.page, check=Mock())
        self.w = WebWindow(browser, self.stop, random_mouse=False)
        with patch("main.OUT", Path(tmp.name)):
            self.m = Match(self.w, False, Mock())
        self.w.match = self.m
        self.m.seen = self.m.playing = True
        self.m.last_board = self.m.zero
        key = patch("web_window.emergency", return_value=False)
        key.start()
        self.addCleanup(key.stop)

    def test_call_avatar_is_table_local_and_only_for_soul_and_daguo(self):
        base = board()
        base[397:402, 200:214] = base[426:431, 204:222] = base[411:414, 205:213] = 230
        frame = base.copy()
        put(frame, "跳過", 620, 414, 28)
        put(frame, "吃", 483, 414, 28)

        def replay(*_):
            def read():
                return buttons.buttons(frame, include_pon=True)

            self.assertEqual(set(read()), {"skip", "chi", "uncertain"})
            self.m.advance(base, 1, 0)
            self.assertIn("uncertain", read())
            self.m.advance(base, 2, 1)
            opts = read()
            active = self.m.level in SOUL_LEVELS
            self.assertEqual("uncertain" not in opts, active)
            self.assertEqual(allowed(self.m, frame, opts["skip"]), active)

        with patch("series.Observer"), patch("main.Session.step"), patch.object(
                self.m, "_run_game", side_effect=replay):
            for level in LEVELS:
                with self.subTest(level=level):
                    self.m.level = level
                    self.m.run_game(1, 1, self.stop)
                    self.assertIsNone(buttons.avatar_check.get())

    def test_moving_brush_needs_both_words_at_the_same_offset(self):
        brush = buttons.brush_text
        frame = blank()
        refs = brush._refs()
        offsets = {}

        def sample(view, slot):
            offset = (918-view.shape[1], 562-view.shape[0])
            return offsets.get((offset, slot), np.zeros_like(refs["skip"]))

        with patch.object(brush, "directions", side_effect=sample):
            for key in ("chi", "pon", "kan", "riichi", "win"):
                with self.subTest(key=key):
                    slot = "riichi" if key == "riichi" else "single"
                    offsets = {((6, 1), "skip"): refs["skip"], ((6, 1), slot): refs[key]}
                    self.assertEqual(brush.moving_action(frame, warm=True), key)
                    if key == "riichi":
                        self.assertIsNone(brush.moving_action(frame, warm=False))
                    offsets[(8, 1), "skip"] = refs["skip"]
                    offsets[(8, 1), "single"] = refs["chi" if key != "chi" else "pon"]
                    self.assertIsNone(brush.moving_action(frame, warm=True))
                    offsets = {((6, 1), "skip"): refs["skip"], ((7, 1), slot): refs[key]}
                    self.assertIsNone(brush.moving_action(frame, warm=True))
                    half = refs[key].copy()
                    half[1] = 0
                    offsets[(6, 1), slot] = half
                    self.assertIsNone(brush.moving_action(frame, warm=True))

    def test_moving_action_keeps_secondary_buttons_and_unknown_guard(self):
        frame = blank()
        put(frame, "跳過", 627, 415, 28)
        put(frame, "碰", 346, 414, 28)
        with patch.object(buttons.brush_text, "moving_action", return_value="kan") as detect:
            buttons.buttons(frame, include_pon=True)
            detect.assert_not_called()
            check = buttons.AvatarCheck()
            self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
            buttons.buttons(frame)
            detect.assert_not_called()
            opts = buttons.buttons(frame, include_pon=True)
            self.assertEqual(opts, {"skip": (620, 414), "kan": (483, 414), "pon": (346, 414)})
            put(frame, "未知", 209, 414, 28)
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
            put(frame, "榮和", 209, 414, 28)
            self.assertIn("win", buttons.buttons(frame, include_pon=True))

    # 抬高的换牌可能占到头像附近。这里检查牌面外观不能替代座位身份。
    def test_raised_exchange_tiles_cannot_replace_avatar(self):
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        base = board()
        put(base, "未知", 209, 425, 16)
        for _ in range(2):
            check.observe(base.copy(), exchanging=True)
        self.assertTrue(check.unchanged(base))
        for x in vision.HAND[1:4]:
            for tag in ("tag", "tag2", None):
                with self.subTest(x=x, tag=tag):
                    raised = board(hover=x)
                    put(raised, "未知", 209, 425, 16)
                    if tag:
                        stamp(raised, tag, x-15, 428)
                    else:
                        # 标签样式改变时仍可从牌的位置排除。
                        raised[425:439, x-15:x+15] = 215
                    for _ in range(2):
                        check.observe(raised.copy(), exchanging=True)
                    self.assertTrue(check.unchanged(base))
        for word, key in (("碰", "pon"), ("吃", "chi"), ("槓", "kan"), ("立直", "riichi")):
            prompt = base.copy()
            put(prompt, "跳過", 620, 414, 28)
            put(prompt, word, 483, 414, 28)
            self.assertEqual(set(buttons.buttons(prompt, include_pon=True)), {"skip", key})
            put(prompt, "榮和", 209, 414, 28)
            self.assertIn("win", buttons.buttons(prompt, include_pon=True))

    def test_covered_avatar_cannot_seed_a_reference(self):
        for x in vision.HAND[1:4]:
            with self.subTest(x=x):
                check = buttons.AvatarCheck()
                raised = board(hover=x)
                stamp(raised, "tag2", x-15, 428)
                for _ in range(3):
                    check.observe(raised.copy(), exchanging=True)
                self.assertIsNone(check.reference)
                clean = board(hover=vision.HAND[5])
                stamp(clean, "tag", x-15, 451)
                check.observe(clean, exchanging=True)
                self.assertIsNone(check.reference)
                check.observe(clean.copy(), exchanging=True)
                self.assertTrue(check.unchanged(clean))

    def test_raised_tag_during_transition_does_not_seed_avatar(self):
        check = buttons.AvatarCheck()
        partial = blank()
        stamp(partial, "tag", 159, 428)
        for _ in range(2):
            check.observe(partial.copy(), exchanging=True)
        self.assertIsNone(check.reference)

    def test_exchange_confirm_does_not_prevent_learning_the_avatar(self):
        check = buttons.AvatarCheck()
        base = blank()
        put(base, "確定", 620, 414, 28)
        for _ in range(2):
            check.observe(base)
        self.assertIsNone(check.reference)
        check.observe(base, exchanging=True)
        self.assertIsNone(check.reference)
        check.observe(base.copy(), exchanging=True)
        self.assertTrue(check.unchanged(base))
        prompt = base.copy()
        put(prompt, "跳過", 620, 414, 28)
        put(prompt, "碰", 483, 414, 28)
        put(prompt, "未知", 209, 414, 28)
        for _ in range(2):
            check.observe(prompt, exchanging=True)
        self.assertFalse(check.unchanged(prompt))

    def test_mid_game_pon_requires_same_avatar_across_turns(self):
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        base = blank()
        base[390:395, 194:196] = base[411:418, 234:242] = 230
        for x in range(184, 251, 10):
            base[423:432, x:x+8] = 230
        prompt = base.copy()
        put(prompt, "跳過", 620, 414, 28)
        put(prompt, "碰", 483, 414, 28)

        def read():
            return buttons.buttons(prompt, include_pon=True)

        for seat in ("self", "self", None):
            check.observe(base, seat=seat)
            self.assertIn("uncertain", read())
        check.observe(base.copy(), seat="right")
        self.assertEqual(set(read()), {"skip", "pon"})
        prompt[412:417, 203:215] = 230
        self.assertIn("uncertain", read())
        self.assertFalse(buttons.safe_to_skip(read()))

    def test_warm_avatar_needs_separate_turns_and_keeps_win(self):
        base = blank()
        base[389:407, 186:222] = (40, 55, 198)
        put(base, "未知", 209, 422, 16)
        self.assertTrue(buttons._warm_button(base[389:439, 159:259]))
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        for seat in ("left", None, "left"):
            check.observe(base, seat=seat)
            self.assertIsNone(check.reference)
        prompt = base.copy()
        put(prompt, "跳過", 620, 414, 28)
        put(prompt, "碰", 483, 414, 28)
        self.assertIn("uncertain", buttons.buttons(prompt, include_pon=True))
        check.observe(base, seat="right")
        self.assertEqual(set(buttons.buttons(prompt, include_pon=True)), {"skip", "pon"})
        put(prompt, "榮和", 209, 414, 28)
        opts = buttons.buttons(prompt, include_pon=True)
        self.assertIn("win", opts)
        self.assertFalse(buttons.safe_to_skip(opts))

    def test_bright_table_texture_requires_two_turns_or_verified_exchange(self):
        base = blank()
        put(base, "未知", 483, 414, 22)
        base[409:415, 596:608] = 170
        self.assertTrue(buttons._glyphs(base[389:439, 433:533], 121))
        for exchange in (True, False):
            check = buttons.AvatarCheck()
            check.observe(base, exchanging=exchange, seat="left")
            check.observe(base.copy(), exchanging=exchange, seat="left")
            self.assertEqual(check.unchanged(base), exchange)
            check.observe(base.copy(), seat="right")
            self.assertTrue(check.unchanged(base))

    def test_avatar_reference_cannot_follow_gradual_button_fade(self):
        check = buttons.AvatarCheck()
        base = blank()
        base[403:423, 198:220] = 200
        check.observe(base, seat="self")
        for brightness in (210, 220):
            base[409:417, 206:212] = brightness
            check.observe(base)
        check.observe(base, seat="left")
        self.assertIsNone(check.reference)

    def test_early_third_button_cannot_become_the_avatar(self):
        base = blank()
        put(base, "未知", 209, 414, 28)
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        for seat in ("left", "left", None, "left"):
            check.observe(base, seat=seat)
        self.assertIsNone(check.reference)
        prompt = base.copy()
        put(prompt, "跳過", 620, 414, 28)
        put(prompt, "碰", 483, 414, 28)
        check.observe(prompt, seat="right")
        self.assertIsNone(check.reference)
        self.assertIn("uncertain", buttons.buttons(prompt, include_pon=True))

    def test_riichi_ignores_only_the_unchanged_avatar(self):
        base = blank()
        base[397:402, 200:214] = base[426:431, 204:222] = base[411:414, 205:213] = 230
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        frame = base.copy()
        put(frame, "跳過", 620, 414, 28)
        put(frame, "立直", 483, 414, 28)
        self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
        check.observe(base)
        check.observe(base.copy())
        self.assertEqual(set(buttons.buttons(frame, include_pon=True)), {"skip", "riichi"})
        put(frame, "未知", 346, 414, 28)
        self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
        put(frame, "榮和", 209, 414, 28)
        self.assertIn("win", buttons.buttons(frame, include_pon=True))

    def test_third_button_and_fade_in_still_block_skip(self):
        base = blank()
        base[397:402, 200:214] = base[426:431, 204:222] = base[411:414, 205:213] = 230
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        check.observe(base)
        check.observe(base.copy())
        for word, expected in (("", None), ("未知", "uncertain"), ("榮和", "win")):
            frame = base.copy()
            if word:
                put(frame, word, 209, 414, 28)
                check.observe(frame)
            for x, label in ((620, "跳過"), (483, "碰"), (346, "槓")):
                put(frame, label, x, 414, 28)
            check.observe(frame)
            opts = buttons.buttons(frame, include_pon=True)
            self.assertEqual(set(opts), {"skip", "pon", "kan"} | ({expected} if expected else set()))
            self.assertEqual(buttons.safe_to_skip(opts), not word)

    def test_last_game_waits_for_progress_then_confirms_once(self):
        page = result()
        with patch("series.perf_counter", side_effect=count(0, .2)):
            self.w.frame = Mock(side_effect=[result(False), result(False), page, page, page])
            self.assertTrue(self.m._run_game(1, 1, self.stop, Mock()))
        self.page.mouse.down.assert_called_once()
        self.assertGreater(self.page.mouse.move.call_args_list[0].args[0], 1000)
        self.assertFalse(self.m.requeued)

    def test_timeout_after_completion_does_not_fail_game(self):
        with patch("series.perf_counter", side_effect=count(0, .2)):
            self.w.frame = Mock(side_effect=[result(False), result(False), Interrupted("取图超时")])
            self.assertTrue(self.m._run_game(1, 1, self.stop, Mock()))
        self.m.emit.assert_any_call("completed", 1)
        self.page.mouse.down.assert_not_called()

    def test_riichi_becoming_kan_never_presses(self):
        frame = board()
        put(frame, "跳過", 620, 414, 27)
        put(frame, "杠", 483, 414, 27)
        target = buttons.buttons(frame)["kan"]
        self.w.frame = Mock(return_value=frame)
        self.assertFalse(self.m.special("riichi", target))
        self.page.mouse.down.assert_not_called()
        self.assertTrue(self.m.special("kan", target))
        self.page.mouse.down.assert_called_once()

    def test_switch_already_set_during_motion(self):
        frame = board()
        self.w.frame = Mock(return_value=frame)
        self.assertTrue(vision.switches(frame)[1])
        self.assertFalse(self.w.click(19, 315, verify=lambda a: not vision.switches(a)[1]))
        self.page.mouse.down.assert_not_called()

    def test_more_games_replay_only(self):
        page = result()
        self.m.ended = True
        self.w.frame = Mock(return_value=page)
        self.m.settle(page, 1)
        self.m.settle(page, 1.5)
        self.page.mouse.down.assert_called_once()
        self.assertLess(self.page.mouse.move.call_args_list[0].args[0], 930)
        self.assertTrue(self.m.requeued)

    def test_queued_can_confirm_daily_but_not_exit_result(self):
        self.m.awaiting_next = self.m.replay_seen = True
        self.m.seen = False
        for stage, page in enumerate((result(False, replay=False), result(replay=False))):
            self.w.frame = Mock(return_value=page)
            self.m.settle(page, 1 + stage)
            self.m.settle(page, 1.5 + stage)
        self.page.mouse.down.assert_called_once()
        self.assertEqual(self.m.result_clicks, {end_text.PROGRESS_OK: 1})
        self.assertTrue(self.m.awaiting_next)

    def test_foreground_prompt_replaces_replay_during_motion(self):
        page = result()
        popup = rematch_over_result("修羅之戰·四人東")
        self.m.ended = True
        self.w.frame = Mock(side_effect=[page, popup])
        self.m.settle(page, 1)
        self.m.settle(page, 1.5)
        self.page.mouse.down.assert_not_called()
        self.assertFalse(self.m.replay_seen)
        self.w.frame = Mock(return_value=popup)
        self.m.advance(popup, 2, 1.5)
        self.page.mouse.down.assert_called_once()
        self.assertEqual(self.m.rematch_clicks, 1)
        self.assertFalse(self.m.requeued)

    def test_stable_blank_progress_only_once_and_never_on_unknown_page(self):
        page = result(replay=False)
        page[430:] = 40
        self.m.ended = True
        self.w.frame = Mock(return_value=page)
        for t in (1, 2, 4.9):
            self.m.settle(page, t)
        self.page.mouse.down.assert_not_called()
        for t in (5.1, 8, 13):
            self.m.settle(page, t)
        self.page.mouse.down.assert_called_once()
        self.assertEqual(self.m.result_clicks[end_text.PROGRESS_BLANK], 1)
        page[445:466, 528:573] = 210
        self.assertIsNone(end_text.button(page, allow_progress=True))
        self.assertIsNone(end_text.button(blank(), allow_progress=True))
        self.assertIsNone(end_text.button(result(confirm="取消", replay=False), allow_progress=True))

    def test_button_appearing_during_blank_move_cancels_press(self):
        page = result(replay=False)
        page[430:] = 40
        self.m.ended = True
        self.w.frame = Mock(side_effect=[page, page, result()])
        self.m.settle(page, 1)
        self.m.settle(page, 5.1)
        self.page.mouse.down.assert_not_called()

    def test_no_replay_does_not_exit_and_changed_progress_cancels(self):
        self.m.ended = True
        self.assertIsNone(end_text.button(result(replay=False)))
        self.assertIsNone(end_text.progress_confirm(result(confirm="取消")))
        self.assertIsNone(end_text.progress_confirm(result(False)))
        self.w.frame = Mock(side_effect=[result(), result(False)])
        self.m.finish_progress(result(), self.stop)
        self.page.mouse.down.assert_not_called()
