"""离线验证两类结算画面。合成样本随仓库可用，实图只从本机读取。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

import end_text
import series
import vision
from window import BASE, load

DATA = Path(os.environ.get("ASURA34_TESTDATA", BASE / "out" / "settlement34"))


class SyntheticSettlement(TestCase):
    def test_reward_recheck_tracks_centered_items_through_character_animation(self):
        for count in (1, 2, 3, 4):
            with self.subTest(count=count):
                a = np.full((562, 918, 3), 45, np.uint8)
                a[179:181] = a[372:374] = (210, 255, 255)
                a[119:160, 381:537] = load(BASE / "samples" / "reward_title.png")
                for i in range(count):
                    x = round(459 + (i - (count-1)/2) * 103)
                    a[210:275, x-32:x+33] = (80, 125, 72)
                b = a.copy()
                # 单侧立绘里即使有方框也不是物品。文字和底部透明区域会透出动效。
                b[210:275, 169:234] = 135
                if count <= 2:
                    b[210:275, 272:337] = 135
                b[286:354, 315:486] = 109
                b[391:449, 365:560] = (72, 69, 109)
                self.assertTrue(end_text.same_reward_banner(a, b, (459, 426)))
                self.assertTrue(end_text.same_reward_banner(b, a, (459, 426)))
                b[222:260, x-13:x+17] = 230
                self.assertFalse(end_text.same_reward_banner(a, b, (459, 426)))

    def test_bright_confirm_and_cyan_icons_require_three_rows(self):
        a = np.zeros((562, 918, 3), np.uint8)
        a[477:515, 775:894] = (190, 255, 255)
        a[484:508, 811:856] = load(BASE / "samples" / "end_ok.png")
        for x, y in ((710, 169), (708, 264), (755, 353)):
            self.assertFalse(vision.result_page(a))
            cv2.circle(a, (x, y), 11, (255, 255, 45), -1)
            cv2.rectangle(a, (x-3, y-3), (x+3, y+3), (255, 255, 255), -1)
        self.assertTrue(vision.result_page(a))
        a[465:] //= 2
        self.assertFalse(vision.result_page(a))

    def test_solid_cyan_discs_need_separate_white_ink(self):
        a = np.zeros((562, 918, 3), np.uint8)
        a[477:515, 775:894] = (190, 255, 255)
        a[484:508, 811:856] = load(BASE / "samples" / "end_ok.png")
        centers = ((710, 169), (708, 264), (755, 353))
        for point in centers:
            cv2.circle(a, point, 11, (255, 255, 135), -1)
        self.assertFalse(vision.result_page(a))
        for point in centers:
            cv2.circle(a, point, 3, (255, 255, 255), -1)
        self.assertTrue(vision.result_page(a))

    def test_reward_vetoes_wide_buttons_even_without_readable_label(self):
        a = np.full((562, 918, 3), 160, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        a[119:160, 381:537] = load(BASE / "samples" / "reward_title.png")
        with patch("end_text.labels", return_value=[]):
            self.assertEqual(end_text.notice(a), (end_text.REWARD, (459, 426)))
            for width in (180, 240, 300):
                with self.subTest(width=width):
                    b = a.copy()
                    cv2.rectangle(b, (459-width//2, 398), (459+width//2, 454), (245, 125, 35), -1)
                    self.assertIsNone(end_text.notice(b))
        with patch("end_text.labels", return_value=[("前往", .99, (329, 390))]):
            self.assertIsNone(end_text.notice(a))

    def test_bright_overlay_requires_title_borders_and_clear_foreground(self):
        a = np.full((562, 918, 3), 160, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        a[119:160, 381:537] = load(BASE / "samples" / "reward_title.png")
        self.assertEqual(end_text.notice(a), (end_text.REWARD, (459, 426)))
        for start, end in ((119, 160), (178, 180), (372, 374)):
            b = a.copy()
            b[start:end] = 160
            self.assertIsNone(end_text.notice(b))
        cv2.rectangle(a, (245, 202), (680, 354), (123, 170, 236), 3)
        self.assertIsNone(end_text.notice(a))

    def test_web_reward_needs_both_title_halves_and_clear_foreground(self):
        a = np.full((562, 918, 3), 160, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        # 繁体首字与简体模板不同，整行 OCR 又缺「獎勵」。仅右半保留真实笔画。
        a[119:160, 459:537] = load(BASE / "samples" / "reward_title.png")[:, 78:]

        def read(parts):
            return [("获得", .99) if part.shape[1] < 100 else ("获得与", .72) for part in parts]

        with patch("end_text.labels", return_value=[]), patch("end_text._read", side_effect=read):
            self.assertEqual(end_text.notice(a), (end_text.REWARD, (459, 426)))
            for start, end in ((119, 160), (178, 180), (372, 374)):
                b = a.copy()
                b[start:end] = 160
                self.assertIsNone(end_text.notice(b))
        with patch("end_text.labels", return_value=[]):
            for prefix in (("领取", .99), ("获得", .65)):
                with patch("end_text._read", return_value=[prefix, prefix]):
                    self.assertIsNone(end_text.notice(a))

    # 标题上半部和下半部是独立证据。牌桌动作仍可见时，金色背景不能单独证明已经结算。
    def test_electron_result_recovers_gold_title_only_with_both_halves_and_no_actions(self):
        a = np.full((562, 918, 3), 160, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        # 整幅蓝通道没有字，仅红绿分量可见右半标题。
        ink = load(BASE / "samples" / "reward_title.png")[:, 78:, 0]
        a[119:160, 459:537, 1:] = ink[:, :, None]
        target = (end_text.REWARD, (459, 426))

        def read(parts):
            return [("获得", .94) if p.shape[1] == 85 else ("获得与", .70) for p in parts]

        with patch("end_text.labels", return_value=[]) as rows, patch("end_text._read", side_effect=read):
            self.assertIsNone(end_text.notice(a))
            self.assertEqual(end_text.notice(a, electron_result=True), target)
            for start, end in ((119, 160), (178, 180), (372, 374)):
                b = a.copy()
                b[start:end] = 160
                self.assertIsNone(end_text.notice(b, electron_result=True))
            b = a.copy()
            b[396:468, 340:579] = (77, 210, 255)
            self.assertIsNone(end_text.notice(b, electron_result=True))
            for word in ("确认", "自选", "领取", "购买", "网络连接", "取消"):
                rows.return_value = [(word, .98, (329, 350))]
                self.assertIsNone(end_text.notice(a, electron_result=True))
            rows.return_value = []
            for prefix in (("获得", .89), ("选择", .99)):
                with patch("end_text._read", return_value=[prefix]):
                    self.assertIsNone(end_text.notice(a, electron_result=True))

    def test_electron_dim_title_requires_near_gold_and_independent_green_detail(self):
        a = np.full((562, 918, 3), 160, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        ink = load(BASE / "samples" / "reward_title.png")[:, 78:, 0]
        a[119:160, 459:537, 1] = ink
        a[119:160, 459:537, 2] = np.maximum(ink.astype(int) - 135, 0)

        def read(parts):
            return [("获得", .94) if p.shape[1] == 85 else ("", 0) for p in parts]

        with patch("end_text.labels", return_value=[]), patch("end_text._read", side_effect=read):
            self.assertIsNone(end_text.notice(a))
            self.assertEqual(end_text.notice(a, electron_result=True), (end_text.REWARD, (459, 426)))
            with patch("end_text._read", return_value=[("领取", .99)]):
                self.assertIsNone(end_text.notice(a, electron_result=True))
            for row in (178, 372):
                changed = a.copy()
                changed[row:row+2] = 160
                self.assertIsNone(end_text.notice(changed, electron_result=True))
            a[119:160, 459:537, 2] = 0
            self.assertIsNone(end_text.notice(a, electron_result=True))

    def test_reward_checks_full_contours_and_button_fill_at_landing(self):
        a = np.full((562, 918, 3), 160, np.uint8)
        a[178:180] = a[372:374] = (210, 255, 255)
        a[119:160, 381:537] = load(BASE / "samples" / "reward_title.png")
        # 过曝背景只在从 y=325 截取后才像一个宽按钮。
        a[235:370, 120:400] = 245
        with patch("end_text.labels", return_value=[]):
            self.assertEqual(end_text.notice(a), (end_text.REWARD, (459, 426)))
            for color in ((245, 125, 35), (77, 210, 255)):
                b = a.copy()
                b[396:468, 340:579] = color  # 模拟按钮粘连背景，超出常规轮廓高度
                self.assertIsNone(end_text.notice(b))


@skipUnless(DATA.is_dir(), "缺少本地 3.4 结算回归素材")
class Settlement34(TestCase):
    def test_glare_with_obscured_title_and_scale_changes(self):
        rank = load(DATA / "standings_bright.png")
        for gain in (.8, 1., 1.68, 1.76, 2., 2.6, 3.):
            for zoom in (.965, 1., 1.035):
                with self.subTest(gain=gain, zoom=zoom):
                    frame = cv2.warpAffine(cv2.convertScaleAbs(rank, alpha=gain),
                                           cv2.getRotationMatrix2D((459, 281), 0, zoom), (918, 562))
                    frame[:110] = 0
                    self.assertTrue(vision.result_page(frame))

    def test_rank_requires_active_ink_and_three_real_rows(self):
        a = cv2.convertScaleAbs(load(DATA / "standings_bright.png"), alpha=1.76)
        a[:205] = 0
        self.assertTrue(vision.result_page(a))
        for change in ("two", "disabled", "whiteout", "gray", "blocks", "round"):
            with self.subTest(change=change):
                b = a.copy()
                if change == "two":
                    b[:300] = 0
                elif change == "disabled":
                    b[465:] //= 2
                elif change == "whiteout":
                    b[475:515, 770:900] = 255
                elif change == "gray":
                    b[465:] = cv2.cvtColor(b[465:], cv2.COLOR_BGR2GRAY)[:, :, None]
                elif change == "blocks":
                    b[:465] = 0
                    for x, y in [(708, 264), (755, 353), (799, 436)]:
                        b[y-10:y+10, x-10:x+10] = (250, 138, 5)
                else:
                    b[465:] = 0
                    icon = load(BASE / "samples" / "round_ok.png")
                    h, w = icon.shape[:2]
                    b[490:490+h, 790:790+w] = icon
                self.assertFalse(vision.result_page(b))

    def test_reward_stable_point_under_changes(self):
        gift = load(DATA / "reward_regions.png")
        for gain, zoom in ((.8, 1.), (1., 1.035), (1.76, .965), (2.6, 1.)):
            with self.subTest(gain=gain, zoom=zoom):
                a = cv2.convertScaleAbs(gift, alpha=gain)
                a[193:360, 40:878] = np.random.default_rng(6).integers(
                    0, 255, (167, 838, 3), dtype=np.uint8)
                frame = cv2.warpAffine(a, cv2.getRotationMatrix2D((459, 281), 0, zoom), (918, 562))
                self.assertEqual(end_text.notice(frame), (end_text.REWARD, (459, 426)))
        gift[190:360, 306:612] = (57, 44, 35)
        self.assertEqual(end_text.notice(gift), (end_text.REWARD, (459, 426)))

    def test_reward_protects_dialog_buttons_and_unreadable_frames(self):
        gift = load(DATA / "reward_regions.png")
        # 任一横线消失且三个通用落点不可用时，不允许走提示区路径。
        for top, bottom in ((115, 168), (169, 195), (364, 385)):
            a = gift.copy()
            a[top:bottom] = 0
            a[393:450] = 205
            self.assertIsNone(end_text.notice(a))
        a = gift.copy()
        cv2.rectangle(a, (245, 202), (680, 354), (123, 170, 236), 3)
        self.assertIsNone(end_text.notice(a))
        gift[470:523, 628:903] = load(DATA / "replay_buttons.png")
        self.assertIsNone(end_text.notice(gift))
        for name in ("standings_regions", "standings_bright", "rematch_dialog"):
            self.assertIsNone(end_text.notice(load(DATA / (name + ".png"))))

    def test_at_timeout_wait_for_rank_to_settle_and_stop_at_target(self):
        rank = cv2.convertScaleAbs(load(DATA / "standings_bright.png"), alpha=1.76)
        w = Mock(web_mode=False)
        w.frame.return_value = rank
        emit, stop = Mock(), Event()
        stop.wait = Mock(return_value=False)
        with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
            game = series.Match(w, False, emit)
            game.last_board = 0
            game.seen = game.playing = True
            ticks = [0, 90.5, 90.57, 90.8, 90.87]
            with patch("series.perf_counter", side_effect=ticks):
                self.assertTrue(game._run_game(1, 1, stop, Mock()))
            self.assertEqual(emit.call_args_list.count(call("completed", 1)), 1)
            w.click.assert_not_called()
