"""结算同帧复核和未按下的安全退回。"""
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import end_text
from tests.test_web import blank, fake_match
from web_window import WebWindow


class SettlementRecheck(TestCase):
    def setUp(self):
        self.browser = SimpleNamespace(page=Mock(), electron=True, input_locked=True, check=Mock())
        self.win = WebWindow(self.browser, Event(), random_mouse=False)
        self.win.match = fake_match(ended=True, log=Mock(), can_confirm=lambda frame: True)
        self.win.frame = Mock(side_effect=lambda: blank() + 180)
        self.win.move = Mock()
        self.win._wait = Mock()
        self.mouse = self.browser.page.mouse
        self.target = (834, 496)
        self.ok = ("确认", self.target)

    def click(self):
        check = end_text.ResultCheck(lambda a, result: result == self.ok)
        return self.win.click(*self.target, verify=check)

    def test_same_frame_once_then_new_button_must_be_read(self):
        self.mouse.down.return_value = False
        with patch("end_text.button", side_effect=[self.ok, (end_text.REPLAY, (690, 496)), self.ok]) as read:
            self.assertFalse(self.click())
            self.win.match.log.assert_called_once_with("result_recheck", self.target)
            self.mouse.up.assert_not_called()
            self.assertFalse(self.click())
            self.mouse.down.assert_called_once_with(button="left", settlement=True)
            self.mouse.down.return_value = None
            self.assertTrue(self.click())
            self.assertEqual(read.call_count, 3)
            self.mouse.up.assert_called_once_with(button="left")

    def test_shared_result_does_not_bypass_second_guard(self):
        with patch("end_text.button", return_value=("继续", self.target)):
            self.assertFalse(self.click())
        self.mouse.down.assert_not_called()

    # 让文字识别耗尽旧帧的有效期，再观察按键前使用的是哪一张画面。
    def test_slow_ocr_uses_fresh_frame_before_press(self):
        for age in (1845, 1502, 1368, 1571, 1439):
            time = [0]
            def capture():
                time[0] = 0
                return blank() + 180
            def read(*args, **kwargs):
                time[0] += age
                return self.ok
            self.win.frame.side_effect = capture
            self.mouse.down.side_effect = lambda **kwargs: time[0] < 950
            with patch("end_text.button", side_effect=read) as ocr:
                self.assertTrue(self.click())
                ocr.assert_called_once()
            self.assertEqual(time[0], 0)
        self.assertEqual(self.mouse.down.call_count, 5)
        self.assertEqual(self.mouse.up.call_count, 5)

    def test_new_frame_vetoes_another_choice_or_changed_text(self):
        for x in (688, 834):
            before = blank() + 180
            after = before.copy()
            after[485:508, x-21:x+21] = 20
            self.win.frame.side_effect = [before, after]
            with patch("end_text.button", return_value=self.ok):
                self.assertFalse(self.click())
        self.mouse.down.assert_not_called()
        self.mouse.up.assert_not_called()

    def test_rank_effects_can_reach_the_middle_of_the_button_row(self):
        for word, x in (("确认", 833), (end_text.REPLAY, 699)):
            with self.subTest(word=word):
                self.target = (x, 497)
                self.ok = (word, self.target)
                before = blank() + 180
                after = before.copy()
                after[430:551, 458:604] = 62
                self.win.frame.side_effect = [before, after]
                with patch("end_text.button", return_value=self.ok):
                    self.assertTrue(self.click())
        self.assertEqual(self.mouse.down.call_count, 2)
        self.assertEqual(self.mouse.up.call_count, 2)

    def test_rank_effects_cannot_hide_a_new_choice(self):
        for x in (535, 699):
            with self.subTest(x=x):
                before = blank() + 180
                after = before.copy()
                after[430:551, 458:604] = 62
                after[478:514, x-58:x+58] = (202, 116, 52)
                self.win.frame.side_effect = [before, after]
                with patch("end_text.button", return_value=self.ok):
                    self.assertFalse(self.click())
        self.mouse.down.assert_not_called()

    def test_other_result_layout_still_checks_the_full_row(self):
        self.target = (768, 445)
        self.ok = ("确认", self.target)
        before = blank() + 180
        after = before.copy()
        after[:, 458:515] = 62
        self.win.frame.side_effect = [before, after]
        with patch("end_text.button", return_value=self.ok):
            self.assertFalse(self.click())
        self.mouse.down.assert_not_called()

    def test_new_option_merged_with_bright_effect_still_vetoes_press(self):
        before = blank() + 180
        before[393:551, 460:495] = (255, 175, 62)
        after = before.copy()
        after[478:514, 468:588] = (255, 175, 62)
        self.win.frame.side_effect = [before, after]
        with patch("end_text.button", return_value=self.ok):
            self.assertFalse(self.click())
        self.mouse.down.assert_not_called()

    def test_new_dialog_or_changed_mapping_must_cancel(self):
        before, after = blank() + 180, blank() + 180
        self.win.frame.side_effect = [before, after]
        with patch("end_text.button", return_value=self.ok), patch(
                "end_text.dialog_bounds", side_effect=lambda f: (170, 96, 578, 372) if f is after else None):
            self.assertFalse(self.click())
        frames = iter([before, after])
        def change():
            frame = next(frames)
            self.win.layout.uncertain = frame is after
            return frame
        self.win.frame.side_effect = change
        with patch("end_text.button", return_value=self.ok):
            self.assertFalse(self.click())
        self.mouse.down.assert_not_called()

    def test_animation_outside_buttons_and_ordinary_actions(self):
        before, after = blank() + 180, blank() + 180
        after[:, :400] = 80
        self.win.frame.side_effect = [before, after]
        with patch("end_text.button", return_value=self.ok):
            self.assertTrue(self.click())
        self.win.match.ended = False
        self.win.frame.side_effect = [before]
        with patch("web_window.allowed", return_value=True):
            self.assertTrue(self.win.click(604, 414, verify=lambda f: True))
        self.mouse.down.assert_called_with(button="left")

    def test_missing_target_is_not_reused_across_frames(self):
        frame = blank()
        check = end_text.ResultCheck(lambda a, result: result == self.ok)
        with patch("end_text.button", side_effect=[self.ok, None]) as read:
            self.assertTrue(check(frame))
            self.assertFalse(check(frame.copy()))
            self.assertEqual(read.call_count, 2)
