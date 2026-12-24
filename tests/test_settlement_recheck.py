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
        self.win.frame = Mock(side_effect=lambda: blank() + 50)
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

    def test_missing_target_is_not_reused_across_frames(self):
        frame = blank()
        check = end_text.ResultCheck(lambda a, result: result == self.ok)
        with patch("end_text.button", side_effect=[self.ok, None]) as read:
            self.assertTrue(check(frame))
            self.assertFalse(check(frame.copy()))
            self.assertEqual(read.call_count, 2)
