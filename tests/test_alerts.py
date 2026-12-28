"""使用透明窗口和模拟音频验证提醒，不操作真实游戏或桌面鼠标。"""

import ctypes
import tkinter as tk
import unittest
from queue import Queue
from threading import Event
from unittest.mock import patch

import panel
import strategy
from window import Halt, ManualStop


class AlertTests(unittest.TestCase):
    def setUp(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch.object(panel, "load_account", return_value=None):
            self.ui = panel.Panel(root)
        self.ui._lock(True)
        show = tk.Toplevel.deiconify

        def transparent(window):
            window.attributes("-alpha", 0)
            show(window)

        mapping = patch.object(tk.Toplevel, "deiconify", transparent)
        mapping.start()
        self.addCleanup(mapping.stop)
        sound = patch("panel.winsound.PlaySound")
        self.play = sound.start()
        self.addCleanup(sound.stop)

    # 同一异常只提醒一次，恢复后应允许下一次独立事件再次提醒。
    def test_attention_deduplicates_and_clears_when_recovered(self):
        ui = self.ui
        ui._handle("attention", "请检查牌桌")
        popup = ui.alert
        self.assertTrue(popup.winfo_ismapped())
        user = ctypes.windll.user32
        hwnd = ctypes.c_void_p(user.GetAncestor(ctypes.c_void_p(popup.winfo_id()), 2))
        self.assertTrue(user.GetWindowLongW(hwnd, -20) & 0x08000000)
        ui._handle("attention", "仍在等待")
        self.assertIs(popup, ui.alert)
        self.assertTrue(self.play.call_args.args[1] & panel.winsound.SND_ASYNC)
        self.play.assert_called_once()
        ui._handle("recovered", None)
        self.assertIsNone(ui.alert)
        self.assertFalse(ui.stop.is_set())

    def test_takeover_button_stops_and_closes(self):
        ui = self.ui
        ui._handle("attention", "连接异常")
        row = ui.alert.winfo_children()[0].winfo_children()[-1]
        buttons = {b.cget("text"): b for b in row.winfo_children()}
        buttons["停止并手动接管"].invoke()
        self.assertTrue(ui.stop.is_set())
        self.assertIsNone(ui.alert)
        ui._handle("error", "已按要求停止")
        self.play.assert_called_once()
        self.assertIsNone(ui.alert)

    def test_task_error_survives_finished_and_web_health_report(self):
        ui = self.ui
        ui._handle("error", "断开连接")
        ui._handle("finished", None)
        ui._handle("web", ("error", "网页已断开"))
        self.assertEqual(ui.connection, "off")
        self.assertIsNotNone(ui.alert)
        self.assertFalse(ui.alert_running)
        self.play.assert_called_once()

    def test_no_audio_device_still_shows_popup(self):
        self.play.side_effect = RuntimeError
        with patch("panel.winsound.MessageBeep", side_effect=RuntimeError):
            self.ui._handle("error", "无法读取牌桌")
        self.assertIsNotNone(self.ui.alert)

    def test_manual_stop_and_normal_finish_are_silent(self):
        for error, event in [(ManualStop("用户切回游戏"), "log"), (Halt("牌桌未知"), "error")]:
            events = Queue()
            with patch("runner.run", side_effect=error):
                panel._worker(1, False, Event(), events, False, strategy.ORIGINAL)
            self.assertEqual(events.get_nowait()[0], event)
        self.ui._handle("completed", 1)
        self.ui._handle("finished", None)
        self.ui._handle("web", ("off", "专用网页已关闭"))
        self.play.assert_not_called()
