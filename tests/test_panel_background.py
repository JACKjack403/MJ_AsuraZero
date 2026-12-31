"""隐藏的本机 Tk 面板，验证队列节拍和连接转换。无登录、任务线程或游戏输入。"""

import tkinter as tk
from unittest import TestCase
from unittest.mock import Mock, patch

import panel


class PanelQueue(TestCase):
    def build(self, enabled=True):
        feature = patch.object(panel, "BACKGROUND", enabled)
        feature.start()
        self.addCleanup(feature.stop)
        root = tk.Tk()
        root.withdraw()
        with patch.object(panel, "load_account", return_value=None):
            self.ui = panel.Panel(root)
        self.root = root
        self.addCleanup(root.destroy)
        return self.ui

    def check(self, delay):
        ui = self.ui
        self.assertEqual(ui._drain_ms, delay)
        ids = self.root.tk.call("after", "info")
        drains = [job for job in ids if "_drain_due" in self.root.tk.call("after", "info", job)[0]]
        self.assertEqual(drains, [ui._drain_id])

    def test_start_replaces_idle_timer_without_duplicates(self):
        ui = self.build()
        self.check(800)
        previous = ui._drain_id
        with patch("panel.threading.Thread") as worker:
            ui.go.invoke()
            worker.return_value.start.assert_called_once()
        self.check(80)
        self.assertNotEqual(ui._drain_id, previous)
        active = ui._drain_id
        for _ in range(10):
            ui._schedule_drain()
        self.assertEqual(ui._drain_id, active)
        ui.cancel()
        self.check(80)
        ui.events.put(("finished", None))
        ui._drain()
        self.check(800)
        for _ in range(6):
            ui._lock(True)
            self.check(80)
            ui._lock(False)
            ui._drain()
            self.check(800)

    def test_pending_fill_health_and_busy_connections_keep_original_delay(self):
        ui = self.build()
        ui.mode_buttons[1].invoke()
        ui.web = Mock()
        ui.web_button.invoke()
        self.assertEqual(ui.connection, "pending")
        self.check(80)
        for state in ("filling", "ready"):
            ui.events.put(("web", (state, "测试连接")))
            ui._drain()
            self.check(80)
        ui.web.health.assert_called_once()
        ui.events.put(("web", ("off", "已关闭")))
        ui._drain()
        self.check(80)
        ui.events.put(("health", None))
        ui._drain()
        self.check(800)

    def test_electron_f8_and_takeover_keep_original_delay(self):
        ui = self.build()
        ui.mode_buttons[2].invoke()
        client = Mock(ready=True, closing=False, filling=False, epoch=7)
        with patch("electron_session.ElectronSession", return_value=client):
            ui.web_button.invoke()
        self.assertIs(ui.electron, client)
        self.check(80)
        ui.events.put(("electron", (client, "requestStart", 7)))
        ui._drain()
        self.assertTrue(ui.busy)
        self.check(80)
        ui.cancel()
        client.send.assert_called_with("manual")
        ui.events.put(("electron", (client, "returned", {"problem": False, "reason": "已交还"})))
        ui._drain()
        self.assertFalse(ui.busy)
        self.check(80)
        ui.events.put(("electron", (client, "closed", "已关闭")))
        ui._drain()
        self.check(800)

    def test_remaining_events_do_not_enter_backoff(self):
        ui = self.build()
        for n in range(101):
            ui.events.put(("status", str(n)))
        ui._drain()
        self.check(80)
        ui._drain()
        self.check(800)
        self.assertEqual(ui.status["text"], "100")

    def test_disabled_keeps_original_interval(self):
        ui = self.build(enabled=False)
        self.check(80)
        ui._lock(True)
        ui._drain()
        self.check(80)
        ui._lock(False)
        ui._drain()
        self.check(80)
