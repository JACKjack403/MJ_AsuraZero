"""所有数据均为虚构。测试不访问真实网页、系统凭据或桌面键鼠。"""

import tkinter as tk
import unittest
from queue import Queue
from threading import Event
from unittest.mock import Mock, patch

import login_fill as login
import panel
import web_session


def children(widget):
    for child in widget.winfo_children():
        yield child
        yield from children(child)


class LoginTests(unittest.TestCase):
    def setUp(self):
        self.account = login.Account("test@example.invalid", "Fake!23")
        self.page = Mock(url=web_session.ENTRY, viewport_size={"width": 1152, "height": 720})
        self.page.context.pages = [self.page]
        self.page.is_closed.return_value = False
        self.page.locator.side_effect = lambda selector: (
            self.canvas if selector.startswith("canvas") else self.input
        )
        self.canvas, self.input = Mock(), Mock()
        self.canvas.count.return_value = 1
        self.canvas.bounding_box.return_value = {"x": 0, "y": 36, "width": 1152, "height": 648}
        self.input.count.return_value = 0
        self.page.evaluate.return_value = True
        self.cancel = Event()
        self.capture = Mock()

    def fill(self):
        with patch.object(login, "login_screen", return_value=True):
            return login.autofill(self.page, self.account, self.cancel, self.capture)

    def test_only_two_fields_and_no_submit(self):
        self.assertTrue(self.fill())
        self.assertEqual([c.args for c in self.page.mouse.click.call_args_list],
                         [(830, 222), (830, 291)])
        self.capture.assert_called_once_with()
        self.assertEqual(self.page.evaluate.call_args.args[1][1:], [True, self.account.password])
        self.page.keyboard.press.assert_not_called()

    def test_wrong_url_extra_tab_or_touched_form(self):
        self.page.url = "https://example.invalid/1/"
        self.assertFalse(self.fill())
        self.page.url = web_session.ENTRY
        self.page.context.pages.append(Mock())
        self.assertFalse(self.fill())
        self.page.context.pages.pop()
        self.input.count.return_value = 1
        self.assertFalse(self.fill())
        self.page.mouse.click.assert_not_called()
        self.page.evaluate.assert_not_called()

    def test_cancel_after_email(self):
        self.page.wait_for_timeout.side_effect = lambda _: self.cancel.set()
        self.assertFalse(self.fill())
        self.page.mouse.click.assert_called_once_with(830, 222)
        self.assertNotIn(self.account.password, str(self.page.mock_calls))

    def test_user_changed_email(self):
        self.page.evaluate.side_effect = [True, True, True, False]
        self.assertFalse(self.fill())
        self.page.mouse.click.assert_called_once_with(830, 222)
        self.assertNotIn(self.account.password, str(self.page.mock_calls))

    def test_no_credentials_in_error_message(self):
        worker = web_session.WebWorker(Queue())
        worker.browser = Mock()
        with patch.object(login, "autofill", side_effect=RuntimeError(self.account.password)):
            worker.connect(self.account)
            worker.pool.shutdown(wait=True)
        events = list(worker.events.queue)
        self.assertEqual([event[1][0] for event in events], ["filling", "ready"])
        self.assertNotIn(self.account.password, repr(events))
        self.assertNotIn(self.account.email, repr(events))
        self.assertNotIn(self.account.password, repr(self.account))

    def test_credential_lifecycle(self):
        with patch.object(login, "cred") as store:
            login.save_account(self.account)
            item = store.CredWrite.call_args.args[0].copy()
            self.assertEqual(item["TargetName"], login.TARGET)
            item["CredentialBlob"] = item["CredentialBlob"].encode("utf-16-le")
            store.CredRead.return_value = item
            self.assertEqual(login.load_account(), self.account)
            login.save_account(None)
            store.CredDelete.assert_called_once_with(login.TARGET, store.CRED_TYPE_GENERIC)

    def test_settings_and_cancel_button(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch.object(panel, "load_account", return_value=None):
            ui = panel.Panel(root)
        ui.web = Mock()
        with (patch.object(panel, "save_account") as save,
              patch.object(tk.Toplevel, "deiconify"), patch.object(tk.Toplevel, "grab_set")):
            ui.account_button.invoke()
            win = next(w for w in children(root) if isinstance(w, tk.Toplevel))
            email, password = [w for w in children(win) if isinstance(w, tk.Entry)]
            self.assertTrue(password.cget("show"))
            email.insert(0, self.account.email)
            password.insert(0, self.account.password)
            next(w for w in children(win) if isinstance(w, tk.Button)
                 and w.cget("text") == "保存并打开网页").invoke()
            save.assert_not_called()
            ui.web.connect.assert_called_once_with(self.account)
            ui._handle("web", ("filling", "等待登录"))
            self.assertEqual(ui.go.cget("state"), "disabled")
            ui.web_button.invoke()
            ui.web.skip_fill.set.assert_called_once()
            ui._handle("web", ("ready", "手动登录"))
            ui.account_button.invoke()
            win = next(w for w in children(root) if isinstance(w, tk.Toplevel))
            next(w for w in children(win) if isinstance(w, tk.Button)
                 and w.cget("text") == "清除账号").invoke()
            save.assert_called_once_with(None)
            self.assertIsNone(ui.account)
            self.assertNotIn(self.account.password, ui.log.get("1.0", "end"))
