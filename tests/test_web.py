"""网页模式离线回归。这里没有真实浏览器、游戏、鼠标或网络。"""

import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from queue import Queue
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import panel
import runner
import strategy
import web_session
import web_window as web
from calls_ai import Call
from tactics import Tactics
from tools.check_web import stamp
from window import SIZE, Halt


def fake_match(**kw):
    values = {
        "seen": True,
        "playing": True,
        "ended": False,
        "awaiting_next": False,
        "on_table": Mock(return_value=True),
        "level": strategy.ORIGINAL,
        "first_board": 0,
        "turn": None,
        "frozen_until": 0,
        "tags": [],
        "declared": [],
    }
    values.update(kw)
    return SimpleNamespace(**values)


def blank():
    return np.zeros((SIZE[1], SIZE[0], 3), np.uint8)


class TestWeb(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = patch.object(runner, "OUT", Path(tmp.name))
        out.start()
        self.addCleanup(out.stop)
        self.browser = SimpleNamespace(page=Mock(), check=Mock(), capture=Mock())
        self.stop = Event()
        self.win = web.WebWindow(self.browser, self.stop)
        self.win.match = fake_match()
        self.mouse = self.browser.page.mouse
        self.key = patch("web_window.emergency", return_value=False)
        self.hotkey = self.key.start()
        self.addCleanup(self.key.stop)

    def test_locked_page_ignores_hotkey_and_honors_panel_stop(self):
        self.browser.input_locked = True
        self.hotkey.return_value = True
        self.win.check()
        self.hotkey.assert_not_called()
        self.assertFalse(self.stop.is_set())
        self.stop.set()
        with self.assertRaises(Halt):
            self.win.check()

    def test_four_levels_and_two_games_never_use_desktop(self):
        for level in strategy.LEVELS:
            events = Queue()
            with (
                patch.object(runner, "exclusive", nullcontext),
                patch.object(runner, "Window", side_effect=AssertionError),
                patch.object(runner, "warmup"),
                patch.object(runner, "Match") as match,
            ):
                panel._worker(2, False, self.stop, events, True, level, self.browser)
                self.assertEqual(match.call_count, 2)
                w, record, _, chosen = match.call_args.args
                self.assertEqual(chosen, level)
                self.assertIs(w.browser, self.browser)
                self.assertTrue(w.random_mouse)
                self.assertFalse(record)
                self.assertFalse(any(k == "error" for k, _ in events.queue))

    def test_unavailable_browser_never_falls_back(self):
        self.browser.check.side_effect = Halt("断开")
        with (
            patch.object(runner, "exclusive", nullcontext),
            patch.object(runner, "Window") as desktop,
        ):
            with self.assertRaisesRegex(Halt, "断开"):
                runner.run(1, False, self.stop, Mock(), web=self.browser)
            desktop.assert_not_called()
        self.mouse.down.assert_not_called()

    def test_mapping(self):
        self.assertEqual([web.point(x, 502).x for x in (128, 174, 219)], [161, 218, 275])
        self.assertLess(abs(web.point(128, 468).y - 593), 2)
        with self.assertRaises(Halt):
            web.point(918, 1)
        a = np.full((720, 1152, 3), (53, 110, 202), np.uint8)
        out = web.normalize(cv2.imencode(".png", a)[1])
        self.assertEqual(out.shape, (562, 918, 3))
        self.assertEqual(out[100, 200].tolist(), [53, 110, 202])
        with self.assertRaises(Halt):
            web.normalize(cv2.imencode(".png", a[:500])[1])

    def test_no_first_match_or_lobby_click(self):
        self.win.match.seen = False
        with self.assertRaises(Halt):
            self.win.click(650, 315)
        self.mouse.move.assert_not_called()
        lobby = blank()
        stamp(lobby, "friend", 566, 353)
        self.assertTrue(web.is_lobby(lobby))
        for m in (fake_match(), fake_match(ended=True), fake_match(awaiting_next=True, seen=False)):
            self.assertFalse(web.allowed(m, lobby, (640, 348)))
            self.assertFalse(web.allowed(m, lobby, (128, 502), True))
        self.mouse.down.assert_not_called()

    def test_discard_needs_own_turn_and_table(self):
        a = blank()
        self.assertFalse(web.allowed(self.win.match, a, (128, 502), True))
        a[263:273, 439:478] = (30, 230, 230)
        self.assertFalse(web.allowed(self.win.match, a, (128, 502), True))
        self.assertTrue(web.allowed(self.win.match, a, (128, 502), True, verify=lambda _: True))
        self.win.match.on_table.return_value = False
        self.assertFalse(web.allowed(self.win.match, a, (128, 502), True, verify=lambda _: True))

    def test_recheck_after_motion_and_reject_blank(self):
        self.win.frame = Mock(return_value=blank())
        self.stop.wait = Mock()
        with self.assertRaises(Halt):
            self.win.click(128, 502, discard=True)
        self.assertGreater(self.mouse.move.call_count, 1)
        self.mouse.down.assert_not_called()

    def test_stop_in_curve_and_hotkey(self):
        self.mouse.move.side_effect = lambda *_: self.stop.set()
        with self.assertRaises(Halt):
            self.win.click(128, 502, discard=True)
        self.mouse.down.assert_not_called()
        self.stop.clear()
        self.hotkey.return_value = True
        with self.assertRaises(Halt):
            self.win.frame()
        self.assertTrue(self.stop.is_set())
        self.browser.capture.assert_not_called()

    def test_release_on_interruption(self):
        self.win.random_mouse = False
        self.stop.wait = Mock()
        self.mouse.down.side_effect = lambda **_: self.stop.set()
        a = blank()
        a[263:273, 439:478] = (30, 230, 230)
        self.win.frame = Mock(return_value=a)
        with self.assertRaises(Halt):
            self.win.click(174, 502, discard=True, verify=lambda _: True)
        self.mouse.move.assert_called_once_with(218, web.point(174, 502).y)
        self.mouse.up.assert_called_once_with(button="left")

    def test_left_skip_never_overrides_win(self):
        with patch("web_window.buttons", return_value={"skip": (593,410), "win": (456,410)}):
            self.assertFalse(web.allowed(self.win.match, blank(), (593,410)))
            self.assertTrue(web.allowed(self.win.match, blank(), (456,410)))

    def test_skip_never_opens_browser_context_menu(self):
        self.stop.wait = Mock()
        a = blank()
        stamp(a, "skip", 556, 392)
        self.assertFalse(web.allowed(self.win.match, a, (593, 410), right=True))
        stamp(a, "pon", 432, 392)
        self.win.frame = Mock(return_value=a)
        self.win.click(593, 410, right=True)
        self.mouse.down.assert_called_once_with(button="left")
        self.mouse.up.assert_called_once_with(button="left")

    def test_recheck_call_kind_after_motion(self):
        tactics = Tactics(strategy.EXPERT)
        match = fake_match(level=strategy.EXPERT, tactics=tactics)
        self.win.match = match
        self.win.frame = Mock(return_value=blank())
        self.win.random_mouse = False
        self.stop.wait = Mock()
        target = (483, 414)
        with patch("web_window.buttons") as options:
            for kind in ("chi", "pon", "kan", "ankan", "kakan"):
                with self.subTest(kind=kind):
                    plan = Call(kind, (), ())
                    own = kind in ("ankan", "kakan")
                    tactics.pending_call = None if own else plan
                    tactics.kan = plan if own else None
                    key = "kan" if own else kind
                    options.return_value = {key: target, "skip": (620, 414)}
                    self.assertTrue(web.allowed(match, blank(), target))
                    options.return_value["win"] = (346, 414)
                    self.assertFalse(web.allowed(match, blank(), target))
                    options.return_value = {"pon" if key == "chi" else "chi": target}
                    with self.assertRaises(Halt):
                        self.win.click(*target)
            self.mouse.down.assert_not_called()

    def test_rematch_only_verified_target(self):
        frame = blank()
        m = fake_match(awaiting_next=True, seen=False)
        with patch(
            "web_window.rematch.inspect",
            return_value=SimpleNamespace(foreground=True, point=(366, 413)),
        ):
            self.assertTrue(web.allowed(m, frame, (366, 413)))
            self.assertFalse(web.allowed(m, frame, (648, 351)))
        m.seen = True
        m.tags = [128, 174, 219]
        with patch("web_window.v.exchange", return_value=True):
            self.assertTrue(web.allowed(m, frame, (128, 503)))
            self.assertFalse(web.allowed(m, frame, (265, 503)))

    def test_fast_exchange_never_confirms_early_or_while_waiting(self):
        self.win.move = Mock()
        self.win.frame = Mock(return_value=blank())
        with patch("web_window.v.selected", return_value=False):
            self.assertFalse(self.win.click(618, 414, exchange=True))
        with patch("web_window.v.selected", return_value=True), patch(
            "web_window.v.exchange_waiting", return_value=True
        ):
            self.assertFalse(self.win.click(618, 414, exchange=True))
        self.mouse.down.assert_not_called()

    # 空闲轨迹只允许移动，提示出现时要停止移动，避免影响后续按下前复核。
    def test_idle_motion_is_move_only_and_skips_prompts(self):
        frame = blank()
        m = fake_match(last_board=10, recovering=None, animation_since=None, notice=None,
                       wait_hint=False, tactics=None)
        self.win.match = m
        self.stop.wait = Mock()
        with patch("web_window.buttons", return_value={}) as buttons, patch(
            "web_window.random.random", return_value=0.9
        ):
            self.win.idle_motion(frame, 10)
            self.mouse.move.assert_not_called()
            self.win.next_idle = 0
            self.win.idle_motion(frame, 10)
            self.assertGreater(self.mouse.move.call_count, 1)
            self.mouse.move.reset_mock()
            self.win.next_idle = 0
            buttons.return_value = {"skip": (510, 410)}
            self.win.idle_motion(frame, 10)
            buttons.return_value = {}
            for key, value in (("turn", 9), ("notice", "reward"), ("animation_since", 8),
                               ("recovering", 7), ("playing", False), ("last_board", 9)):
                with patch.object(m, key, value):
                    self.win.next_idle = 0
                    self.win.idle_motion(frame, 10)
            self.win.next_idle = 0
            frame[263:273, 439:478] = (30, 230, 230)
            self.win.idle_motion(frame, 10)
            self.win.random_mouse = False
            self.win.next_idle = 0
            self.win.idle_motion(blank(), 10)
        self.mouse.move.assert_not_called()
        self.mouse.down.assert_not_called()
        self.browser.capture.assert_not_called()

    def test_sampling_rate(self):
        m = fake_match()
        period = self.win.interval
        idle = period(m, 12)
        m.level = strategy.EXPERT
        self.assertLess(period(m, 12), idle)
        m.turn = 9
        self.assertLessEqual(period(m, 12), 0.10)
        m.ended = True
        self.assertGreater(period(m, 12), idle)

    def test_electron_active_still_after_slow_capture_waits_for_new_pixels(self):
        self.win.electron = True
        still = np.full((720, 1152, 3), 92, np.uint8)
        self.browser.capture.side_effect = [still, still, still, still + 12]
        with patch("web_window.monotonic", side_effect=[1, 21, 23, 26]), patch.object(self.win, "_wait"):
            self.win.frame()
            self.assertEqual(self.win.frame().max(), 104)
        self.mouse.down.assert_not_called()
        self.assertEqual(self.browser.capture.call_count, 4)

    def test_electron_continuous_stall_stops_at_30_seconds(self):
        self.win.electron = True
        self.browser.capture.return_value = np.full((720, 1152, 3), 92, np.uint8)
        with patch("web_window.monotonic", side_effect=[1, 21, 30.1, 31]), patch.object(self.win, "_wait"):
            self.win.frame()
            with self.assertRaisesRegex(Halt, "30 秒"):
                self.win.frame()
        self.mouse.down.assert_not_called()

    def test_electron_waiting_keeps_existing_outer_deadline(self):
        self.win.electron = True
        self.browser.capture.return_value = np.full((720, 1152, 3), 92, np.uint8)
        for queued, matching_at in [(True, None), (False, 12), (False, None)]:
            self.win.match = fake_match(awaiting_next=queued, matching_at=matching_at)
            self.win.last = None
            self.win.sampled = 0
            with patch("web_window.monotonic", side_effect=[1, 40]):
                self.win.frame(waiting=True)
                with self.assertRaises(web.Interrupted):
                    self.win.frame(waiting=True)
            self.browser.capture.assert_called_with(waiting=True, matching=queued or matching_at is not None)
        self.mouse.down.assert_not_called()

    def test_stalled_and_black_screens(self):
        self.browser.capture.return_value = cv2.imencode(
            ".png", np.full((720, 1152, 3), 92, np.uint8)
        )[1]
        with patch("web_window.monotonic", side_effect=[1, 17]):
            self.win.frame()
            with self.assertRaisesRegex(Halt, "未更新"):
                self.win.frame()
        self.browser.capture.return_value = cv2.imencode(
            ".png", np.zeros((720, 1152, 3), np.uint8)
        )[1]
        with patch("web_window.monotonic", side_effect=[18, 19, 20]):
            self.win.frame()
            self.win.frame()
            with self.assertRaisesRegex(Halt, "黑屏"):
                self.win.frame()
        self.mouse.down.assert_not_called()


class TestBrowser(unittest.TestCase):
    def test_capture_reuses_unscaled_surface(self):
        page = Mock()
        session = page.context.new_cdp_session.return_value
        session.send.return_value = {"data": "cG5n"}
        capture = web_session.ViewportCapture(page)
        for _ in range(2):
            self.assertEqual(capture(), b"png")
        page.context.new_cdp_session.assert_called_once_with(page)
        for args in session.send.call_args_list:
            self.assertEqual(args.args[0], "Page.captureScreenshot")
            self.assertFalse(args.args[1]["captureBeyondViewport"])
            self.assertNotIn("clip", args.args[1])
            self.assertEqual(args.kwargs["timeout"], 2500)

    def test_native_125_percent_requires_unchanged_css_geometry(self):
        page = Mock()
        raw = cv2.imencode(".png", np.full((900, 1440, 3), 87, np.uint8))[1]
        page.evaluate.return_value = [1152, 720, 1152, 720, 1, 0, 0]
        self.assertEqual(web.normalize(raw, page).shape, (562, 918, 3))
        for geometry in ([1440, 900, 1440, 900, 1, 0, 0], [1152, 720, 1152, 720, 1.25, 0, 0]):
            page.evaluate.return_value = geometry
            with self.assertRaises(Halt):
                web.normalize(raw, page)

    def test_site_and_hotkey(self):
        self.assertTrue(web_session.official(web_session.ENTRY))
        for url in [
            "http://game.maj-soul.com/1/",
            "https://game.maj-soul.com.evil.test/1/",
            "https://game.maj-soul.com/2/",
            "about:blank",
        ]:
            self.assertFalse(web_session.official(url))
        with patch("web_session.USER") as u:
            for pressed, flag in [({27}, False), ({1, 2, 123}, False), ({17, 18, 123}, True)]:
                u.GetAsyncKeyState.side_effect = lambda key, keys=pressed: (
                    -32768 if key in keys else 0
                )
                self.assertEqual(web_session.emergency(), flag)

    def test_window_state(self):
        b = web_session.Browser()
        b.hwnd = 99
        b.pid = 3
        b.page = Mock(url=web_session.ENTRY, viewport_size={"width": 1152, "height": 720})
        b.page.context.pages = [b.page]
        b.page.is_closed.return_value = False
        b.browser = Mock()
        with patch("web_session.USER") as u, patch("web_session.process_id", return_value=3):
            u.IsIconic.return_value = False
            for fg in (1, 2, 3):
                u.GetForegroundWindow.return_value = fg
                b.check()
            u.GetForegroundWindow.return_value = 99
            with self.assertRaises(Halt):
                b.check()
            u.GetForegroundWindow.return_value = 2
            u.IsIconic.return_value = True
            with self.assertRaises(Halt):
                b.check()
            u.IsIconic.return_value = False
            b.page.context.pages.append(Mock())
            with self.assertRaises(Halt):
                b.check()

    def test_single_owner_thread(self):
        events = Queue()
        worker = web_session.WebWorker(events)
        threads = []

        def log(*_):
            threads.append(get_ident())

        worker.browser.open = log
        worker.browser.close = log
        worker.connect()
        worker.submit(log)
        worker.disconnect()
        worker.pool.shutdown(wait=True)
        self.assertEqual(len(threads), 3)
        self.assertEqual(len(set(threads)), 1)
        self.assertNotIn(get_ident(), threads)

    def test_restore_cv_threads(self):
        old = cv2.getNumThreads()
        with web_session.light_worker():
            self.assertEqual(cv2.getNumThreads(), 1)
        self.assertEqual(cv2.getNumThreads(), old)
