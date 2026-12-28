"""只使用本地样本和模拟窗口，不连接游戏。"""

import random
import unittest
from concurrent.futures import Future
from contextlib import ExitStack
from ctypes.wintypes import POINT
from threading import Event
from unittest.mock import Mock, call, patch

import numpy as np

import buttons
import discard_priority as priority
import runner
import tiles
from window import BASE, SIZE, Halt, Window, load


class StrategyTests(unittest.TestCase):
    def test_tenpai(self):
        hand = "1m 2m 3m 1p 2p 3p 1s 2s 3s 7s 8s 9s 5z 6z".split()
        self.assertEqual(tiles.riichi_discards(hand), [12, 13])
        groups = tiles.discard_order(hand)
        self.assertEqual(groups[0], (12, 13))
        self.assertEqual(tiles.best_indices(hand, groups, allowed=(13,)), (13,))

    def test_seven_pairs(self):
        hand = "1m 1m 2m 2m 3p 3p 4p 4p 5p 5p 6s 6s 7z 1z".split()
        self.assertEqual(tiles.riichi_discards(hand), [12, 13])

    # 赤五的打点单独处理，但同牌种的四张上限与普通五共享。
    def test_red_fives_share_the_four_tile_limit(self):
        draws = tiles.possible_draws(("0m", "5m", "5m", "5m"))
        self.assertIn("1m", draws)
        self.assertNotIn("0m", draws)
        self.assertNotIn("5m", draws)

    def test_unknown_and_invalid_hands(self):
        self.assertEqual(tiles.riichi_discards(["?", "1m"]), [])
        self.assertEqual(tiles.discard_order(["5m"] * 5), ())
        self.assertEqual(tiles.safe_indices(["1m"] * 3 + ["2z", "2z", "9s"]), (5,))

    def test_merge_reads(self):
        merge = priority._merge_reads
        self.assertEqual(merge(("1m", "?"), ("?", "2p")), ("1m", "2p"))
        self.assertEqual(merge(("1m", "3s"), ("?", "2p")), ("?", "2p"))
        second = ("?", "5p", "5p", "5p", "5p")
        self.assertEqual(merge(("0p", "?", "?", "?", "?"), second), second)

    def test_two_plans_and_highlight_filter(self):
        xs = (100, 145, 190)
        job = Future()
        plan = (xs, job)
        self.assertEqual(priority.candidates(plan, xs, bright=[145]), [145])
        job.set_result(priority.Choices((2,), hand=("1m", "2m", "3m"), predicted=((0,), (1,))))
        self.assertEqual(priority.candidates(plan, xs), [100])
        self.assertEqual(priority.candidates(plan, xs, bright=[145]), [145])
        self.assertEqual(priority.candidates(plan, xs, allow_strategy=False), [190])


class RecognitionTests(unittest.TestCase):
    def test_local_tile_samples(self):
        paths = sorted((BASE / "samples" / "tiles").glob("*.png"))
        self.assertTrue(paths)
        labels = priority.reader().read([load(p) for p in paths])
        self.assertEqual(labels, [p.stem.split("_")[0] for p in paths])

    def test_blank_table_has_no_buttons(self):
        blank = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
        self.assertEqual(buttons.buttons(blank), {})


class WindowGuardTests(unittest.TestCase):
    def test_invalid_game_count(self):
        with patch.object(runner, "Window") as make_window:
            for n in (0, 100, 1.5):
                with self.assertRaises(ValueError):
                    runner.run(n, False, Event(), Mock())
            make_window.assert_not_called()

    def test_focus_loss_aborts_before_capture(self):
        window = Mock(spec=Window)
        window.focused.return_value = False
        with self.assertRaisesRegex(Halt, "失焦"):
            Window.check(window)

    def test_out_of_bounds_never_moves_pointer(self):
        window = Mock(bounds=(0, 0, *SIZE))
        with self.assertRaisesRegex(Halt, "超出"):
            Window.move(window, SIZE[0], 100)
        window.u.SetCursorPos.assert_not_called()

    def test_mouse_is_released_even_if_interrupted(self):
        window = Mock()
        with patch("window.sleep", side_effect=Halt("stop")), self.assertRaises(Halt):
            Window.click(window, 100, 200)
        self.assertEqual(
            window.u.mouse_event.call_args_list, [call(2, 0, 0, 0, 0), call(4, 0, 0, 0, 0)]
        )


class MouseTests(unittest.TestCase):
    def setUp(self):
        # 不初始化 user32，所有鼠标事件只写入 Mock。
        w = self.w = Window.__new__(Window)
        w.random_mouse = True
        w.bounds = (0, 0, *SIZE)
        w.hwnd = 1
        w.u = Mock()
        w.u.GetAncestor.return_value = w.hwnd
        w.check = Mock(side_effect=lambda: w.bounds)
        w._cursor = lambda: (
            POINT(*w.u.SetCursorPos.call_args.args) if w.u.SetCursorPos.called else POINT(100, 200)
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.sleep = stack.enter_context(patch("window.sleep"))
        stack.enter_context(patch("window.random", random.Random(42)))

    def test_curve_changes_and_finishes_at_scaled_target(self):
        self.w.bounds = (-100, -200, 2 * SIZE[0], 2 * SIZE[1])
        arcs = set()
        for _ in range(10):
            self.w.u.reset_mock()
            self.w.move(400, 200)
            points = [c.args for c in self.w.u.SetCursorPos.call_args_list]
            self.assertEqual(points[-1], (700, 200))
            arcs.add(max((y - 200 for x, y in points), key=abs))
        self.assertLess(min(arcs), 0)
        self.assertGreater(max(arcs), 0)

    def test_click_offsets_and_timing(self):
        self.w.move = Mock()
        for discard, limit in ((False, 3), (True, 7)):
            samples = []
            for _ in range(20):
                self.w.click(400, 502, discard=discard)
                x, y, settle = self.w.move.call_args.args
                self.assertLessEqual(max(abs(x - 400), abs(y - 502)), limit)
                hold, pause = self.sleep.call_args_list[-2:]
                samples.append((x, y, settle, hold.args[0], pause.args[0]))
            for values in zip(*samples):
                self.assertGreater(len(set(values)), 1)

    def test_edge_click_and_invalid_target(self):
        self.w.click(1, SIZE[1] - 1)
        x, y = self.w.u.SetCursorPos.call_args.args
        self.assertTrue(1 <= x <= 4 and SIZE[1] - 4 <= y < SIZE[1])
        self.w.u.reset_mock()
        with self.assertRaises(Halt):
            self.w.click(0, 200)
        self.w.u.SetCursorPos.assert_not_called()
        self.w.u.mouse_event.assert_not_called()

    def test_focus_loss_mid_curve_stops_before_click(self):
        self.w.check.side_effect = [self.w.bounds, Halt("失焦")]
        with self.assertRaisesRegex(Halt, "失焦"):
            self.w.click(400, 502)
        self.w.u.SetCursorPos.assert_called_once()
        self.w.u.mouse_event.assert_not_called()

    def test_user_movement_mid_curve_stops_before_click(self):
        self.w._cursor = Mock(side_effect=[POINT(100, 200), POINT(10, 10)])
        with self.assertRaisesRegex(Halt, "用户移动"):
            self.w.click(400, 502)
        self.w.u.SetCursorPos.assert_called_once()
        self.w.u.mouse_event.assert_not_called()

    def test_disabled_preserves_direct_move_and_timing(self):
        self.w.random_mouse = False
        self.w.click(400, 502, discard=True)
        self.w.u.SetCursorPos.assert_called_once_with(400, 502)
        self.assertEqual(self.sleep.call_args_list, [call(0.11), call(0.08), call(0.105)])
        self.sleep.reset_mock()
        self.w.u.reset_mock()
        self.w.click(600, 414, right=True)
        self.w.u.SetCursorPos.assert_called_once_with(600, 414)
        self.assertEqual(self.sleep.call_args_list, [call(0.055), call(0.057), call(0.055)])
        self.assertEqual(
            self.w.u.mouse_event.call_args_list, [call(8, 0, 0, 0, 0), call(16, 0, 0, 0, 0)]
        )
