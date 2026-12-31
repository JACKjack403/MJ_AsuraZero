"""只复用本轮标准化取图的纯函数结果，换图、并发和退出均重新判读。"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import end_text
import frame_reuse
from series import Match
from tests.test_turn_safety import board
import vision as v


class FrameReuse(TestCase):
    def test_private_capture_expires_and_restores_flags(self):
        source = board()
        with patch.object(end_text, "_dialog_outline", wraps=end_text._dialog_outline) as scan:
            with frame_reuse.captured(source):
                for i in range(2):
                    with frame_reuse.step(source, enabled=True) as image:
                        self.assertIs(source, image)
                        self.assertFalse(image.flags.writeable)
                        with self.assertRaises(ValueError):
                            image[0, 0] = 0
                        self.assertIsNone(end_text.dialog_bounds(image))
                        self.assertIsNone(end_text.dialog_bounds(image))
                        self.assertEqual(scan.call_count, i+1)
                    self.assertTrue(source.flags.writeable)
            source[189:360, 306:612] = (76, 56, 32)
            self.assertEqual(end_text.dialog_bounds(source), (170, 96, 578, 372))
            self.assertEqual(scan.call_count, 3)

    def test_fresh_image_view_and_hover_bypass(self):
        calls = []

        @frame_reuse.once
        def read(image, *, hover=None):
            calls.append(hover)
            return image[0, 0, 0], hover

        source = board()
        with frame_reuse.captured(source), frame_reuse.step(source, enabled=True) as image:
            first = read(image)
            self.assertEqual(read(image), first)
            # 移动后的取图和任何派生视图即使像素相同也要独立读。
            fresh = image.copy()
            self.assertEqual(read(fresh), first)
            fresh[0, 0] = 255
            self.assertNotEqual(read(fresh), first)
            alias = image.view()
            self.assertEqual(read(alias), first)
            self.assertEqual(read(alias), first)
            self.assertEqual(read(image, hover=3)[1], 3)
            self.assertEqual(read(image, hover=6)[1], 6)
            self.assertEqual(read(image), first)
        self.assertEqual(calls, [None]*5 + [3, 6])

    def test_external_input_or_shared_capture_is_frozen_without_flag_changes(self):
        source = board()
        for view in (source, source[:, ::-1], source.view()):
            with frame_reuse.captured(None if view is source else view):
                with frame_reuse.step(view, enabled=True) as frozen:
                    self.assertFalse(np.shares_memory(view, frozen))
                    self.assertFalse(frozen.flags.writeable)
                    self.assertTrue(view.flags.writeable)
                    before = int(frozen[0, 0, 0])
                    view[0, 0, 0] ^= 255
                    self.assertEqual(frozen[0, 0, 0], before)
                    self.assertNotEqual(view[0, 0, 0], before)

    def test_threads_nested_scopes_and_exceptions(self):
        source = board()
        calls = []

        @frame_reuse.once
        def read(image):
            calls.append(1)
            if len(calls) == 1:
                raise LookupError
            return len(calls)

        with ThreadPoolExecutor(1) as pool:
            with self.assertRaises(ZeroDivisionError):
                with frame_reuse.captured(source), frame_reuse.step(source, enabled=True) as image:
                    with self.assertRaises(LookupError):
                        read(image)
                    self.assertEqual(read(image), 2)
                    self.assertEqual(pool.submit(copy_context().run, read, image).result(), 3)
                    with frame_reuse.step(source, enabled=True) as nested:
                        self.assertEqual(read(nested), 4)
                        self.assertEqual(read(image), 5)
                    with frame_reuse.step(source, enabled=False) as disabled:
                        self.assertIs(image, disabled)
                        self.assertEqual(read(disabled), 6)
                        self.assertEqual(read(disabled), 7)
                    self.assertEqual(read(image), 2)
                    raise ZeroDivisionError
        self.assertTrue(source.flags.writeable)
        self.assertEqual(read(source), 8)

    def test_caller_mutation_does_not_change_switches(self):
        frame = board()
        expected = v.switches(frame)
        with frame_reuse.step(frame, enabled=True) as image:
            status = v.switches(image)
            status.clear()
            self.assertEqual(v.switches(image), expected)
            self.assertEqual(v.controls(image), v.controls(frame))

    def test_each_advance_has_separate_scope_even_on_early_return(self):
        source = board()
        calls = []

        def advance(frame, t, prev):
            calls.append((t, prev))
            return end_text.dialog_bounds(frame), end_text.dialog_bounds(frame)

        match = SimpleNamespace(_advance=advance)
        with patch.object(end_text, "_dialog_outline", wraps=end_text._dialog_outline) as scan:
            for enabled, expected in ((True, 2), (False, 4)):
                scan.reset_mock()
                with patch.object(frame_reuse, "ENABLED", enabled):
                    for t in (1., 2.):
                        self.assertEqual(Match.advance(match, source, t, t-1), (None, None))
                self.assertEqual(scan.call_count, expected)
        self.assertEqual(calls, [(1., 0.), (2., 1.)]*2)

    def test_pixels_return_identical_values_in_both_modes(self):
        images = [board(), board(()), np.zeros((562, 918, 3), np.uint8)]
        images[-1][189:360, 306:612] = (76, 56, 32)
        readers = (v.title_evidence, v.toolbar, v.controls, v.ending, v.yellow_confirm,
                   v.result_page, v.switches, v.exchange, v.round_ok, v.choosing_discard,
                   v.action_ok, v.final_ok, v.selected, v.own, v.scoring_animation,
                   end_text.dialog_bounds)
        for source in images:
            expected = [read(source) for read in readers]
            with frame_reuse.captured(source), frame_reuse.step(source, enabled=True) as image:
                for _ in range(2):
                    self.assertEqual([read(image) for read in readers], expected)
