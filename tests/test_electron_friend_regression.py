"""Electron 友人场故障回归。实战截图和日志只在本地读取。"""

from pathlib import Path
from unittest import TestCase, skipUnless

import end_text
from tests.test_traditional import result
from window import load


RUNS = tuple(Path("out") / f"run_20261228_{stamp}" for stamp in ("180115_157356", "181035_306930"))


class ProgressCheck(TestCase):
    @skipUnless(all(len(list(run.glob("05*_result_button.jpg"))) == 5 for run in RUNS),
                "缺少本地友人场结算连续截图")
    def test_confirm_across_animation(self):
        for run in RUNS:
            frames = [load(path) for path in sorted(run.glob("05*_result_button.jpg"))]
            for before, latest in zip(frames, frames[1:]):
                check = end_text.ResultCheck(lambda _, target: target == (end_text.PROGRESS_OK, (833, 497)))
                self.assertTrue(check(before))
                self.assertTrue(check.unchanged(latest))
                check.verify = lambda *_: False
                self.assertFalse(check.unchanged(latest))

    def test_preserve_choices_progress_and_blank_guards(self):
        before = result(replay=False)
        check = end_text.ResultCheck(lambda *_: True)
        self.assertEqual(check.read(before)[0], end_text.PROGRESS_OK)
        animated = before.copy()
        animated[300:380, 555:600] = 170
        self.assertTrue(check.unchanged(animated))
        self.assertFalse(check.unchanged(result(replay=True)))
        for area in ((slice(200, 212), slice(420, 465)), (slice(195, 216), slice(490, 535)),
                     (slice(478, 518), slice(800, 870))):
            changed = animated.copy()
            changed[area] = 0
            self.assertFalse(check.unchanged(changed))
        check.result = end_text.PROGRESS_BLANK, (550, 455)
        self.assertFalse(check.unchanged(animated))
