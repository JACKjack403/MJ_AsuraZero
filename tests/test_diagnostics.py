"""启动、停止和运行异常都应留下脱敏记录。"""

from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import runner
from countdown import Reading
from window import Halt, ManualStop


class Logs(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        for name in ("main.OUT", "runner.OUT"):
            stack.enter_context(patch(name, self.folder))
        stack.enter_context(patch("runner.exclusive", nullcontext))
        stack.enter_context(patch("runner.warmup"))
        stack.enter_context(patch("builtins.print"))
        self.web = Mock()

    def execute(self):
        runner.run(1, False, Event(), Mock(), web=self.web)

    def logs(self):
        data = (self.folder / "tasks.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("private", data)
        self.assertNotIn("Users", data)
        start, end = map(json.loads, data.splitlines())
        self.assertEqual(start["event"], "started")
        self.assertEqual(start["task"], end["task"])
        return end

    def test_startup_failure(self):
        self.web.check.side_effect = Halt("网页未打开")
        with self.assertRaises(Halt):
            self.execute()
        end = self.logs()
        self.assertEqual((end["stage"], end["reason"]), ("startup", "网页未打开"))

    # 模拟取图后才出错，核对日志能定位故障阶段，同时避免记录敏感的原始异常内容。
    def test_failure_after_capture(self):
        def fail(s, *args):
            s.seen = True
            s.timer.last = Reading(2, 20)
            s.grab = .145
            s.log("table")
            raise RuntimeError("private")
        with patch.object(runner.Match, "run_game", fail), self.assertRaises(RuntimeError):
            self.execute()
        end = self.logs()
        run = self.folder / end["run"]
        self.assertEqual(json.loads((run / "diagnostics.jsonl").read_text(encoding="utf-8")), end)
        self.assertEqual((end["event"], end["stage"], end["last_event"]), ("error", "playing", "table"))
        self.assertEqual(end["capture_ms"], 145)
        self.assertEqual(end["clock"]["seconds"], 2)
        self.assertIn("fail", end["stack"][-1])
        self.assertIn("task_error", (run / "events.csv").read_text(encoding="utf-8-sig"))
        self.assertFalse(list(run.glob("*.jpg")))

    def test_manual_stop(self):
        with patch.object(runner.Match, "run_game", side_effect=ManualStop("手动停止")), self.assertRaises(ManualStop):
            self.execute()
        self.assertEqual(self.logs()["event"], "stopped")

    def test_success(self):
        with patch.object(runner.Match, "run_game", return_value=True):
            self.execute()
        self.assertEqual(self.logs()["event"], "completed")

    def test_countdown_failure_is_nonfatal(self):
        s = runner.Match(Mock(), False, Mock())
        with patch("countdown.read", side_effect=RuntimeError("private")) as ocr:
            s.read_clock(None, 1, "discard")
            s.read_clock(None, 2, "discard")
            ocr.assert_called_once()
        self.assertFalse(s.urgent)
        data = (s.folder / "diagnostics.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("private", data)
        self.assertEqual(json.loads(data)["component"], "countdown")
