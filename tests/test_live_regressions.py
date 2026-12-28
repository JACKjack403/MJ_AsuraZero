"""按本机留存的网页对局时序复查，所有点击只调用验证函数。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from buttons import buttons
from countdown import reserve_active
import play_read
from river_log import Observer
from series import Match
from strategy import SOUL
from turn_guard import Discard
import vision
from web_window import allowed
from window import load


class LiveRegressions(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        output = patch("main.OUT", self.folder)
        output.start()
        self.addCleanup(output.stop)
        self.window = Mock(web_mode=True)
        self.match = Match(self.window, False, Mock(), SOUL)
        self.match.playing = self.match.seen = True
        self.match.index = 1
        self.match.first_board = self.match.zero

    def samples(self, run):
        root = Path(__file__).resolve().parents[1] / "out"
        folder = next(root.glob(f"run_20261222_{run}_*"), None)
        if not folder:
            self.skipTest("本机未安装本次实战截图")
        return {float(p.name.split("_")[0]): p for p in sorted(folder.glob("*.jpg"))}

    def observer(self):
        observer = Observer(self.folder, self.match.emit)
        observer.connect(self.match.tactics)
        self.addCleanup(observer.close)
        return observer

    # 旧碰牌机会失效后进入储备时间，核对跳过是否仍绑定当前提示。
    def test_reserve_skip_after_missed_pon(self):
        shots = self.samples("154732")
        white, gold, fresh = (load(shots[t]) for t in (163.73, 165.21, 166.62))
        self.assertFalse(reserve_active(white))
        self.assertTrue(reserve_active(gold))
        s = self.match
        observer = self.observer()

        def click(x, y, *, right, verify):
            self.assertFalse(right)
            self.assertEqual((x, y), buttons(gold)["skip"])
            self.assertFalse(verify(white))
            self.assertTrue(verify(fresh))
            self.assertTrue(allowed(s, fresh, (x, y), verify=verify))
            with patch("main.buttons", return_value={"win": (500, 414), "skip": (x, y)}):
                self.assertFalse(verify(fresh))
            return True

        self.window.click.side_effect = click
        for i, t in enumerate((155.68, 157.14, 158.6, 159.85, 161.26, 162.5, 163.73, 165.21)):
            frame = load(shots[t])
            dt = 1 + i * .35
            observer._process(frame, 1, dt)
            if i >= 5:
                s.advance(frame, s.zero + dt + .02, s.zero + dt - .32)
            if t < 165:
                self.window.click.assert_not_called()
        self.window.click.assert_called_once()
        self.assertIsNone(s.tactics.prompt)

    def test_right_river_recovers_after_animation(self):
        observer = self.observer()
        for t, path in self.samples("154732").items():
            if t > 169.68:
                break
            frame = load(path)
            if vision.controls(frame) and not vision.exchange(frame):
                observer._process(frame, 1, t)
                self.assertFalse(observer.failed)
        self.assertNotIn("right", observer.journal.obscured)
        self.assertEqual(len(observer.journal.stable["right"]), 13)

    def test_scoring_and_exchange_before_dealer_draw(self):
        shots = self.samples("155111")
        s = self.match
        self.assertTrue(s.animation_wait(load(shots[67.98]), s.zero + 68, False))
        frame = load(shots[77.61])
        recommended = vision.recommended(frame)
        self.assertEqual(recommended, [627, 672, 732])
        self.assertEqual(s.tactics.swap(frame, recommended), recommended)
        s.exchange_active, s.playing, s.resume_after = True, False, s.zero + 82
        for t in (82.32, 83.51, 84.72, 85.9):
            self.assertEqual(s.ready_to_resume(load(shots[t]), s.zero + t), t == 85.9)
        frame = load(shots[97.74])
        hand = play_read.hand(frame, play_read.layout(frame, packed=(13,)))
        self.assertEqual(hand[7:9], ("6s", "6s"))

    def test_both_unconfirmed_discards_verify_against_remaining_hand(self):
        shots = self.samples("155111")
        for before, after, tile in ((10.79, 12.09, "6z"), (96.31, 97.74, "8s")):
            with self.subTest(tile=tile):
                frame = load(shots[before])
                xs = tuple(play_read.layout(frame))
                plan = Discard(xs, play_read.hand(frame, xs), 491)
                self.assertEqual(plan.tile, tile)
                self.assertTrue(plan.confirmed(load(shots[after])))

    def test_dark_edge_raised_four(self):
        shots = self.samples("154121")
        frame = load(shots[306.25])
        xs = tuple(play_read.layout(frame))
        plan = Discard(xs, play_read.hand(frame, xs), 219)
        self.assertEqual(plan.tile, "4m")
        self.assertTrue(plan.matches(load(shots[310.35])))
