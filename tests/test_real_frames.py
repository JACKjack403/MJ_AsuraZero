"""真实牌桌回归，截图仅在本机 out/real_cases 内，不接触游戏或桌面输入。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import strategy
import vision
from buttons import buttons, safe_to_skip
from faces import crops
from discard_priority import reader
from handlayout import layout
from river import Reader
from river_log import Observer
from series import Match
from turn_guard import Discard
from window import load


CASES = Path(__file__).resolve().parents[1] / "out" / "real_cases"


def codes(text):
    return tuple(text[i:i+2] for i in range(0, len(text), 2))


def hand(frame):
    xs = layout(frame) or layout(frame, packed=(13,))
    return tuple(reader().read(crops(frame, xs)))


@skipUnless(CASES.is_dir(), "本机未安装实战截图，未做实图验证")
class RealFrames(TestCase):
    def frames(self, pattern, count):
        paths = sorted(CASES.glob(pattern))
        self.assertEqual(len(paths), count, pattern)
        for path in paths:
            frame = load(path)
            self.assertEqual(frame.shape, (562, 918, 3))
            self.assertTrue(vision.controls(frame) and vision.match_name(frame), path.name)
            yield frame

    def test_match_room_both_scripts(self):
        paths = list(CASES.glob("*.jpg"))
        self.assertEqual(len(paths), 47)
        for path in paths:
            self.assertEqual(vision.room_kind(load(path)), vision.MATCH_ROOM, path.name)

    def test_calls_and_hands(self):
        # 对照原图人工核对，不能用待测识别器输出自动更新基线。
        groups = [
            ("114341", 9, "2m4m5m6m1p2p2s3s0s7s8s9s9s", "chi"),
            ("114410", 2, "4m5m6m1p2p4p2s3s0s7s8s9s9s", "chi"),
            ("114430", 1, "4m5m6m1p1p2p2s3s0s7s8s9s9s", "chi"),
            ("114636_001[67]", 2, "4m5m6m1p1p2p2s3s0s7s8s9s9s", None),
            ("114636_0019", 1, "4m5m6m1p1p2p2s3s0s7s8s9s9s", "chi"),
            ("114636_002", 6, "4m5m6m1p1p2p2s3s0s7s8s9s9s", "chi"),
            ("114753_002", 3, "2m3m3m5p5p1s3s4s5s5s6s7s8s", "chi"),
            ("114753_003", 1, "2m3m3m5p5p3s4s5s5s6s7s8s5z", "chi"),
            ("114909", 3, "2m3m3m5p5p3s4s5s5s6s7s8s5z", "chi"),
            ("114926", 2, "2m3m3m5p5p6p3s4s5s5s6s7s8s", "pon"),
            ("115043_003[245]", 3, "3m3m4p5p5p6p3s4s5s5s6s7s8s", "chi"),
            ("115043_003[78]", 2, "3m3m4p5p5p6p3s4s5s5s6s7s8s7p", "riichi"),
        ]
        for prefix, n, expected, kind in groups:
            for index, frame in enumerate(self.frames(prefix + "*frame.jpg", n)):
                with self.subTest(group=prefix, index=index):
                    opts = buttons(frame, include_pon=True)
                    self.assertEqual(set(opts), {"skip", kind} if kind else set())
                    self.assertEqual(hand(frame), codes(expected))
                    if kind == "pon":
                        tile = Reader().read(frame)["right"][-1]
                        self.assertEqual(tile.name, "0s")
                        self.assertGreaterEqual(tile.confidence, .88)

    def test_public_screens(self):
        for name, kind, expected in (
            ("opening", None, "1m4m4m2s4s5s5s6s9s9s3z3z4z5z"),
            ("riichi", "riichi", "1m9m1p9p9p1s9s1z4z5z6z6z7z2z"),
            ("win", "win", "1m9m1p9p1s9s1z2z3z5z6z7z7z"),
        ):
            frame = load(CASES / (name + ".png"))
            opts = buttons(frame, include_pon=True)
            self.assertEqual(set(opts), {"skip", kind} if kind else set())
            self.assertEqual(hand(frame), codes(expected))
            if kind == "win":
                self.assertFalse(safe_to_skip(opts))
                frame[:, 550:688] = 0
                self.assertEqual(set(buttons(frame)), {"win"})

    def test_exchange_and_discard(self):
        for i, frame in enumerate(self.frames("114306_*.jpg", 7)):
            self.assertTrue(vision.exchange(frame))
            self.assertEqual(vision.exchange_count(frame), int(i > 0))
            self.assertEqual(vision.exchange_raised(frame), [128] if i else [])
            self.assertEqual([x for x in vision.SLOTS if vision.tagged(frame, x)],
                             [355, 672] if i else [128, 355, 672])
        frame, = self.frames("114753_*exchange.jpg", 1)
        self.assertTrue(vision.exchange(frame))
        self.assertEqual(vision.exchange_count(frame), 0)
        plan = Discard(tuple(vision.SLOTS), codes("2m3m3m5p5p1s3s4s5s5s6s7s8s3z"), 732)
        for frame in self.frames("*discard_blocked.jpg", 4):
            self.assertIsNone(plan.mismatch(frame))

    def test_lightning_and_flash(self):
        for prefix, expected in (("114909", "3z1s7m"), ("114926", "3z1s7m5z")):
            for frame in self.frames(prefix + "*frame.jpg", 3 if prefix == "114909" else 2):
                self.assertEqual(tuple(t.name for t in Reader().read(frame)["self"]), codes(expected))
        frame, = self.frames("114636_0025*frame.jpg", 1)
        self.assertIn(Reader().read(frame)["top"][4].name, ("?", "2z"))

    # 连续画面会积累牌河和提示状态，拆成独立截图后无法检验重复确认。
    @patch("main.reserve_active", return_value=False)
    def test_real_call_sequence(self, _normal_time):
        # 固定为常规时间，单独验证特效复读，长考应急另用原始读秒测试。
        # 按原次序回放留存帧。间隔按观察线程采样周期重设，不用来估计实战用时。
        frames = list(self.frames("114636_*.jpg", 9))
        with TemporaryDirectory() as folder, patch("main.OUT", Path(folder)):
            window = Mock(web_mode=False)
            session = Match(window, False, Mock(), strategy.SOUL)
            session.index = 1
            session.seen = session.playing = True
            session.first_board = session.zero
            observer = Observer(Path(folder), session.emit)
            observer.connect(session.tactics)
            attempts = []

            def click(x, y, *, right, verify):
                self.assertFalse(right)
                self.assertEqual((x, y), buttons(frames[i])["skip"])
                self.assertFalse(verify(frames[1]))  # 提示前尚未打出四万。
                attempts.append(verify(frames[i+1]))
                return attempts[-1]

            window.click.side_effect = click
            try:
                for i, frame in enumerate(frames[:-1]):
                    elapsed = .35 * i
                    now = session.zero + elapsed
                    session.advance(frame, now, now - .35)
                    observer._process(frame, 1, elapsed)
                    self.assertFalse(observer.failed)
                    if i == 1:
                        position = observer.feed.read(1, elapsed)
                        self.assertEqual(position.rivals[1].groups[0], ("1s", "2s", "3s"))
                        self.assertLessEqual(max(position.visible((), ())), 4)
            finally:
                observer.close()
            # 首张提示的闪光缺字只涉及已知旧牌。新四万与第二张一致，残留按钮不再触发。
            self.assertEqual(attempts, [True])
            self.assertEqual(session.prompt_probes["skip"][:2], (1, 1))
            self.assertIsNone(session.tactics.prompt)

    def test_riichi_flash_keeps_turn_without_pressing(self):
        lit, dark = self.frames("115043_003[78]*.jpg", 2)
        self.assertTrue(vision.own(lit))
        self.assertFalse(vision.own(dark))
        with TemporaryDirectory() as folder, patch("main.OUT", Path(folder)):
            window = Mock(web_mode=False)
            session = Match(window, False, Mock(), strategy.SOUL)
            session.playing = session.seen = True
            session.turn = session.first = session.zero
            session.frozen_until = session.zero
            for dt in (.1, .3, .5, 2.6, 2.9, 3.9, 4.1):
                session.step(dark, session.zero + dt, session.zero)
                session.update_help(dark, session.zero + dt, False)
                self.assertEqual(session.wait_hint, dt >= 4)
            self.assertEqual(session.turn, session.zero)
            self.assertIsNone(session.tactics.prompt)
            window.click.assert_not_called()
