"""真实牌河与网页失败现场。所有图像只在本机 out 下读取。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import cv2
import river
import strategy
import vision
from buttons import buttons
from river import Reader, SEATS
from river_log import Observer
from series import Match
from web_window import allowed
from window import load, normalize_client


OUT = Path(__file__).resolve().parents[1] / "out"
CLOTH = OUT / "cloth_review"
FAILURE = OUT / "failure-1330.png"

# 外部牌谱截图。3-0 有 MAKA 评价与分支跳转，其余有巡目播放条。
# 只核对牌河和拒绝入桌。依次为上家、对家、下家、自己。! 表示横置。
TABLES = """
0-3 1z9m9s2z5z3m5z2s4p 4z6z6z1p2z2s8s5z5z3z 9p6z4z4z5s7s!3p4p6z 9p1s7s3s1m1s3z6m1s
0-4 2z3z7z6z1z2m2p6p4z5p 7p9s1s6p8m3s9p6m 2z4z2p5p6s9s4z4p!6m 1p2z7z3m5z1z9s6z4p
1-1 9m4z6z9s 6z9m2s7m 1z8p6p8m 1m3m6z4s
1-2 1p4z1m1z8p7z2z9m1s 4z2z9m1z5z7p1s2z6s 3z9s8s5s2s3z4z3m7p 4z9p2s1z1s7z5s4p9m
1-3 7z7m1m1m 3z1m8m3z 3z9p1p5z 3z4z4z6z
1-4 2z3z1p4z9s9p 1p9p2s2s2s5p 4z2z6z6z9s4m 1s1p8m6z1z7m
2-0 6z 2z - -
2-2 2z9p!4p7z 6z8s9p 4z1p4z 3z9s6z
2-4 1m9s1z1m4p3s8m9m0p5p3p5z 2z1z6z6z2s2s1s2s5z9m 4z1z6z8p9m9m3z8p2z3p 9p9p2z5z8s3z1s2s7p3z
3-0 4z2s9p9p5m1s1p9s 3z6z5z8s1m1z1s9m 6z2s8s9s5s3p7m 4z9m5z3z8p8m1s
4-0 9s9p7p7z4m 2m4p5m7p3p7s 4z5z7z9m 2z8s3m7m4m
4-1 3s9m1p2p5z3s2p2z3z1m9s6z5z6m9m3p1m4p 1p2s1s3z3z3z3p5p5p4z9s9s6z3p1z6p6p 1s2p4p1p!5s7s4m5p1s1p6m7p3s1z6p6z 1m9p1z7s4z1s2s1m4z6z7z5z4p2p9s5z
4-2 3s9m1p2p5z 1p2s1s3z 1s2p4p 1m9p1z
4-3 3z5z1z2z9s4s6s1m9m9p5z2s!2z5s7p 2m1m6m4m4z5s5s3s4z2s3s4s8m9s4s9p 4z1z2z5z9p3z3s9s!5m8m2p8m4m3m 2m5z7z3z4p2p6p4p1m2s9m1z1z5s
4-4 9s4z1m9m4s9p2z2m 4z6s7m3s1m9s7p9p 9p1p3z1m9p1z5z9s8s 5z2m1z5m1z2z2z1s
5-0 3z7z1z2p3z9m9s1m9p 3z8m6z1s1p8p8s1p 6z5z4z9s6p0m1p5s 4z9m6z5z1p7z7z9p
7-0 - - - -
9-0 6z 3z 1s -
9-1 6z1s 3z1m 1s6z 9p
9-2 6z1s1m2m3m4z 3z1m1z7z5z9m 1s6z4z9m2p2s 9p9p6z4z5z5p
9-3 9p6z1z7z4z2m 9m2z2p7z3m7s7p6m 1p6z1m4s8p2z 3z6z1z1p3m1m
9-4 2p4s2z7m3m3m!1m1p 1z2z9p3z3z9s1z2p 2z1s1m4z3z4z8p 3z7z9m2p1p9m9s
"""


def describe(rows):
    return ["".join(("!" if t.sideways else "") + t.name for t in rows[s]) or "-" for s in SEATS]


class TableScreens(TestCase):
    @skipUnless(CLOTH.is_dir(), "本机未安装多桌布截图")
    def test_replay_images_are_not_live_tables(self):
        for line in TABLES.strip().splitlines():
            key = line.split()[0]
            a = normalize_client(load(CLOTH / f"{key}.png"))
            with self.subTest(key=key):
                self.assertFalse(vision.controls(a))
                self.assertFalse(vision.match_name(a))

    @skipUnless(CLOTH.is_dir(), "本机未安装多桌布截图")
    def test_public_tables(self):
        for line in TABLES.strip().splitlines():
            key, *expected = line.split()
            frame = load(CLOTH / f"{key}.png")
            h, w = frame.shape[:2]
            for width in (w, 1152, 918):
                with self.subTest(key=key, width=width):
                    sample = cv2.resize(frame, (width, round(h*width/w)), interpolation=cv2.INTER_AREA)
                    self.assertEqual(describe(Reader().read(sample)), expected)

    @skipUnless((OUT / "replay").is_dir(), "本机未安装连续回放截图")
    def test_incremental_matches_full_scan(self):
        # 相同的计分盘跟踪与分类器，只比较牌河缓存。全量结果不作为人工牌名标注。
        paths = sorted((OUT / "replay").glob("*.jpg"), key=lambda p: int(p.stem))
        self.assertEqual(len(paths), 407)
        cached, full = Reader(), Reader()
        classify = river._identify
        totals = [0, 0]

        def counted(cells):
            totals[index] += len(cells)
            return classify(cells)

        with patch("river._identify", counted):
            for path in paths:
                frame = load(path)
                full.cache.clear()
                results = []
                for index, reader in enumerate((cached, full)):
                    rows = reader.read(frame)
                    results.append(describe(rows) if rows is not None else None)
                self.assertEqual(*results, path.name)
        self.assertLess(totals[0], totals[1] // 2)

    # 相同牌名可能连续出现。判断是否漏过鸣牌需要结合舍牌位置和发生顺序。
    @skipUnless((OUT / "failure-1435").is_dir(), "本机未安装网页碰牌失败截图")
    @patch("main.reserve_active", return_value=False)
    def test_repeated_seven_and_missed_pon(self, _normal_time):
        def frame(name):
            return load(OUT / "failure-1435" / (name + ".png"))

        expected = ["2z7s7s2z8p", "3z1s2s9s1p", "9m5z4z7p7p", "5z8p8m2s9m"]
        for name in ("174.37", "175.69", "177.04", "178.39", "179.75", "184.10", "prompt"):
            self.assertEqual(describe(Reader().read(frame(name))), expected, name)
        with TemporaryDirectory() as folder, patch("main.OUT", Path(folder)):
            w = Mock(web_mode=True)
            s = Match(w, False, Mock(), strategy.SOUL)
            s.seen = s.playing = True
            s.index = 2
            s.first_board = s.zero
            observer = Observer(Path(folder), s.emit)
            observer.connect(s.tactics)

            def click(x, y, *, right, verify):
                self.assertFalse(right)
                self.assertEqual((x, y), buttons(frame("prompt"))["skip"])
                self.assertFalse(verify(frame("179.75")))  # 同一提示，右家灯已熄灭
                self.assertFalse(verify(frame("171.82")))
                self.assertTrue(verify(frame("184.10")))
                return True

            w.click.side_effect = click
            try:
                # 第五张九万和下家第二张七筒同时进入观察器，无法靠增量确定来源。
                for i, name in enumerate(("171.82", "171.82", "174.37", "175.69", "177.04", "prompt")):
                    a = frame(name)
                    elapsed = 1 + i * .36
                    observer._process(a, s.index, elapsed)
                    self.assertFalse(observer.failed)
                    if i >= 4:
                        self.assertEqual(describe(observer.journal.stable), expected)
                        t = s.zero + elapsed + .01
                        s.advance(a, t, t - .36)
                        self.assertIsNone(s.tactics.position.last)
                    if i < 5:
                        w.click.assert_not_called()
                w.click.assert_called_once()
                self.assertIsNone(s.tactics.prompt)
            finally:
                observer.close()

    @skipUnless(FAILURE.exists(), "本机未安装网页友人场失败截图")
    @patch("main.reserve_active", return_value=False)
    def test_lightning_and_missed_event(self, _normal_time):
        # 故意让观察器先读完同一画面，模拟前台错过新增事件。不能凭一次灯光跳过。
        frame = load(FAILURE)
        self.assertEqual(describe(Reader().read(frame)),
                         ["5s1s7p5z2s", "1m8p8s4m", "7z6z6z!3m", "3z7z6z1s"])
        dark = frame.copy()
        dark[207:244, 398:411] = 0
        with TemporaryDirectory() as folder, patch("main.OUT", Path(folder)):
            w = Mock(web_mode=True)
            s = Match(w, False, Mock(), strategy.SOUL)
            s.index = 2
            s.seen = s.playing = True
            s.first_board = s.zero
            observer = Observer(Path(folder), s.emit)
            observer.connect(s.tactics)

            def click(x, y, *, right, verify):
                self.assertFalse(right)
                self.assertEqual((x, y), buttons(frame)["skip"])
                self.assertTrue(allowed(s, frame, (x, y)))
                self.assertFalse(verify(dark))
                self.assertTrue(verify(frame))
                return True

            w.click.side_effect = click
            try:
                for i in range(4):
                    elapsed = .35 * i
                    if i >= 2:
                        now = s.zero + elapsed
                        s.advance(frame, now, now - .35)
                    observer._process(frame, s.index, elapsed)
                    self.assertFalse(observer.failed)
                    if i == 2:
                        self.assertIsNone(s.tactics.position.last)
                        w.click.assert_not_called()
                w.click.assert_called_once()
                self.assertIsNone(s.tactics.prompt)
            finally:
                observer.close()
