"""纯本地桌布、立直棒、区域遮挡及转场测试。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

import river
import vision
from position_ai import Feed
from river_log import Journal, Observer
from table_effects import Effects, crosses_digits
from table_read import TableReader, markers, melds
from test_river import crop, row
from test_table_read import strip as meld_strip


# BGR，包含原先会判成特效的橙色、高饱和蓝色和近白底。
CLOTHS = ((60, 100, 40), (190, 160, 125), (245, 245, 245), (40, 110, 215),
          (215, 110, 40), (200, 200, 200), (235, 185, 125), (230, 228, 207), (255, 255, 255))


def board(color=CLOTHS[0], texture=0, dx=0):
    frame = np.full((720, 1280, 3), color, np.uint8)
    if texture:
        y, x = np.ogrid[:720, :1280]
        ripple = texture*np.sin(x/7+y/18)*np.cos(x/14-y/30)
        frame = np.clip(frame+ripple[:, :, None], 0, 255).astype(np.uint8)
    frame[200:348, 528+dx:752+dx] = river._anchor()[:, :, None]
    return frame


class Cloth(TestCase):
    def test_static_cloth_is_neither_flash_nor_meld(self):
        with patch("table_read.read_scores", return_value=None):
            for color in CLOTHS:
                for texture in (0, 60):
                    with self.subTest(color=color, texture=texture):
                        reader = TableReader(shura=True)
                        a = board(color, texture)
                        for _ in range(2):
                            result = reader.read(a)
                            self.assertEqual(reader.status, "visible")
                            self.assertFalse(any(result.values()))
                            self.assertFalse(reader.extra["obscured"])
                            for meld in reader.extra["melds"].values():
                                self.assertTrue(meld["complete"])
                                self.assertFalse(meld["groups"])

    def test_checkered_cloth_does_not_create_seams(self):
        y, x = np.ogrid[:720, :1280]
        for size in (3, 8, 14, 24, 45):
            for dark in (110, 200):
                with self.subTest(size=size, dark=dark):
                    frame = board((245, 245, 245))
                    frame[(x//size + y//size) % 2 == 0] = dark
                    frame[200:348, 528:752] = river._anchor()[:, :, None]
                    reader = TableReader(shura=False)
                    self.assertFalse(any(reader.read(frame).values()))
                    for group in reader.extra["melds"].values():
                        self.assertEqual(group, {"complete": True, "groups": []})

    def test_light_cloth_distinguishes_pon_and_added_kan(self):
        for code in ("6z", "5z", "4z"):
            for stacked in (False, True):
                for level in (200, 245, 255):
                    with self.subTest(code=code, stacked=stacked, level=level):
                        region = meld_strip(([code]*3, 1, stacked))
                        region[(region == 0).all(axis=2)] = level
                        result = melds(region, "right")
                        self.assertTrue(result["complete"])
                        self.assertEqual([g["kind"] for g in result["groups"]],
                                         ["kakan" if stacked else "pon"])

    def test_real_tiles_on_light_and_textured_background(self):
        names = ["6s", "5z", "1p"]
        for color in CLOTHS:
            for texture in (0, 48):
                with self.subTest(color=color, texture=texture):
                    strip = board(color, texture)[:160, :154].copy()
                    strip[:32, :72] = row(*names)[:32, :72]
                    with patch("river.strip", return_value=strip):
                        result = river.Reader().read(strip, river.Board(640, 274, 1, 1))
                    for seat in river.SEATS:
                        self.assertEqual([t.name for t in result[seat]], names)

    def test_new_tile_including_blank_is_not_flash(self):
        for color in CLOTHS:
            for name in river.LABELS:
                with self.subTest(color=color, name=name):
                    guard = Effects()
                    a = np.full((160, 154, 3), color, np.uint8)
                    guard.blocked("top", a)
                    a[:32, :24] = crop(name)
                    self.assertFalse(guard.blocked("top", a))
                    a[:32, :24] = color
                    self.assertFalse(guard.blocked("top", a))

    def test_white_flash_over_one_tile_does_not_replace_it(self):
        for code in river.LABELS:
            if code == "5z":
                continue
            with self.subTest(code=code):
                guard = Effects()
                original = row(code)
                guard.blocked("top", original)
                flash = original.copy()
                flash[:32, :24] = 255
                for _ in range(5):
                    self.assertTrue(guard.blocked("top", flash))
                self.assertFalse(guard.blocked("top", original))

    def test_sticks_on_all_edges_and_cold_start(self):
        a = board()
        for color in ((205, 140, 245), (0, 225, 245), (245, 245, 245)):
            for y in (204, 331):
                a[y:y+14, 576:704] = color
            for x in (534, 725):
                a[220:329, x:x+23] = color
            reader = TableReader()
            reader.read(a)
            self.assertEqual(reader.status, "visible")
            self.assertEqual(reader.board, river.Board(640, 274, 1, 1))
            reader.read(board())
            self.assertEqual(reader.status, "visible")

    def test_center_decorations_are_not_wins_or_turn_lamps(self):
        a = np.zeros((258, 525, 3), np.uint8)
        a[80:94, 249:268] = (172, 175, 220)
        self.assertEqual(markers(a), [])
        a[95:109, 136:158] = (172, 175, 220)
        self.assertEqual(len(markers(a)), 1)
        a = np.zeros((562, 918, 3), np.uint8)
        a[265:270, 409:510] = (15, 220, 240)
        self.assertFalse(vision.own(a))
        a[263:273, 439:478] = (15, 220, 240)
        self.assertTrue(vision.own(a))
        a[:] = (15, 220, 240)
        self.assertFalse(vision.own(a))

    def test_stick_across_points_skips_ocr(self):
        score = np.zeros((40, 128, 3), np.uint8)
        score[13:22] = (20, 220, 248)
        self.assertTrue(crosses_digits(score))
        with patch("table_read.score_inputs", return_value=[score]*4), patch("table_read.read_scores") as read:
            r = TableReader(shura=True)
            r.read(board())
            self.assertIsNone(r.extra["scores"])
            self.assertIn("scores", r.extra["obscured"])
            read.assert_not_called()


class EffectsInPlay(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.frame = board()

    def test_one_spurious_sideways_tile_cannot_replace_clean_reference(self):
        guard = Effects()
        original = row("5z", "8p", "8m", "2s")
        transient = row("5z", "8p", "8m", "2s", "9m", "1p", sideways=5)
        transient[:, 120:122] = 0  # 留出牌缝，避免两张连成一大片遮挡
        real = row("5z", "8p", "8m", "2s", "9m")
        old = [river.Tile(name, .99) for name in ("5z", "8p", "8m", "2s")]
        new = old + [river.Tile("9m", .96)]
        for image, tiles in ((original, old), (transient, new + [river.Tile("1p", .99, True)]),
                             (real, new), (real, new)):
            previous = guard.clean.get("self")
            self.assertFalse(guard.blocked("self", image))
            guard.confirm_river("self", tiles, previous, 16)
            if image is transient:
                self.assertIs(previous, guard.clean["self"])
                self.assertEqual(guard.river_extent["self"], 16)
        np.testing.assert_array_equal(guard.clean["self"],
                                      cv2.resize(real, (77, 80), interpolation=cv2.INTER_AREA))

    # 单家遮挡只暂停该区域，不能清空历史或把恢复时重新出现的牌当成新弃牌。
    def test_one_glowing_river_never_erases_history_or_claims_a_discard(self):
        strips = {s: row() for s in river.SEATS}
        strips["left"] = row("1m", "2p")
        obs = Observer(self.folder, Mock())
        self.addCleanup(obs.close)
        obs.feed = Feed()
        with patch("river.strip", side_effect=lambda a, b, s: strips[s]), patch("table_read.read_scores", return_value=None):
            for t in (0, .3):
                obs._process(self.frame, 1, t)
            strips["left"][:32, :58] = (10, 110, 254)
            strips["right"] = row("3p")
            for n in range(6):
                obs._process(self.frame, 1, 1+n*.3)
                self.assertFalse(obs.failed)
                self.assertIn("left", obs.journal.obscured)
                self.assertEqual([c.name for c in obs.journal.stable["left"]], ["1m", "2p"])
            self.assertEqual([c.name for c in obs.journal.stable["right"]], ["3p"])
            strips["left"] = row("1m", "2p", "6s")
            for t in (3, 3.3):
                obs._process(self.frame, 1, t)
                self.assertIsNone(obs.feed.read(1, t).last)
            self.assertEqual(len(obs.journal.stable["left"]), 3)
            self.assertFalse(obs.journal.obscured)
        data = (self.folder / "river_events.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("shorter", data)

    def test_dora_and_meld_occlusion_independent(self):
        a = np.zeros((32, 120, 3), np.uint8)
        a[:, :24] = crop("9m")
        areas = {s: np.zeros((52, 424, 3), np.uint8) for s in river.SEATS[:3]}
        reader = TableReader()
        with patch("table_read.panel", return_value=(1, 1, 1., 1.)), patch(
            "table_read.indicator_strip", return_value=a
        ), patch("table_read.rect", side_effect=lambda f, b, s: areas[s]):
            reader.read(self.frame)
            self.assertEqual(reader.extra["dora_indicators"], ["9m"])
            a[:] = (0, 120, 255)
            areas["top"][:, :120] = (250, 90, 40)
            reader.read(self.frame)
            self.assertEqual(reader.extra["obscured"], ["dora_indicators", "melds.top"])
            self.assertIsNone(reader.extra["dora_indicators"])
            self.assertFalse(reader.extra["melds"]["top"]["complete"])
            self.assertTrue(reader.extra["melds"]["right"]["complete"])

    def test_flash_and_relocation_recalibrate_without_reusing_old_pixels(self):
        reader = TableReader()
        reader.read(self.frame)
        reader.hud = (2, 3, 1., 1.)
        reader.memo["old"] = None
        self.assertIsNone(reader.read(board(CLOTHS[3])))
        self.assertEqual(reader.status, "effect")
        self.assertFalse(reader.cache or reader.memo)
        self.assertIsNone(reader.hud)
        self.assertIsNone(reader.read(board(dx=21)))
        self.assertEqual(reader.status, "rechecking")
        self.assertIsNotNone(reader.read(board(dx=21)))
        self.assertEqual(reader.board.x, 661)
        self.assertEqual(reader.status, "visible")
        self.assertIsNone(reader.read(np.zeros_like(self.frame)))
        self.assertIsNone(reader.board)
        self.assertIsNone(reader.read(self.frame))
        self.assertIsNotNone(reader.read(self.frame))

    def test_full_cover_signals_once_after_a_known_board(self):
        obs = Observer(self.folder, Mock())
        self.addCleanup(obs.close)
        flash = np.full_like(self.frame, 255)
        with patch("table_read.read_scores", return_value=None):
            obs._process(flash, 1, 0)
            self.assertIsNone(obs.last_effect)
            obs._process(self.frame, 1, .3)
            obs._process(flash, 1, .6)
            obs._process(flash, 1, .9)
            self.assertFalse(obs.failed)
            self.assertEqual(obs.last_effect, (1, .6))
            self.assertEqual(obs.journal.last_status, "unavailable")

    def test_explicit_animation_invalidates_feed_and_pending_votes(self):
        obs = Observer(self.folder, Mock())
        obs.feed = Feed()
        self.addCleanup(obs.close)
        with patch("river.strip", return_value=row("6s")), patch("table_read.read_scores", return_value=None):
            obs.offer(self.frame, 1, 0)
            obs.job.result()
            self.assertIsNotNone(obs.feed.read(1, .1))
            obs.recalibrate(.2)
            self.assertIsNone(obs.feed.read(1, .2))
            obs.offer(board(dx=8), 1, .4)
            obs.job.result()
            self.assertEqual(obs.reader.status, "rechecking")
            obs.offer(board(dx=8), 1, .8)
            obs.job.result()
            self.assertFalse(obs.journal.stable["left"])
            obs.offer(board(dx=8), 1, 1.2)
            obs.job.result()
            self.assertEqual(obs.journal.stable["left"][0].name, "6s")
            self.assertEqual(obs.reader.board.x, 648)
            self.assertEqual(json.loads((self.folder / "rivers.json").read_text(encoding="utf-8"))["round"], 1)
