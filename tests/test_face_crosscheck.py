"""手牌补读只看当前裁片，不借用上巡牌名或策略判断。"""

from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

from discard_priority import reader
from faces import FaceReader
import play_read
from window import BASE, load


TILES = BASE / "samples" / "tiles"
CLIENT = BASE / "out" / "client_replay"


def reflection(name, center=16, width=9, slope=-.6):
    tile = cv2.convertScaleAbs(load(TILES / (name + ".png")), alpha=.86)
    y, x = np.indices(tile.shape[:2])
    distance = np.abs(x + slope*(y-35) - center)
    opacity = .9 * np.maximum(0, 1 - distance/width)
    return np.rint(tile + (255 - tile) * opacity[:, :, None]).astype(np.uint8)


class CrossCheck(TestCase):
    def test_glare_on_circles_and_bamboo(self):
        crops = [reflection("6p"), reflection("2p"), reflection("7s", slope=.6)]
        self.assertEqual(reader().read(crops), ["6p", "2p", "7s"])

    def test_disagreement_or_low_confidence_remains_unknown(self):
        crop = reflection("6p")
        for votes in ([("4p", 1.)]*2, [("6p", .999), ("4p", .999)],
                      [("6p", 1.), ("6p", .96)], [("6p", 1.)]):
            with self.subTest(votes=votes), patch("river.classify_many", return_value=votes) as net:
                self.assertEqual(reader().read([crop]), ["?"])
                net.assert_called_once()
                self.assertEqual([a.shape for a in net.call_args.args[0]], [(32, 24, 3)]*2)

    def test_no_model_for_clear_or_obscured_fives(self):
        with patch("river.classify_many") as net:
            for name in ("0m", "0p", "0s", "5m", "5p", "5s", "7m"):
                clear = load(TILES / (name + ".png"))
                self.assertEqual(reader().read([clear]), [name])
                self.assertIn(reader().read([reflection(name, 8, 24, .6)])[0], (name, "?"))
            net.assert_not_called()

    def test_missing_model_keeps_template_path_without_retry(self):
        local = FaceReader(TILES)
        with patch("river.classify_many", side_effect=OSError("test")) as net:
            with self.assertLogs("faces", "WARNING") as records:
                for _ in range(2):
                    self.assertEqual(local.read([reflection("6p"), load(TILES / "7s.png")]),
                                     ["?", "7s"])
            self.assertEqual(len(records.output), 1)
            net.assert_called_once()


@skipUnless(CLIENT.is_dir(), "本机未安装实战手牌截图")
class ClientFaces(TestCase):
    # 单帧样本没有历史上下文，用来隔离模板和分类器自身的判断。
    def test_single_frame_without_history(self):
        # 对照原图标注。第四张二筒和第十一张七索有多帧不同程度的反光。
        for index, expected in (
            (3908, "3m 6m 7m 7m 3p 4p 5p 7p 4s 5s 7s 8s 9s"),
            (6230, "6m 7m 7m 3p 4p 5p 4s 5s 6s 7s 8s 8s 9s 7m"),
            (9125, "7m 8m 1p 2p 3p 4s 4s 4s 6s 7s"),
            (9129, "7m 8m 1p 2p 3p 4s 4s 4s 6s 7s"),
            (11365, "7m 8m 1p 2p 3p 4s 4s"),
        ):
            with self.subTest(frame=index):
                labels = tuple(expected.split())
                a, xs = play_read.drawn_layout(load(CLIENT / f"{index}.png"), packed=(len(labels),))
                self.assertEqual(play_read.hand(a, xs), labels)

    def test_cursor_and_dimmed_selections_do_not_authorize_guessing(self):
        for index, position in ((1650, 4), (1950, 0), (4596, 2), (6265, 1), (10320, 7)):
            with self.subTest(frame=index):
                a, xs = play_read.drawn_layout(load(CLIENT / f"{index}.png"), packed=(13, 14, 8))
                self.assertEqual(play_read.hand(a, xs)[position], "?")
