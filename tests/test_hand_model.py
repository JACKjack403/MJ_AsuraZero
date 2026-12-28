"""批量读牌、宝牌提示和点击前后对照的保护条件。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from discard_priority import reader
from faces import crops
import hand_model as model
import play_read
from series import Match
import strategy
from turn_guard import Discard
from window import BASE, load


TILES = BASE / "samples/tiles"
CLIENT = BASE / "out/client_replay"
EFFECT = BASE / "out/replay/4320.jpg"
GLARE = BASE / "out/run_20261222_194823_300953/0456.07_frame.jpg"


class ModelTests(TestCase):
    def test_indicator_cycles_and_incomplete_observations(self):
        for suit in "mps":
            for i in range(10):
                n = i or 5
                self.assertEqual(model.dora_hints([f"{i}{suit}"]), {f"{n%9+1}{suit}"})
        for i, n in enumerate((2, 3, 4, 1, 6, 7, 5), 1):
            self.assertEqual(model.dora_hints((f"{i}z",)), {f"{n}z"})
        self.assertEqual(model.dora_hints(["4m", "6s"]), {"5m", "7s"})
        for bad in (None, "2s", (), ("3m", "?"), ("9z",), ("4s",)*6):
            self.assertFalse(model.dora_hints(bad))

    def test_deployed_cpu_model_and_class_order(self):
        net = model.deployed()
        self.assertEqual(net.session.get_providers(), ["CPUExecutionProvider"])
        pieces = [load(TILES / (name+".png")) for name in model.NAMES[:-1]]
        self.assertEqual([name for name, _ in net.predict(pieces)], list(model.NAMES[:-1]))
        self.assertEqual(model.recognize(pieces, reader()), list(model.NAMES[:-1]))

    def test_conflicting_evidence_cannot_be_resolved_by_indicator(self):
        net = model.deployed()
        clear = load(TILES/"1m.png")
        with patch.object(net, "predict", return_value=[("9p", 1.)]):
            self.assertEqual(net.read([clear], reader(), ("8p",)), ["?"])
        with patch.object(net, "predict", return_value=[("5s", 1.)]):
            self.assertEqual(net.read([load(TILES/"0s.png")], reader(), ("4s",)), ["?"])
        self.assertEqual(net.read([np.full_like(clear, 255)], reader(), ("7z",)), ["?"])

    def test_failure_deactivates_net_and_preserves_legacy(self):
        net = Mock(disabled=False)
        net.read.side_effect = RuntimeError("inference")
        piece = load(TILES / "6m.png")
        with patch("hand_model.deployed", return_value=net), self.assertLogs("hand_model") as log:
            for _ in range(3):
                self.assertEqual(model.recognize([piece], reader()), ["6m"])
                self.assertFalse(model.supports_obscured(piece, "6m"))
            net.read.assert_called_once()
            self.assertEqual(len(log.output), 1)
        with patch("hand_model.deployed", return_value=None):
            self.assertEqual(model.recognize([piece], reader()), ["6m"])

    @skipUnless(GLARE.exists(), "本机未安装该组宝牌截图")
    def test_real_glare_requires_verified_indicator(self):
        frame = load(GLARE)
        xs = play_read.layout(frame, packed=(13,))
        piece = crops(frame, [xs[7]])[0]
        self.assertEqual(reader().read([piece]), ["?"])
        self.assertEqual(model.recognize([piece], reader(), ("7p",)), ["?"])
        self.assertEqual(model.recognize([piece], reader(), ("8p",)), ["9p"])
        self.assertEqual(play_read.hand(frame, xs, indicators=("8p",), verify=True)[7], "?")


@skipUnless(EFFECT.exists() and (CLIENT/"4140.png").exists() and (CLIENT/"4230.png").exists(),
            "本机未安装该组点击特效原图")
class ClickReference(TestCase):
    # 点击前裁片和确认后的余牌是两份证据。缺少任意一份时不能凭旧牌名填空。
    def test_uncovered_pre_click_and_confirmed_rest_are_both_required(self):
        pre = load(CLIENT/"4140.png")
        clear = load(CLIENT/"4230.png")
        covered = load(EFFECT)
        aligned, xs = play_read.drawn_layout(pre)
        labels = play_read.hand(aligned, xs)
        self.assertEqual((labels[0], labels[7]), ("3m", "7p"))
        window = Mock(web_mode=False, random_mouse=False)
        window.click.side_effect = lambda *a, verify, **kw: verify(pre)
        with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
            match = Match(window, False, Mock(), strategy.SOUL)
            match.seen = match.playing = True
            match.first_board = match.first = match.turn = match.zero
            match.tactics.hand, match.tactics.xs = labels, tuple(xs)
            self.assertTrue(match.click_discard(xs, xs[7]))
            self.assertEqual(len(match.before_discard), 7)
            plan = match.sent_discard
            self.assertIsInstance(plan, Discard)
            self.assertFalse(plan.confirmed(covered))
            match.discard_feedback(clear, match.clicked+.2, False)
            self.assertEqual(match.tactics.river, ["7p"])
            self.assertFalse(match.before_discard)
            window.click.assert_called_once()
            ref = match.tactics.rest_image
            now = play_read.offer_layout(covered)[1]
            read = play_read.hand(covered, now, indicators=("2m",))
            self.assertEqual(read[0], "?")
            self.assertEqual(ref.restore(covered, now, read), ref.labels)
            self.assertEqual(ref.labels[0], "3m")
            self.assertFalse(play_read.Offer((), now, ref.labels).same_hand(covered))
            no_prior = play_read.RestImage(ref.xs, ref.labels, ref.patches)
            self.assertEqual(no_prior.restore(covered, now, read), read)
            different = ("?", "8s", *read[2:])
            self.assertEqual(ref.restore(covered, now, different), different)
            with patch("play_read.supports_obscured", return_value=False):
                self.assertEqual(ref.restore(covered, now, read), read)
            hidden = covered.copy()
            hidden[474:501, now[0]-18:now[0]+18] = (255, 210, 210)
            self.assertEqual(ref.restore(hidden, now, read), read)
            match.tactics.new_round()
            self.assertIsNone(match.tactics.rest_image)
