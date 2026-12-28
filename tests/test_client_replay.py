"""真实电脑对战原帧回归。输入只发给替身，不调用系统鼠标。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

import brush_text
import play_read
import strategy
import vision
from buttons import buttons, safe_to_skip
from series import Match
from tools.client_replay import ACTIONS, EMPTY, EXCHANGE, FRAMES, HANDS, REFERENCES, ROUND, UNCERTAIN
from turn_guard import Discard
from window import load


ROOT = Path(__file__).resolve().parents[1] / "out" / "client_replay"


def frame(i):
    return load(ROOT / f"{i}.png")


@skipUnless(ROOT.is_dir(), "本机未安装客户端回放，请用 tools/client_replay.py 提取")
class ClientReplay(TestCase):
    def test_dealing_does_not_count_as_play(self):
        with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
            for i, previous, exchange in ((670, 0, 900), (7642, 1, 7800)):
                s = Match(Mock(web_mode=False), False, Mock(), strategy.EXPERT)
                s.index = previous
                s.seen = s.round_closed = bool(previous)
                a = frame(i)
                if previous:
                    self.assertTrue(vision.own(a))
                with patch.object(s, "swap"):
                    for dt in (0, .5):
                        s.advance(a, s.zero + dt, s.zero)
                    self.assertFalse(s.playing)
                    self.assertEqual(s.index, previous)
                    for dt in (1, 1.2):
                        s.advance(frame(exchange), s.zero + dt, s.zero)
                    self.assertEqual(s.index, previous + 1)

    def test_manual_riichi_selection_cannot_authorize_discard(self):
        with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
            w = Mock(web_mode=False)
            s = Match(w, False, Mock(), strategy.EXPERT)
            s.seen = s.playing = True
            s.turn = s.zero
            a = frame(4596)
            self.assertTrue(vision.choosing_discard(a))
            self.assertFalse(vision.choosing_discard(frame(4650)))
            for dt in (.5, 1.4, 1.7):
                s.step(a, s.zero + dt, s.zero)
            self.assertIsNone(s.turn)
            w.click.assert_not_called()

    def test_hover_during_chi_preserves_whole_hand(self):
        for start, end in ((2250, 2280), (4004, 4016), (4004, 4020), (4994, 5010)):
            a = frame(start)
            offer = play_read.Offer.read(a, buttons(a, include_pon=True))
            self.assertEqual(len(offer.labels), 13, start)
            self.assertTrue(offer.verify(frame(end), None), start)

    def test_highlighted_six_does_not_truncate_left_river(self):
        from river import Reader

        reader = Reader()
        for i in (4004, 4016):
            row = reader.read(frame(i), verify=("left", 8))["left"]
            self.assertEqual("".join(t.name for t in row), "9p7z2z6p0p6m2s4p7s", i)

    def test_river_recovers_after_hand_animation(self):
        from table_read import TableReader

        for seat, indices, count, tile in (
            ("top", (3908, 3924, 3940, 3956, 3996, 4012), 8, "1s"),
            ("right", (4826, 4842, 4858, 4874, 4994), 10, "1z"),
        ):
            table = TableReader(shura=True)
            for i in indices:
                rows = table.read(frame(i))
            self.assertNotIn(seat, table.effects.hidden)
            self.assertEqual(len(rows[seat]), count)
            self.assertEqual(rows[seat][-1].name, tile)

    # 灯光脉冲与牌面遮挡叠在一起时，必须保留已发送记录，等待可核实的余牌。
    def test_confirm_after_lamp_pulse_and_briefly_obscured_tile(self):
        for start, x, tile, sequence in (
            (1320, 627, "2z", (1334, 1338, 1346, 1374, 1380)),
            (9081, 536, "7z", (9121,)),
            (9081, 536, "7z", (9125, 9129, 9133, 9141)),
        ):
            with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
                w = Mock(web_mode=False)
                s = Match(w, False, Mock(), strategy.EXPERT)
                s.seen = s.playing = True
                s.last_switch = s.zero + 1
                s.first = s.turn = s.clicked = s.zero
                a = play_read.drawn_frame(frame(start))
                xs = tuple(play_read.layout(a))
                s.sent_discard = s.pending_discard = Discard(xs, play_read.hand(a, xs), x)
                s.discard_limit = s.zero + 2.05
                s.discard_sends = 1
                self.assertEqual(s.pending_discard.tile, tile)
                for i in sequence:
                    s.step(frame(i), s.zero + (i - start) / 60, s.zero)
                    if i in (9125, 9129):
                        # 红中已经打出，斜光扫过第四张二筒。后续帧不能重复记账。
                        remaining = frame(i)
                        positions = play_read.layout(remaining, packed=(10,))
                        self.assertEqual(play_read.hand(remaining, positions),
                                         tuple("7m 8m 1p 2p 3p 4s 4s 4s 6s 7s".split()))
                    if i in (1334, 1338, 1346, 1374):
                        self.assertIsNotNone(s.pending_discard, i)
                        self.assertFalse(s.tactics.river)
                    else:
                        self.assertIsNone(s.pending_discard)
                        self.assertEqual(s.tactics.river, [tile])
                self.assertEqual(s.tactics.river, [tile])
                w.click.assert_not_called()

    def test_river_faces(self):
        from river import Reader, SEATS

        # 原始录像放大核对，! 表示横置。对家第三行包括横置赤五筒。
        labels = """
1830 9p7z 1s2m 4z6p 2z1p
3120 9p7z2z6p0p6m 1s2m4z7z2m 4z6p7m1m1z 2z1p2m3z6z3z
3900 9p7z2z6p0p6m2s4p 1s2m4z7z2m9p9p 4z6p7m1m1z3s9m8m 2z1p2m3z6z3z1z2z
6090 9p7z2z6p0p6m2s4p7s5m0m4z8p7z 1s2m4z7z2m9p9p1s3z3p5z5z9s 4z6p7m1m1z3s9m8m4m1z1m2m1p8p 2z1p2m3z6z3z1z2z7p1m3m2p2z9m
9930 9s4m8m 2z3z2s 5z4z3m7m 4z2z4s2p
10980 9s4m8m1z6s1z1m 2z3z2s8s2z3m2m 5z4z3m7m3p6s1p 4z2z4s2p2p2z
12060 9s4m8m1z6s1z1m9s3z 2z3z2s8s2z3m2m7s5s3s 5z4z3m7m3p6s1p9p9m5p3s 4z2z4s2p2p2z4z5m
12690 9s4m8m1z6s1z1m9s3z8m9p4z4m 2z3z2s8s2z3m2m7s5s3s2m1m!0p 5z4z3m7m3p6s1p9p9m5p3s5m3p4p4m 4z2z4s2p2p2z4z5m
"""
        for line in labels.strip().splitlines():
            index, *expected = line.split()
            rows = Reader().read(frame(int(index)))
            self.assertEqual(["".join(("!" if t.sideways else "") + t.name for t in rows[s])
                              for s in SEATS], expected, index)

    def test_flare_cannot_replace_a_tile(self):
        from river import Reader
        self.assertEqual(Reader().read(frame(10290))["left"][0].name, "9s")
        self.assertIn(Reader().read(frame(11375))["left"][0].name, ("?", "9s"))
        self.assertEqual([t.name for t in Reader().read(frame(6220))["self"][-2:]], ["2z", "9m"])

    def test_friend_room_overlay_and_obscured_title(self):
        for i in FRAMES:
            expected = None if i in ROUND else vision.FRIEND_ROOM
            self.assertEqual(vision.room_kind(frame(i)), expected, i)
        hidden = frame(1290)
        hidden[96:122, :76] = 0
        self.assertTrue(vision.match_name(hidden))
        self.assertIsNone(vision.room_kind(hidden))

    def test_room_display_once_across_settlement(self):
        with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
            emit = Mock()
            s = Match(Mock(web_mode=False), False, emit, strategy.EXPERT)
            with patch("series.Session.step"):
                for dt, i in enumerate((1290, 1320, 1380, 7320)):
                    s.advance(frame(i), s.zero+dt, s.zero)
            self.assertEqual(s.room.kind, vision.FRIEND_ROOM)
            self.assertEqual([c.args for c in emit.call_args_list if c.args[0] == "room"],
                             [("room", vision.FRIEND_ROOM)])

    def test_glyph_references(self):
        self.assertTrue(all((ROOT / f"{i}.png").is_file() for i in FRAMES))
        for name, i in REFERENCES.items():
            slot = name if name in brush_text.SLOTS else "single"
            self.assertTrue(np.allclose(brush_text.directions(frame(i), slot),
                                        brush_text._refs()[name], atol=1e-5), name)

    def test_live_offers_and_transitions(self):
        for action, ids in ACTIONS.items():
            for i in ids:
                with self.subTest(action=action, frame=i):
                    a = frame(i)
                    self.assertTrue(vision.controls(a) and vision.match_name(a))
                    opts = buttons(a, include_pon=True)
                    self.assertEqual(set(opts), {"skip", action})
                    self.assertEqual(safe_to_skip(opts), action != "win")
        for i in EMPTY + UNCERTAIN:
            opts = buttons(frame(i), include_pon=True)
            self.assertEqual(set(opts), {"skip", "uncertain"} if i in UNCERTAIN else set(), i)
            self.assertFalse(safe_to_skip(opts))

    def test_exchange_and_round(self):
        for i, count in EXCHANGE.items():
            a = frame(i)
            self.assertTrue(vision.exchange(a))
            self.assertEqual(vision.exchange_count(a), count)
            self.assertEqual(vision.selected(a), i in (960, 7950), i)
        for i in ROUND:
            a = frame(i)
            self.assertEqual(vision.round_ok(a), None if i == 7500 else (834, 513), i)
            self.assertFalse(vision.final_ok(a))

    def test_original_hover_to_confirmed_discard(self):
        # 第 21.5 秒已悬停在南。用第 22 秒画面进行按下前复核，第 23 秒核对余牌。
        with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
            window = Mock(random_mouse=True, web_mode=False)
            session = Match(window, False, Mock(), strategy.EXPERT)
            session.seen = session.playing = True
            # 录屏中用户关闭了自动和牌。此次仅回放打牌，跳过助手初始化开关。
            session.last_switch = session.zero
            window.click.side_effect = lambda x, y, **kw: kw["verify"](frame(1320))
            with patch("main.think_delay", return_value=.31) as delay:
                for dt in (0, .13, .25):
                    session.step(frame(1290), session.zero + dt, session.zero)
                window.click.assert_not_called()
                session.step(frame(1320), session.zero + .5, session.zero)
                delay.assert_called_once_with(web=False)
            self.assertEqual(window.click.call_args.args, (627, 502))
            self.assertEqual(session.pending_discard.tile, "2z")
            self.assertFalse(session.tactics.river)
            session.finish_turn(frame(1380))
            self.assertEqual(session.tactics.river, ["2z"])

    def test_hover_and_occlusion_guards(self):
        for i in HANDS:
            self.assertFalse(buttons(frame(i), include_pon=True), i)
        for start, check, end, index, tile in (
            (1590, 1590, 1650, 4, "1p"), (1890, 1950, 2010, 0, "2m"),
            (4080, 4140, 4230, 7, "7p"), (8670, 8700, 8760, 8, "2z"),
            (10290, 10320, 10380, 7, "5s"),
        ):
            with self.subTest(frame=start):
                a = play_read.drawn_frame(frame(start))
                xs = tuple(play_read.layout(a))
                plan = Discard(xs, play_read.hand(a, xs), xs[index])
                self.assertEqual(plan.tile, tile)
                self.assertEqual(plan.matches(frame(check)), check not in (1950, 10320))
                remaining = frame(end)
                if end == 8760:
                    # 南已打出，第四张二筒的右下圆纹被宝牌闪光扫过。
                    xs = play_read.layout(remaining, packed=(10,))
                    self.assertEqual(play_read.hand(remaining, xs),
                                     tuple("7m 8m 1p 2p 3p 4s 4s 6s 7s 7z".split()))
                self.assertEqual(plan.confirmed(remaining), end != 1650)

    def test_lamp_pulse_keeps_wait_and_cannot_authorize_click(self):
        with TemporaryDirectory() as tmp, patch("main.OUT", Path(tmp)):
            window = Mock(random_mouse=True, web_mode=False)
            s = Match(window, False, Mock(), strategy.EXPERT)
            s.seen = s.playing = True
            s.last_switch = s.zero
            s.step(frame(4140), s.zero, s.zero)
            for dt in (.1, .2, .3):
                s.step(frame(4170), s.zero + dt, s.zero)
            self.assertEqual(s.turn, s.zero)
            self.assertTrue(s.holding_light)
            window.click.assert_not_called()
