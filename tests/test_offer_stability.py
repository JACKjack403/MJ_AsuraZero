"""故障牌河、同一提示的有限复核和计分动画。现场回归只读取本机原图。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from handlayout import layout
from play_state import CallPrompt, offered_discard
from position_ai import Feed
from river import Reader, Tile
from river_log import Journal
from series import Match
import strategy
import play_read
from buttons import buttons
from table_state import Position, Rival
import tiles
from turn_guard import Discard
import vision
from window import BASE, load


RUN = BASE / "out" / "run_20261222_194823_300953"


def position(*left):
    return Position((Rival("left", left), Rival("top"), Rival("right")))


def rows(*left):
    return dict(left=[Tile(name, .2 if name == "?" else .99) for name in left],
                self=[], top=[], right=[])


class OfferEvidence(TestCase):
    def test_journal_does_not_commit_an_empty_glowing_tail(self):
        with TemporaryDirectory() as folder:
            journal = Journal(folder)
            for t in range(5):
                journal.update(1, t, rows("3s", "?"))
            self.assertEqual([x.name for x in journal.stable["left"]], ["3s"])
            self.assertEqual(journal.previous["left"][-1].name, "?")
            for t in (5, 6):
                journal.update(1, t, rows("3s", "6p"))
            self.assertEqual([x.name for x in journal.stable["left"]], ["3s", "6p"])

    def test_flash_can_cover_old_tile_only(self):
        p = position("3s", "6p")
        found = offered_discard(rows("3s", "?", "2m"), p, 1)
        self.assertEqual(found.rivals[0].river, ("3s", "6p", "2m"))
        self.assertEqual(found.last, ("left", "2m", 1))
        for bad in (rows("3s", "6p", "?"), rows("3s", "4p", "2m"), rows("?", "?", "2m"),
                    rows("3s", "6p", "2m", "?")):
            self.assertIsNone(offered_discard(bad, p, 1))

    def test_trailing_phantom_recovered_on_two_fresh_frames_only(self):
        p = position("6p", "2m", "?")
        for actions in ({"chi"}, {"pon"}, {"kan"}, {"pon", "kan"}, {"chi", "pon"}):
            with self.subTest(actions=actions):
                prompt = CallPrompt(0, frozenset(actions | {"skip"}), p)
                clean = rows("6p", "2m")
                self.assertIsNone(prompt.recover_call(p, .1, clean, "left"))
                self.assertIsNone(prompt.recover_call(p, .2, rows("6p", "2m", "?"), "left"))
                self.assertIsNone(prompt.recover_call(p, .3, clean, "left"))
                found = prompt.recover_call(p, 1.4, clean, "left")
                self.assertEqual(found.last, ("left", "2m", 1.4))
                self.assertEqual(found.rivals[0].river, ("6p", "2m"))
                self.assertEqual(p.rivals[0].river, ("6p", "2m", "?"))

    def test_switching_seat_or_moving_button_breaks_retry(self):
        opts = {"pon": (483, 414), "skip": (620, 414)}
        prompt = CallPrompt(0, frozenset(opts), None)
        self.assertEqual(prompt.poll(0, opts, "left"), "read")
        self.assertEqual(prompt.poll(.01, opts, None), "wait")
        self.assertEqual(prompt.poll(.2, opts, "top"), "changed")
        self.assertEqual(prompt.poll(.2, dict(opts, pon=(490, 414)), "left"), "changed")

    def test_thirteen_orphans_needs_a_pair(self):
        base = tuple("1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z".split())
        self.assertTrue(tiles.closed_win(base + ("9m",)))
        self.assertFalse(tiles.closed_win(base + ("2m",)))
        self.assertFalse(tiles.closed_win(base + ("?",)))


@skipUnless((RUN / "0358.44_draw.jpg").is_file(), "本机未保留 19:48 对局")
class RecordedOffer(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.w = Mock(web_mode=True, random_mouse=False, electron=False)
        with patch("main.OUT", Path(folder.name)):
            self.s = Match(self.w, False, Mock(), strategy.SOUL)
        self.s.playing = self.s.seen = self.s.switched = True
        self.s.first_board = self.s.zero
        self.s.index = 1
        self.s.tactics.feed = Feed()

    def tick(self, at):
        a = load(next(RUN.glob(f"{at:07.2f}_*.jpg")))
        t = self.s.zero + at
        with patch("main.now", return_value=t), patch("play_input.perf_counter", return_value=t):
            self.s.advance(a, t, t-.08)
        return a

    def stalled(self):
        # 只隔离牌河来源。首次判断和按下前复核用两张不同的实战图。
        a = load(RUN / "0059.76_frame.jpg")
        fresh = load(RUN / "0060.87_frame.jpg")
        self.w.click.side_effect = lambda *args, verify, **kw: verify(fresh)
        for dt in (0, .05, .14, .28, .4, .65, .94, 1.27, 1.4):
            t = self.s.zero + dt
            with patch("main.now", return_value=t):
                self.s.tactics.response(self.s, a, t, vision.switches(a))
            if dt == 1.27:
                self.assertEqual(self.s.tactics.prompt.reads, 6)
                self.w.click.assert_not_called()

    def test_stable_prompt_without_discard_stops_rereading_before_reserve(self):
        self.stalled()
        self.w.click.assert_called_once()
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 1))
        self.assertIsNone(self.s.tactics.prompt)

    def test_fresh_win_vetoes_expired_fallback(self):
        with patch("main.buttons", return_value={"win": (483, 414), "skip": (620, 414)}):
            self.stalled()
        self.assertTrue(self.s.prompt_win)
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 0))

    # 历史余牌可帮助辨认瞬间反光。真正按下前仍要用新图独立核对。
    def test_remaining_hand_recovers_flash_but_cannot_authorize_the_press(self):
        before = load(RUN / "0076.59_discard.jpg")
        xs = tuple(layout(before))
        plan = Discard(xs, play_read.hand(before, xs), xs[-1])
        state = self.s.tactics
        self.assertTrue(plan.confirmed(load(RUN / "0077.80_frame.jpg"), remember=state.remember_rest))
        rest = state.rest_image
        self.assertEqual(rest.labels, plan.hand[:-1])
        frame = load(RUN / "0081.13_frame.jpg")
        opts = buttons(frame, include_pon=True)
        offer = play_read.Offer.read(frame, opts, rest=rest)
        self.assertEqual(offer.labels, rest.labels)
        self.assertEqual(offer.labels[4], "6p")
        self.assertTrue(offer.verify(load(RUN / "0082.23_frame.jpg"), None))
        # 强制复核时单格仍缺字，不能仅凭历史图授权。
        unclear = (*rest.labels[:4], "?", *rest.labels[5:])
        self.assertEqual(rest.restore(frame, rest.xs, unclear), rest.labels)
        with patch("play_read.hand", return_value=unclear):
            self.assertFalse(offer.verify(frame, None))
        conflict = ("4m", *unclear[1:])
        self.assertEqual(rest.restore(frame, rest.xs, conflict), conflict)
        # 另一张实图中的同列为五筒，留空时也不能按旧六筒补全。
        other = load(RUN / "0039.36_frame.jpg")
        self.assertEqual(rest.restore(other, rest.xs, unclear), unclear)
        self.assertEqual(rest.restore(before, xs, (*rest.labels, "?"), draw=True)[-1], "?")
        state.new_round()
        self.assertIsNone(state.rest_image)

    def test_pulsing_opponent_can_continue_an_observation_but_not_press(self):
        a, dim, gone = [load(RUN / f"{t}_frame.jpg") for t in ("0072.13", "0073.25", "0074.36")]
        state = self.s.tactics
        rivers = Reader().read(a)
        state.position = Position(
            tuple(Rival(seat, tuple(t.name for t in rivers[seat])) for seat in ("left", "top", "right")),
            tuple(t.name for t in rivers["self"]))
        self.assertEqual(play_read.lit_opponent(a), "left")
        self.assertIsNone(play_read.lit_opponent(dim))
        self.w.click.side_effect = lambda *args, verify, **kw: verify(gone)
        state.response(self.s, a, self.s.zero, vision.switches(a))
        self.w.click.assert_not_called()
        state.response(self.s, dim, self.s.zero+1.12, vision.switches(dim))
        self.w.click.assert_called_once()
        self.assertEqual(self.s.prompt_probes["skip"][:2], (1, 0))

    def test_score_overlays_do_not_inherit_old_turn_timeout(self):
        for start, end in ((138.21, 139.33), (154.24, 160.37), (294.93, 303.58)):
            self.s.unread_since = self.s.zero + start-3
            for file in sorted(RUN.glob("*.jpg")):
                at = float(file.name.split("_")[0])
                if start <= at <= end:
                    with self.subTest(at=at):
                        self.assertTrue(vision.dimmed_table(self.tick(at)))
                        self.assertIsNone(self.s.unread_since)
                        self.assertFalse(self.s.wait_hint)
            self.s.dimmed_at = None
        self.assertFalse(vision.dimmed_table(self.tick(355.37)))
        self.assertIsNone(self.s.dimmed_at)
        self.w.click.assert_not_called()

    def test_closed_tsumo_requires_no_discard_or_retry(self):
        self.s.index = 4
        first = self.tick(358.44)
        self.tick(359.89)
        self.assertIsNotNone(self.s.auto_win_at)
        hand = self.s.tactics.hand
        self.assertTrue(tiles.closed_win(hand))
        xs = tuple(layout(first))
        plan = Discard(xs, hand[:-1]+("?",), xs[10])
        self.assertIn("门清自摸", plan.mismatch(first))
        with patch("turn_guard.reader") as reader:
            reader.return_value.read.return_value = hand[:-1]+("?",)
            self.assertIn("门清自摸", Discard(xs, hand, xs[10]).mismatch(first))
        for at in (360.97, 362.07, 363.11, 364.24, 365.35):
            self.tick(at)
            self.assertFalse(self.s.wait_hint)
        self.assertIsNone(self.s.auto_win_at)
        self.assertIsNone(self.s.turn)
        self.w.click.assert_not_called()

    def test_stalled_tsumo_still_reports_after_grace(self):
        self.tick(358.44)
        a = self.tick(359.89)
        self.s.update_help(a, self.s.zero+366, False)
        self.assertTrue(self.s.wait_hint)
        self.w.click.assert_not_called()

    def test_retired_player_releases_unconfirmed_discard_without_credit(self):
        self.s.tactics.feed = Mock()
        self.s.tactics.feed.read.return_value = Position(retired=("self",))
        self.s.sent_discard = self.s.pending_discard = Mock()
        self.s.turn = self.s.clicked = self.s.zero + 359.89
        self.s.discard_limit = self.s.zero + 361.94
        self.tick(364.24)
        self.assertFalse(self.s.wait_hint)
        self.assertIsNone(self.s.sent_discard)
        self.assertIsNone(self.s.turn)
        self.assertFalse(self.s.tactics.river)
        self.w.click.assert_not_called()
