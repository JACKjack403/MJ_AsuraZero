"""长考耗尽前的独立按键保护，所有输入只发给测试替身。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from countdown import Reading
import reserve_guard
from series import Match
from strategy import SOUL, DAGUO
from tests.test_countdown import draw_timer
from tests.test_turn_safety import XS, board
import web_window


SKIP = (620, 414)
RIICHI = (483, 414)
UNKNOWN = {"skip": SKIP, "uncertain": (209, 414)}
READY = tuple("1m 2m 3m 4m 5m 6m 7p 8p 9p 3s 4s 5s 1z 2z".split())


class LastReserve(TestCase):
    def session(self, level=DAGUO):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        w = Mock(web_mode=True, electron=True, random_mouse=False)
        with patch("main.OUT", Path(tmp.name)):
            s = Match(w, False, Mock(), level)
        s.seen = s.playing = True
        s.first_board = s.last_switch = s.zero
        self.pressed = []

        def click(x, y, *, verify, discard=False, **kw):
            if not discard and not web_window.allowed(s, self.fresh, (x, y), verify=verify):
                return False
            if not verify(self.fresh):
                return False
            self.pressed.append((x, y))
            return True

        w.click.side_effect = click
        return s

    def test_gold_only_strictly_more_than_five_from_current_reserve(self):
        for initial in (20, 12):
            watch = reserve_guard.ReserveWatch()
            self.assertFalse(watch.due(draw_timer(1, initial), 0, reserve=initial))
            for i in range(7):
                gold = draw_timer(initial-i, color="#ffd43b")
                self.assertEqual(watch.due(gold, i+1), initial-i if i == 6 else None)
            self.assertFalse(watch.due(draw_timer(1), 8))
            self.assertFalse(watch.due(draw_timer(1, 20), 9))

    def test_white_time_never_counts_as_reserve_or_borrows_a_previous_balance(self):
        watch = reserve_guard.ReserveWatch()
        with patch("reserve_guard._gold", side_effect=[None, None, None, 12, 11, 9, 7, 6]):
            for t in (0, 2, 4, 5, 6, 8, 10):
                self.assertFalse(watch.due(None, t, reserve=20))
            self.assertEqual(watch.due(None, 11), 6)

    def test_gap_reset_and_bad_clock_do_not_inherit_time(self):
        watch = reserve_guard.ReserveWatch()
        with patch("reserve_guard._gold", side_effect=[20, 19, 14, 13, 18, 9]):
            for t in (0, 1, 7, 8, 9, 10):
                self.assertFalse(watch.due(None, t))
        with patch("countdown.read", side_effect=RuntimeError):
            self.assertFalse(watch.due(draw_timer(2, color="#ffd43b"), 11))

    def tick(self, s, i, opts, *, own=False, fresh=None, second=None, frame=None):
        a = board(READY if own else READY[:-1])
        self.fresh = a if frame is None else frame
        fresh = opts if fresh is None else fresh
        t = s.zero+i
        read = 20-i
        with (patch("main.now", return_value=t), patch("reserve_guard.perf_counter", return_value=t),
              patch("countdown.read", return_value=Reading(read, None)),
              patch("countdown._gold_digits", return_value=len(str(read))),
              patch("reserve_guard._gold", side_effect=[read, read if second is None else second]),
              patch("play_read.buttons", return_value=opts), patch("main.buttons", return_value=opts),
              patch("reserve_guard.buttons", return_value=fresh), patch("web_window.buttons", return_value=fresh)):
            if own:
                s.step(a, t, t-.03)
            else:
                s.tactics.response(s, a, t, [True, True, False])

    def warm(self, s, *, own=False):
        for i in range(6):
            self.tick(s, i, UNKNOWN, own=own)
        self.assertFalse(self.pressed)
        self.assertFalse(s.reserve_due)

    def test_unknown_or_stuck_call_skips_once_even_if_ordinary_probes_used_up(self):
        for level in (DAGUO, SOUL):
            for opts in (UNKNOWN, {"skip": SKIP}, dict(UNKNOWN, chi=RIICHI),
                         dict(UNKNOWN, kan=RIICHI, pon=(346, 414))):
                with self.subTest(level=level, opts=opts):
                    s = self.session(level)
                    self.warm(s)
                    s.prompt_probes["skip"] = (4, 0, 0)
                    self.tick(s, 6, opts)
                    self.tick(s, 7, opts)
                    self.assertEqual(self.pressed, [SKIP])
                    self.assertTrue(s.prompt_sent("skip"))

    def test_fresh_win_riichi_moved_skip_or_new_clock_cancels(self):
        s = self.session()
        self.warm(s)
        for fresh in (dict(UNKNOWN, win=RIICHI), dict(UNKNOWN, riichi=RIICHI),
                      {"skip": (660, 410)}, {}):
            self.tick(s, 6, UNKNOWN, fresh=fresh)
            self.assertFalse(self.pressed)
            s.prompt_win = False
        s = self.session()
        self.warm(s)
        self.tick(s, 6, UNKNOWN, second=20)
        self.assertFalse(self.pressed)

    def test_two_empty_frames_and_other_modes_never_reuse_evidence(self):
        s = self.session()
        self.warm(s)
        s.report_options({}, board())
        s.report_options({}, board())
        self.tick(s, 6, UNKNOWN)
        self.assertFalse(self.pressed)
        s.w.electron = False
        for i in range(7, 14):
            self.tick(s, i, UNKNOWN)
        self.assertFalse(self.pressed)

    # 立直一旦进入选牌阶段，只允许当前亮牌。储备时间保护不能把这个阶段当作可跳过提示。
    def test_riichi_first_then_only_legal_bright_tile_and_no_reverse_skip(self):
        s = self.session()
        self.warm(s, own=True)
        opts = dict(UNKNOWN, riichi=RIICHI, kan=(346, 414))
        self.tick(s, 6, opts, own=True)
        self.assertEqual(self.pressed, [RIICHI])
        self.assertEqual(len(s.declared), len(XS))
        self.assertTrue(all(abs(a-b) <= 1 for a, b in zip(s.declared, XS)))
        target = s.declared[-1]
        self.assertEqual(s.tactics.hand, READY)
        self.tick(s, 7, opts, own=True)
        self.assertEqual(self.pressed, [RIICHI])
        self.fresh = board(READY, target)
        with (patch("vision.choosing_discard", return_value=True),
              patch("main.bright_tiles", return_value=[target]),
              patch("turn_guard.bright_tiles", return_value=[target])):
            for dt in (7.1, 7.35):
                with patch("main.now", return_value=s.zero+dt):
                    s.declare(board(READY), s.zero+dt, {})
                if s.sent_discard:
                    break
        self.assertEqual(self.pressed, [RIICHI, (target, 502)])
        self.assertTrue(s.sent_discard.riichi)

    def test_riichi_rechecks_same_hand_own_turn_and_offer(self):
        s = self.session()
        self.warm(s, own=True)
        opts = dict(UNKNOWN, riichi=RIICHI)
        self.tick(s, 6, opts, own=True, frame=board(READY[:-1]+("3z",)))
        self.tick(s, 7, opts, own=True, frame=board(READY[:-1]))
        self.tick(s, 8, opts, own=True, fresh=UNKNOWN)
        self.assertFalse(self.pressed)
        self.assertFalse(s.declared)
