"""客户端第二局的加杠、吃牌和出牌回执。只读原图，按键交给验证替身。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from buttons import buttons
import calls_ai
from play_read import Offer, drawn_layout, hand
from position_ai import Feed
from river_log import Journal
from series import Match
from strategy import SOUL
from table_read import TableReader
from table_state import Position, Rival
from tests.test_client_replay import ROOT, frame
from tools.client_replay import MELDS
from turn_guard import Discard


@skipUnless(all((ROOT / f"{i}.png").is_file() for i in MELDS),
            "未安装客户端鸣牌回放，请用 tools/client_replay.py 提取")
class RecordedMelds(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Mock(web_mode=False, electron=False, random_mouse=False)
        with patch("main.OUT", Path(tmp.name)):
            self.s = Match(self.w, False, Mock(), SOUL)
        self.s.seen = self.s.playing = True
        self.s.index = 2
        self.s.first_board = self.s.zero
        self.s.last_switch = self.s.zero + 20  # 录屏关闭了自动和牌，跳过可选开关。
        self.state = self.s.tactics
        self.state.feed = Feed()
        self.reader, self.journal = TableReader(shura=True), Journal(tmp.name)

    def observe(self, *ids):
        for i in ids:
            a = frame(i)
            elapsed = (i - 8295) / 60
            rows = self.reader.read(a)
            self.journal.update(2, elapsed, rows, self.reader.extra, self.reader.status)
            self.state.feed.publish(self.journal, a, self.reader, elapsed)

    def step(self, i, check=None):
        t = current = self.s.zero + (i - 8295) / 60
        count = self.w.click.call_count

        def click(x, y, *, verify, **kw):
            nonlocal current
            self.assertIsNotNone(check, f"第 {i} 帧发生额外操作")
            self.assertGreater(check, i)
            current = t + (check - i) / 60
            self.assertTrue(verify(frame(check)), f"第 {check} 帧拒绝了 {(x, y)}")
            return True

        self.w.click.side_effect = click
        with (patch("main.now", lambda: current), patch("play_input.perf_counter", lambda: current)):
            self.s.step(frame(i), t, t - .06)
        self.assertEqual(self.w.click.call_count - count, int(check is not None))
        if check and self.state.call_sent_at is not None:
            # 只将按下回执对齐到录像时间，策略计算仍用真实单调时钟。
            self.state.call_sent_at = current

    def replay_previous_pon(self):
        # 原片是玩家选择碰发。用提示和两次实际舍牌建立加杠前状态。
        a = frame(8295)
        opts = buttons(a, include_pon=True)
        offer = Offer.read(a, opts)
        p = Position((Rival("left"), Rival("top"), Rival("right", ("6z",))),
                     last=("right", "6z", 0.))
        self.assertTrue(offer.verify(frame(8315), p))
        self.state.pending_call, = calls_ai.offers(offer.labels, opts, p)
        self.assertFalse(self.state.layout(frame(8330)))
        xs = self.state.layout(frame(8370))
        self.assertEqual(self.state.melds, [("pon", ("6z",) * 3)])
        self.assertEqual(len(xs), 11)
        for i, check, end, tile in ((8370, 8376, 8490, "4z"), (8670, 8700, 8760, "2z")):
            a, xs = drawn_layout(frame(i), packed=(11,))
            labels = hand(a, xs, verify=True)
            move = Discard(tuple(xs), labels, xs[labels.index(tile)])
            self.assertIsNone(move.mismatch(frame(check)))
            self.assertTrue(move.confirmed(frame(end)))
            self.state.end_call_turn()
            self.state.record(tile)
            self.state.reset_turn()

    # 先加杠再吃牌会连续改变暗手。验证每一步只确认一次，并使用当时的手牌。
    def test_added_kan_then_chi_uses_each_new_hand_and_confirms_only_once(self):
        self.replay_previous_pon()
        self.observe(8935, 8940)
        self.step(8945, 8960)
        self.assertEqual(self.state.kan.kind, "kakan")
        self.assertEqual(self.w.click.call_args.args, (483, 414))
        # 灯暗后重新亮起，第 9030 帧只剩十张，岭上牌还没来。
        for i in (8980, 9030):
            self.step(i)
            self.assertTrue(self.s.meld_pending)
            self.assertFalse(self.s.short_turn.after_meld)
        self.step(9051, 9081)
        self.assertTrue(self.s.short_turn.after_meld)
        self.assertEqual(self.state.melds, [("kakan", ("6z",) * 4)])
        self.assertEqual(self.s.sent_discard.hand,
                         ("7m", "8m", "1p", "2p", "3p", "4s", "4s", "6s", "7s", "7z", "4s"))
        self.assertEqual(self.s.sent_discard.tile, "7z")
        self.assertIsNone(self.state.call_plan)
        self.assertTrue(self.s.sent_discard.matches(frame(9060)))
        self.step(9125)
        self.assertEqual(self.state.river, ["4z", "2z", "7z"])

        # 上家碰走红中，再打八索。提示、移动后验牌、吃牌动画各用不同画面。
        self.observe(9160, 9180, 9240)
        self.step(9270, 9300)
        call = self.state.pending_call
        self.assertEqual(call.meld, ("6s", "7s", "8s"))
        self.assertEqual(call.plan.tile, "4s")
        self.assertIsNone(self.state.call_plan)
        for i in (9420, 9450, 9461):
            self.step(i)
            self.assertTrue(self.s.meld_pending)
            self.assertIsNone(self.s.sent_discard)
        self.step(9467, 9476)
        self.assertEqual(self.state.call_plan, call.plan)
        self.assertTrue(self.s.short_turn.after_meld)
        self.assertGreater(self.s.short_turn.cutoff, self.s.turn)
        self.assertEqual(self.state.blocked, (25, 22))
        self.assertEqual(self.s.sent_discard.hand, ("7m", "8m", "1p", "2p", "3p", "4s", "4s", "4s"))
        self.assertEqual(self.s.sent_discard.tile, "4s")
        # 玩家悬停的是另一张同名四索。余牌仍有八张，不能当成成功回执。
        for i in (9485, 9493):
            self.step(i)
            self.assertIsNotNone(self.s.sent_discard)
            self.assertEqual(self.state.river, ["4z", "2z", "7z"])
        self.step(9555)
        self.assertEqual(self.state.river, ["4z", "2z", "7z", "4s"])
        self.assertIsNone(self.state.call_plan)
        self.assertFalse(self.state.blocked)
        self.assertIsNone(self.s.sent_discard)
        self.assertEqual(self.w.click.call_count, 4)
