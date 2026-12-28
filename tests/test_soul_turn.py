"""魂天同巡复读和拆听授权。实战材料仅在本机读取，点击由测试替身复核。"""

from dataclasses import replace
import json
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import patch

import strategy
from decision_core import Engine, Request, engine_for
from decision_log import restore
from fast_shape import tenpai_indices
from main import buttons, drawn_layout
from play_policy import TurnPolicy
from tests import test_short_turn
from tests.test_decision_core import HAND, POSITION, TABLE
from tests.test_turn_safety import XS, board
from window import load


HISTORY = test_short_turn.LATE
FRAME = HISTORY / "0333.45_riichi.jpg"
LOG = HISTORY / "decisions.jsonl"


class SoulTurn(TestCase):
    session = test_short_turn.ShortTurns.session

    def setup_hand(self):
        s = self.session()
        s.first = s.turn = perf_counter()
        s.grab = 0.
        t = s.tactics
        t.hand, t.xs, t.position = HAND, XS, POSITION
        return s, t

    def test_riichi_retry_requires_same_offer_and_legal_index(self):
        s, t = self.setup_hand()
        hand = tuple("2m 3m 4m 4m 5m 7m 8m 9m 3p 4p 5p 7p 8p 9p".split())
        calm = replace(POSITION, rivals=tuple(replace(r, sideways=False) for r in POSITION.rivals))
        t.position, t.hand, t.riichi_offer = calm, hand, True
        original = t._decision(deep=False)
        self.assertTrue(original.plan.declare)
        t.clear_read()
        t.hand, t.xs, t.riichi_offer = hand, XS, True
        t.search_deadline = 0.
        with patch("strategy.decide", side_effect=AssertionError("相同牌面重开搜索")):
            self.assertTrue(t._bounded(s, "riichi", perf_counter() + .42))
            self.assertIs(t.decision, original)
            s.recovery.excluded.add(original.index)
            self.assertNotEqual(t.choose(s, XS), XS[original.index])
        t.clear_read()
        t.hand, t.xs, t.riichi_offer = hand, XS, False
        self.assertFalse(t._decision(deep=False).plan.declare)

    def test_changed_river_with_time_refreshes_risk(self):
        s, t = self.setup_hand()
        original = t._decision(deep=False)
        self.assertTrue(original.fold)
        left, *others = POSITION.rivals
        new = replace(POSITION, rivals=(replace(left, river=("1z", "1m", "5m")), *others))
        t.update_position(new, 1., locked=False)
        refreshed = t._decision(deep=False)
        self.assertFalse(refreshed.fold)
        self.assertTrue(refreshed.plan.waits_scored)
        self.assertEqual(refreshed.plan.by_seat[0][1], 0.)
        self.assertFalse(t.intentional_fold(HAND, original.index))

    # 取消立直后只有同一份桌面和手牌才能复用估值，单纯牌数一样不足以命中缓存。
    @skipUnless(FRAME.exists() and LOG.exists(), "缺少本机 19:48 实战截图和记录")
    def test_cancelled_riichi_keeps_scored_choice_on_exact_reread(self):
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
        first, second = [restore(e) for e in rows if e["elapsed_s"] in (333.448, 334.276)]
        self.assertEqual(first.table, second.table)
        table = first.table
        s, t = self.setup_hand()
        t.clear_read()
        t.position, t.river = table.position, list(table.river)
        t.custom_swap = dict(enumerate(table.sent))
        frame, xs = drawn_layout(load(FRAME))
        opts = buttons(frame, include_pon=True)
        self.assertIn("riichi", opts)
        with patch("strategy.decide", wraps=strategy.decide) as compute:
            self.assertFalse(t.prepare(s, frame, s.turn + .3, xs, opts.copy()))
            original = t.decision
            self.assertEqual(TurnPolicy.capture(t).table, table)
            self.assertTrue(original.plan.declare)
            self.assertEqual(t.hand[original.index], "7z")
            # 模拟按下前复核取消，下一帧相同按钮和牌面重新识别。
            t.clear_read()
            t.search_deadline = 0.
            self.assertFalse(t.prepare(s, frame, s.turn + 1., xs, opts.copy()))
            self.assertIs(t.decision, original)
            self.assertEqual(t.search_deadline, 0.)
            self.assertEqual(t.choose(s, xs, [xs[5], xs[12]]), xs[12])
            self.assertEqual(compute.call_count, 1)

    def test_skip_then_fold_passes_real_discard_checks(self):
        s, t = self.setup_hand()
        opts = {"riichi": (483, 414), "skip": (620, 414)}
        with patch.object(s, "skip", return_value=True), patch("play_read.hand", return_value=HAND):
            self.assertTrue(t.prepare(s, None, s.turn + .3, XS, opts))
            self.assertTrue(t.declined)
            t.search_deadline = 0.
            self.assertFalse(t.prepare(s, None, s.turn + 1., XS, {}))
        with patch("strategy.decide", side_effect=AssertionError("复用时不重算")):
            pick = t.choose(s, XS)
        self.assertTrue(t.decision.fold and t.decision.plan.waits_scored)
        self.assertEqual(HAND[XS.index(pick)], "1z")
        self.next_frame = board(HAND)
        self.assertTrue(s.click_discard(XS, pick))
        self.assertEqual(s.sent_discard.tile, "1z")
        self.assertEqual(len(self.pressed), 1)

    def test_stale_position_or_changed_hand_cannot_reuse(self):
        for change in ("position", "hand", "blocked", "new_turn", "new_round"):
            with self.subTest(change=change):
                s, t = self.setup_hand()
                first = t._decision(deep=False)
                self.assertTrue(first.fold)
                t.clear_read()
                if change == "new_turn":
                    t.reset_turn()
                if change == "new_round":
                    t.new_round()
                t.hand, t.xs, t.position = HAND, XS, POSITION
                if change == "position":
                    t.position = replace(POSITION, retired=("left",), count=1)
                if change == "hand":
                    t.hand = (*HAND[:-1], "0m")
                if change == "blocked":
                    t.blocked = (27,)
                t.search_deadline = 0.
                second = t._decision(deep=False)
                self.assertIsNot(first, second)
                self.assertFalse(second.fold)
                self.assertFalse(second.plan.waits_scored)
                self.assertIsNone(second.plan.summary()["chosen"][4])
                self.assertFalse(second.plan.declare)

    def test_unscored_or_partial_wait_layer_never_authorizes_retreat(self):
        engine = engine_for(strategy.SOUL)
        request = Request(TABLE, "discard")
        with patch("soul.Search.check", side_effect=[None, TimeoutError()]):
            partial = engine.resolve(request)
        expired = engine.resolve(request, deadline=0.)
        for result in (partial, expired):
            d = result.action.decision
            self.assertEqual(d.shanten, 0)
            self.assertFalse(d.fold or d.plan.declare)
            self.assertIs(d.plan.waits_scored, False)
            self.assertIsNone(d.plan.chosen.gain)
            self.assertIn("draw_ev", dict(d.plan.context))

    def test_only_original_first_attempt_can_break_tenpai(self):
        s, t = self.setup_hand()
        pick = t.choose(s, XS)
        self.assertTrue(t.decision.fold)
        ready = {XS[i] for i in tenpai_indices(HAND, range(14))}
        self.assertNotIn(pick, ready)
        for obj, name, value in (
            (s, "urgent", True), (s, "attempts", 1), (s, "declared", XS),
            (s, "riichi_active", True), (s.recovery, "rejections", 1),
            (s.recovery, "excluded", {2}), (s.recovery, "final_attempt", True),
            (s.short_turn, "reported", True), (s.short_turn, "limit", 0.),
            (t, "position", replace(POSITION, count=1)),
            (t, "blocked", (27,)), (t, "decision", replace(t.decision)),
        ):
            with self.subTest(name=name), patch.object(obj, name, value):
                self.assertIn(s.short_turn.protect(s, XS, HAND, pick), ready)
        other = XS[12] if pick == XS[11] else XS[11]
        self.assertIn(s.short_turn.protect(s, XS, HAND, other), ready)
        self.next_frame = board((*HAND[:-1], "0m"))
        self.assertFalse(s.click_discard(XS, pick))
        self.assertFalse(self.pressed)

    def test_baseline_fallback_and_other_levels_keep_protection(self):
        for level in strategy.LEVELS:
            with self.subTest(level=level):
                s = self.session(level)
                if s.tactics:
                    t = s.tactics
                    t.hand, t.xs, t.position = HAND, XS, POSITION
                    if level == strategy.SOUL:
                        t.engine = Engine()
                    t._decision(deep=False)
                pick = s.short_turn.protect(s, XS, HAND, XS[11])
                self.assertIn(XS.index(pick), tenpai_indices(HAND, range(14)))
