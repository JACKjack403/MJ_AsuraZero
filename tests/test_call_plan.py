"""吃碰前原有评估的保存与余牌核对。离线读日志和原图，不发送输入。"""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import calls_ai
from calls_ai import Call, CallPlan
from decision_core import Request, Table, engine_for
from decision_log import DecisionLog, replay, restore, selection
from play_state import RoundState
import strategy
from table_state import Rival
from test_position_ai import CHI, KAN, PON, offered
from test_soul_stage4 import CHI as FORMAL, table


RUN = Path(__file__).resolve().parents[1] / "out" / "run_20261222_211730_689614"
REST = tuple("2m 3m 4m 6m 7m 8m 0p 5p 6s 6s 7s".split())
PLAN = CallPlan("6s", 0, (22, 25), 5)
PON_2P = Call("pon", ("2p",) * 3, REST, (10,), PLAN)


def confirmed(call):
    state = RoundState(strategy.SOUL)
    state.pending_call = call
    if not state.accept_call(call.rest):
        raise AssertionError("未接受完整余牌")
    return state


class CallPlans(TestCase):
    def test_expert_and_soul_keep_original_assessment_on_the_selected_call(self):
        for level in strategy.CALL_LEVELS:
            for kind, hand, code, plan in (
                ("chi", CHI, "6m", CallPlan("8m", 0, (19,), 3)),
                ("pon", PON, "5z", CallPlan("9m", 0, (18,), 3)),
                ("kan", KAN, "5z", None),
            ):
                with self.subTest(level=level, kind=kind):
                    p = offered(code)
                    req = Request(Table(level, hand, position=p), "response", options=(kind, "skip"))
                    result = engine_for(level).resolve(req)
                    self.assertIsNone(result.fallback)
                    call = result.action.call
                    self.assertEqual(call.kind, kind)
                    self.assertEqual(call.plan, plan)
                    self.assertIn(call, calls_ai.offers(hand, req.options, p))
                    self.assertEqual(call, replace(call, plan=None))

    def test_late_soul_chi_keeps_its_own_discard_even_when_expert_passes(self):
        t = table(2, FORMAL)
        left = Rival("left", t.position.rivals[0].river + ("6m",))
        p = replace(t.position, rivals=(left, *t.position.rivals[1:]), last=("left", "6m", 1.))
        req = Request(replace(t, position=p), "response", options=("chi", "skip"))
        self.assertIsNone(calls_ai.response(FORMAL, req.options, p, (), ()))
        call = engine_for(t.level).resolve(req).action.call
        self.assertEqual(call.plan, CallPlan("9p", 0, (20, 23, 26), 5))

    def test_plan_cannot_supply_a_missing_tile_or_bind_an_unconfirmed_hand(self):
        s = RoundState(strategy.SOUL)
        s.pending_call = PON_2P
        self.assertIsNone(s.planned_index(REST))
        self.assertFalse(s.accept_call(REST[:-1] + ("?",)))
        self.assertIsNone(s.call_plan)
        self.assertTrue(s.accept_call(REST[::-1]))
        self.assertEqual(s.planned_index(REST[::-1]), 1)
        s.clear_read()
        self.assertEqual(s.planned_index(REST), 8)
        for wrong in (None, (), REST[:-1], REST + ("1p",), REST[:-1] + ("?",),
                      REST[:-1] + ("8s",), REST[:6] + ("5p",) + REST[7:]):
            self.assertIsNone(s.planned_index(wrong))
        self.assertFalse(s.hand)

    def test_exact_red_identity_and_current_kuikae(self):
        for tile, index in (("0p", 6), ("5p", 7)):
            call = replace(PON_2P, plan=replace(PLAN, tile=tile))
            s = confirmed(call)
            self.assertEqual(s.planned_index(REST), index)
            self.assertEqual(s.planned_index(REST[::-1]), len(REST) - index - 1)
            s.blocked = (13,)
            self.assertIsNone(s.planned_index(REST))
            banned = confirmed(replace(call, forbidden=(13,)))
            self.assertIsNone(banned.planned_index(REST))

    def test_plan_stops_at_discard_turn_boundary_or_next_call(self):
        for action in ("record", "reset_turn", "end_call_turn", "new_round"):
            s = confirmed(PON_2P)
            if action == "record":
                s.record("6s")
            else:
                getattr(s, action)()
            self.assertIsNone(s.call_plan)
            self.assertIsNone(s.planned_index(REST))
        s = confirmed(PON_2P)
        s.pending_call = Call("pon", ("6s",) * 3, REST[:8], (23,))
        self.assertIsNone(s.planned_index(REST))
        self.assertTrue(s.accept_call(REST[:8]))
        self.assertIsNone(s.call_plan)

    def test_replacement_must_be_evaluated_separately(self):
        s = confirmed(PON_2P)
        s.kan = Call("kakan", ("2p",), REST[:-1])
        self.assertIsNone(s.planned_index(REST))
        self.assertTrue(s.accept_kan(len(REST), REST))
        self.assertIsNone(s.call_plan)
        s.pending_call = Call("kan", ("6s",) * 4, REST[:7], plan=PLAN)
        self.assertTrue(s.accept_call(REST[:8]))
        self.assertIsNone(s.call_plan)

    def test_log_separates_predicted_discard_from_actual_action(self):
        t = Table(strategy.EXPERT, PON, position=offered("5z"))
        req = Request(t, "response", options=("pon", "skip"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.jsonl"
            result = engine_for(t.level, DecisionLog(path)).resolve(req)
            entry = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(entry["action"], {"kind": "pon", "meld": ["5z"] * 3})
        self.assertNotIn("evaluation", entry)
        self.assertEqual(entry.pop("call_plan"),
                         dict(tile="9m", shanten=0, outs=["1s"], copies=3))
        self.assertEqual(restore(entry), req)
        self.assertEqual(selection(replay(entry).action), selection(result.action))

    # 对照鸣牌前后的实际牌位。碰后牌序发生变化，复用下标可能选中另一种牌。
    @skipUnless((RUN / "0363.77_discard.jpg").is_file() and (RUN / "decisions.jsonl").is_file(),
                "本机未保留 21:17 碰二筒原图与决策日志")
    def test_real_pon_two_pin_replans_six_sou_against_both_original_frames(self):
        import play_read
        from window import load

        entries = (json.loads(line) for line in (RUN / "decisions.jsonl").read_text("utf8").splitlines())
        record = next(e for e in entries if e["elapsed_s"] == 361.414)
        result = replay(record)
        self.assertIsNone(result.fallback)
        self.assertEqual(selection(result.action), record["action"])
        self.assertEqual(result.action.call.plan, PLAN)
        s = RoundState(strategy.SOUL)
        s.pending_call = result.action.call
        for name in ("0363.08_draw.jpg", "0363.77_discard.jpg"):
            frame = load(RUN / name)
            xs = play_read.layout(frame, packed=(11,))
            hand = play_read.hand(frame, xs, verify=True)
            self.assertEqual(hand, REST)
            if s.pending_call:
                self.assertTrue(s.accept_call(hand))
            index = s.planned_index(hand)
            self.assertEqual((index, hand[index], xs[index]), (8, "6s", 491))
