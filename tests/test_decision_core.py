"""固定牌面、版本隔离、共享时限和离线记录回归。"""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import calls_ai
import soul
import soul_opponents
import strategy as ai
from decision_core import Action, Current, Engine, Ready, Request, Table
from decision_log import DecisionLog, replay, restore, selection
from play_policy import TurnPolicy
from table_state import Position, Rival
from tactics import Tactics

HAND = ("1m", "3m", "1p", "2p", "3p", "4p", "5p", "6p", "4s", "5s", "6s", "1z", "1z", "5m")
PON = ("1m", "2m", "3m", "4p", "5p", "6p", "6s", "7s", "8s", "1s", "5z", "5z", "9m")
POSITION = Position(
    (Rival("left", ("1z",), True), Rival("top"), Rival("right")), count=0, dealer="left"
)
TABLE = Table(ai.SOUL, HAND, position=POSITION, riichi_offer=True)
DISCARD = Request(TABLE, "discard", allowed=tuple(range(14)))


class Decisions(TestCase):
    def test_current_matches_direct_algorithm(self):
        for level in ai.LEVELS[1:]:
            for allowed in (tuple(range(14)), (13,), ()):
                with self.subTest(level=level, allowed=allowed):
                    t = replace(TABLE, level=level)
                    locked = allowed == (13,)
                    request = Request(t, "discard", allowed, locked)
                    action = Engine().resolve(request).action
                    self.assertEqual(
                        action.decision,
                        ai.decide(
                            HAND,
                            level,
                            allowed=allowed,
                            position=POSITION,
                            deep=False,
                            riichi=True,
                            locked=locked,
                        ),
                    )
                    self.assertEqual(action.kind, "discard" if allowed else "wait")

    def test_wait_and_skip_are_distinct(self):
        t = Table(ai.SOUL, PON)
        request = Request(t, "response", options=("pon", "skip"))
        trial = Mock(version="trial")
        self.assertEqual(Engine(trial).resolve(request).action.kind, "wait")
        trial.decide.assert_not_called()
        p = Position((Rival("left", ("5z",)),), last=("left", "5z", 1.0), count=0)
        request = replace(request, table=replace(t, position=p))
        plan = calls_ai.response(PON, request.options, p, (), ())
        self.assertEqual(Engine().resolve(request).action, Action("pon", call=plan))
        trial.decide.return_value = Action("pass")
        self.assertEqual(Engine(trial).resolve(request).action.kind, "pass")
        trial.decide.return_value = Action("pon", call=replace(plan, rest=()))
        self.assertEqual(Engine(trial).resolve(request).fallback, "invalid")

    def test_one_module_can_be_replaced_per_session(self):
        model = Mock(wraps=soul_opponents)

        class Trial(Current):
            version = "new-opponents"
            modules = soul.Modules(model=model)

        result = Engine(Trial()).resolve(DISCARD)
        self.assertEqual(result.version, "new-opponents")
        self.assertEqual(model.read.call_count, 3)
        self.assertGreaterEqual(model.risk.call_count, 34)
        previous = Engine().resolve(DISCARD)
        self.assertEqual(previous.version, "v1")
        self.assertEqual(previous.action, result.action)
        self.assertEqual(model.read.call_count, 3)

    def test_failure_and_illegal_cut_fall_back_within_original_limits(self):
        request = replace(DISCARD, allowed=(13,), locked=True, deep=True)
        trial = Mock(version="experimental")
        trial.decide.side_effect = [
            ValueError("private"),
            Action("discard", decision=ai.Decision(0, 0, (), 0, False, 0)),
        ]
        with patch("strategy.decide", wraps=ai.decide) as stable:
            for reason in ("ValueError", "invalid"):
                result = Engine(trial).resolve(request)
                self.assertEqual(result.fallback, reason)
                self.assertEqual(result.version, "v1")
                self.assertEqual(result.action.decision.index, 13)
                self.assertFalse(stable.call_args.kwargs["deep"])
                self.assertEqual(
                    stable.call_args.kwargs["deadline"], trial.decide.call_args.args[1]
                )

    def test_late_result_and_expired_budget(self):
        trial = Mock(version="late")
        trial.decide.return_value = Engine().resolve(DISCARD).action
        with patch("decision_core.perf_counter", side_effect=[1, 1.3, 1.31, 2, 2.01]):
            self.assertEqual(Engine(trial).resolve(DISCARD).fallback, "timeout")
            result = Engine(trial).resolve(DISCARD, deadline=1.5)
            self.assertEqual(result.fallback, "timeout")
            self.assertEqual(result.budget_ms, 0)
            trial.decide.assert_called_once()

    def test_bright_replan_shares_budget_until_reset(self):
        t = Tactics(ai.SOUL)
        t.hand, t.position, t.riichi_offer = HAND, POSITION, True
        with patch("strategy.decide", wraps=ai.decide) as stable:
            d = t._decision(deep=True)
            self.assertIs(d, t._decision(deep=True))
            cut = (d.index + 1) % len(HAND)
            self.assertEqual(TurnPolicy.capture(t).choose(d, [cut], deep=True)[0], cut)
            self.assertEqual(stable.call_count, 2)
            self.assertEqual(
                [call.kwargs["deadline"] for call in stable.call_args_list], [t.search_deadline] * 2
            )
            self.assertTrue(stable.call_args.kwargs["locked"])
        deadline = t.search_deadline
        t.clear_read()
        self.assertEqual(t.search_deadline, deadline)
        self.assertIsNone(t.decision)
        t.reset_turn()
        self.assertIsNone(t.search_deadline)

    def test_partial_hand_preserves_known_tile_fallback(self):
        t = Tactics(ai.SOUL)
        t.hand = ("?",) + HAND[1:]
        policy = TurnPolicy.capture(t)
        self.assertIsNone(policy.decide(deep=False))
        self.assertEqual(policy.choose(None, (0, 1), deep=False), (1, None))
        with self.assertRaises(ValueError):
            policy.choose(None, [0], deep=False)


class Records(TestCase):
    # 日志回放既要还原桌面状态，又要还原选择，避免只碰巧选中同一张牌。
    def test_json_reconstructs_state_and_selection(self):
        rival = Rival("left", ("5z",), groups=(("4s", "0s", "6s"),), passed=(7,))
        p = Position((rival,), last=("left", "5z", 1.0), count=0)
        requests = [
            DISCARD,
            Request(TABLE, "riichi", ready=Ready(13, (1,), 2, 0.0, False)),
            Request(TABLE, "exchange", recommended=(0, 1, 2)),
            Request(replace(TABLE, pons=frozenset({31}), melds=(("pon", ("5z",) * 3),)), "own_kan"),
            Request(Table(ai.SOUL, PON, position=p), "response", options=("pon", "skip")),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.jsonl"
            engine = Engine(record=DecisionLog(path))
            results = [engine.resolve(r) for r in requests]
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([restore(e) for e in entries], requests)
        self.assertIn("chosen", entries[0]["evaluation"]["plan"])
        self.assertEqual(entries[-1]["action"]["kind"], "pon")
        for entry, result in zip(entries, results):
            self.assertEqual(entry["action"], selection(result.action))
            self.assertEqual(entry["action"], selection(replay(entry, Engine()).action))
        with self.assertRaises(ValueError):
            restore(dict(entries[0], schema=2))

    def test_unwritable_log_does_not_prevent_play(self):
        with TemporaryDirectory() as folder:
            log = DecisionLog(Path(folder))
            result = Engine(record=log).resolve(DISCARD)
            self.assertEqual(result.action.kind, "discard")
            self.assertTrue(log.disabled)
