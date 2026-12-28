"""真实线程阻塞的回归。没有窗口和鼠标。"""

from threading import Event, current_thread
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import decision_wait
from decision_core import Current, Engine, Table
from play_policy import TurnPolicy
from table_state import Position, Rival
import strategy
import tiles
from tactics import Tactics


HAND = tuple("1m 2m 3m 4p 5p 6p 7s 8s 9s 2z 2z 3z 3z 6z".split())
XS = tuple(range(100, 800, 50))
SKIP = (620, 414)


def session(seconds):
    return SimpleNamespace(decision_seconds=seconds, w=SimpleNamespace(urgent=False),
                           first=perf_counter(), turn=10., urgent=False, riichi_active=False,
                           log=Mock(), skip=Mock(return_value=True), recovery=SimpleNamespace(excluded=set()))


def state(engine):
    t = Tactics(strategy.STANDARD, engine=engine)
    t.hand, t.xs = HAND, XS
    return t


class Delayed(Current):
    version = "blocked"

    def __init__(self, kind):
        self.kind = kind
        self.release = Event()
        self.calls = []
        self.worker = None

    def decide(self, request, deadline):
        self.calls.append(request.kind)
        if request.kind == self.kind:
            self.worker = current_thread()
            self.release.wait(2)
        return super().decide(request, deadline)

    def finish(self):
        self.release.set()
        if self.worker is not None:
            self.worker.join(2)


class BoundedDecisions(TestCase):
    # 故意保留一个仍在运行的旧任务。前台超时并不意味着工作槽已释放。
    def test_late_result_is_not_adopted_and_busy_worker_never_queues(self):
        strategy_job = Delayed("discard")
        record = Mock()
        engine = Engine(strategy_job, record)
        s, t = session(.07), state(engine)
        try:
            start = perf_counter()
            self.assertIn(t.choose(s, XS), XS)
            self.assertLess(perf_counter() - start, .75)
            self.assertIsNotNone(strategy_job.worker)
            self.assertTrue(strategy_job.worker.daemon)
            self.assertTrue(s.urgent and s.w.urgent)
            s.log.assert_called_once_with("decision_timeout", ("discard", "expired"))
            self.assertIsNone(t.decision)
            other = session(.42)
            self.assertIn(state(engine).choose(other, XS), XS)
            other.log.assert_called_once_with("decision_timeout", ("discard", "busy"))
        finally:
            strategy_job.finish()
        self.assertEqual(strategy_job.calls, ["discard"])
        self.assertIsNone(t.decision)
        record.assert_not_called()
        t.clear_read()
        t.hand, t.xs = HAND, XS
        self.assertIn(t.choose(s, XS), XS)
        s.log.assert_called_once()
        self.assertEqual(strategy_job.calls, ["discard"])
        t.reset_turn()
        t.hand, t.xs = HAND, XS
        self.assertIn(t.choose(session(.42), XS), XS)
        record.assert_called_once()
        self.assertIsNotNone(t.decision)

    def test_zero_budget_never_runs_strategy_or_uses_forbidden_slots(self):
        s, t = session(0.), state(Engine())
        t.hand = ("?", "0m", "1z", "2z", "1m", "4p") + HAND[6:]
        t.blocked = (tiles._IDS["1z"],)
        t.position = Position(dora=(tiles._IDS["2z"],))
        s.recovery.excluded.update((4, *range(6, 14)))
        with patch("decision_wait.Thread") as worker, patch("tiles.choose_discard") as heavy:
            self.assertEqual(t.choose(s, XS), XS[5])
            s.recovery.excluded.add(5)
            self.assertEqual(t.choose(s, XS), XS[3])
            self.assertIsNone(t.choose(s, XS, XS[:5]))
            s.recovery.excluded.update((1, 3))
            self.assertIsNone(t.choose(s, XS))
            worker.assert_not_called()
            heavy.assert_not_called()

    def test_delayed_special_only_uses_existing_verified_skip(self):
        for action, kind in (("riichi", "riichi"), ("kan", "own_kan")):
            with self.subTest(action=action):
                job = Delayed(kind)
                record = Mock()
                t = state(Engine(job, record))
                t.decision = strategy.Decision(13, 0, (30,), 4, False, 1)
                s = session(.07)
                try:
                    opts = {action: (483, 414), "skip": SKIP}
                    self.assertTrue(t.prepare(s, None, 10.3, XS, opts))
                    s.skip.assert_called_once_with(SKIP)
                    s.log.assert_any_call("decision_timeout", (action, "expired"))
                    self.assertIsNone(t.kan)
                    self.assertTrue(t.declined)
                    self.assertIsNotNone(job.worker)
                finally:
                    job.finish()
                record.assert_not_called()
                self.assertIsNone(t.decision)

    def test_timeout_does_not_skip_unclear_or_changed_prompt(self):
        for names in (("kan",), ("riichi",), ("riichi", "skip", "uncertain"),
                      ("kan", "skip", "win"), ("kan", "skip", "chi")):
            with self.subTest(names=names):
                s, t = session(0.), state(Engine())
                wait = t.prepare(s, None, 10.4, XS, {name: SKIP for name in names})
                self.assertEqual(wait, "win" not in names)
                s.skip.assert_not_called()
                self.assertFalse(t.declined)
        s, t = session(0.), state(Engine())
        s.skip.return_value = False
        self.assertTrue(t.prepare(s, None, 10.4, XS, {"riichi": (483, 414), "skip": SKIP}))
        self.assertFalse(t.declined)
        self.assertEqual(t.hand, HAND)

    def test_completed_snapshot_keeps_decision_and_records_only_on_caller(self):
        logged = []
        t = state(Engine(record=lambda req, res: logged.append((current_thread(), req.kind))))
        s = session(.42)
        first = t.choose(s, XS)
        self.assertEqual(first, XS[t.decision.index])
        self.assertEqual(t.choose(s, XS), first)
        self.assertEqual(logged, [(current_thread(), "discard")])
        self.assertFalse(s.urgent)

    def test_riichi_uses_the_already_checked_bright_candidate_without_waiting(self):
        t = state(Engine())
        t.hand = tuple("1m 2m 3m 3m 4m 0m 6m 7m 8p 9p 1s 1s 1s 4m".split())
        self.assertEqual(tiles.riichi_discards(t.hand), [2, 3])
        t.decision = strategy.Decision(3, 0, (15,), 4, False, 1)
        s = session(0.)
        self.assertEqual(t.choose(s, XS, XS[2:4]), XS[3])
        s.log.assert_called_once()
        self.assertEqual(s.log.call_args.args[0], "decision")
        s.recovery.excluded.add(3)
        self.assertEqual(t.choose(s, XS, XS[:4]), XS[2])
        self.assertIsNone(t.choose(s, XS, XS[:2]))
        self.assertIsNone(t.choose(s, XS, []))
        s.recovery.excluded.clear()
        t.decision = None
        self.assertEqual(t.choose(s, XS, XS[2:4]), XS[2])

    def test_previously_excluded_discard_is_not_retried_even_with_budget(self):
        t = state(Engine())
        s = session(.42)
        original = t.choose(s, XS)
        s.recovery.excluded.add(XS.index(original))
        with patch("decision_wait.Thread") as worker:
            self.assertIn(t.choose(s, XS), set(XS) - {original})
            worker.assert_not_called()
        t.clear_read()
        t.hand, t.xs = HAND, XS
        self.assertIn(t.choose(s, XS), set(XS) - {original})

    def test_response_retains_wait_and_plan_and_only_replays_timely_records(self):
        hand = tuple("1m 2m 3m 4p 5p 6p 6s 7s 8s 1s 5z 5z 9m".split())
        p = Position((Rival("left", ("5z",)),), last=("left", "5z", 1.), count=0)
        keys = frozenset(("pon", "skip"))
        for position in (None, p):
            table = Table(strategy.EXPERT, hand, position=position)
            expected = TurnPolicy(table, Engine()).response(keys)
            record = Mock()
            policy = TurnPolicy(table, Engine(record=record))
            actual = decision_wait.evaluate(policy, "response", perf_counter()+.42, options=keys)
            self.assertEqual(actual, expected)
            record.assert_called_once()
            self.assertEqual(record.call_args.args[0].kind, "response")

        job = Delayed("response")
        record = Mock()
        policy = TurnPolicy(Table(strategy.EXPERT, hand, position=p), Engine(job, record))
        try:
            with self.assertRaises(decision_wait.DecisionTimeout):
                decision_wait.evaluate(policy, "response", perf_counter()+.07, options=keys)
            self.assertEqual(job.calls, ["response"])
        finally:
            job.finish()
        record.assert_not_called()

    def test_mock_without_runtime_budget_keeps_inline_path(self):
        t = state(Engine())
        with patch("decision_wait.Thread") as worker:
            self.assertIn(t.choose(Mock(urgent=False, first=perf_counter()), XS), XS)
            worker.assert_not_called()
