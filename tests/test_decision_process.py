"""进程、超时、类型、跨巡和原有选择的独立验证，不接触游戏。"""
from dataclasses import replace
from io import BytesIO
import os
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import decision_process as process
import decision_wire as wire
from decision_core import Action, Request, Table, _worker_valid, engine_for
import calls_ai
import rust_tiles
import strategy
from table_state import Position, Rival

HAND = tuple("1m 2m 3m 4p 0p 6p 6s 7s 8s 1s 5z 5z 9m 8m".split())
P = Position((Rival("left", ("5z",)), Rival("top"), Rival("right")),
             last=("left", "5z", 1.), count=0, dealer="left")
TABLE = Table(strategy.DAGUO, HAND, position=P)
DISCARD = Request(TABLE, "discard", allowed=(13,))
PON = Request(replace(TABLE, hand=HAND[:-1]), "response", options=("pon", "skip"))


class Protocol(TestCase):
    def test_values_are_immutable_across_boundary(self):
        for req in (PON, DISCARD, replace(DISCARD, table=replace(TABLE, level=strategy.SOUL))):
            result = engine_for(req.table.level).resolve(req).action
            copied = wire.read(BytesIO(wire.pack((req, result))))
            self.assertEqual(copied, (req, result))
            self.assertEqual(wire.pack(copied), wire.pack((req, result)))
            self.assertIsInstance(copied[0].table.pons, frozenset)

    def test_bad_schema_and_excessive_data_cannot_create_objects(self):
        for line in (b'{"Other":[]}', b'{"Table":[]}', b'{"Table":1}', b'[NaN]',
                     b'1' * wire.LIMIT):
            with self.assertRaises((KeyError, ValueError, EOFError)):
                wire.read(BytesIO(line + b"\n"))
        with self.assertRaises(EOFError):
            wire.read(BytesIO(b"[]"))

    def test_call_plan_must_be_legal_independently_of_the_meld(self):
        call = next(c for c in calls_ai.offers(PON.table.hand, PON.options, P, attack=True)
                    if c.kind == "pon")
        bad = replace(call, plan=calls_ai.CallPlan("7z", 0, (0,), 3))
        self.assertFalse(_worker_valid(PON, Action("pon", call=bad)))
        self.assertTrue(_worker_valid(PON, Action("pon", call=call)))

    def test_invalid_proposal_uses_original_restricted_candidate(self):
        worker = Mock(failed=None)
        worker.decide.return_value = Action("discard", strategy.Decision(0, 0, (), 0, False, 10.))
        result = engine_for(strategy.DAGUO, worker=worker).resolve(DISCARD)
        self.assertEqual(result.action.decision.index, 13)
        worker.disable.assert_called_once_with("invalid")

    def test_timeout_never_retries_an_unfinished_response(self):
        worker = Mock(failed=None)
        worker.decide.side_effect = TimeoutError
        result = engine_for(strategy.DAGUO, worker=worker).resolve(PON)
        self.assertEqual((result.action.kind, result.fallback), ("pass", "timeout"))
        worker.decide.assert_called_once()

    def test_missing_evidence_unknown_and_expired_do_not_enter_worker(self):
        worker = Mock(failed=None)
        engine = engine_for(strategy.DAGUO, worker=worker)
        self.assertEqual(engine.resolve(replace(PON, table=replace(TABLE, position=None))).action.kind, "wait")
        req = replace(DISCARD, table=replace(TABLE, hand=("?",) + HAND[1:]))
        self.assertEqual(engine.resolve(req).action.kind, "wait")
        self.assertEqual(engine.resolve(DISCARD, deadline=0).action.decision.index, 13)
        worker.decide.assert_not_called()

    def test_old_dll_opt_out_and_original_never_start(self):
        with patch.object(process, "DecisionProcess") as cls:
            with patch.dict(os.environ, ASURA_RUST_DECISION="0"), process.session(strategy.DAGUO):
                self.assertIsNone(process.current())
            with process.session(strategy.ORIGINAL):
                self.assertIsNone(process.current())
            with patch.object(rust_tiles, "_decision_abi", return_value=False), process.session(strategy.SOUL):
                self.assertIsNone(process.current())
            cls.assert_not_called()


@skipUnless(rust_tiles._decision_abi(), "未构建新版决策库")
class Isolated(TestCase):
    def setUp(self):
        self.worker = process.DecisionProcess()
        self.worker.start()
        self.addCleanup(self.worker.close)

    def test_reuses_one_process_and_stops_on_exit(self):
        pid = self.worker.proc.pid
        for level in strategy.LEVELS[1:]:
            engine = engine_for(level, worker=self.worker)
            req = replace(DISCARD, table=replace(TABLE, level=level))
            self.assertEqual(engine.resolve(req).action, engine_for(level).resolve(req).action)
        self.assertEqual(self.worker.completed, 4)
        self.assertEqual(self.worker.proc.pid, pid)
        self.assertIsNone(self.worker.failed)
        proc = self.worker.proc
        self.worker.close()
        self.assertEqual(proc.poll(), 0)

    def test_crashed_worker_leaves_original_engine_intact(self):
        self.worker.proc.kill()
        self.worker.proc.wait(timeout=2)
        engine = engine_for(strategy.DAGUO, worker=self.worker)
        self.assertEqual(engine.resolve(DISCARD).action.decision.index, 13)
        self.assertEqual(self.worker.failed, "exited")
        self.assertEqual(engine.resolve(DISCARD).action.decision.index, 13)

    def test_wrong_sequence_rejected(self):
        class Late:
            def put(self, item):
                if item:
                    item[1].set_result((0, "ok", Action("pass"), .1))
        with patch.object(self.worker, "_inbox", Late()):
            self.assertIsNone(self.worker.decide(PON, perf_counter()+1))
        self.assertEqual(self.worker.failed, "protocol")

    def test_stalled_pipe_is_bounded(self):
        with patch.object(self.worker._inbox, "put", lambda item: None):
            with self.assertRaises(TimeoutError):
                self.worker.decide(PON, perf_counter()+.02)
        self.assertEqual(self.worker.failed, "deadline")
        self.assertIsNone(self.worker.decide(DISCARD, perf_counter()+1))
