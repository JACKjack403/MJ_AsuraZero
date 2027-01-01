"""只使用牌桌快照，覆盖模型实算、规则保护和进程隔离。"""

from dataclasses import replace
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import decision_process
import mortal_model as model
import mortal_prediction
import strategy
from decision_core import Engine, Request, Table, engine_for
from mortal_soul import aggression
from soul_stage4 import StageFour
from table_state import Position, Rival

POSITION = Position(
    tuple(Rival(s) for s in ("left", "top", "right")),
    indicators=("7z",),
    dora=(31,),
    dealer="self",
    scores=(25000,) * 4,
    count=0,
)
HAND = (
    "2m",
    "8m",
    "9m",
    "0p",
    "7p",
    "8p",
    "9p",
    "9p",
    "5s",
    "9s",
    "1z",
    "3z",
    "6z",
    "7z",
)
TABLE = Table(strategy.SOUL, HAND, sent=("4z", "5z", "6z"), position=POSITION)
DISCARD = Request(TABLE, "discard")


class MortalTests(TestCase):
    def test_sent_copies_reduce_native_stock_without_changing_public_tiles(self):
        if mortal_prediction.encoder() is None:
            self.skipTest("需要原包编码器")
        # 换出的两张北已有一张出现在下家河里，另一张仍不可摸。
        p = replace(POSITION, own=("2z",), rivals=(
            Rival("left", ("3z",)), Rival("top", ("1s",)), Rival("right", ("4z",))))
        t = replace(TABLE, position=p, river=p.own, sent=("4z", "4z", "5z"))
        with patch.object(mortal_prediction, "_inventory", wraps=mortal_prediction._inventory) as inv:
            action = engine_for(strategy.SOUL).resolve(Request(t, "discard", deep=True)).action
        self.assertEqual(dict(action.decision.plan.context)["mortal_prediction"], "libriichi")
        _, obs, stock = inv.call_args.args
        self.assertEqual((obs[835, 30], obs[835, 31]), (0.25, 0))
        self.assertEqual((stock[30], stock[31]), (2, 3))
        own, public, _ = mortal_prediction._inventory(t, obs, stock)
        self.assertEqual((public.count("4z"), public.count("5z")), (2, 1))
        self.assertNotIn("4z", own)

    def test_open_hand_after_call_or_draw(self):
        if mortal_prediction.encoder() is None:
            self.skipTest("需要原包编码器")
        hand = tuple("1m 2m 3m 3p 4p 5p 2s 3s 7s 7s 8s".split())
        for kind, group in (("chi", ("4m", "5m", "6m")), ("pon", ("5z",) * 3),
                            ("ankan", ("5z",) * 4), ("kakan", ("5z",) * 4),
                            ("kan", ("5z",) * 4)):
            for immediate in ([False, True] if len(group) == 3 else [False]):
                with self.subTest(kind=kind, immediate=immediate):
                    called = () if kind == "ankan" else (group[-1],)
                    p = replace(POSITION, own=() if immediate else ("9s",), rivals=(
                        Rival("left", ("1z",), called=called), Rival("top"), Rival("right")))
                    t = Table(strategy.SOUL, hand, p.own, group, melds=((kind, group),),
                              blocked=(model.IDS[group[-1]],) if immediate else (),
                              opened=kind != "ankan", position=p)
                    result = engine_for(strategy.SOUL).resolve(Request(t, "discard", deep=True))
                    self.assertIsNone(result.fallback)
                    d = result.action.decision
                    self.assertEqual(dict(d.plan.context)["mortal_prediction"], "libriichi")
                    self.assertNotIn(model.IDS[hand[d.index]], t.blocked)

    def test_retirement_counts_called_discard_once_and_scales_draws(self):
        if mortal_prediction.encoder() is None:
            self.skipTest("需要原包编码器")
        p = replace(POSITION, own_called=("4z",), retired=("left", "right"), count=2,
                    rivals=(Rival("left", ("2z",), True, (("4z",) * 3,), declaration="2z"),
                            Rival("top", ("8s",)), Rival("right")))
        t = replace(TABLE, river=("4z",), position=p, sent=())
        obs = model.observation(t, 12)
        self.assertEqual(obs[835, 30], .75)
        self.assertFalse(obs[854:860].any())
        actual = mortal_prediction.predict(t, 12, obs)
        other = replace(t, position=replace(p, count=0, retired=()))
        expected = mortal_prediction.predict(other, 24, model.observation(other, 24))
        self.assertIsNotNone(actual)
        np.testing.assert_array_equal(actual, expected)
        self.assertIsNone(mortal_prediction.predict(t, 1, obs))
        missing = replace(p, rivals=(Rival("left", ("?",)), *p.rivals[1:]))
        self.assertIsNone(mortal_prediction.predict(replace(t, position=missing), 12, obs))

    def test_exchange_keeps_original_policy_without_model_inference(self):
        t = Table(strategy.SOUL, tuple("2m 3m 4m 0m 7m 8m 9m 3p 8p 2s 7s 8s 4z".split()))
        picks = (8, 9, 12)
        with patch.object(model, "infer") as run:
            result = engine_for(strategy.SOUL).resolve(Request(t, "exchange", recommended=picks))
            self.assertEqual(result.action.picks, picks)
            run.assert_not_called()

    def test_libriichi_features_from_closed_snapshot(self):
        # M1179685，按原包 PlayerState 从起手重放到摸四筒，尚未打牌。
        p = Position(
            (Rival("left", tuple("4z 9p 9m 1z 7z 1z".split())),
             Rival("top", tuple("9m 3z 9s 2m 6z 4p".split())),
             Rival("right", tuple("9p 9s 2z 8m 3s".split()))),
            own=tuple("9m 2p 6m 8s 3z".split()),
            dealer="top", scores=(17900, 26300, 36900, 18900),
            dora=(32,), indicators=("5z",), count=0,
        )
        hand = tuple("2m 3m 7p 8p 3s 4s 4s 5s 5s 1z 1z 2z 2z 4p".split())
        t = Table(strategy.SOUL, hand, p.own, position=p)
        obs = model.observation(t, 47)
        self.assertFalse(obs[36].any() or obs[135].any())
        self.assertEqual(obs[[40, 143, 330, 525], [8, 17, 8, 30]].tolist(), [1.] * 4)
        np.testing.assert_allclose(obs[131, [8, 25, 29]], np.exp([-.8, -.2, 0]))
        self.assertIsNone(mortal_prediction.rivers(t, 46))
        self.assertIsNone(mortal_prediction.rivers(replace(t, position=replace(p, count=1)), 47))
        with patch.object(mortal_prediction, "encoder", return_value=None):
            self.assertIsNone(mortal_prediction.predict(t, 47, obs))
            result = engine_for(strategy.SOUL).resolve(Request(t, "discard", deep=True))
            self.assertEqual(dict(result.action.decision.plan.context)["mortal_prediction"], "shura")
        if mortal_prediction.encoder() is None:
            self.skipTest("需要原包的 Python 3.10 x64 Windows 编码器")
        with patch.object(mortal_prediction, "predict", wraps=mortal_prediction.predict) as run:
            result = engine_for(strategy.SOUL).resolve(Request(t, "discard", deep=True))
            self.assertEqual(run.call_count, 1)
            self.assertEqual(dict(result.action.decision.plan.context)["mortal_prediction"], "libriichi")
        obs[889:] = mortal_prediction.predict(t, 47, obs)
        np.testing.assert_allclose(obs[889:891, 0], [.00795492, .02651639], atol=1e-6)
        self.assertEqual(np.flatnonzero(obs[959]).tolist(), [12])
        np.testing.assert_allclose(obs[[961, 978, 995], 12], [.6253367, .14598896, 1], atol=1e-6)

    def test_wait_channel_omits_exhausted_tile_without_erasing_furiten(self):
        hand = tuple("3m 4m 0m 2p 2p 2p 4p 4p 5p 6p 7p 9p 9p 6p".split())
        t = Table(strategy.SOUL, hand, ("9p", "9p"), position=POSITION)
        with patch.object(model, "infer", wraps=model.infer) as run:
            engine_for(strategy.SOUL).resolve(Request(t, "discard", deep=True))
            obs = run.call_args.args[0]
        self.assertEqual(np.flatnonzero(obs[860]).tolist(), [12])
        self.assertTrue(obs[861].all())

    def test_prediction_respects_insufficient_riichi_points(self):
        if mortal_prediction.encoder() is None:
            self.skipTest("需要原包的 Python 3.10 x64 Windows 编码器")
        # M1669314，当前自家点数不足，不能按四家 25000 的开局预测。
        p = Position(
            (Rival("left", ("1p", "8s", "1m", "5z")),
             Rival("top", ("9m", "8m", "3m", "4s")),
             Rival("right", ("1z", "1m", "6z"))),
            own=("3z", "9m", "9s"), dealer="top", count=0,
            scores=(15000, 36800, 50300, -2100), indicators=("8p",), dora=(17,),
        )
        hand = tuple("1m 2m 2m 6p 7p 7p 8p 0s 5s 2z 2z 2z 6z 2p".split())
        t = Table(strategy.SOUL, hand, p.own, position=p)
        obs = model.observation(t, 55)
        prediction = mortal_prediction.predict(t, 55, obs)
        np.testing.assert_allclose(prediction[:2, 0], [.007703, .02567668], atol=1e-6)

    def test_cpu_real_checkpoint_and_legal_mask(self):
        session = model.session()
        self.assertEqual(session.get_providers(), ["CPUExecutionProvider"])
        obs = np.zeros((1012, 34), np.float32)
        raw = session.run(None, {"obs": obs[None]})[0][0]
        np.testing.assert_allclose(
            raw[[0, 1, 36, 38, 46]],
            [0.176776, 0.184422, -0.526798, -0.279104, 0.183843],
            atol=2e-5,
        )
        q = model.infer(obs, (0, 35, 35), perf_counter() + 1)
        self.assertEqual(set(q), {0, 35})
        self.assertAlmostEqual(q[0] - q[35], raw[1] - raw[36], places=5)
        self.assertEqual(model.infer(obs, (0, 35), 0), {})

    def test_v4_seat_order_red_and_retirement(self):
        rivals = (
            Rival("left", ("?", "1m"), True, declaration="1m"),
            Rival("top"),
            Rival("right", ("3s",), True, declaration="3s"),
        )
        p = replace(
            POSITION,
            rivals=rivals,
            scores=(11000, 22000, 33000, 34000),
            retired=("right",),
            count=1,
        )
        a = model.observation(replace(TABLE, position=p), 52)
        self.assertEqual(a.shape, (1012, 34))
        self.assertEqual(model.action_id("0p"), 35)
        self.assertEqual(model.action_id("5p"), 13)
        self.assertEqual((a[5, 0], a[0, 13], a[835, 20]), (1.0, 1.0, 0.25))
        np.testing.assert_allclose(a[7:15:2, 0], [0.34, 0.33, 0.22, 0.11])
        self.assertEqual(a[854:860, 0].tolist(), [0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        self.assertEqual(a[132 + 2 * 195 + 8 + 3, 0], 1.0)
        self.assertEqual(a[132 + 3, 20], 1.0)

    def test_real_model_changes_choice_and_respects_allowed(self):
        engine = engine_for(strategy.SOUL)
        r = engine.resolve(DISCARD)
        self.assertEqual(r.version, "mortal-shura-v2")
        self.assertIsNone(r.fallback)
        d = r.action.decision
        self.assertEqual(dict(d.plan.context)["mortal"], "ok")
        original = Engine(StageFour()).resolve(DISCARD).action.decision
        self.assertNotEqual(HAND[d.index], HAND[original.index])
        self.assertEqual(d.shanten, original.shanten)
        allowed = replace(DISCARD, allowed=(original.index,))
        self.assertEqual(engine.resolve(allowed).action.decision.index, original.index)

    def test_first_discard_without_position_uses_hand_only(self):
        t = replace(TABLE, position=None)
        with patch.object(model, "infer", wraps=model.infer) as run:
            d = engine_for(strategy.SOUL).resolve(Request(t, "discard")).action.decision
            self.assertIsNone(d.plan)
            self.assertTrue(run.called)
            self.assertFalse(run.call_args.args[0][854:860].any())

    def test_failed_or_late_model_keeps_original_choice(self):
        engine = engine_for(strategy.SOUL)
        expected = Engine(StageFour()).resolve(DISCARD).action.decision
        with patch.object(model, "session", return_value=None):
            fallback = engine_for(strategy.SOUL).resolve(DISCARD)
            self.assertEqual(fallback.version, StageFour.version)
            self.assertEqual(fallback.action.decision, expected)
        for result in (RuntimeError("test"), {}):
            with patch.object(model, "infer", side_effect=[result]):
                r = engine.resolve(DISCARD)
                self.assertIsNone(r.fallback)
                d = r.action.decision
                self.assertEqual((d.index, d.score), (expected.index, expected.score))
        with patch.object(model, "infer") as run:
            engine.resolve(DISCARD, deadline=0)
            run.assert_not_called()

    def test_conflict_skips_model(self):
        p = replace(POSITION, own=("9p",) * 3)
        with patch.object(model, "infer") as run:
            req = replace(DISCARD, table=replace(TABLE, position=p))
            d = engine_for(strategy.SOUL).resolve(req).action.decision
            self.assertEqual(dict(d.plan.context)["mortal"], "conflict")
            run.assert_not_called()

    def test_call_requires_evidence_and_preserves_discard_plan(self):
        hand = (
            "1m",
            "2m",
            "3m",
            "4p",
            "5p",
            "6p",
            "6s",
            "7s",
            "8s",
            "1s",
            "5z",
            "5z",
            "9m",
        )
        t = Table(strategy.SOUL, hand, position=POSITION)
        req = Request(t, "response", options=("pon", "skip"))
        engine = engine_for(strategy.SOUL)
        self.assertEqual(engine.resolve(req).action.kind, "wait")
        p = replace(
            POSITION,
            indicators=(),
            dora=(),
            last=("left", "5z", 1.0),
            rivals=(Rival("left", ("5z",)), *POSITION.rivals[1:]),
        )
        action = engine.resolve(replace(req, table=replace(t, position=p))).action
        self.assertEqual(action.kind, "pon")
        self.assertIn(action.call.plan.tile, action.call.rest)
        self.assertEqual(set(dict(dict(action.comparison)["mortal"])), {41, 45})

    def test_exchange_avoids_gifting_pair(self):
        hand = (
            "2m",
            "3m",
            "4m",
            "4p",
            "0p",
            "6p",
            "6s",
            "7s",
            "8s",
            "5z",
            "5z",
            "3z",
            "4z",
            "9p",
        )
        req = Request(Table(strategy.SOUL, hand), "exchange", recommended=(9, 10, 13))
        self.assertEqual(
            engine_for(strategy.SOUL).resolve(req).action.picks, (11, 12, 13)
        )

    def test_aggression_and_other_levels(self):
        self.assertEqual(
            [aggression(replace(POSITION, count=n)) for n in range(3)],
            [1.0, 0.95, 0.85],
        )
        self.assertEqual(
            aggression(replace(POSITION, scores=(25000,) * 3 + (34000,))), 1.0
        )
        self.assertGreater(
            aggression(replace(POSITION, scores=(25000,) * 3 + (14000,))), 1.0
        )
        with (
            patch.object(model, "session") as session,
            patch.object(model, "infer") as run,
        ):
            for level in strategy.LEVELS:
                if level != strategy.SOUL:
                    engine = engine_for(level)
                    if level != strategy.ORIGINAL:
                        engine.resolve(
                            replace(DISCARD, table=replace(TABLE, level=level))
                        )
            session.assert_not_called()
            run.assert_not_called()

    def test_live_dispatch_uses_model(self):
        with decision_process.session(strategy.SOUL):
            worker = decision_process.current()
            result = engine_for(strategy.SOUL, worker=worker).resolve(DISCARD)
            self.assertIsNone(result.fallback)
            self.assertEqual(dict(result.action.decision.plan.context)["mortal"], "ok")
            if worker:
                self.assertEqual(worker.completed, 1)
                self.assertIsNone(worker.failed)
