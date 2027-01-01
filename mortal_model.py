"""Mortal v4 四人推理。只消费策略快照，不获取画面或网络数据。"""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import exp
from pathlib import Path
from time import perf_counter

import numpy as np

import mortal_prediction
import strategy
import tiles
from table_state import SEATS, Position, Rival

MODEL = Path(__file__).with_name("models") / "mortal4p.onnx"
DIGEST = "416558c50d0749b6c56f20ad3cca1aa27bb9af7beb28e4226e49e721da4e5eb6"
RED = {"0m": 34, "0p": 35, "0s": 36}
IDS = tiles._IDS


class InconsistentTable(ValueError):
    pass


@lru_cache(maxsize=1)
def session():
    """首次使用魂天时预热，损坏或不兼容时本进程沿用原策略。"""
    try:
        import onnxruntime as ort

        data = MODEL.read_bytes()
        if sha256(data).hexdigest() != DIGEST:
            return None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        engine = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
        (out,) = engine.run(None, {"obs": np.zeros((1, 1012, 34), np.float32)})
        if out.shape == (1, 47) and np.isfinite(out).all():
            return engine
    except Exception:  # noqa: BLE001 加载器和 ORT 后端可能抛出不同类型的异常
        return None


def action_id(label):
    return RED.get(label, IDS[label])


def call_id(call, offered):
    if call.kind == "pon":
        return 41
    return 38 + IDS[offered] - min(IDS[x] for x in call.meld)


def _set(a, start, labels, *, meld=False):
    for i, count in Counter(IDS[x] for x in labels if x != "?").items():
        if count > 4:
            raise InconsistentTable("超过四枚")
        a[start : start + count, i] = 1
    for label in labels:
        if label in RED:
            a[start + 4 + (0 if meld else RED[label] - 34)] = 1


def _mark(a, start, label, dora):
    a[start, IDS[label]] = 1
    if label in RED:
        a[start + 1] = 1
    if IDS[label] in dora:
        a[start + 2] = 1


def _river(a, start, river, dora, length, *, rival=False, reach=None, offset=0):
    width = 8 if rival else 4
    declaration = len(river) - 1 - river[::-1].index(reach) if reach in river else None
    for i, label in enumerate(river):
        if label == "?":
            continue
        age = len(river) - 1 - i
        first = i + offset
        for slot in (first if first < 6 else None, 6 + age if age < 18 else None):
            if slot is not None:
                row = start + width * slot
                _mark(a, row + (3 if rival else 1), label, dora)
                if i == declaration:
                    a[row + 6 : row + 8] = 1
        recent = start + width * 24
        a[recent, IDS[label]] = exp(-0.2 * (length - 1 - first))
        if i == declaration:
            a[recent + 1 : recent + 3, IDS[label]] = a[recent, IDS[label]]


def observation(t, wall):
    """按 libriichi v4 的通道顺序编码。牌河无法还原的手切/摸切等信息留空。"""
    p = t.position or Position()
    a = np.zeros((1012, 34), np.float32)
    _set(a, 0, t.hand)
    # 快照按上家、对家、下家、自己，模型按自己、下家、对家、上家。
    by_seat = {r.seat: r for r in p.rivals}
    rivals = [by_seat.get(s, Rival(s)) for s in ("right", "top", "left")]
    if p.scores:
        scores = p.scores[::-1]
        for j, score in enumerate(scores):
            a[7 + 2 * j] = min(1.0, max(0, score) / 100000)
            a[8 + 2 * j] = min(1.0, max(0, score) / 30000)
        a[15 + sum(x > scores[0] for x in scores)] = 1
    a[25, 27] = 1  # 东风战；没有局序、本场、供托的可靠读数。
    if p.dealer:
        a[26, 27 + (SEATS.index(p.dealer) + 1) % 4] = 1
    _set(a, 28, p.indicators)
    own_complete = len(p.own) + len(p.own_called) >= len(t.river)
    own = p.own if own_complete else t.river
    rivers = [own] + [r.river for r in rivals]
    # 原版按自家起算一圈。首圈庄家之前的座位有一个空槽，逆序区不加空槽。
    dealer = (-SEATS.index(p.dealer) - 1) % 4 if p.dealer else 0
    length = max(len(row) + (j < dealer) for j, row in enumerate(rivers))
    _river(a, 35, own, p.dora, length, offset=int(dealer != 0))
    for j, r in enumerate(rivals):
        active = r.seat not in p.retired
        reach = r.declaration if active and r.sideways else None
        _river(a, 132 + j * 195, r.river, p.dora, length, rival=True, reach=reach,
               offset=int(j + 1 < dealer))
        if reach in IDS:
            _mark(a, 845 + 3 * j, reach, p.dora)
        if active and r.sideways:
            a[854 + j] = a[857 + j] = 1
    a[717] = min(1.0, wall / 69)
    groups = [tuple(g for k, g in t.melds if k != "ankan")] + [r.groups for r in rivals]
    for k, g in t.melds:
        if k == "ankan":
            a[831, IDS[g[0]]] = 1
    for j, (river, melds) in enumerate(zip(rivers, groups)):
        called = rivals[j - 1].called if j else (p.own_called if own_complete else ())
        _set(a, 723 + 7 * j, river + called)
        for k, group in enumerate(melds[:4]):
            _set(a, 751 + 20 * j + k * 5, group, meld=True)
        owned = t.hand + t.shown if not j else tuple(x for g in melds for x in g)
        a[718 + j] = min(
            1.0, sum(p.dora.count(IDS[x]) + (x in RED) for x in owned if x in IDS) / 12
        )
    visible = p.visible(t.river, t.shown)
    counts = tiles._parse(t.hand)[1]
    seen = [n + v for n, v in zip(counts, visible)]
    if max(seen) > 4:
        raise InconsistentTable("可见牌冲突")
    a[835] = np.asarray(seen) / 4
    reds = set(t.hand + t.shown + t.river + p.indicators + p.own)
    for r in rivals:
        reds.update(r.river)
        for group in r.groups:
            reds.update(group)
    a[722] = (sum(4 - seen[i] for i in p.dora) + 3 - len(reds.intersection(RED))) / 23
    return a


def call_obs(t, wall, before, codes):
    a = observation(t, wall)
    a[862 + min(6, before.depth)] = 1
    a[960, list(before.outs)] = 1
    if before.depth == 0:
        a[860, list(before.outs)] = 1
        river = t.river + t.position.own + t.position.own_called
        if any(IDS.get(x) in before.outs for x in river):
            a[861] = 1
    _mark(a, 871, t.position.last[1], t.position.dora)
    for code in codes:
        a[880 + code - 38] = 1
    return a


def discard_obs(t, battle, candidates):
    # 首巡有时只有手牌。保留手牌和进张，不假定任何对手的立直或副露。
    a = observation(t, battle.wall if battle else 69)
    ids, counts = tiles._parse(t.hand)
    need = (len(t.hand) - 2) // 3
    low = candidates[0][0].shanten
    # 最右牌按摸牌处理。吃碰后没有新摸牌时不虚构原听口。
    depth = low
    if not t.blocked:
        base = tiles._remove(counts, ids[-1])
        depth = strategy.distance(base, need)
        if depth == 0:
            waits = strategy._outs(base, need, 0, battle.stock if battle else (4,) * 34)
            # 原版记录摸牌前仍有余枚的听口。振听判断仍使用完整听口集合。
            a[860, [i for i in waits if i == ids[-1] or a[835, i] < 1]] = 1
            p = t.position or Position()
            if any(IDS.get(x) in waits for x in t.river + p.own + p.own_called):
                a[861] = 1
    a[862 + min(depth, 6)] = 1
    a[878] = bool(battle and battle.locked)
    scores = (
        battle.scores if battle else {ids[d.index]: d.shanten for d, _ in candidates}
    )
    for tile, distance in scores.items():
        a[874, tile] = 1
        if distance == depth:
            a[875, tile] = 1
        elif distance < depth:
            a[876, tile] = 1
    for d, declare in candidates:
        if declare and battle and not battle.locked:
            a[879] = 1
        if not declare and d.forecast and any(w[3] for w in d.forecast.waits):
            a[877, ids[d.index]] = 1
    # 初筛和最终评分共享本次请求的单人预测。只替换预测区，保留修罗合法性判断。
    if battle and not battle.locked:
        if not battle.prediction_checked:
            battle.prediction_checked = True
            if perf_counter() + 0.008 < battle.deadline:
                battle.mortal_prediction = mortal_prediction.predict(
                    t, battle.wall, a, stock=battle.stock
                )
        if battle.mortal_prediction is not None:
            a[889:] = battle.mortal_prediction
            # 四人模型不知道换三张。送出后已不可摸的牌不能重新列为进张。
            if t.sent:
                a[891:959, np.asarray(battle.stock) == 0] = 0
            return a
    # 牌河不完整、副露、退场或编码器不可用时保留修罗推演。
    best = max(candidates, key=lambda pair: pair[0].copies)[0]
    a[959, ids[best.index]] = 1
    max_ev = max((d.forecast.gain5 for d, _ in candidates if d.forecast), default=0.0)
    a[889] = min(1.0, max_ev / 100000)
    a[890] = min(1.0, max_ev / 30000)
    for d, declare in candidates:
        tile = ids[d.index]
        a[891 + tile + 34 * int(d.shanten > low), list(d.outs)] = 1
        f = d.forecast
        if not f:
            continue
        draws = battle.draws if battle else 17
        for i in range(min(17, draws)):
            turns = draws - i
            for row, value in (
                (961, 1 - (1 - min(1.0, f.ready3)) ** (turns / 3)),
                (978, 1 - (1 - min(1.0, f.tsumo5)) ** (turns / 5)),
                (995, f.gain5 / max(1.0, max_ev) * min(1.0, turns / 5)),
            ):
                a[row + i, tile] = max(a[row + i, tile], value)
    return a


def infer(obs, actions, deadline):
    """Dueling DQN 只对可用动作做中心化。绝不返回模型未获准执行的动作。"""
    if perf_counter() + 0.002 >= deadline:
        return {}
    engine = session()
    if engine is None or perf_counter() + 0.002 >= deadline:
        return {}
    try:
        raw = engine.run(None, {"obs": obs[None]})[0][0]
    except Exception as exc:
        raise RuntimeError("Mortal 推理失败") from exc
    keys = sorted(set(actions))
    if not keys or not np.isfinite(raw).all() or perf_counter() >= deadline:
        return {}
    advantages = raw[1:][keys]
    q = raw[0] + advantages - advantages.mean()
    return dict(zip(keys, map(float, q)))
