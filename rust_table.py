"""隔离进程的按桌批量估值。传值调用，所有掩码、数组长度和返回状态均检查。"""
import ctypes as C
from functools import lru_cache
from math import isfinite

import rust_tiles

_U8, _U64, _I, _D = C.c_uint8, C.c_uint64, C.c_int32, C.c_double
_Hand = _U8 * 34


def _bind(name, result, *args):
    if rust_tiles.decision_enabled():
        fn = getattr(rust_tiles.backend.lib, name, None)
        if fn is not None:
            fn.argtypes, fn.restype = args, result
            return fn
    return None


class _World(C.Structure):
    _fields_ = [("hands", _Hand * 3), ("wall", _U8 * 8), ("size", _U8), ("active", _U8)]


class _Path(C.Structure):
    _fields_ = [("draws", _U8 * 2), ("cuts", _U8 * 6), ("retired", _U8 * 3),
                ("sizes", _U8 * 3), ("valid", _U8)]


_sim = _bind("asura_simulate_v1", _Path, _World)


def simulate(hands, world):
    if _sim is None or len(hands) != 3 or any(i not in range(3) for i in world.active):
        return None
    w = _World()
    for j, hand in enumerate(hands):
        w.hands[j][:] = hand
    wall = world.wall[:8]
    if any(i not in range(34) for i in wall):
        return None
    w.wall[:len(wall)] = wall
    w.size = len(wall)
    w.active = sum(1 << s for s in world.active)
    p = _sim(w)
    if p.valid != 1:
        return None
    result = []
    for data, size, limit in zip((p.draws, p.cuts, p.retired), p.sizes, (34, 34, 3)):
        if size > len(data) or any(i >= limit for i in data[:size]):
            return None
        result.append(tuple(data[:size]))
    return tuple(result)


class _Flow(C.Structure):
    _fields_ = [("paths", _U8 * 20 * 3), ("lengths", _U8 * 3), ("seats", _U8 * 3),
                ("declared", _U8), ("size", _U8), ("weights", _D * 34 * 3 * 3)]


class _Waits(C.Structure):
    _fields_ = [("draw", _D), ("points", _D), ("total", _D), ("size", _I),
                ("outs", _D * 4 * 34)]


class _Income(C.Structure):
    _fields_ = [("gain", _D), ("finish", _D), ("reach", _D), ("rates", _D * 2 * 3 * 3),
                ("valid", _I)]


_income = _bind("asura_flow_v1", _Income, _Flow, _Waits)


def flow(model):
    if _income is None or not 1 <= len(model.windows) == len(model.weights) <= 3:
        return None
    data = _Flow()
    data.size = len(model.windows)
    data.declared = sum(1 << i for i in model.declared)
    for j, (window, weights) in enumerate(zip(model.windows, model.weights)):
        if len(window) > 20:
            return None
        data.lengths[j] = len(window)
        data.paths[j][:len(window)] = window
        for i, row in weights.items():
            data.weights[j][i][:] = row
            data.seats[j] |= 1 << i
    return data


def income(model, outs, draw, draw_points, total):
    if model._native is None or len(outs) > 34:
        return None
    w = _Waits(draw, draw_points, total, len(outs))
    for i, row in enumerate(outs):
        w.outs[i][:] = row
    value = _income(model._native, w)
    if (value.valid != 1 or not isfinite(value.gain)
            or not 0 <= value.finish <= 1 or not 0 <= value.reach <= 1):
        return None
    rates = tuple({s: tuple(value.rates[j][s]) for s in weights}
                  for j, weights in enumerate(model.weights))
    return value.gain, value.finish, value.reach, rates


class _Rival(C.Structure):
    _fields_ = [("safe", _U64), ("passed", _U64), ("honors", _U64), ("dragons", _U64),
                ("ready", _D), ("points", _D), ("declaration", _I), ("flush", _I),
                ("triplets", _I), ("dealer", _I)]


class _Table(C.Structure):
    _fields_ = [("rivals", _Rival * 3), ("seen", _Hand), ("dora", _Hand), ("size", _U8),
                ("simple", _U8)]


class _Risk(C.Structure):
    _fields_ = [("chance", _D), ("loss", _D), ("rows", _D * 2 * 3)]


class _Risks(C.Structure):
    _fields_ = [("risks", _Risk * 34), ("valid", _I)]


_risks = _bind("asura_risks_v1", _Risks, _Table, _I)


def _mask(indices):
    return sum(1 << i for i in indices)


@lru_cache(maxsize=128)
def risk_batch(rivals, seen, dora, dealer, red=False, simple=False):
    if _risks is None or len(rivals) > 3 or len(seen) != 34 or not 0 <= min(seen) <= max(seen) <= 4:
        return None
    t = _Table()
    t.size = len(rivals)
    t.simple = simple
    t.seen[:] = seen
    for tile in dora:
        if not 0 <= tile < 34 or t.dora[tile] >= 5:
            return None
        t.dora[tile] += 1
    for i, r in enumerate(rivals):
        if simple:
            safe, weight, flush = r
            t.rivals[i] = _Rival(_mask(safe), 0, _mask((27, 31, 32, 33)), 0, weight, 0,
                                  -1, -1 if flush is None else flush, 0, 0)
        else:
            t.rivals[i] = _Rival(_mask(r.safe), _mask(r.passed), _mask(r.honors), _mask(r.dragons),
                                  r.ready, r.points, -1 if r.declaration is None else r.declaration,
                                  -1 if r.flush is None else r.flush, r.triplets, r.seat == dealer)
    reply = _risks(t, red)
    if reply.valid != 1:
        return None
    if simple:
        return tuple(r.chance for r in reply.risks)
    return tuple((x.chance, x.loss, tuple((r.seat, *x.rows[j]) for j, r in enumerate(rivals)))
                 for x in reply.risks)
class _Draw(C.Structure):
    _fields_ = [("scores", _D * 4), ("ready", _D * 3), ("seats", _U8 * 3),
                ("rivals", _U8), ("payers", _U8), ("ranked", _U8)]


class _Balance(C.Structure):
    _fields_ = [("points", _D * 2), ("places", _D * 2), ("valid", _U8)]


_draw = _bind("asura_draw_v1", _Balance, _Draw)


def draw(rivals, payers, scores, seats):
    if _draw is None or not 0 <= payers <= len(rivals) <= 3:
        return None
    data = _Draw()
    data.rivals, data.payers = len(rivals), payers
    if len(scores) == 4:
        data.scores[:] = scores
        data.ranked = 1
    for j, r in enumerate(rivals):
        data.ready[j], data.seats[j] = r.ready, seats.index(r.seat)
    result = _draw(data)
    if result.valid == 1:
        return tuple(result.points), tuple(result.places)
    return None
class _Endgame(C.Structure):
    _fields_ = [("scores", _D * 4), ("threats", _D * 3 * 3), ("points", _D * 2),
                ("places", _D * 2), ("gain", _D), ("pressure", _D), ("weight", _D),
                ("chance", _D), ("ready", _D), ("shape", _D), ("net", _D),
                ("bonus", _D), ("draws", _U8), ("ranked", _U8), ("opponent", _U8),
                ("depth", _U8)]


class _EndResult(C.Structure):
    _fields_ = [("net", _D), ("draw", _D), ("place", _D), ("valid", _U8)]


_end = _bind("asura_end_v1", _EndResult, _Endgame)


def endgame(battle, row, d, ready, bonus, cut, seats):
    if _end is None:
        return None
    data = _Endgame()
    scores = battle.position.scores
    data.ranked = len(scores) == 4
    if data.ranked:
        data.scores[:] = scores
        for j, (seat, p, loss) in enumerate(battle.cuts[cut].by_seat):
            if j >= 3:
                return None
            data.threats[j][:] = seats.index(seat), p, loss
    data.points[:], data.places[:] = battle.points, battle.places
    data.gain, data.pressure, data.weight = row.gain or 0., battle.pressure, battle.weight
    data.chance, data.ready, data.shape, data.net = row.chance, ready, row.value, row.net
    data.bonus, data.draws, data.depth = bonus, battle.draws, d.shanten
    data.opponent = seats.index(battle.rivals[0].seat) if battle.duel and len(battle.rivals) == 1 else 3
    r = _end(data)
    if r.valid and all(map(isfinite, (r.net, r.draw, r.place))):
        return r.net, r.draw, r.place
    return None


class _Profile(C.Structure):
    _fields_ = [("progress", _D), ("melds", _U8), ("dragons", _U8), ("bonus", _U8),
                ("yakuhai", _U8), ("flags", _U8)]


class _Threat(C.Structure):
    _fields_ = [("ready", _D), ("points", _I)]


_threat = _bind("asura_threat_v1", _Threat, _Profile)


def threat(progress, n, dragons, bonus, yakuhai, *flags):
    if _threat is None or bonus > 255:
        return None
    bits = sum(1 << j for j, flag in enumerate(flags) if flag)
    result = _threat(_Profile(progress, n, len(dragons), bonus, yakuhai, bits))
    if 0 <= result.ready <= .99 and result.points > 0:
        return result.ready, result.points
    return None
