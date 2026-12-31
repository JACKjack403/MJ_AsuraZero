"""隔离计算进程的大果接口。只传入按值快照，None 让调用者保留原规则。"""

import ctypes as C
from math import isfinite

import rust_tiles
import tiles
from table_state import OTHERS, SEATS

_I = C.c_int32
_U = C.c_uint8
_Bits = C.c_uint64
_F = C.c_double
_Hand = rust_tiles._Counts


def _bind(name, result, *params):
    if rust_tiles.backend is None or not rust_tiles.decision_enabled():
        return None
    try:
        # 每次绑定取得独立函数对象，避免 ctypes 缓存的签名影响其他对照实例。
        fn = rust_tiles.backend.lib["asura_attack_" + name]
    except (AttributeError, KeyError, TypeError):
        return None
    fn.argtypes = params
    fn.restype = result
    return fn


def _bits(kinds):
    value = 0
    for i in kinds:
        value |= 1 << i
    return value


class _Evidence(C.Structure):
    _fields_ = [("stock", _Hand), ("left", _Hand), ("held", _Hand), ("rivals", _U * 21),
                ("own", _U * 70), ("size", _U)]


class _Reads(C.Structure):
    _fields_ = [("draw", _F * 34), ("ron", _F * 34), ("exposed", _I)]


class _LastTurn(C.Structure):
    _fields_ = [("safe", _Bits * 3), ("passed", _Bits * 3), ("scores", _I * 4),
                ("active", _U), ("declared", _U), ("closed", _U), ("long_river", _U),
                ("dealer", _U), ("wall", _U), ("cut", _U), ("bonus", _U)]


_reads = _bind("reads", _Reads, _Evidence)
_single = _bind("single", _F, _I, _I, _I, _I, _I)
_wall = _bind("wall", _I, _I, _I, _I, _I, _I, _I)
_large = _bind("large", _I, _Hand, _Hand, _Bits, _I, _I, _I, _I, _I)
_safe = _bind("safe", C.c_int64, _LastTurn)


def reads(p, river, stock, left, counts):
    if _reads is None or len(p.rivals) > 3 or any(len(h) != 34 for h in (stock, left, counts)):
        return None
    source = p.own if len(p.own) >= len(river) else river
    own = bytes(tiles._IDS[x] for x in source if x in tiles._IDS)
    if len(own) > 70:
        return None
    try:
        rivals = bytearray()
        for r in p.rivals:
            rows = [tiles._IDS[x] // 9 for x in r.river if x in tiles._IDS]
            groups = [tiles._IDS[x] // 9 for g in r.groups for x in g if x in tiles._IDS]
            rivals.extend((rows.count(0), rows.count(1), rows.count(2),
                           groups.count(0), groups.count(1), groups.count(2), r.seat in p.retired))
        raw = (bytes(stock) + bytes(left) + bytes(counts) + rivals.ljust(21, b"\0")
               + own.ljust(70, b"\0") + bytes((len(own),)))
    except (TypeError, ValueError, OverflowError):
        return None
    result = _reads(_Evidence.from_buffer_copy(raw))
    if result.exposed in (0, 1):
        draw, ron = tuple(result.draw), tuple(result.ron)
        if all(0. < f < 2. for f in draw + ron):
            return draw, ron, bool(result.exposed)
    return None


def single(i, live, seat, exposed, declare):
    if _single is not None and type(i) is int and type(live) is int:
        factor = _single(i, live, -1 if seat is None else seat, exposed, declare)
        if 0. < factor < 2.:
            return factor
    return None


def remaining(p, river, melds, discarding):
    if _wall is None:
        return None
    n = _wall(len(p.own), len(river), len(p.own_called), discarding,
              sum(len(r.river) for r in p.rivals),
              sum(len(g) == 4 for _, g in melds) + sum(len(g) == 4 for r in p.rivals for g in r.groups))
    return n if 0 <= n <= 70 else None


def large_hint(table, scores, counts, kept, size):
    if _large is None:
        return None
    c = rust_tiles._pack(counts)
    dora = bytearray(34)
    for i in table.dora:
        if not 0 <= i < 34 or dora[i] >= 5:
            return None
        dora[i] += 1
    if c is None or any(not 0 <= i < 34 for i in table.honors):
        return None
    result = _large(c, _Hand.from_buffer_copy(dora), _bits(table.honors),
                    sum(x.startswith("0") for x in kept), table.closed,
                    size, len(table.melds), not scores or scores[-1] >= 1000)
    return bool(result) if result in (0, 1) else None


def endgame_safe(p, wall, tile):
    """外层已核验牌河、人数、座位和退场记录。此处保持自风与分数字段的原座次。"""
    if _safe is None or type(wall) is not int or not 0 <= wall <= 5:
        return None
    cut = tiles._IDS[tile]
    bonus = p.dora.count(cut) + tile.startswith("0")
    if bonus > 6:
        return None
    req = _LastTurn(wall=wall, cut=cut, bonus=bonus, dealer=255)
    if len(p.scores) == 4 and p.dealer in SEATS:
        if any(type(n) is not int or not -(1 << 31) <= n < 1 << 31 for n in p.scores):
            return None
        req.scores[:] = p.scores
        req.dealer = SEATS.index(p.dealer)
    for r in p.active:
        seat = OTHERS.index(r.seat)
        req.active |= 1 << seat
        req.declared |= int(r.sideways and r.declaration in r.river) << seat
        req.closed |= int(not r.groups) << seat
        req.long_river |= int(len(r.river) >= 2) << seat
        req.safe[seat] = _bits(r.safe)
        req.passed[seat] = _bits(tiles._IDS[x] for x in r.passed if x in tiles._IDS)
    mask = _safe(req)
    if not 0 <= mask < 1 << 34:
        return None
    result = frozenset(i for i in range(34) if mask & (1 << i))
    # 异常结果不能扩大任一家认可的安全集合。
    if any(not result <= r.safe for r in p.active):
        return None
    return result or ()



class _Forecast(C.Structure):
    _fields_ = [("score", _F), ("future", _F), ("ready", _F), ("tsumo", _F), ("gain", _F),
                ("ron", _F), ("quality", _F), ("bonus", _F), ("late", _F), ("depth", _I),
                ("payers", _I), ("copies", _I), ("paths", _I), ("forecast", _I), ("entry", _I)]


class _Value(C.Structure):
    _fields_ = [("gain", _F), ("value", _F), ("net", _F)]


class _Row(C.Structure):
    _fields_ = [("net", _F), ("gain", _F), ("ready", _F), ("price", _F), ("bonus", _F),
                ("loss", _F), ("draw_points", _F), ("copies", _I), ("draw_pairs", _I),
                ("ron_pairs", _I), ("dead", _I), ("blocked", _I), ("total", _I),
                ("kept", _I), ("cut", _U), ("premium", _U), ("shanten", _U),
                ("furiten", _U), ("forecast", _U), ("entry", _U), ("discount", _U)]


class _Ordering(C.Structure):
    _fields_ = [("rows", _Row * 28), ("safe", _Bits), ("size", _U), ("mode", _U),
                ("guard", _U), ("prefer", _U), ("risks", _U)]


class _Order(C.Structure):
    _fields_ = [("index", _U * 28), ("losses", C.c_uint32), ("mode", _U)]


class _Final(C.Structure):
    _fields_ = [("rows", _U * 126), ("size", _U), ("wall", _U), ("safe", _Bits)]


_value = _bind("value", _Value, _Forecast)
_order = _bind("order", _Order, _Ordering)
_final = _bind("final", _I, _Final)
_MODES = ("大果进攻", "现物优先", "保留宝牌", "进张优先")


def value(battle, d):
    if _value is None or not battle.depth or not 1 <= d.shanten <= 8:
        return None
    f = d.forecast
    entry = f and f.entry
    args = _Forecast(d.score, d.future, f.ready3 if f else 0., f.tsumo5 if f else 0.,
                     f.gain5 if f else 0., f.ron5 if f else 0., f.quality if f else 0.,
                     entry.bonus if entry else 0., battle.flow.late, d.shanten, battle.payers,
                     d.copies, f.paths if f else 0, bool(f), bool(entry))
    out = _value(args)
    if not all(map(isfinite, (out.gain, out.value, out.net))):
        return None
    # 保留原无进张保底的整型 -80，避免改变决策记录格式。
    return out.gain, -80 if not d.copies and not f else out.value, out.net


def _wait_info(row, battle, choice, f, compare):
    if not battle.flow.throws:
        return
    ron = [w for w in f.waits if w[1] and w[3]]
    if not ron:
        return
    row.total = sum(w[1] for w in ron)
    if not compare:
        return
    row.kept = sum(w[1] for w in ron if "Iipeiko" in w[9])
    if choice.action != "立直":
        tile = tiles._IDS[ron[0][0]]
        early = (battle.pace < 6 and len(ron) == 1 and "Chiitoitsu" in ron[0][9]
                 and tile < 27 and 3 <= tile % 9 <= 5)
        limit = 12000 if battle.table.dealer == "self" else 8000
        row.discount = not early and min(w[3] for w in ron) < limit


def order(battle, rows, candidates, ippatsu):
    """返回稳定排序后的原候选。对手模型按需提供保宝牌决胜所需的损失。"""
    if _order is None or not 1 <= len(rows) <= 28:
        return None
    request = _Ordering(size=len(rows))
    if not battle.depth and all(d.forecast for d, _ in candidates):
        compare = not battle.locked and any(
            declare and any(w[3] for w in d.forecast.waits) for d, declare in candidates)
        request.mode = 2 if compare else 1
    threats = ()
    p = battle.position
    if battle.depth and not ippatsu and len(rows) > 1 and not battle.locked and battle.payers:
        threats = tuple(r for r in p.active if r.sideways)
        if threats and all(len(r.river) >= 2 and r.declaration in tiles._IDS
                           and r.declaration in r.river for r in threats):
            safe = frozenset.intersection(*(r.safe for r in threats))
            best = max(rows, key=lambda row: (not row[0].furiten, row[1].net))[0]
            if battle.ids[best.index] not in safe and not battle._large(best):
                request.guard = True
                request.safe = _bits(safe)
        request.prefer = battle.depth == 1 and battle.turns >= 2 and not battle.flow.declared
    for i, (d, c) in enumerate(rows):
        if not 0 <= d.shanten <= 8 or not 0 <= d.copies <= 136:
            return None
        row = request.rows[i]
        row.net, row.gain = c.net, c.gain or 0.
        row.cut = battle.ids[d.index]
        row.premium = battle.table.dora.count(row.cut) + c.tile.startswith("0")
        row.copies, row.shanten, row.furiten = d.copies, d.shanten, d.furiten
        f = d.forecast
        if request.mode:
            _wait_info(row, battle, c, f, request.mode == 2)
        elif f:
            row.forecast, row.ready = True, f.ready3
            e = f.entry
            if e:
                row.entry, row.price, row.bonus = True, max(e.ron, e.tsumo), e.bonus
                row.draw_points = e.draw_points
                row.draw_pairs, row.ron_pairs = e.draw_pairs, e.ron_pairs
                row.dead, row.blocked = e.dead, e.furiten
    out = _order(request)
    if out.losses:
        if not request.guard or out.losses >= (1 << len(rows)):
            return None
        rivals = tuple(battle.model.read(r, p) for r in threats)
        for i, (_, c) in enumerate(rows):
            if out.losses & (1 << i):
                row = request.rows[i]
                row.loss = battle.model.risk(row.cut, rivals, battle.seen, p,
                                             red=c.tile.startswith("0")).loss
        request.risks = True
        out = _order(request)
    indices = out.index[:len(rows)]
    if out.losses or out.mode >= len(_MODES) or sorted(indices) != list(range(len(rows))):
        return None
    return [rows[i] for i in indices], "避一发" if ippatsu else _MODES[out.mode]


def final(battle, rows, safe, wall):
    if _final is None or type(wall) is not int or not 0 <= wall <= 5:
        return None
    items = [d for d, _ in rows] + list(battle.endgame_options)
    if not 1 <= len(items) <= 42:
        return None
    req = _Final(size=len(items), wall=wall, safe=_bits(safe))
    for i, d in enumerate(items):
        if not 0 <= d.shanten <= 8 or not 0 <= d.copies <= 136:
            return None
        req.rows[3*i:3*i+3] = battle.ids[d.index], d.shanten, d.copies
    selected = _final(req)
    return selected if -1 <= selected < len(items) else None
