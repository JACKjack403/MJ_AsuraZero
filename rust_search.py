"""隔离进程的搜索接口。参数按值复制，失败时返回 None，由调用者走同一层原算法。"""

import ctypes as C
from functools import lru_cache
from math import isfinite
from struct import error as StructError, pack, unpack_from

import rust_table
import rust_tiles

_SOUL = 0
_ATTACK = 1
_DAGUO = 2
_NONE = 255
_Hand = rust_tiles._Counts
_U64 = C.c_uint64
_Int = C.c_int32
_Byte = C.c_uint8
_Double = C.c_double


class _Progress(C.Structure):
    _fields_ = [("count", _Int), ("links", _Int), ("flex", _Double), ("structure", _Double)]


class _Expansion(C.Structure):
    _fields_ = [("base", _Hand), ("stock", _Hand), ("dora", _Hand),
                ("variant", _Byte), ("need", _Byte), ("depth", _Byte),
                ("honors", _U64), ("reds", _U64), ("draws", _U64)]


class _Cuts(C.Structure):
    _fields_ = [("cuts", _Byte * 34), ("ok", _Byte)]


def _bind(name, result, *parameters):
    if not rust_tiles.decision_enabled() or rust_tiles.backend is None:
        return None
    fn = getattr(rust_tiles.backend.lib, name, None)
    if fn is not None:
        fn.argtypes = parameters
        fn.restype = result
    return fn


_progress = _bind("asura_search_progress", _Progress, _Hand, _Hand, _Int, _Int, _U64)
_expand = _bind("asura_search_expand", _Cuts, _Expansion, _Int)
_width = _bind("asura_search_width", C.c_int64, _Hand, _Hand, _Int, _Int, _U64, _Int)


def _mask(indices):
    bits = 0
    for i in indices:
        if type(i) is not int or not 0 <= i < 34:
            return None
        bits |= 1 << i
    return bits


@lru_cache(maxsize=128)
def _table(dora, honors):
    counts = bytearray(34)
    for i in dora:
        if not 0 <= i < 34 or counts[i] >= 5:
            return None
        counts[i] += 1
    bits = _mask(honors)
    if bits is None or len(honors) != bits.bit_count():
        return None
    return _Hand.from_buffer_copy(counts), bits


def progress(base, stock, need, depth, honors):
    if _progress is None or not 0 <= depth <= 2 * need <= 8:
        return None
    c, left = rust_tiles._pack(base), rust_tiles._pack(stock)
    settings = _table((), tuple(honors))
    if c is None or left is None or settings is None:
        return None
    p = _progress(c, left, need, depth, settings[1])
    if (0 <= p.count <= 136 and 0 <= p.links <= 128 and 0 <= p.flex <= 128
            and 0 <= p.structure <= 128):
        return p.count, p.links, p.flex, p.structure
    return None


def _branch(search, state, draws, depth, variant, improvements):
    if _expand is None or not 1 <= depth <= 2 * search.need <= 8:
        return None
    settings = _table(search.table.dora, search.table.honors if variant else (27, 31, 32, 33))
    c, left = rust_tiles._pack(state.base), rust_tiles._pack(state.stock)
    reds, mask = _mask(state.reds), _mask(draws)
    if settings is None or c is None or left is None or reds is None or mask is None:
        return None
    dora, honors = settings
    request = _Expansion(c, left, dora, variant, search.need, depth, honors, reds, mask)
    search.check()
    reply = _expand(request, improvements)
    search.check()
    if reply.ok != 1:
        return None
    cuts = reply.cuts
    for draw in draws:
        cut = cuts[draw]
        if cut != _NONE and (cut >= 34 or cut == draw or not state.base[cut]):
            return None
    return cuts


def child(search, state, draw, depth, variant):
    cuts = _branch(search, state, (draw,), depth, variant, False)
    if cuts is None:
        return None
    return cuts[draw]


def improvements(search, state, effective, variant):
    """一次比较所有未直接推进的邻近摸牌，按原牌种次序构造入选分支。"""
    if _expand is None or state.depth <= 0:
        return None
    draws = []
    for i, n in enumerate(state.stock):
        if not n or i in effective:
            continue
        start, end = (max(i-2, i//9*9), min(i+3, i//9*9+9)) if i < 27 else (i, i+1)
        if any(state.base[start:end]):
            draws.append(i)
    cuts = _branch(search, state, draws, state.depth, variant, True)
    if cuts is None:
        return None
    return {i: state.draw_cut(i, cuts[i], state.depth) for i in draws if cuts[i] != _NONE}


def next_width(search, d, root):
    if _width is None or not 1 <= root.depth <= 2 * search.need <= 8 or not 1 <= d.copies <= 136:
        return None
    base, stock = rust_tiles._pack(root.base), rust_tiles._pack(root.stock)
    outs = _mask(d.outs)
    if base is None or stock is None or outs is None:
        return None
    search.check()
    result = _width(base, stock, search.need, root.depth, outs, d.copies)
    search.check()
    count, extra = divmod(result, 1 << 32)
    if 0 <= count <= 136**2 and 0 <= extra <= 136**2 and sum(root.stock):
        return count, count / d.copies + extra / sum(root.stock)
    return None


class _Valuation(C.Structure):
    _fields_ = [("original", _Hand), ("fixed", _Hand), ("red", _U64), ("sent", _U64),
                ("dora", _U64), ("honors", _U64), ("indicators", _Byte), ("need", _Byte),
                ("payers", _Byte), ("opponents", _Byte), ("dealer", _Byte), ("seat", _Byte),
                ("exposed", _Byte), ("pace", _Byte), ("locked", _Byte), ("rounds", _Double),
                ("share", _Double), ("ron", _Double * 34), ("draw", _Double * 34)]


class _Hearing(C.Structure):
    _fields_ = [("base", _Hand), ("live", _Hand), ("stock", _Hand), ("declare", _Byte),
                ("count", _Byte), ("past", _U64), ("wins", _Byte * (14 * 16))]


class _Value(C.Structure):
    _fields_ = [("draw", _Double), ("points", _Double), ("rows", (_Double * 4) * 14),
                ("copies", _Int), ("size", _Int)]


_value = _bind("asura_search_value", _Value, _Valuation, _Hearing)


def valuation(table, need, flow, value, reads):
    """固定参数每个模型只打包一次。缺少完整山读或使用自定义估值的杠分支沿用原逻辑。"""
    if _value is None or value is None or reads is None or not 0 <= need <= 4:
        return None
    from daguo_reads import Reads
    from daguo_value import DiscardValue

    if type(reads) is not Reads or type(value) is not DiscardValue or value.table != table:
        return None
    settings = _mask(value.red), _mask(value.sent), _mask(table.dora), _mask(table.honors)
    stored, fixed = rust_tiles._pack(value.stock), rust_tiles._pack(value.fixed)
    if None in settings or stored is None or fixed is None or len(table.indicators) > 5:
        return None
    if (len(reads.ron) != 34 or len(reads.draw) != 34
            or table.opponents not in (None, 0, 1, 2, 3) or not 0 <= flow.payers <= 3):
        return None
    n = _NONE if table.opponents is None else table.opponents
    dealer = 0 if table.dealer is None else 1 if table.dealer == "self" else 2
    seats = 3 - len(table.retired)
    share = 0 if table.dealer in table.retired or not seats else min(1., n / seats)
    rounds = max(1, flow.turns, flow.throws / max(1, flow.payers))
    return _Valuation(stored, fixed, *settings, len(table.indicators), need, flow.payers, n,
                      dealer, reads.seat if reads.seat is not None else _NONE, reads.exposed,
                      flow.pace, bool(flow.declared), rounds, share, reads.ron, reads.draw)


def evaluate(model, base, live, stock, past, details, declare):
    if model is None or _value is None or not 0 < len(details) <= 14:
        return None
    from tiles import _IDS

    mask = _mask(past)
    if mask is None or len(base) != 34 or len(live) != 34 or len(stock) != 34:
        return None
    try:
        # 8 字节的枚数及番符后跟两个 32 位点数，不传入任何对 Python 对象的引用。
        data = bytearray(bytes(base) + bytes(live) + bytes(stock))
        data.extend(pack("<BBQ", bool(declare), len(details), mask))
        for row in details:
            data.extend(pack("<7BxII", _IDS[row[0]], row[1], row[2], row[5], row[6],
                             row[7], row[8], row[3], row[4]))
        data.extend(bytes((14 - len(details)) * 16))
        h = _Hearing.from_buffer_copy(data)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, StructError):
        return None
    out = _value(model, h)
    if not (0 <= out.size <= len(details) and 0 <= out.copies <= 56
            and isfinite(out.draw) and isfinite(out.points)):
        return None
    outs = []
    for tile, mass, points, locked in out.rows[:out.size]:
        if (not 0 <= tile < 34 or not tile.is_integer() or not isfinite(mass)
                or not isfinite(points) or not isfinite(locked)):
            return None
        outs.append((int(tile), mass, points, locked))
    return outs, out.draw, out.points, out.copies


class _Path(C.Structure):
    _fields_ = [("draws", _Byte * 5), ("cuts", _Byte * 5), ("counts", _Byte * 5), ("length", _Byte)]


class _Distribution(C.Structure):
    _fields_ = [("ready", _Double), ("win", _Double)]


class _OutcomeInput(C.Structure):
    _fields_ = [("paths", (_Byte * 21) * 3), ("count", _Byte), ("rates", _Double * 18)]


class _Outcome(C.Structure):
    _fields_ = [("ready", _Double), ("win", _Double), ("ron", _Double)]


_path = _bind("asura_search_path", _Path, _Expansion, _Double, _Hand)
_distribution = _bind("asura_search_distribution", _Distribution, _U64, _Int, _Int)
_outcome = _bind("asura_search_outcome", _Outcome, _OutcomeInput, _U64, _Int, _Double)
_no_upgrades = _Hand()


def path(search, root, q, improved, variant):
    if _path is None or not 1 <= root.depth <= 4 or not 0 <= search.need <= 4:
        return None
    settings = _table(search.table.dora, search.table.honors if variant else (27, 31, 32, 33))
    c, left = rust_tiles._pack(root.base), rust_tiles._pack(root.stock)
    reds, extra = _mask(root.reds), _mask(improved)
    if settings is None or c is None or left is None or reds is None or extra is None:
        return None
    upgraded = _no_upgrades
    if improved:
        if list(improved) != sorted(improved):
            return None
        upgraded = _Hand()
        for i, state in improved.items():
            cut = next((j for j, n in enumerate(root.base) if state.base[j] < n), None)
            if cut is None:
                return None
            upgraded.tiles[i] = cut
    dora, honors = settings
    req = _Expansion(c, left, dora, variant, search.need, root.depth, honors, reds, extra)
    search.check()
    plan = _path(req, q, upgraded)
    search.check()
    if plan.length == 0:
        return (), None
    if plan.length not in (root.depth, root.depth + 1) or plan.length > 5:
        return None
    state = root
    for j in range(plan.length):
        draw = plan.draws[j]
        if draw >= 34 or not state.stock[draw] or not 0 < plan.counts[j] <= 136:
            return None
        if j == plan.length - 1:
            if state.depth != 1:
                return None
            # 最后一步逐个听口比较，仍应用所有已知振听、赤牌、立直及番符规则。
            return plan.counts[:plan.length], search.next_state(state, draw, 0)
        cut = plan.cuts[j]
        if cut >= 34 or not state.base[cut] or cut == draw:
            return None
        if j == 0 and draw in improved:
            state = improved[draw]
        else:
            state = state.draw_cut(draw, cut, state.depth - 1)
    return None


def _sizes(sizes):
    if not 1 <= len(sizes) <= 7:
        return None
    try:
        return int.from_bytes(bytes(sizes), "little") | (len(sizes) << 56)
    except (ValueError, OverflowError, TypeError):
        return None


def distribution(sizes, total, turns):
    if _distribution is None or type(total) is not int or type(turns) is not int:
        return None
    packed = _sizes(sizes)
    if packed is not None and 0 <= total <= 136 and 0 <= turns <= 70:
        result = _distribution(packed, total, turns)
        if 0 <= result.ready <= 1.000001 and 0 <= result.win <= 1.000001:
            return result.ready, result.win
    return None


@lru_cache(maxsize=128)
def _windows(paths):
    if not 1 <= len(paths) <= 3 or any(len(p) > 20 for p in paths):
        return None
    return b"".join(bytes(p).ljust(21, b"\xff") for p in paths).ljust(63, b"\xff") + bytes([len(paths)])


def outcome(windows, rates, sizes, total, draw):
    if _outcome is None or not 0 <= total <= 136 or len(windows) != len(rates):
        return None
    packed = _sizes(sizes)
    paths = _windows(windows)
    if paths is None or packed is None:
        return None
    values = [0.] * 18
    for j, row in enumerate(rates):
        for seat, (hit, points) in row.items():
            if seat not in (0, 1, 2):
                return None
            offset = 6*j + 2*seat
            values[offset], values[offset+1] = hit, points
    data = _OutcomeInput.from_buffer_copy(paths + pack("<18d", *values))
    result = _outcome(data, packed, total, draw)
    if (0 <= result.ready <= 3.000001 and 0 <= result.win <= 3.000001
            and isfinite(result.ron)):
        return result.ready, result.win, result.ron
    return None


class _Rules(C.Structure):
    _fields_ = [("shown", _Hand), ("dora", _Hand), ("honors", _Byte * 5),
                ("adjacent", _Byte * 5), ("fixed", _U64), ("melds", _Byte),
                ("concealed", _Byte), ("closed", _Byte)]


class _Routes(C.Structure):
    _fields_ = [("mask", _Int), ("bonus", _Double)]


class _Development(C.Structure):
    _fields_ = [("rules", _Rules), ("stock", _Hand), ("red", _U64),
                ("early", _Double), ("late", _Double), ("depth", _Byte),
                ("pricing", _Byte), ("fixed_bonus", _Byte), ("held_red", _Byte)]


_routes = _bind("asura_search_routes", _Routes, _Rules, _Hand, _Int)
_development = _bind("asura_search_development", _Double, _Development, _Hand, _Int, _U64)
_NAMES = ("役牌", "七对子", "国士无双", "断幺九", "对对和", "清一色", "混一色")


@lru_cache(maxsize=256)
def _rules(table):
    import tiles

    if (len(table.dora) > 5 or len(table.honors) > 5 or len(table.melds) > 4
            or any(x not in tiles._IDS for _, group in table.melds for x in group)
            or any(not group for _, group in table.melds)):
        return None
    exposed = tuple(x for _, group in table.melds for x in group)
    shown = rust_tiles._pack(tiles._parse(exposed)[1])
    settings = _table(table.dora, table.honors)
    if shown is None or settings is None:
        return None
    fixed = _mask(min(tiles._IDS[x] for x in g) for k, g in table.melds if k == "chi")
    adjacent = tuple(set(table.dora))
    return _Rules(shown, settings[0], table.honors + (_NONE,) * (5-len(table.honors)),
                  adjacent + (_NONE,) * (5-len(adjacent)), fixed, len(table.melds),
                  sum(k == "ankan" for k, _ in table.melds), table.closed)


def routes(base, table, depth):
    if _routes is None or not 0 <= depth <= 8:
        return None
    from soul_score import Table

    if type(table) is not Table:
        return None
    rules = _rules(table)
    c = rust_tiles._pack(base)
    if rules is None or c is None:
        return None
    result = _routes(rules, c, depth)
    if 0 <= result.mask < 128 and 0 <= result.bonus <= 10:
        names = tuple(name for i, name in enumerate(_NAMES) if result.mask & (1 << i))
        return (names, result.bonus) if names else (("普通形",), 0)
    return None


def development_model(model):
    if _development is None or not 0 <= model.depth <= 8:
        return None
    from daguo_value import DiscardValue
    from soul_score import Table

    if type(model.table) is not Table:
        return None
    if model.pricing is not None:
        if (type(model.pricing) is not DiscardValue or model.pricing.stock != model.stock
                or model.pricing.table != model.table):
            return None
        reds = model.pricing.red
    else:
        reds = model.red_seen
    stock = rust_tiles._pack(model.stock)
    rules = _rules(model.table)
    red = _mask(reds)
    if stock is not None and rules is not None and red is not None:
        return _Development(rules, stock, red, model.early, model.late, model.depth,
                            model.pricing is not None, model.fixed_bonus, len(model.red))
    return None


def development(model, base, red_cut, outs):
    if model is None or _development is None or not 0 <= red_cut <= 3:
        return None
    c, kinds = rust_tiles._pack(base), _mask(outs)
    if c is None or kinds is None:
        return None
    result = _development(model, c, red_cut, kinds)
    return result if isfinite(result) else None


class _Scoring(C.Structure):
    _fields_ = [("fixed", _Hand), ("dora", _Hand), ("red", _U64), ("share", _Double),
                ("melds", _Byte * 8), ("indicators", _Byte * 5), ("need", _Byte), ("wind", _Byte),
                ("opponents", _Byte), ("closed", _Byte)]


class _Node(C.Structure):
    _fields_ = [("base", _Hand), ("live", _Hand), ("stock", _Hand), ("draw", _Byte),
                ("offer", _Byte), ("past", _U64), ("reds", _U64)]


class _Wait(C.Structure):
    _fields_ = [("live", C.c_uint32), ("draw", C.c_uint32), ("average", _Double),
                ("quality", _Double), ("masks", (_U64 * 2) * 14), ("wins", _Byte * (16 * 14)),
                ("count", _Byte), ("valid", _Byte)]


class _Ready(C.Structure):
    _fields_ = [("wait", _Wait), ("cut", _Byte), ("valid", _Byte)]


class _Projection(C.Structure):
    _fields_ = [("wait", _Wait), ("income", rust_table._Income), ("speed", _Double),
                ("cost", _Double), ("draw_value", _Double), ("draw_mass", _Double),
                ("priority", _Double), ("can_ron", _Byte), ("cut", _Byte), ("valid", _Byte)]


_wait = _bind("asura_search_wait", _Wait, _Scoring, _Node)
_ready = _bind("asura_search_ready", _Ready, _Scoring, _Node)
_continue = _bind("asura_search_continue", _Projection, _Scoring, _Node,
                  _Valuation, rust_table._Flow, _Double, _Int)


def scorer(table, need):
    if _wait is None or not 0 <= need <= 4:
        return None
    from soul_score import Table

    if type(table) is not Table or need + len(table.melds) != 4:
        return None
    return _scorer(table, need)


@lru_cache(maxsize=256)
def _scorer(table, need):
    import tiles
    from soul_score import _WINDS

    rules = _rules(table)
    if (rules is None or table.opponents not in (None, 0, 1, 2, 3) or len(table.retired) > 3
            or len(table.indicators) > 5 or _mask(table.indicators) is None):
        return None
    melds = []
    reds = []
    for kind, names in table.melds:
        code = {"chi": 1, "pon": 2, "kan": 3, "kakan": 3, "ankan": 4}.get(kind)
        if not code or len(names) != (3 if code < 3 else 4):
            return None
        ids = sorted(tiles._IDS[n] for n in names)
        if code == 1:
            if ids[0] >= 27 or ids[0] % 9 > 6 or ids != [ids[0], ids[0]+1, ids[0]+2]:
                return None
        elif ids[-1] != ids[0]:
            return None
        reds.extend(tiles._IDS[n] for n in names if n.startswith("0"))
        melds.extend((ids[0], code))
    if len(set(reds)) != len(reds):
        return None
    n = _NONE if table.opponents is None else table.opponents
    seats = 3 - len(table.retired)
    share = 0 if table.dealer in table.retired or not seats else min(1., n / seats)
    return _Scoring(rules.shown, rules.dora, _mask(reds), share,
                    tuple(melds) + (_NONE,) * (8-len(melds)),
                    table.indicators + (_NONE,) * (5-len(table.indicators)), need,
                    _WINDS.get(table.dealer, _NONE), n, table.closed)


def _node(search, state, draw, offer):
    past, reds = _mask(state.past), _mask(state.reds)
    if (past is None or reds is None or not (draw == _NONE or 0 <= draw < 34)
            or len(state.base) != 34 or len(state.live) != 34 or len(state.stock) != 34):
        return None
    try:
        raw = (bytes(state.base) + bytes(state.live) + bytes(state.stock)
               + pack("<BBQQ", draw, bool(offer and search.riichi), past, reds))
        return _Node.from_buffer_copy(raw)
    except (OverflowError, ValueError, TypeError):
        return None


def _decode(wait):
    if (wait.valid != 1 or wait.count > 14 or wait.live > 56 or wait.draw > 56
            or not isfinite(wait.average) or not isfinite(wait.quality)):
        return None
    import soul
    from soul_score import _names, _YAKU

    rows = []
    last = -1
    wins = wait.wins
    for j in range(wait.count):
        tile, n, available, rh, rf, th, tf, ron, draw = unpack_from("<7BxII", wins, j*16)
        r, t = wait.masks[j]
        if (not last < tile < 34 or not 0 <= available <= n <= 4 or rh > 78 or th > 78
                or rf > 170 or tf > 170 or (r | t) >= 1 << len(_YAKU)):
            return None
        rows.append((soul.ai.NAMES[tile], n, available, ron, draw, rh, rf, th, tf,
                     _names(r), _names(t)))
        last = tile
    return soul.Wait(wait.live, wait.draw, wait.average, wait.quality, tuple(rows))


def wait(search, state, offer):
    if search._native_score is None or _wait is None:
        return None
    node = _node(search, state, _NONE, offer)
    if node is None:
        return None
    search.check()
    result = _wait(search._native_score, node)
    search.check()
    return _decode(result)


def ready(search, state, draw, offer, attack=False):
    """进听的最后一摸同时比较所有合法切法，只有整组计分成功才返回。"""
    if search._native_score is None or _ready is None:
        return None
    node = _node(search, state, draw, offer)
    if node is None:
        return None
    search.check()
    if attack:
        model = search.future
        flow = model.flow
        if (_continue is None or model._valuation is None or flow._native is None
                or model.table != search.table or model.need != search.need):
            return None
        result = _continue(search._native_score, node, model._valuation, flow._native,
                           flow.late, bool(flow.throws))
    else:
        result = _ready(search._native_score, node)
    search.check()
    if result.valid != 1:
        return None
    cut = result.cut
    if cut == _NONE:
        return _NONE
    if cut >= 34 or cut == draw or not state.base[cut]:
        return None
    selection = _decode(result.wait)
    if selection is None:
        return None
    child = state.draw_cut(draw, cut, 0)
    if attack and offer:
        from daguo_wait import ProjectedWait, Quote

        values = result.income
        if (values.valid != 1 or not 0 <= values.finish <= 1 or not 0 <= values.reach <= 1
                or result.can_ron not in (0, 1) or not all(map(isfinite, (
                    values.gain, result.speed, result.cost, result.draw_value,
                    result.draw_mass, result.priority)))):
            return None
        rates = tuple({s: tuple(values.rates[j][s]) for s in weights}
                      for j, weights in enumerate(flow.weights))
        quote = Quote(values.gain, result.speed, result.cost, values.finish, values.reach,
                      rates, result.draw_value, result.draw_mass)
        search.projections[child] = ProjectedWait(
            selection.live, selection.drawable, selection.average, selection.quality,
            selection.details, quote, search.model.flow, (bool(result.can_ron), result.priority))
    else:
        search.waits[child, offer] = selection
    return child


class _Candidate(C.Structure):
    _fields_ = [("outs", _U64), ("score", _Double), ("cut", _Byte),
                ("red", _Byte), ("copies", _Byte)]


class _Shortlist(C.Structure):
    _fields_ = [("rules", _Rules), ("full", _Hand), ("stock", _Hand), ("past", _U64),
                ("late", _Double), ("options", _Candidate * 14), ("size", _Byte),
                ("depth", _Byte), ("need", _Byte), ("limit", _Byte)]


class _Selection(C.Structure):
    _fields_ = [("scores", _Double * 14), ("indices", _Byte * 14), ("size", _Byte)]


_shortlist = _bind("asura_search_shortlist", _Selection, _Shortlist)


def shortlist(battle, options, limit):
    if (_shortlist is None or limit != 4 or not 1 <= len(options) <= 14
            or not 1 <= battle.depth <= 2 * battle.need <= 8):
        return None
    from dataclasses import replace
    from soul_score import Table

    if type(battle.table) is not Table:
        return None
    rules = _rules(battle.table)
    past = _mask(battle.past)
    full, stock = rust_tiles._pack(battle.counts), rust_tiles._pack(battle.stock)
    if rules is None or past is None or full is None or stock is None:
        return None
    rows = []
    for d in options:
        outs = _mask(d.outs)
        if outs is None or not 0 <= d.index < len(battle.ids) or not 0 <= d.copies <= 136:
            return None
        rows.append(_Candidate(outs, d.score, battle.ids[d.index],
                               battle.hand[d.index].startswith("0"), d.copies))
    req = _Shortlist(rules, full, stock, past, battle.flow.late, tuple(rows),
                     len(options), battle.depth, battle.need, limit)
    result = _shortlist(req)
    count = sum(d.copies > 0 for d in options)
    if result.size != (limit if count > limit else len(options)):
        return None
    indices = result.indices[:result.size]
    if (len(set(indices)) != len(indices) or any(i >= len(options) for i in indices)
            or any(not isfinite(result.scores[i]) for i in indices)):
        return None
    return [options[i] if options[i].score == result.scores[i] else
            replace(options[i], score=result.scores[i]) for i in indices]


class _Follow(C.Structure):
    _fields_ = [("draws", _U64), ("late", _Double), ("total", _Byte), ("hits", _Byte),
                ("mass", _Byte), ("samples", _Byte), ("attack", _Byte), ("throws", _Byte),
                ("payers", _Byte), ("turns", _Byte), ("paths", _Byte * 63), ("size", _Byte)]


class _ForecastRows(C.Structure):
    _fields_ = [("rows", (_Double * 6) * 34), ("size", _Byte)]


_follow = _bind("asura_search_follow", _ForecastRows, _Scoring, _Node,
                _Valuation, rust_table._Flow, _Follow)
_empty_valuation = _Valuation()
_empty_flow = rust_table._Flow()


def followups(search, state, choices, total, hits, mass, attack):
    if (_follow is None or search._native_score is None or not choices
            or not 1 <= hits <= total <= 136 or not 1 <= mass <= 4):
        return None
    mask = _mask(choices)
    node = _node(search, state, _NONE, True)
    if node is None or mask is None or tuple(choices) != tuple(sorted(set(choices))):
        return None
    args = _Follow(mask, 0., total, hits, mass, 2, attack)
    pricing, paths = _empty_valuation, _empty_flow
    if attack:
        flow = search.model.flow
        later = search.future.flow
        windows = _windows(flow.windows)
        pricing, paths = search.future._valuation, later._native
        if (pricing is None or paths is None or windows is None or search.future.table != search.table
                or len(later.windows) != len(flow.windows) or search.future.need != search.need):
            return None
        args.samples = 0 if search.exact or len(choices) <= 3 else 3
        args.late, args.throws = later.late, bool(later.throws)
        args.payers, args.turns = flow.payers, flow.turns
        args.paths[:], args.size = windows[:63], windows[63]
    search.check()
    result = _follow(search._native_score, node, pricing, paths, args)
    search.check()
    if result.size > (args.samples or len(choices)):
        return None
    rows = []
    for row in result.rows[:result.size]:
        if not 0 <= row[0] <= 1 or not all(map(isfinite, row)):
            return None
        rows.append((row[0], tuple(row[1:])))
    return rows
