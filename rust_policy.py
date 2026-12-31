"""决策进程的规则计算接口。只传定长值，导出缺失或结果不完整时交回原实现。"""

import ctypes
from functools import lru_cache
from math import isfinite

import rust_tiles
import tiles


class _Input(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("data", ctypes.c_double * 320)]


class _Output(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("data", ctypes.c_double * 144)]


@lru_cache(maxsize=32)
def _bind(lib, name):
    fn = getattr(lib, "asura_policy_v1_" + name, None)
    if fn is not None:
        fn.argtypes = (_Input,)
        fn.restype = _Output
    return fn


def enabled():
    return rust_tiles.decision_enabled() and rust_tiles.backend is not None


def _call(name, values, size=None):
    if not enabled() or len(values) > 320:
        return None
    fn = _bind(rust_tiles.backend.lib, name)
    if fn is None:
        return None
    try:
        data = _Input()
        data.n = len(values)
        data.data[:data.n] = values
        reply = fn(data)
    except (ArithmeticError, ctypes.ArgumentError, OSError, TypeError, ValueError):
        return None
    if not 0 < reply.n <= 144 or (size is not None and reply.n != size):
        return None
    row = reply.data[:reply.n]
    return row if all(isfinite(v) for v in row) else None


def _mask(ids):
    mask = 0
    for i in ids:
        if type(i) is not int or not 0 <= i < 34:
            return -1
        mask |= 1 << i
    return mask


def _bits(code):
    mask = int(code)
    return tuple(i for i in range(34) if mask & (1 << i))


def _boolean(values):
    if values and values[0] in (0., 1.):
        return bool(values[0])
    return None


def _dora(ids):
    return tuple(ids.count(i) for i in range(34))


def rank(hand, level, counts, left, stock, past, honors, position, positions, scores, risks,
         development):
    import strategy as ai

    p = position
    data = [*counts, *left, *stock, _mask(past), _mask(honors), level == ai.EXPERT and bool(p),
            level in ai.CALL_LEVELS, p.tsumo if p else -1, p.lead if p else 0,
            bool(p and p.opponents == 1), p.threat if p and level == ai.EXPERT else 0,
            bool(p and len(p.own) >= 11), *_dora(p.dora if p else ()), len(positions)]
    for tile, idx in positions.items():
        data.extend((tile, idx, hand[idx].startswith("0"), scores[tile], risks[tile],
                     development.get(tile, 0.)))
    rows = _call("rank", data)
    if not rows or rows[0] not in (0., 1.) or (len(rows) - 1) % 6:
        return None
    fold, low = bool(rows[0]), min(scores.values())
    if fold and not (p and level == ai.EXPERT):
        return None
    valid = {idx: tile for tile, idx in positions.items() if fold or scores[tile] == low}
    if len(rows) != 1 + 6 * (1 if fold else len(valid)):
        return None
    result = []
    for j in range(1, len(rows), 6):
        index, depth, mask, copies, furiten, score = rows[j:j+6]
        if (index not in valid or scores[valid[index]] != depth or (depth > low) != fold
                or not 0 <= mask < 1 << 34 or mask != int(mask) or furiten not in (0., 1.)):
            return None
        tile = valid.pop(index)
        outs = _bits(mask)
        remaining = stock if depth else left
        if (sum(remaining[i] for i in outs) != copies
                or bool(furiten) != (not depth and any(i == tile or i in past for i in outs))):
            return None
        result.append(ai.Decision(int(index), int(depth), outs, int(copies), bool(furiten),
                                  score, danger=risks[tile], fold=fold))
    return result


def second(base, left, stock, draws, past, depth, position):
    result = _call("second", (*base, *left, *stock, _mask(draws), _mask(past), depth,
                              position.tsumo if position else -1), 1)
    if result is None or result[0] < 0:
        return None
    return int(result[0]) if depth == 2 or result[0] == 0 else result[0]


def candidates(counts, shown, honors, ids, legal):
    allowed = _mask(ids[i] for i in legal)
    result = _call("candidates", (*counts, *tiles._parse(shown)[1], _mask(honors), allowed), 1)
    if (not result or not 0 < result[0] <= allowed or result[0] != int(result[0])
            or int(result[0]) & ~allowed):
        return None
    return [i for i in legal if int(result[0]) & (1 << ids[i])]


def declare(table, ready):
    if not enabled():
        return None
    import strategy as ai

    p = table.position
    hand = table.hand
    rest = hand[:ready.index] + hand[ready.index+1:]
    planned = ready.planned if table.level in ai.SOUL_LEVELS else None
    check = bool(p and table.level in ai.CALL_LEVELS and table.level != ai.DAGUO)
    return _boolean(_call("declare", (
        *tiles._parse(rest)[1], *tiles._parse(table.shown)[1],
        _mask(p.honors if p else ()), _mask(ready.outs), -1 if planned is None else planned,
        not p or not p.scores or p.scores[-1] >= 1000, check, p.threat if check else 0,
        ready.danger, ready.copies, p.lead if check else 0, bool(check and p.opponents == 1)), 1))


def can_call(base, exposed, p, d, before):
    return _boolean(_call("can_call", (
        _mask(p.honors), *base, *tiles._parse(exposed)[1], _mask(d.outs), d.shanten,
        before, d.copies, d.furiten, d.fold, d.danger, p.threat, p.opponents == 1, p.lead), 1))


def kan(counts, stock, shown, tile, position, added):
    return _boolean(_call("kan", (*counts, *stock, *tiles._parse(shown)[1],
                                  _mask(position.honors if position else ()), tile, added), 1))


def kan_bonus(details, base, exposed, stock, replacement):
    if not details or not isinstance(details, (list, tuple)):
        return None
    values = [*base, *exposed, *stock, replacement, len(details)]
    for name, _, _, ron, tsumo, rh, rf, th, tf, *_ in details:
        values.extend((tiles._IDS[name], ron, rh, rf, tsumo, th, tf))
    rows = _call("kan_bonus", values, 2 * len(details))
    if rows is None:
        return None
    return tuple((*row[:3], rows[j*2], rows[j*2+1], *row[5:]) for j, row in enumerate(details))


def exchange(mode, hand, ids, official, dora, honors):
    official = _mask(official)
    red = _mask(i for i, x in enumerate(hand) if x.startswith("0"))
    rows = _call("exchange", (mode, _mask(honors), *_dora(dora), official, red, len(ids), *ids))
    if not rows:
        return None

    def valid(code):
        return (0 < code < 1 << len(ids) and code == int(code) and int(code).bit_count() == 3
                and ((mode == 0 and not official)
                     or (int(code) & red).bit_count() <= (official & red).bit_count()))

    if mode != 2:
        return _bits(rows[0]) if len(rows) == 1 and valid(rows[0]) else None
    if len(rows) % 4 or len(rows) > 84:
        return None
    result = []
    for j in range(0, len(rows), 4):
        code, reds, depth, score = rows[j:j+4]
        if not valid(code) or depth not in range(9) or (int(code) & red).bit_count() != reds:
            return None
        result.append((_bits(code), int(reds), int(depth), score))
    return result


def sample(base, stock, samples, *, width=False):
    draws = [i for row in samples for i in row]
    result = _call("sample", (*base, *stock, width, len(samples), *draws), 1)
    return result[0] if result else None


def income(waits, total, payers, turns, dora, factor, extra_throws):
    if not isinstance(waits, (list, tuple)):
        return None
    data = [total, _mask(dora), factor, len(waits)]
    for w in waits:
        data.extend((tiles._IDS.get(w[0], -1), *w[1:5]))
    mass = _call("wait_mass", data, 5)
    if not mass or not 0 <= mass[0] <= 1:
        return None
    # Windows 上不同工具链求幂的末位可能不同，沿用解释器的幂函数。
    miss = mass[0]
    result = _call("income", (*mass[1:], total, turns, miss ** payers, miss ** extra_throws), 3)
    return tuple(result) if result and 0 <= result[0] <= 1 else None


def battle(ctx, d, declare, retreat, risk, remaining):
    from soul_defense import Choice

    f = d.forecast
    ready = (0., 0., 0.)
    if retreat:
        mode = "退向听"
    elif not d.shanten and f:
        mode = "立直" if declare else "副露听牌" if ctx.need < 4 and not f.closed else "默听"
        ready = ctx._ready(d, declare)
    elif not d.shanten:
        mode = "听牌保底"
    else:
        mode = "改良退听" if ctx.depth == 0 else "进张"
    data = (d.shanten, ctx.depth, d.copies, d.score, d.future, retreat,
            risk.chance, risk.loss, ctx.stressed, remaining, ctx.incoming, ctx.protection,
            ctx.payers, ctx.turns, bool(f), *ready, f.gain5 if f else 0., f.ron5 if f else 0.,
            f.tsumo5 if f else 0., f.ready3 if f else 0., f.quality if f else 0.,
            bool(f and f.entry), f.entry.bonus if f and f.entry else 0.)
    result = _call("battle", data, 5)
    if result is None:
        return None
    gain, incoming, lock, value, net = result
    # 保留 JSON 快照中的整数和浮点类型，历史动作按完整字段对比。
    if not d.shanten and f and not retreat:
        gain, lock = ready[0], ready[2]
    if (retreat or (not d.shanten and bool(f))
            or (not d.copies and mode != "改良退听")):
        value = int(value)
    return Choice(ctx.hand[d.index], mode, risk.chance, risk.loss,
                  None if mode == "听牌保底" else gain, incoming, lock, value, net)


def call_cost(reserve, remains, pressure, loss, lead, chance, value, depth, before):
    row = _call("call_cost", (reserve, remains, pressure, loss, lead, chance, value,
                              depth, before), 3)
    if row and row[2] in (0., 1.):
        return row[0], row[1], bool(row[2])
    return None


def call_best(before, choices):
    data = [before.value, len(choices)]
    for _, line, _, d in choices:
        data.extend((d.score, line.live, d.index))
    row = _call("call_best", data, 2)
    if row and row[0] in range(len(choices)) and row[1] in (0., 1.):
        return choices[int(row[0])], bool(row[1])
    return None


def call_ready(value, kinds, ron, physical, throws):
    row = _call("call_ready", (value, kinds, ron, physical, throws), 1)
    return row[0] if row else None


def call_entry(f, payers, speed, turns, calling, honor, closed, followup):
    e = f.entry
    row = _call("call_entry", (f.gain5, f.ron5, payers, speed, e.bonus, turns, f.ready3,
                               calling, honor, e.yaku, e.total, closed, e.wide, followup), 1)
    return row[0] if row else None


def soul_entry(f, turns, throws, closed, speed, bonus, copies, stock, calls):
    row = _call("soul_entry", (f.gain5, f.ron5, turns, throws, closed, f.ready3, f.entry.bonus,
                               speed, bonus, copies, stock, len(calls), *calls), 1)
    return row[0] if row else None


def offers(hand, ids, tile, left, opts, can_kan):
    if len(hand) > 13 or -1 in ids:
        return None
    red = _mask(i for i, name in enumerate(hand) if name.startswith("0"))
    row = _call("offers", (tile, left, "chi" in opts, "pon" in opts, "kan" in opts,
                           can_kan, red, len(ids), *ids), 6)
    if not row or row[0] not in (0., 1.) or any(int(x) != x for x in row):
        return None
    valid, pon, a, b, extra, kan = map(int, row)
    if not (0 <= pon < 1 << len(ids) and 0 <= kan < 1 << len(ids)):
        return None
    if a < 0 and (a, b, extra) != (-1, -1, -1):
        return None
    options = []
    if pon:
        picks = _bits(pon)
        if ("pon" not in opts or len(picks) != 2 or
                any(i >= len(ids) or ids[i] != tile for i in picks)):
            return None
        options.append(("pon", picks, (tile,)))
    if a >= 0:
        if ("chi" not in opts or not left or a >= len(ids) or not 0 <= b < len(ids)
                or not 0 <= tile < 27 or extra < -1 or extra >= 27):
            return None
        seq = sorted((ids[a], ids[b], tile))
        if seq[0] // 9 != seq[2] // 9 or seq != [seq[0], seq[0]+1, seq[0]+2]:
            return None
        options.append(("chi", (a, b), (tile,) if extra == -1 else (tile, extra)))
    if kan:
        picks = _bits(kan)
        if (not can_kan or "kan" not in opts or len(picks) != 3 or
                any(i >= len(ids) or ids[i] != tile for i in picks)):
            return None
        options.append(("kan", picks, ()))
    return bool(valid), options


def open_kan(counts, base, exposed, left, past, honors, before):
    row = _call("open_kan", (*counts, *base, *tiles._parse(exposed)[1], *left,
                             _mask(past), _mask(honors), before), 1)
    return int(row[0]) if row and row[0] in range(137) else None


def positions(hand, ids, counts, allowed):
    legal = tuple(i for i in allowed if 0 <= i < len(ids))
    if not legal:
        return {}, {}
    if len(legal) > 254 or any(type(i) is not int for i in legal):
        return None
    red = _mask(i for i, name in enumerate(hand) if name.startswith("0"))
    keys = tuple(dict.fromkeys(ids[i] for i in legal))
    row = _call("positions", (*counts, red, *ids, len(legal), *legal), len(keys)*2)
    if not row:
        return None
    positions, scores = {}, {}
    for tile, index, depth in zip(keys, row[::2], row[1::2]):
        if index not in legal or ids[int(index)] != tile or depth not in range(9):
            return None
        positions[tile] = int(index)
        scores[tile] = int(depth)
    return positions, scores


def deeper(counts, hand, ids, low, options, futures):
    from dataclasses import replace

    data = [*counts, low, len(options)]
    for d, future in zip(options, futures):
        data.extend((ids[d.index], d.index, hand[d.index].startswith("0"),
                     d.score, d.copies, d.furiten, future))
    row = _call("deeper", data, 2)
    if row and row[0] in range(len(options)):
        chosen = int(row[0])
        return replace(options[chosen], score=row[1], future=futures[chosen])
    return None


def retreats(ctx, rows, scored):
    import strategy as ai

    allowed = scored is not False and not ctx.locked and ctx.stressed
    data = [*ctx.counts, *ctx.stock, ctx.depth, allowed, len(rows)]
    for _, choice in rows:
        data.extend((choice.net, choice.loss))
    data.append(len(ctx.positions))
    for cut in ctx.positions:
        data.extend((cut, ctx.scores[cut], ctx.cuts[cut].loss))
    values = _call("retreats", data)
    if not values or values[0] not in range(len(rows)) or (len(values)-1) % 3:
        return None
    if not allowed and len(values) != 1:
        return None
    out = []
    for j in range(1, len(values), 3):
        cut, mask, copies = values[j:j+3]
        if (cut not in ctx.positions or ctx.scores[cut] <= ctx.depth
                or not 0 <= mask < 1 << 34 or mask != int(mask)):
            return None
        outs = _bits(mask)
        if sum(ctx.stock[i] for i in outs) != copies:
            return None
        out.append(ai.Decision(ctx.positions[cut], ctx.scores[cut], outs, int(copies),
                               False, 0., fold=True))
    return rows[int(values[0])][1], out


_MODES = ("听牌保底", "改良退听", "弃和", "迂回防守", "进攻", "攻守兼顾")


def choose(ctx, rows, scored):
    data = [scored is not False, ctx.depth == 0, ctx.stressed, ctx.pressure, ctx.threat, len(rows)]
    for d, c in rows:
        data.extend((d.shanten, d.fold, d.copies, c.net, c.loss, c.gain or 0.))
    order = _call("choose", data, 1+len(rows))
    if (not order or order[0] not in range(len(_MODES))
            or sorted(order[1:]) != list(range(len(rows)))):
        return None
    return [rows[int(i)] for i in order[1:]], _MODES[int(order[0])]
