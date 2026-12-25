"""大果专用杠判断。仅比较上游已核验的唯一杠与跳过，不生成新的操作。"""

from collections import Counter
from time import perf_counter

import strategy as ai
import tiles
from daguo_wait import WaitModel, _base_points
from soul import Search, State
from soul_score import Table, previous, red_tiles
from table_state import Position


def _with_kan(melds, call):
    if call.kind != "kakan":
        return (*melds, (call.kind, call.meld))
    # 加杠替换原碰，不能当成另一组，也不能丢掉碰中已有的赤五。
    for j, (kind, group) in enumerate(melds):
        if kind == "pon" and tiles._IDS[group[0]] == tiles._IDS[call.meld[0]]:
            return (*melds[:j], (call.kind, group + call.meld), *melds[j+1:])
    return ()


def _bonus_waits(details, base, melds, stock):
    """用未见指示牌的分布估算新增杠宝。无役的一侧仍然不能荣和。"""
    exposed = tiles._parse(x for _, group in melds for x in group)[1]
    total = max(1, sum(stock))
    counts = tuple(a + b for a, b in zip(base, exposed))
    for name, n, draw, ron, tsumo, rh, rf, th, tf, *yaku in details:
        win = tiles._IDS[name]

        def estimate(points, han, fu):
            if not points or not han or not fu or han >= 13:
                return points
            basic = _base_points(han, fu)
            extra = sum(stock[previous(i)] * (_base_points(han + k + (i == win), fu) - basic)
                        for i, k in enumerate(counts) if k or i == win)
            return points * (1 + extra / total / basic)

        yield (name, n, draw, estimate(ron, rh, rf), estimate(tsumo, th, tf),
               rh, rf, th, tf, *yaku)


def _replacement(wait, stock):
    # 岭上即和发生在宣言立直之前，只对这一次自摸估计额外一番。
    direct = 0.
    for _, _, copies, _, points, _, _, han, fu, *_ in wait.details:
        if points and han and fu:
            direct += copies * (900 + points * _base_points(han+1, fu) / _base_points(han, fu))
    total = max(1, sum(stock))
    return direct / total, 1 - wait.drawable / total


def consider(table, call, wall, deadline):
    """杠只占用少量原决策预算，超时即跳过，仍给同帧的立直选择留时间。"""
    stop = min(deadline - .006, perf_counter() + .032)
    melds = _with_kan(table.melds, call)
    if (wall <= 5 or not melds or len(melds) + (len(call.rest)-1)//3 != 4
            or Counter(x for _, g in table.melds for x in g) != Counter(table.shown)):
        return False, (("reason", "杠前牌组或余牌不足"),)
    try:
        return _compare(table, call, wall, stop, melds)
    except TimeoutError:
        return False, (("reason", "杠收益比较未完成"),)


def _compare(t, call, wall, stop, melds):
    p = t.position or Position()
    payers = p.opponents if p.opponents is not None else len(p.active) or 2
    own = call.kind != "kan"
    left = ai._stock(tiles._parse(t.hand)[1], t.river, t.shown, p)
    sent = tiles._parse(t.sent)[1]
    seen = tiles._parse(x for r in p.rivals for row in (r.river, *r.groups) for x in row)[1]
    stock = tuple(max(0, n - max(0, s-v)) for n, s, v in zip(left, sent, seen))
    past = frozenset(tiles._IDS[x] for x in (*t.river, *p.own, *p.own_called) if x in tiles._IDS)
    pace = max([len(p.own), len(t.river)] + [len(r.river) + len(r.called) for r in p.active])
    enough = not p.scores or p.scores[-1] >= 1000

    def evaluate(hand, groups, river, kan):
        need = (len(hand)-1)//3
        base = tiles._parse(hand)[1]
        depth = ai.distance(base, need)
        turns = min(5, (wall - int(kan)) // (payers + 1))
        if depth:
            # 未听时只比较同向听下的实际进张，补摸一次也能提前进听。
            live = sum(stock[i] for i in ai._outs(base, need, depth, stock))
            return depth, live * (turns + int(kan))
        score_table = Table.read(p, groups)
        search = Search(score_table, need, stop, enough)
        state = State(base, left, stock, river, red_tiles(hand), 0)
        silent = search.wait(state, False)

        def price(wait, declare, span):
            model = WaitModel(score_table, need, payers, pace, span)
            rows = wait.details
            if kan:
                rows = tuple(_bonus_waits(rows, base, groups, stock))
            return model.evaluate(base, left, stock, river, rows, declare).net

        value = price(silent, False, turns)
        # 跳过大明杠后要等下一次自摸才能立直。暗杠后可在补摸再切时立直。
        available = turns - int(not kan and (not own or t.riichi_offer is False))
        if enough and score_table.closed and available > 0:
            declared = search.wait(state, True)
            if declared.ron:
                value = max(value, price(declared, True, available))
        if kan:
            direct, miss = _replacement(silent, stock)
            value = direct + miss * value
        return 0, value

    after, gain = evaluate(call.rest, melds, past, True)
    candidates = {}
    if own:
        for j in t.allowed(range(len(t.hand))):
            candidates.setdefault(t.hand[j], j)
    else:
        candidates[None] = None
    best = None
    for name, j in candidates.items():
        if perf_counter() >= stop:
            raise TimeoutError
        hand = t.hand if j is None else t.hand[:j] + t.hand[j+1:]
        river = past if j is None else past | {tiles._IDS[name]}
        depth, value = evaluate(hand, t.melds, river, False)
        best = max(best or (-depth, value), (-depth, value))
    if best is None or perf_counter() >= stop:
        raise TimeoutError
    return (-after, gain) > best, (("kind", call.kind), ("pass", (-best[0], round(best[1]))),
                                  ("kan", (after, round(gain))))
