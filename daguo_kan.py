"""大果专用杠判断。仅比较上游已核验的唯一杠与跳过，不生成新的操作。"""

from collections import Counter
from time import perf_counter

import rust_policy
import strategy as ai
import tiles
from daguo_table import Flow
from daguo_wait import WaitModel, _base_points
from soul import Search, State
from soul_score import Table, previous, red_tiles
from table_state import Position


# 返回的是假设开杠后的牌组，供收益比较。找不到原碰就放弃该假设，不能提交到实际牌局。
def _with_kan(melds, call):
    if call.kind != "kakan":
        return (*melds, (call.kind, call.meld))
    # 加杠替换原碰，不能当成另一组，也不能丢掉碰中已有的赤五。
    for j, (kind, group) in enumerate(melds):
        if kind == "pon" and tiles._IDS[group[0]] == tiles._IDS[call.meld[0]]:
            return (*melds[:j], (call.kind, group + call.meld), *melds[j+1:])
    return ()


def _bonus_waits(details, base, melds, stock, *, replacement=False):
    """用未见指示牌的分布估算新增杠宝。无役的一侧仍然不能荣和。"""
    exposed = tiles._parse(x for _, group in melds for x in group)[1]
    if rust_policy.enabled():
        rows = rust_policy.kan_bonus(details, base, exposed, stock, replacement)
        if rows is not None:
            yield from rows
            return
    total = max(1, sum(stock))
    counts = tuple(a + b for a, b in zip(base, exposed))
    for name, n, draw, ron, tsumo, rh, rf, th, tf, *yaku in details:
        win = tiles._IDS[name]

        def estimate(points, han, fu, extra_han=0):
            if not points or not han or not fu or han >= 13:
                return points
            basic = _base_points(han, fu)
            raised = _base_points(han + extra_han, fu)
            extra = sum(stock[previous(i)] * (_base_points(han + extra_han + k + (i == win), fu) - raised)
                        for i, k in enumerate(counts) if k or i == win)
            return points * (raised + extra / total) / basic

        yield (name, n, draw, estimate(ron, rh, rf), estimate(tsumo, th, tf, int(replacement)),
               rh, rf, th, tf, *yaku)


def _replacement(wait, base, groups, stock):
    # 补摸即和在宣言立直之前。岭上和杠宝一起计入，避免分开相乘越过满贯等上限。
    rows = _bonus_waits(wait.details, base, groups, stock, replacement=True)
    direct = sum(n * (900 + points) for _, _, n, _, points, *_ in rows if points)
    total = max(1, sum(stock))
    return direct / total, 1 - wait.drawable / total


# 杠是可放弃的动作。到达内部截止时刻后保留不杠选项，不占用后续按钮复核时间。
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
    own = call.kind != "kan"
    source = None if own else p.last[0]
    skip = Flow(p, wall, after=source or "self", source=source)
    take = Flow(p, wall - 1, source=source)
    left = ai._stock(tiles._parse(t.hand)[1], t.river, t.shown, p)
    sent = tiles._parse(t.sent)[1]
    seen = tiles._parse(x for r in p.rivals for row in (r.river, *r.groups) for x in row)[1]
    stock = tuple(max(0, n - max(0, s-v)) for n, s, v in zip(left, sent, seen))
    past = frozenset(tiles._IDS[x] for x in (*t.river, *p.own, *p.own_called) if x in tiles._IDS)
    enough = not p.scores or p.scores[-1] >= 1000

    def evaluate(hand, groups, river, kan):
        need = (len(hand)-1)//3
        base = tiles._parse(hand)[1]
        depth = ai.distance(base, need)
        flow = take if kan else skip
        if depth:
            # 未听时只比较同向听下的实际进张，补摸一次也能提前进听。
            live = sum(stock[i] for i in ai._outs(base, need, depth, stock))
            return depth, live * (min(5, flow.draws) + int(kan))
        score_table = Table.read(p, groups)
        search = Search(score_table, need, stop, enough)
        state = State(base, left, stock, river, red_tiles(hand), 0)
        silent = search.wait(state, False)

        def rows(wait):
            if kan:
                return tuple(_bonus_waits(wait.details, base, groups, stock))
            return wait.details

        # 跳过大明杠后要等下一次自摸才能立直。暗杠后可在补摸再切时立直。
        delayed = not kan and (not own or t.riichi_offer is False)
        riichi = ()
        if enough and score_table.closed and (not delayed or flow.turns):
            declared = search.wait(state, True)
            if declared.ron:
                riichi = rows(declared)
        model = WaitModel(score_table, need, flow)
        value = model.ready_value(state, rows(silent), riichi, delayed=delayed)
        if kan:
            direct, miss = _replacement(silent, base, groups, stock)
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
