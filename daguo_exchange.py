"""大果换三张。对各候选使用相同的未知换入样本，完整算完一层才采纳。"""

from itertools import combinations
from random import Random
from time import perf_counter

import rust_policy
import strategy as ai
import tiles
from daguo_shape import Development
from soul_score import Table
from table_state import Position


def _width(full, stock, depth, dealer_hand, limit):
    # 庄家换完有 14 张，进张取打出一张、维持最低向听后的最佳值。
    if depth < 0:
        return 0
    choices = (tiles._remove(full, i) for i, n in enumerate(full) if n) if dealer_hand else (full,)
    best = 0
    for base in choices:
        if perf_counter() >= limit:
            raise TimeoutError
        if dealer_hand and ai.distance(base, 4) != depth:
            continue
        best = max(best, sum(stock[i] for i in ai._outs(base, 4, depth, stock)))
    # 高向听进张天然更多，只按同等距离下的相对宽度给予有限奖励。
    return min(1., best / (8, 24, 48, 72, 96)[min(depth, 4)])


def exchange(table, recommended, deadline):
    hand = table.hand
    if len(hand) not in (13, 14) or not ai.valid(hand):
        return ()
    official = ()
    if (len(recommended) == 3 and all(type(i) is int and 0 <= i < len(hand) for i in recommended)
            and len(set(recommended)) == 3):
        official = tuple(sorted(recommended))
    start = perf_counter()
    limit = min(start + .072, deadline - .008)
    if start >= limit:
        return official
    ids, counts = tiles._parse(hand)
    p = table.position or Position()
    score_table = Table.read(p, ())
    stock = ai._stock(counts, (), (), p)
    reds = {i for i, name in enumerate(hand) if name.startswith("0")}
    max_red = len(reds.intersection(official))

    # 相同牌面只算一次。同等组合沿用原推荐位置，不额外换出赤五。
    options = {}
    native = (rust_policy.exchange(2, hand, ids, official, score_table.dora, p.honors)
              if rust_policy.enabled() else None)
    if native is not None:
        for picks, red, depth, value in native:
            base = tiles._remove(counts, *(ids[i] for i in picks))
            options[base, red] = (value - depth, picks, depth, value)
    else:
        for picks in combinations(range(len(hand)), 3):
            if perf_counter() >= limit:
                return official
            red = len(reds.intersection(picks))
            if red > max_red:
                continue
            sent = tuple(ids[i] for i in picks)
            base = tiles._remove(counts, *sent)
            key = base, red
            if key in options and picks != official:
                continue
            # 换入前仅剩十或十一张，不因暂缺三张单牌而提前淘汰五对等路线。
            pairs = sum(n >= 2 for n in base)
            depth = min(ai.distance(base, 4), 6 - pairs + max(0, base.count(0) - 30))
            value = .013 * ai._shape(base) + .11 * sum(base[i] >= 2 for i in p.honors)
            value += .045 * pairs + .21 * (sum(base[i] for i in score_table.dora) - red)
            value -= .15 * (3 - len(set(sent)))
            options[key] = (value - depth, picks, depth, value)
    if not options:
        return official

    # 初筛保留牌形，再按复合搭子、手役潜力和宝牌连接评估。分值以一向听为单位。
    scored = {}
    ranked = sorted(options.items(), key=lambda item: item[1][0], reverse=True)
    for rank, ((base, red), (_, picks, depth, value)) in enumerate(ranked):
        if rank >= 20 and picks != official:
            continue
        if perf_counter() >= limit:
            return official
        prospect = Development(hand, score_table, stock, depth, p).value(base, red)
        merit = value + .055 * prospect + .08 * (picks == official)
        scored[picks] = (merit - depth, base, merit)
    # 先把换出三张的组合缩到少量候选，再用相同的摸回样本比较，避免对每种组合展开完整搜索。
    finalists = sorted(scored, key=lambda picks: scored[picks][0], reverse=True)[:6]
    if official and official not in finalists:
        finalists.append(official)
    fallback = official or finalists[0]

    # 送出的牌已在原手牌中扣除。打乱未知实物牌后每三张一组，避免重复抽同一枚。
    deck = [i for i, n in enumerate(stock) for _ in range(n)]
    Random(3517).shuffle(deck)
    samples = [deck[i:i+3] for i in range(0, len(deck)-2, 3)]
    if not samples:
        return fallback
    expected = {}
    for picks in finalists:
        _, base, merit = scored[picks]
        if native is not None and perf_counter() >= limit:
            return fallback
        total = rust_policy.sample(base, stock, samples) if native is not None else None
        if total is None:
            total = 0
            for a, b, c in samples:
                if perf_counter() >= limit:
                    return fallback
                full = ai._add(ai._add(ai._add(base, a), b), c)
                total += ai.distance(full, 4)
        elif perf_counter() >= limit:
            return fallback
        expected[picks] = merit - total / len(samples)

    # 进张只用共同子样本。未算齐时不让已遍历的方案独享加分。
    widths = {}
    subset = samples[:4 if len(hand) == 14 else 12]
    try:
        for picks in finalists:
            _, base, _ = scored[picks]
            if native is not None and perf_counter() >= limit:
                raise TimeoutError
            width = (rust_policy.sample(base, stock, subset, width=True)
                     if native is not None else None)
            if width is None:
                width = 0
                for a, b, c in subset:
                    full = ai._add(ai._add(ai._add(base, a), b), c)
                    left = tiles._remove(stock, a, b, c)
                    width += _width(full, left, ai.distance(full, 4), len(hand) == 14, limit)
            elif perf_counter() >= limit:
                raise TimeoutError
            widths[picks] = expected[picks] + .32 * width / len(subset)
    except TimeoutError:
        return fallback if perf_counter() >= deadline - .008 else max(expected, key=expected.get)
    return max(widths, key=widths.get)
