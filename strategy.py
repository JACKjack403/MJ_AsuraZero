"""两档本地牌效判断。只使用可确认的手牌、自家舍牌及碰杠，不假设能看到牌山。"""

from dataclasses import dataclass, replace
from itertools import combinations
from time import perf_counter

import tiles
from efficiency import shanten as distance

ORIGINAL, STANDARD, EXPERT = LEVELS = ("浑天", "混天", "魂天")
# 只在东风战中使用。未知自风不计入确定有役的牌。
VALUE_HONORS = (27, 31, 32, 33)
NAMES = tuple(k for k in tiles._IDS if not k.startswith("0"))
SEARCH_SECONDS = 0.085


def valid(hand):
    ids, counts = tiles._parse(hand)
    return bool(ids) and -1 not in ids and max(counts) <= 4


def _add(counts, i):
    return counts[:i] + (counts[i] + 1,) + counts[i + 1 :]


def _available(counts, river, shown):
    left = [4 - n for n in counts]
    for label in (*river, *shown):
        if label in tiles._IDS:
            i = tiles._IDS[label]
            left[i] = max(0, left[i] - 1)
    return tuple(left)


def _outs(base, needed, shanten, left):
    # 振听检查也要看已经打光的和牌张。
    if shanten == 0:
        return tuple(
            i for i, n in enumerate(base) if n < 4 and tiles._complete(_add(base, i), needed)
        )
    return tuple(i for i, n in enumerate(left) if n and distance(_add(base, i), needed) < shanten)


def _shape(counts):
    """同向听、接近的进张数下，偏好两面、役牌对子和手牌完整度。"""
    links = 0
    for i, n in enumerate(counts[:27]):
        if not n:
            continue
        if i % 9 < 8 and counts[i + 1]:
            links += 1 if i % 9 in (0, 7) else 3
        if i % 9 < 7 and counts[i + 2]:
            links += 1
    return links + 3 * tiles._melds(counts) + 2 * sum(counts[i] >= 2 for i in VALUE_HONORS)


def _flexibility(tile):
    """孤立牌同效时，保留可向两侧延伸的中张和能直接做役的字牌。"""
    if tile >= 27:
        return 1 if tile in VALUE_HONORS else 0
    return 1 + min(3, tile % 9, 8 - tile % 9)


def _value(counts, needed):
    # 可从手牌确认的部分役。只作价值比较，不当成完整算番。
    value = sum(counts[i] >= 3 for i in VALUE_HONORS)
    if needed == 4:
        value += 2 * (counts.count(2) == 7)
        value += int(not any(counts[i] for i in tiles._ORPHANS))
        if sum(any(counts[i : i + 9]) for i in (0, 9, 18)) == 1:
            value += 3 if any(counts[27:]) else 6
    return value


@dataclass(frozen=True)
class Decision:
    index: int
    shanten: int
    outs: tuple[int, ...]
    copies: int
    furiten: bool
    score: float
    future: float = 0.0


def shura_wait(live, furiten, opponents):
    """相对听口分。按还在打的对手人数折算自摸，荣和保留全额。"""
    return live * (opponents / 3 + (0 if furiten else 1)) / 2


def _wait_score(live, furiten):
    # 截图无法确定退场者，等权比较三种局面。非实际和率或点数。
    return sum(shura_wait(live, furiten, n) for n in (1, 2, 3)) / 3


def _second(base, draws, needed, depth, left, drawable, river, deadline):
    """逐一模拟有效摸牌，比较随后最佳进张或听口，按可摸张数加权。"""
    total = 0
    for draw in draws:
        full = _add(base, draw)
        next_drawable = tiles._remove(drawable, draw)
        best = 0
        for cut, n in enumerate(full):
            if not n or cut == draw:
                continue
            if perf_counter() >= deadline:
                return None
            after = tiles._remove(full, cut)
            if distance(after, needed) != depth - 1:
                continue
            if depth == 2:
                waits = _outs(after, needed, 1, next_drawable)
                best = max(best, sum(next_drawable[w] for w in waits))
            else:
                waits = _outs(after, needed, 0, left)
                live = sum(left[w] - (w == draw) for w in waits)
                furiten = any(w in river or w == cut for w in waits)
                held = sum(left[w] - drawable[w] for w in waits)
                best = max(best, _wait_score(live, furiten) - _wait_score(held, True))
        total += drawable[draw] * best
    return total


def decide(hand, level, river=(), shown=(), allowed=None, *, sent=()):
    """按手牌位置返回首选，allowed 可限制立直亮牌。读不全时交给调用者复读。"""
    if level not in (STANDARD, EXPERT):
        raise ValueError("需要混天或魂天策略")
    if len(hand) not in tiles._HAND_SIZES or not valid(hand):
        return None
    deadline = perf_counter() + SEARCH_SECONDS
    ids, counts = tiles._parse(hand)
    positions = {}
    for i in range(len(ids)) if allowed is None else allowed:
        if 0 <= i < len(ids):
            t = ids[i]
            if t not in positions or hand[positions[t]].startswith("0"):
                positions[t] = i
    if not positions:
        return None
    needed = (len(ids) - 2) // 3
    left = _available(counts, river, shown)
    past = {tiles._IDS[x] for x in river if x in tiles._IDS}
    scores = {i: distance(tiles._remove(counts, i), needed) for i in positions}
    low = min(scores.values())
    # 送出的三张不会再从牌山摸入，但对手仍可能打出供荣和。
    drawable = _available(counts, river, (*shown, *sent)) if level == EXPERT else left
    options = []
    for tile, idx in positions.items():
        if scores[tile] != low:
            continue
        base = tiles._remove(counts, tile)
        remaining = drawable if low else left
        outs = _outs(base, needed, low, remaining)
        copies = sum(remaining[i] for i in outs)
        furiten = low == 0 and any(w == tile or w in past for w in outs)
        score = float(copies)
        if level == EXPERT:
            if low == 0:
                value = sum(left[w] * min(4, _value(_add(base, w), needed)) * 0.28 for w in outs)
                unavailable = sum(left[i] - drawable[i] for i in outs)
                score = _wait_score(copies + value, furiten) - _wait_score(unavailable, True)
            else:
                score += 0.16 * _shape(base)
                score += 1.2 * sum(base[h] >= 2 for h in VALUE_HONORS)
                if counts[tile] == 1 and low >= 2:
                    score -= 0.3 * _flexibility(tile)
            score -= 2.0 * hand[idx].startswith("0")
        options.append(Decision(idx, low, outs, copies, furiten, score))

    def key(d):
        i = ids[d.index]
        return (
            d.copies > 0,
            not d.furiten,
            d.score,
            not hand[d.index].startswith("0"),
            _shape(tiles._remove(counts, i)),
            -_flexibility(i) if counts[i] == 1 else 0,
            d.index == len(hand) - 1,
        )

    options.sort(key=key, reverse=True)
    top = options[0]
    if level != EXPERT or low not in (1, 2) or len(options) < 2 or not top.copies:
        return top
    # 只比较前几个接近的候选。超时放弃整层，避免偏向先算的牌。
    deeper = []
    close = [d for d in options[:3] if d.copies >= top.copies * 0.70]
    if len(close) < 2:
        return top
    for d in close:
        tile = ids[d.index]
        future = _second(
            tiles._remove(counts, tile),
            d.outs,
            needed,
            low,
            left,
            drawable,
            past | {tile},
            deadline,
        )
        if future is None:
            return top
        deeper.append(replace(d, score=d.score + future / (6 if low == 1 else 18), future=future))
    return max(deeper, key=key)


def exchange(hand):
    """比较所有换三张的组合，保护特殊手、成组牌和赤五，减少送同张。"""
    if len(hand) not in (13, 14) or not valid(hand):
        return ()
    ids, counts = tiles._parse(hand)

    def key(picks):
        sent = [ids[i] for i in picks]
        kept = tiles._remove(counts, *sent)
        penalty = 5 * (3 - len(set(sent))) + 8 * sum(hand[i].startswith("0") for i in picks)
        return (distance(kept, 4), penalty - _shape(kept), sum(t in VALUE_HONORS for t in sent))

    return min(combinations(range(len(hand)), 3), key=key)


def concealed_kan(hand, river=(), shown=()):
    """仅处理唯一暗杠。比较补牌前向听与进张，拒绝破坏已有听牌或特殊手。"""
    if len(hand) not in (14, 11, 8, 5) or not valid(hand):
        return None
    ids, c = tiles._parse(hand)
    if c.count(4) != 1:
        return None
    tile = c.index(4)
    needed = (len(hand) - 2) // 3
    base = tiles._remove(c, tile, tile, tile, tile)
    after = distance(base, needed - 1)
    scores = {i: distance(tiles._remove(c, i), needed) for i in set(ids)}
    low = min(scores.values())
    if after > low:
        return None
    left = _available(c, river, shown)
    new = _outs(base, needed - 1, after, left)
    live = sum(left[i] for i in new)
    if not live:
        return None
    for cut, s in scores.items():
        if s != low:
            continue
        old = _outs(tiles._remove(c, cut), needed, low, left)
        if low == 0 and set(new) != set(old):
            return None
        if after == low and live < sum(left[i] for i in old):
            return None
    return NAMES[tile]


def pon_options(hand, river=(), shown=()):
    """只碰确定有役且提速的牌。无法确认对方舍牌时，所有可能的碰都须满足条件。"""
    if len(hand) not in (13, 10, 7, 4) or not valid(hand):
        return {}
    ids, c = tiles._parse(hand)
    pairs = [i for i, n in enumerate(c) if n >= 2]
    if not pairs or any(i not in VALUE_HONORS or c[i] != 2 for i in pairs):
        return {}
    before = distance(c, (len(ids) - 1) // 3)
    options = {}
    for tile in pairs:
        rest = tuple(label for label in hand if tiles._IDS[label] != tile)
        meld = (NAMES[tile],) * 3
        d = decide(rest, STANDARD, river, (*shown, *meld))
        if not d or d.shanten >= before or d.shanten > 1 or d.furiten or not d.copies:
            return {}
        options[tuple(sorted(rest))] = meld
    return options
