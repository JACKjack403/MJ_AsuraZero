"""日麻离线手牌判断。所有返回值均按原手牌从零编号。"""

from functools import lru_cache
from itertools import groupby

import rust_tiles

_IDS = {
    f"{rank}{suit}": 9 * suit_id + rank - 1
    for (suit_id, suit) in enumerate("mpsz")
    for rank in range(1, 8 if suit == "z" else 10)
}
_IDS.update({f"0{suit}": _IDS[f"5{suit}"] for suit in "mps"})
_ORPHANS = (0, 8, 9, 17, 18, 26, *range(27, 34))
_HAND_SIZES = (14, 11, 8, 5, 2)


# ids 与屏幕位置一一对应，counts 按 34 种牌归并。
# 赤五和普通五算同类，计算打点时仍要取原牌名。
def _parse(hand):
    ids = [_IDS.get(label, -1) for label in hand]
    counts = [0] * 34
    for tile in ids:
        if tile >= 0:
            counts[tile] += 1
    return (ids, tuple(counts))


def _remove(counts, *tiles):
    rest = list(counts)
    for tile in tiles:
        rest[tile] -= 1
    return tuple(rest)


@lru_cache(maxsize=32768)
def _normal(counts, needed, blocks=0, pair=False):
    """普通形向听数。needed 为还缺的面子数，blocks 为已取的搭子数。"""
    i = next((k for (k, n) in enumerate(counts) if n), None)
    if i is None:
        return 2 * needed - min(needed, blocks) - int(pair)
    best = _normal(_remove(counts, i), needed, blocks, pair)
    if counts[i] >= 2:
        rest = _remove(counts, i, i)
        if not pair:
            best = min(best, _normal(rest, needed, blocks, True))
        if blocks < needed:
            best = min(best, _normal(rest, needed, blocks + 1, pair))
        if needed and counts[i] >= 3:
            best = min(best, _normal(_remove(rest, i), needed - 1, blocks, pair))
    if i < 27 and needed:
        if i % 9 <= 6 and counts[i + 1] and counts[i + 2]:
            rest = _remove(counts, i, i + 1, i + 2)
            best = min(best, _normal(rest, needed - 1, blocks, pair))
        if blocks < needed:
            for step in (1, 2):
                if i % 9 + step < 9 and counts[i + step]:
                    rest = _remove(counts, i, i + step)
                    best = min(best, _normal(rest, needed, blocks + 1, pair))
    return best


# needed 表示暗手还需组成的面子数。已经副露时，不能再把七对子当作可达路线。
@lru_cache(maxsize=8192)
def _shanten(counts, needed):
    value = _normal(counts, needed)
    if needed == 4:
        pairs = sum(n >= 2 for n in counts)
        distinct = sum(n > 0 for n in counts)
        seven = 6 - pairs + max(0, 7 - distinct)
        orphans = 13 - sum(counts[i] > 0 for i in _ORPHANS)
        orphans -= int(any(counts[i] >= 2 for i in _ORPHANS))
        value = min(value, seven, orphans)
    if value == 0 and 4 in counts:
        for i, n in enumerate(counts):
            if n < 4:
                draw = list(counts)
                draw[i] += 1
                if _complete(tuple(draw), needed):
                    return 0
        return 1
    return value


def _scores(counts, size, tiles):
    needed = (size - 2) // 3
    return {t: _shanten(_remove(counts, t), needed) for t in set(tiles)}


def riichi_discards(hand: list[str]) -> list[int]:
    """返回打出后听牌的所有下标。假设门清，未检查点数、牌山等场况。"""
    (ids, counts) = _parse(hand)
    if len(hand) not in _HAND_SIZES or -1 in ids or max(counts) > 4:
        return []
    scores = _scores(counts, len(hand), ids)
    return [i for (i, tile) in enumerate(ids) if scores[tile] == 0]


def _priority(counts, tile):
    """向听数相同时优先单张字牌、孤立幺九，再看连接能力并保留字牌对子。"""
    if tile >= 27:
        if counts[tile] == 1:
            return (0, 0)
        return (3, 0)
    rank = tile % 9
    links = 2 * (counts[tile] - 1)
    for step in (-2, -1, 1, 2):
        if 0 <= rank + step < 9:
            links += counts[tile + step] * (3 - abs(step))
    return (1 if links == 0 else 2, 5 * links + min(rank, 8 - rank))


@lru_cache(maxsize=8192)
def _suit_melds(suit):
    """单一花色最多能同时保留的顺子、刻子数。同一张牌不能重复使用。"""
    i = next((i for (i, n) in enumerate(suit) if n), None)
    if i is None:
        return 0
    best = _suit_melds(_remove(suit, i))
    if suit[i] >= 3:
        best = max(best, 1 + _suit_melds(_remove(suit, i, i, i)))
    if i <= 6 and suit[i + 1] and suit[i + 2]:
        best = max(best, 1 + _suit_melds(_remove(suit, i, i + 1, i + 2)))
    return best


def _melds(counts):
    if rust_tiles.backend is not None:
        result = rust_tiles.backend.melds(counts)
        if result is not None:
            return result
    return sum(_suit_melds(counts[i : i + 9]) for i in (0, 9, 18)) + sum(
        n >= 3 for n in counts[27:]
    )


def _complete(counts, needed):
    """只在补入一张后检查和牌形。先取雀头，再核对面子能否用完余牌。"""
    if rust_tiles.backend is not None:
        result = rust_tiles.backend.complete(counts, needed)
        if result is not None:
            return result
    if needed == 4 and (counts.count(2) == 7 or (
            all(counts[i] for i in _ORPHANS) and any(counts[i] >= 2 for i in _ORPHANS))):
        return True
    return any(n >= 2 and _melds(_remove(counts, i, i)) == needed for (i, n) in enumerate(counts))


def closed_win(hand):
    """完整门清手牌的和牌形。役种和开关由调用方核实。"""
    if len(hand) != 14:
        return False
    ids, counts = _parse(hand)
    return -1 not in ids and max(counts) <= 4 and _complete(counts, 4)


def _furiten(remaining, needed, river):
    for i in river:
        if remaining[i] < 4:
            draw = list(remaining)
            draw[i] += 1
            if _complete(tuple(draw), needed):
                return True
    return False


def _guard(counts, tile):
    if tile < 0:
        return 1
    if counts[tile] == 3:
        return 3
    if tile >= 27:
        if counts[tile] == 1:
            return 0
        if counts[tile] == 2 and counts.count(2) == 1:
            return 2
    return 1


def safe_indices(hand, allowed=None):
    """无须计算向听数，读牌不全或回退时仍保护已知刻子和唯一字牌雀头。"""
    (ids, counts) = _parse(hand)
    choices = range(len(hand)) if allowed is None else allowed
    levels = {i: _guard(counts, ids[i]) for i in choices}
    best = min(levels.values(), default=None)
    return tuple(i for (i, level) in levels.items() if level == best)


def possible_draws(base):
    """枚举能加入当前手牌的牌面，赤五另列，但共享四枚上限。"""
    (ids, counts) = _parse(base)
    if len(base) + 1 not in _HAND_SIZES or -1 in ids or max(counts) > 4:
        return ()
    return tuple(label for (label, tile) in _IDS.items() if counts[tile] < 4)


# 返回分组后的手牌下标。排序时比较牌种，落到可点击位置时还要区分同名牌及亮牌范围。
def discard_order(hand, discarded=()):
    """按优先级分组。立直时可在同一份排序里只取仍然亮起的牌。"""
    if len(hand) not in _HAND_SIZES:
        return ()
    (ids, counts) = _parse(hand)
    unknown = ids.count(-1)
    if unknown > 2 or max(counts) > 4:
        return ()
    known = {t for t in ids if t >= 0}
    if not known:
        return ()
    river = {_IDS[name] for name in discarded if name in _IDS}
    groups = rust_tiles.order(hand, ids, river)
    if groups is not None:
        return groups
    scores = {} if unknown else _scores(counts, len(hand), known)
    needed = (len(hand) - 2) // 3
    drawn = ids[-1]
    before = _remove(counts, drawn) if drawn >= 0 else counts
    ranks = {}
    for tile in known:
        remaining = _remove(counts, tile)
        original = before if tile == drawn else _remove(before, tile)
        furiten = scores.get(tile) == 0 and _furiten(remaining, needed, river | {tile})
        priority = _priority(counts, tile)
        if tile >= 27 and counts[tile] == 2 and (counts.count(2) > 1):
            priority = (1, 1)
        guard = _guard(counts, tile)
        ranks[tile] = (
            guard == 3,
            scores.get(tile, 0),
            furiten,
            guard,
            -_melds(remaining),
            -_melds(original),
            priority,
        )
    keys = sorted((ranks[t], hand[i][0] == "0", i) for (i, t) in enumerate(ids) if t >= 0)
    return tuple(
        tuple(i for (_, _, i) in group) for (_, group) in groupby(keys, key=lambda key: key[:2])
    )


def best_indices(hand, groups, allowed=None):
    if allowed is not None and "?" not in hand:
        valid = allowed
    else:
        valid = safe_indices(hand, allowed)
    for group in groups:
        selected = tuple(i for i in group if i in valid)
        if selected:
            return selected
    return ()


def shape_discards(hand, discarded=()):
    return best_indices(hand, discard_order(hand, discarded))


def choose_discard(hand: list[str], allowed: list[int] | None = None) -> int | None:
    """选一张可打的牌。识别不足时先打可见孤字，找不到才取候选倒数第二张。"""
    choices = [i for i in range(len(hand)) if allowed is None or i in allowed]
    if not choices:
        return None
    (ids, counts) = _parse(hand)
    known = [i for i in choices if ids[i] >= 0]
    unknown = ids.count(-1)
    if unknown:
        for i in known:
            if ids[i] >= 27 and counts[ids[i]] == 1:
                return i
    if not known or 2 * unknown >= len(hand):
        for i in reversed(choices[:-1]):
            if ids[i] < 27 and (not hand[i].startswith("0")):
                return i
        return choices[-1]
    scores = {}
    if not unknown and len(hand) in _HAND_SIZES and (max(counts) <= 4):
        scores = _scores(counts, len(hand), (ids[i] for i in known))

    def key(i):
        tile = ids[i]
        return (scores.get(tile, 0), _priority(counts, tile), hand[i][0] == "0")

    return min(known, key=key)
