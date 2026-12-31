"""按花色缓存牌形，供新策略在多步搜索中复用。只保留不被其他拆法覆盖的组合。"""

from functools import lru_cache

import rust_tiles
from tiles import _ORPHANS, _complete, _remove

# 三元组依次是面子数、搭子数（含对子）、是否有可作雀头的对子。
_EMPTY = ((0, 0, False),)


def _best(states):
    # 面子更多、总组数不少且雀头条件不差时，较弱拆法不可能改善向听。
    return tuple(
        sorted(
            (m, b, p)
            for m, b, p in states
            if not any(
                x >= m and x + y >= m + b and z >= p and (x, y, z) != (m, b, p)
                for x, y, z in states
            )
        )
    )


@lru_cache(maxsize=8192)
def _suit(c):
    i = next((k for k, n in enumerate(c) if n), None)
    if i is None:
        return _EMPTY
    states = set(_suit(_remove(c, i)))

    def take(group, meld=False, pair=False):
        for m, b, p in _suit(_remove(c, *group)):
            states.add((m + meld, b + (not meld), p or pair))

    if c[i] >= 2:
        take((i, i), pair=True)
    if c[i] >= 3:
        take((i, i, i), meld=True)
    if len(c) == 9:
        for j in (i + 1, i + 2):
            if j < 9 and c[j]:
                take((i, j))
        if i <= 6 and c[i + 1] and c[i + 2]:
            take((i, i + 1, i + 2), meld=True)
    return _best(states)


@lru_cache(maxsize=4096)
def _combine(a, b):
    return _best({(m + x, t + y, p or q) for m, t, p in a for x, y, q in b})


# 各花色共用拆解缓存。合并后再扣雀头、限制可用搭子数量，避免每门花色各算一个雀头。
@lru_cache(maxsize=8192)
def shanten(c, needed):
    if rust_tiles.backend is not None:
        result = rust_tiles.backend.shanten(c, needed)
        if result is not None:
            return result
    suits = _combine(_suit(c[:9]), _suit(c[9:18]))
    other = _combine(_suit(c[18:27]), _suit(c[27:]))
    value = min(2 * (needed - m) - min(needed - m, b - p) - p for m, b, p in _combine(suits, other))
    if needed == 4:
        seven = 6 - sum(n >= 2 for n in c) + max(0, c.count(0) - 27)
        orphans = 13 - sum(c[i] > 0 for i in _ORPHANS) - any(c[i] >= 2 for i in _ORPHANS)
        value = min(value, seven, orphans)
    if value == 0 and 4 in c:
        # 四枚已在手中时，排除等第五枚的假听。摸牌状态先试切一张。
        if sum(c) == 3 * needed + 2:
            return min(shanten(_remove(c, i), needed) for i, n in enumerate(c) if n)
        for i, n in enumerate(c):
            if n < 4 and _complete(c[:i] + (n + 1,) + c[i + 1 :], needed):
                return 0
        return 1
    return value
