"""魂天的短程对局模拟。固定种子，共用同一组暗手和摸牌顺序，不读取真实暗牌。"""

from dataclasses import dataclass
from random import Random
from time import perf_counter

import strategy as ai
import tiles
import rust_table
from table_state import OTHERS

SAMPLES = 6
ROUNDS = 2


@dataclass(frozen=True)
class World:
    hands: tuple
    wall: tuple
    active: tuple


@dataclass(frozen=True)
class Path:
    draws: tuple
    discards: tuple
    retired: tuple


# 从未知牌池构造一种可能的分配。模拟手牌只用于比较候选，绝不能写回观察到的牌河或副露。
def sample(position, left, stock, wall_size, rng):
    """left 含未现身的送牌，stock 不含它们。退场者的暗手同样占用库存。"""
    by_seat = {r.seat: r for r in position.rivals}
    if set(by_seat) != set(OTHERS) or position.opponents == 0:
        return None
    sizes = [13 - 3 * len(by_seat[seat].groups) for seat in OTHERS]
    pool = [i for i, n in enumerate(stock) for _ in range(n)]
    sent = [i for i, n in enumerate(left) for _ in range(n - stock[i])]
    if min(sizes) < 1 or sum(sizes) > len(pool) + len(sent):
        return None
    owners = [i for i, size in enumerate(sizes) if size >= len(sent)]
    if not owners:
        return None
    owner = rng.choice(owners)
    rng.shuffle(pool)
    hands = []
    for i, size in enumerate(sizes):
        known = sent if i == owner else []
        hands.append(tuple(known + [pool.pop() for _ in range(size - len(known))]))
    active = [i for i, seat in enumerate(OTHERS) if seat not in position.retired]
    if position.opponents is not None and len(active) > position.opponents:
        active = sorted(rng.sample(active, position.opponents))
    # 取有限前缀。其余未分配牌包含王牌和未知的退场和牌张。
    return World(tuple(hands), tuple(pool[:wall_size]), tuple(active))


def simulate(world, deadline):
    """按下家、对家、上家、自家的顺序推进。对手贪心降向听，模拟自摸后退出。"""
    hands = [tiles._parse(ai.NAMES[i] for i in hand)[1] for hand in world.hands]
    if ROUNDS == 2 and rust_table._sim is not None:
        if perf_counter() >= deadline:
            raise TimeoutError
        path = rust_table.simulate(hands, world)
        if path is not None:
            if perf_counter() >= deadline:
                raise TimeoutError
            return Path(*path)
    active = set(world.active)
    wall = iter(world.wall)
    draws, discards, retired = [], [], []
    for _ in range(ROUNDS):
        for seat in reversed(range(3)):
            if seat not in active:
                continue
            if perf_counter() >= deadline:
                raise TimeoutError
            draw = next(wall, None)
            if draw is None:
                break
            full = ai._add(hands[seat], draw)
            need = (sum(full) - 2) // 3
            if tiles._complete(full, need):
                active.remove(seat)
                retired.append(seat)
                continue

            # 同向听优先保留对子、搭子和中张。
            def cost(i, full=full, need=need):
                base = tiles._remove(full, i)
                links = sum(full[j] for j in (i - 1, i + 1) if i < 27 and j // 9 == i // 9)
                return ai.distance(base, need), full[i] + links, ai._flexibility(i)

            cut = min((i for i, n in enumerate(full) if n), key=cost)
            hands[seat] = tiles._remove(full, cut)
            discards.append(cut)
        if not active:
            break
        draw = next(wall, None)
        if draw is None:
            break
        draws.append(draw)
    return Path(tuple(draws), tuple(discards), tuple(retired))


# 只在预算内采样。不同候选复用这些路径，降低随机发牌差异对相对排序的干扰。
def paths(position, left, stock, wall_size, deadline):
    if not wall_size:
        return ()
    rng = Random(416)
    result = []
    try:
        for _ in range(SAMPLES):
            if perf_counter() >= deadline:
                break
            world = sample(position, left, stock, wall_size, rng)
            if not world:
                break
            result.append(simulate(world, deadline))
    except TimeoutError:
        pass
    return tuple(result)


def bonus(paths, d):
    """小样本只轻微调整排序。听牌后按计分器确认的自摸、荣和张分别匹配。"""
    if not paths:
        return 0.0
    if d.shanten:
        hits = sum(any(i in d.outs for i in p.draws) for p in paths)
        return 45 * hits / len(paths)
    if not d.forecast:
        return 0.0
    ron = {tiles._IDS[w[0]] for w in d.forecast.waits if w[3]}
    tsumo = {tiles._IDS[w[0]] for w in d.forecast.waits if w[4]}
    hits = sum(bool(ron.intersection(p.discards) or tsumo.intersection(p.draws)) for p in paths)
    return 90 * hits / len(paths)
