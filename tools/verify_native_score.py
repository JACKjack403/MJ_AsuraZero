"""用可复现的随机和牌核对隔离进程里的番、符、点、役名顺序。只处理生成的牌组。"""

import argparse
from itertools import combinations_with_replacement
from pathlib import Path
from random import Random
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rust_tiles
import soul_score as score
import tiles


def name(i, red):
    return f"{0 if red else i % 9 + 1}{'mpsz'[i // 9]}"


def hands(count, seed):
    rng = Random(seed)
    seats = ("left", "top", "right")
    for n in range(count):
        # 单门提高多解比例。其余牌例混入副露、暗杠、七对、退场和不完整自风。
        suit = rng.randrange(3) * 9
        pool = list(range(suit, suit + 9)) if n % 4 == 0 else list(range(34))
        runs = [i for i in pool if i < 27 and i % 9 <= 6]
        declared = rng.choice((0, 0, 0, 1, 2, 3, 4))
        if n % 21 == 0:
            full = rng.sample(pool, 7) * 2
            melds = []
        else:
            while True:
                full = [rng.choice(pool)] * 2
                melds = []
                stock = full[:]
                for j in range(4):
                    if rng.random() < .55:
                        i = rng.choice(runs)
                        group = [i, i + 1, i + 2]
                        kind = "chi"
                    else:
                        kind = rng.choice(("pon", "pon", "kan", "ankan", "kakan")) if j < declared else "pon"
                        group = [rng.choice(pool)] * (3 if kind == "pon" else 4)
                    if j < declared:
                        melds.append((kind, group))
                    else:
                        full.extend(group)
                    stock.extend(group)
                if max(map(stock.count, stock)) <= 4:
                    break
        win = full.pop(rng.randrange(len(full)))
        base = tuple(full.count(i) for i in range(34))
        red = {i for i in (4, 13, 22) if rng.randrange(2)}
        groups = []
        for kind, group in melds:
            group_names = []
            for i in group:
                group_names.append(name(i, i in red))
                red.discard(i)
            groups.append((kind, tuple(group_names)))
        reds = frozenset(red.intersection(full))
        indicators = tuple(rng.randrange(34) for _ in range(rng.randrange(6)))
        dealer = rng.choice((*seats, "self", None))
        retired = tuple(rng.sample(seats, rng.randrange(3)))
        opponents = rng.choice((3 - len(retired), None))
        table = score.Table(tuple(groups), indicators, dealer, opponents, retired)
        yield base, win, reds, table


def verify(count, seed=4337):
    if rust_tiles.backend is None or score._score_function(rust_tiles.backend.lib) is None:
        raise RuntimeError("请先编译带 asura_score_v1 的决策库")
    comparisons = delegated = no_yaku = 0
    for i, (base, win, reds, table) in enumerate(hands(count, seed), 1):
        hand = score._material(base, win, reds, table.melds)
        if not hand:
            raise AssertionError(("无效牌组", i))
        for riichi in ((False, True) if table.closed else (False,)):
            for tsumo in (False, True):
                expected = score._python_payment(hand, table, tsumo, riichi)
                actual = score._native_payment(hand, table, tsumo, riichi)
                if actual is None:
                    delegated += 1
                    continue
                if expected != actual:
                    raise AssertionError((i, base, win, reds, table, tsumo, riichi, expected, actual))
                no_yaku += expected.han == 0
                comparisons += 1
    if not comparisons:
        raise AssertionError("原生计分没有返回任何结果")
    print(f"随机牌组 {count} 组，原生计分 {comparisons} 次，其中无役 {no_yaku} 次，"
          f"差异 0，另有 {delegated} 次交回原计分器")


def verify_single_suit():
    """枚举单门所有普通和牌形与和牌位置，逐项核对多解时的取舍。"""
    groups = [(i, i, i) for i in range(9)] + [(i, i + 1, i + 2) for i in range(7)]
    unique = set()
    for choices in combinations_with_replacement(groups, 4):
        hand = sum(choices, ())
        for pair in range(9):
            ids = hand + (pair, pair)
            counts = tuple(ids.count(i) for i in range(9))
            if max(counts) <= 4:
                unique.add(counts + (0,) * 25)
    table = score.Table(dealer="left")
    compared = 0
    for full in sorted(unique):
        for win, n in enumerate(full):
            if not n:
                continue
            hand = score._material(tiles._remove(full, win), win, frozenset(), ())
            for tsumo in (False, True):
                expected = score._python_payment(hand, table, tsumo, False)
                actual = score._native_payment(hand, table, tsumo, False)
                if actual != expected:
                    raise AssertionError((full, win, tsumo, expected, actual))
                compared += 1
    print(f"单门普通和牌形 {len(unique)} 组，遍历和牌张、荣和与自摸 {compared} 次，差异 0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=4337)
    parser.add_argument("--single-suit", action="store_true", help="另测单门标准和牌形与不同和牌位置")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("牌组数须为正数")
    verify(args.count, args.seed)
    if args.single_suit:
        verify_single_suit()
