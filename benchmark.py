"""离线比较各档牌效。直接运行本文件，不连接游戏，不产生鼠标事件。"""

from random import Random
from statistics import median, quantiles
from time import perf_counter, process_time

import efficiency
import strategy
import tiles


# 离线计时衡量固定输入下的决策计算，截图、动画等待和鼠标操作需要用实战记录另行核对。
def decisions():
    rng = Random(42)
    hands = []
    for j in range(200):
        if j < 100:
            h = rng.sample(strategy.NAMES * 4, 14)
        else:
            while True:
                h = []
                for _ in range(3):
                    i = rng.randrange(3) * 9 + rng.randrange(7)
                    h += strategy.NAMES[i : i + 3]
                h += [rng.choice(strategy.NAMES)] * 2 + rng.sample(strategy.NAMES, 3)
                if strategy.valid(h):
                    break
        hands.append(h)
    for mode in strategy.LEVELS[1:]:
        for fn in (
            efficiency._combine,
            efficiency._suit,
            efficiency.shanten,
            tiles._suit_melds,
        ):
            fn.cache_clear()
        times = []
        start = process_time()
        for hand in hands:
            t = perf_counter()
            strategy.decide(hand, mode)
            times.append(1000 * (perf_counter() - t))
        cpu = (process_time() - start) * 1000 / len(hands)
        print(
            f"{mode}  每次决策 CPU 平均 {cpu:.2f} ms，耗时中位 {median(times):.2f} ms，P95 {quantiles(times, n=20)[-1]:.2f} ms"
        )


def draw_test():
    rng = Random(296)
    rounds = []
    for _ in range(240):
        wall = list(strategy.NAMES) * 4
        rng.shuffle(wall)
        rounds.append(wall)
    for mode in strategy.LEVELS:
        reached = 0
        for wall in rounds:
            hand = wall[:13]
            river = []
            for draw in wall[13:25]:
                hand.append(draw)
                if tiles._complete(tiles._parse(hand)[1], 4):
                    reached += 1
                    break
                if mode == strategy.ORIGINAL:
                    i = rng.choice(tiles.shape_discards(hand))
                else:
                    i = strategy.decide(hand, mode, river).index
                river.append(hand.pop(i))
                if tiles._shanten(tiles._parse(hand)[1], 4) == 0:
                    reached += 1
                    break
        print(f"{mode}  12 巡内听牌或成和形 {reached} / {len(rounds)}")


def defense():
    """固定牌山，分别比较魂天的常规桌面与高威胁桌面。仅统计决策线程所在进程。"""
    from collections import Counter
    from dataclasses import replace

    from decision_core import Request, Table, engine_for
    from table_state import Position, Rival

    rng = Random(20261222)
    engine = engine_for(strategy.SOUL)
    fallback = Counter()
    results = {"常规": [], "横牌": []}
    for j in range(100):
        wall = list(strategy.NAMES) * 4
        rng.shuffle(wall)
        if j >= 50:
            # 从同一牌池抽出三个顺子，让样本也包含接近听牌的局面。
            for start in (0, 10, 20):
                for i in range(start, start + 3):
                    wall.remove(strategy.NAMES[i])
                    wall.insert(0, strategy.NAMES[i])
        hand = wall[:14]
        rivals = tuple(
            Rival(s, tuple(wall[k : k + 7]))
            for s, k in zip(("left", "top", "right"), (14, 21, 28))
        )
        # 同一牌山两次计算，轮换先后顺序以平衡缓存命中率。
        for name, samples in list(results.items())[:: 1 if j % 2 else -1]:
            left = replace(rivals[0], sideways=name == "横牌")
            p = Position(
                (left, *rivals[1:]), tuple(wall[35:42]), count=0, dealer="left"
            )
            cpu, start = process_time(), perf_counter()
            table = Table(strategy.SOUL, tuple(hand), position=p, riichi_offer=True)
            result = engine.resolve(Request(table, "discard", deep=True))
            if result.fallback:
                fallback[result.fallback] += 1
            d = result.action.decision
            samples.append(
                (
                    (perf_counter() - start) * 1000,
                    (process_time() - cpu) * 1000,
                    d.plan.mode if d.plan else "基础牌效",
                )
            )
    print(f"决策版本 {engine.algorithm.version}，回退 {dict(fallback)}")
    for name, rows in results.items():
        times, cpu, modes = zip(*rows)
        print(
            f"{name} {len(rows)} 副，单次 CPU 平均 {sum(cpu) / len(cpu):.2f} ms，"
            f"耗时中位 {median(times):.2f} ms，P95 {quantiles(times, n=20)[-1]:.2f} ms，"
            f"最大 {max(times):.2f} ms，{dict(Counter(modes))}"
        )


if __name__ == "__main__":
    import sys

    if "--defense" in sys.argv:
        defense()
    else:
        decisions()
        draw_test()
