"""离线比较各档牌效。直接运行本文件，不连接游戏，不产生鼠标事件。"""

from random import Random
from statistics import median, quantiles
from time import perf_counter, process_time

import efficiency
import strategy
import tiles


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
        for fn in (efficiency._combine, efficiency._suit, efficiency.shanten, tiles._suit_melds):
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


if __name__ == "__main__":
    decisions()
    draw_test()
