"""离线核对基础算法，不接入窗口。原版在本进程保持启用，Rust 走独立入口。"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter

if __name__ == "__main__":
    # 在导入策略和缓存前固定基准实现，另建 Native 实例做逐项对照。
    os.environ["ASURA_RUST_TILES"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import efficiency
import rust_tiles
import strategy
import tiles


def random_hands(rng, count):
    # 混合三门、清一色、字牌以及带四枚的牌形，覆盖副露后剩余 0 到 4 个面子。
    for j in range(count):
        need = j % 5
        pool = (list(range(34)), list(range(9)), list(range(27, 34)),
                list(range(9, 27)), list(range(34)))[j // 5 % 5] * 4
        size = 3 * need + 2
        if j % 3 == 0 and size >= 4:
            quad = rng.choice(pool)
            hand = [quad] * 4 + rng.sample([i for i in pool if i != quad], size - 4)
        else:
            hand = rng.sample(pool, size)
        full = tuple(hand.count(i) for i in range(34))
        yield full, hand[-1]


def history(folder, stats):
    paths = sorted(folder.glob("run_*/decisions.jsonl"))
    if not paths:
        raise ValueError("找不到历史决策记录")
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                request = json.loads(line)["request"]
                if request["kind"] != "discard":
                    continue
                ids, full = tiles._parse(request["table"]["hand"])
                if len(ids) not in tiles._HAND_SIZES or -1 in ids or max(full) > 4:
                    stats["skipped"] += 1
                    continue
                stats["discards"] += 1
                for cut in sorted(set(ids)):
                    yield full, cut


def check(hands, native, rng):
    count = 0
    for full, cut in hands:
        need = (sum(full) - 2) // 3
        base = tiles._remove(full, cut)
        depth = efficiency.shanten(base, need)
        stock = tuple(4 - n for n in base)
        limited = tuple(rng.randrange(n + 1) for n in stock)
        expected = (depth, efficiency.shanten(full, need), tiles._complete(full, need),
                    tiles._melds(full), tiles._melds(base),
                    strategy._outs(base, need, depth, stock), strategy._outs(base, need, depth, limited))
        actual = (native.shanten(base, need), native.shanten(full, need), native.complete(full, need),
                  native.melds(full), native.melds(base),
                  native.outs(base, need, depth, stock), native.outs(base, need, depth, limited))
        if actual != expected:
            raise AssertionError((count, full, cut, expected, actual))
        count += 1
    return count


def benchmark(native, hand_count=2000):
    # 仅比较单批有效进张，包含跨语言调用和 Python 库存过滤。
    cases = []
    for full, cut in random_hands(Random(79), hand_count):
        base = tiles._remove(full, cut)
        need = (sum(full) - 2) // 3
        cases.append((base, need, efficiency.shanten(base, need), tuple(4 - n for n in base)))
    timings = {"Python": [], "Rust": []}
    engines = [("Python", strategy._outs), ("Rust", native.outs)]
    for round_no in range(4):
        for name, fn in engines[::1 if round_no % 2 else -1]:
            efficiency.shanten.cache_clear()
            start = perf_counter()
            result = [fn(*case) for case in cases]
            timings[name].append(round((perf_counter() - start) * 1000, 2))
            if name == "Python":
                reference = result
            else:
                candidate = result
        if reference != candidate:
            raise AssertionError("进张计时对照失败")
    print(f"进张枚举每轮 {hand_count} 次，毫秒", timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--history", type=Path, help="包含 run_*/decisions.jsonl 的只读目录")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.count < 1 or rust_tiles.backend is not None:
        parser.error("基准需使用 Python 后端，且 --count 必须为正数")
    native = rust_tiles.Native()
    count = check(random_hands(Random(7021), args.count), native, Random(215))
    print(f"随机牌形 {count} 组，差异 0", flush=True)
    if args.history:
        stats = Counter()
        count = check(history(args.history, stats), native, Random(88))
        if not count:
            raise ValueError("没有可复算的舍牌记录")
        print(f"历史舍牌 {stats['discards']} 手，跳过 {stats['skipped']} 手，候选 {count} 组，差异 0", flush=True)
    if args.benchmark:
        benchmark(native)


if __name__ == "__main__":
    main()
