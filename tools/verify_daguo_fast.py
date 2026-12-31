"""离线逐项对照大果搜索，只生成牌形与库存，不启动游戏。"""

import argparse
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import daguo_search as search
import daguo_shape
import rust_tiles
import strategy
import tiles
from tools.verify_rust_tiles import random_hands


def verify(count):
    if not search.FAST:
        raise RuntimeError("请先构建新版牌形库并设置 ASURA_DAGUO_FAST=1")
    rng = Random(1023)
    for n, (full, cut) in enumerate(random_hands(Random(671), count), 1):
        need = (sum(full) - 2) // 3
        base = tiles._remove(full, cut)
        depth = strategy.distance(base, need)
        stock = tuple(rng.randrange(5 - x) for x in base)
        honors = tuple(dict.fromkeys((27, 31, 32, 33, rng.randrange(27, 31))))
        # 同时检查有解和空集合。牌种必须保持编号顺序，不能只比较集合。
        for target in (depth, rng.randrange(2 * need + 1)):
            expected = search._original_cuts(full, need, target)
            actual = rust_tiles.backend.cuts(full, need, target)
            if actual != expected or search._cuts(full, need, target) != expected:
                raise AssertionError(("cuts", n, full, need, target, expected, actual))
        expected = search._original_kinds(base, need, depth)
        actual = search._kinds(base, need, depth)
        if actual != expected:
            raise AssertionError(("kinds", n, base, need, depth, expected, actual))
        expected = (strategy._shape(base, honors), daguo_shape.flexibility(base, stock),
                    daguo_shape.structure(base, stock, need))
        actual = daguo_shape.progress_features(base, stock, need, honors)
        if actual != expected:
            raise AssertionError(("shape", n, base, stock, need, expected, actual))
    print(f"牌形特征与有序进张各 {count} 组，批量候选 {2 * count} 组，差异 0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5000)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("请输入正数")
    verify(args.count)
