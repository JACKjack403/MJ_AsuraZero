"""生成可重复的离线牌例。对比 Python 策略与 Rust 规则，拒绝静默回退。"""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calls_ai
import daguo_exchange
import rust_policy as policy
import rust_tiles
import soul_stage4
import strategy as ai
from decision_core import Table
from table_state import Position, Rival


def compare(fn, *args, **kwargs):
    with patch.object(policy, "enabled", lambda: False):
        expected = fn(*args, **kwargs)
    actual = fn(*args, **kwargs)
    if expected != actual:
        raise AssertionError((fn.__name__, args, kwargs, expected, actual))


def verify(count=1000, exchanges=50, seed=272):
    rng = Random(seed)
    if rust_tiles.backend is None or not rust_tiles._decision_abi():
        raise RuntimeError("请先构建带决策接口的原生库")
    calls = Counter()
    original = policy._call

    def checked(name, data, size=None):
        output = original(name, data, size)
        if output is None:
            raise AssertionError(f"原生计算回退 {name}")
        calls[name] += 1
        return output

    with ExitStack() as stack:
        stack.enter_context(patch.object(policy, "_call", checked))
        stack.enter_context(patch.object(rust_tiles, "decision_enabled", lambda: True))
        for module in (ai, daguo_exchange, soul_stage4):
            stack.enter_context(patch.object(module, "perf_counter", lambda: 1.))

        def labels(n, suits):
            h = [ai.NAMES[i] for i in rng.sample(list(range(suits)) * 4, n)]
            for suit in "mps":
                if "5"+suit in h and rng.randrange(2):
                    h[h.index("5"+suit)] = "0"+suit
            return tuple(h)

        for j in range(max(count, exchanges)):
            river = labels(j % 15, 34)
            p = Position((Rival("left", labels(6, 34), bool(j % 2)), Rival("top"), Rival("right")),
                         own=river, dora=tuple(rng.randrange(34) for _ in range(j % 5)),
                         scores=(20000, 25000, 20000, rng.choice((20000, 40000))),
                         dealer=rng.choice((None, "left", "self")), count=j % 3)
            suits = (9, 18, 34)[j % 3]
            if j < count:
                h = labels(2 + 3 * (j % 5), suits)
                allowed = tuple(rng.sample(range(len(h)), 1 + rng.randrange(len(h))))
                for level in (ai.STANDARD, ai.EXPERT):
                    compare(ai.decide, h, level, river, allowed=allowed, sent=("2m", "3p", "5s"),
                            position=p if j % 4 else None)
                if len(h) != 14:
                    compare(calls_ai.candidates, h, ("1p", "2p", "3p"), p.honors, (5,), allowed)
                if len(h) >= 5:
                    tile = rng.randrange(27, 34)
                    hand = labels(len(h)-4, 27) + (ai.NAMES[tile],)*4
                    compare(ai.concealed_kan, hand, river, position=p)
            if j < exchanges:
                h = labels(13 + j % 2, suits)
                picks = tuple(rng.sample(range(len(h)), 3)) if j % 4 else ()
                compare(ai.exchange, h, picks)
                compare(soul_stage4.exchange, Table(ai.SOUL, h, position=p), picks, 2.)
                compare(daguo_exchange.exchange, Table(ai.DAGUO, h, position=p), picks, 2.)
        if (count and not calls["rank"]) or (exchanges and not calls["sample"]):
            raise AssertionError("未覆盖必要计算分支")
    return calls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--exchanges", type=int, default=50)
    parser.add_argument("--seed", type=int, default=272)
    args = parser.parse_args()
    if args.count <= 0 or args.exchanges <= 0:
        parser.error("样本数必须为正数")
    print("差异 0，原生调用次数", dict(verify(args.count, args.exchanges, args.seed)))
