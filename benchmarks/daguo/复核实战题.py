"""离线校验五年实战题库。Python 3.10+，依赖 mahjong 2.3.0。无网络，无游戏客户端依赖。"""

import json
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from mahjong.agari import Agari
from mahjong.shanten import Shanten

T = [str(n) + s for s in "mpsz" for n in range(1, 8 if s == "z" else 10)]


def N(t):
    return t.replace("0", "5")


def idx(t):
    return T.index(N(t))


def counts(seq):
    a = Counter(N(t) for t in seq)
    return tuple(a[t] for t in T)


def step(C, i, d):
    return C[:i] + (C[i] + d,) + C[i + 1 :]


def disp(c):
    return [i for i, n in enumerate(c) if n]


def pack(c):
    return ".".join(
        sorted("".join(map(str, c[i : i + 9])) for i in (0, 9, 18)) + ["".join(map(str, c[27:]))]
    )


@lru_cache(150000)
def sh(c):
    return Shanten.calculate_shanten(c)


@lru_cache(60000)
def win(c):
    return tuple(i for i, n in enumerate(c) if n < 4 and Agari.is_agari(step(c, i, 1)))


def best(L, f):
    if not L:
        return set()
    mx = max(v[f] for v in L)
    return {v["t"] for v in L if v[f] == mx}


def check(p):
    """仅使用当前可见牌，逐切枚举，拒绝使用对局的后续事件。"""
    t = p["tag"]
    s = p["actor"]
    river = p["river"]
    ri = p["ri"]
    H = p["hand"]
    calls = p["calls"]
    assert 0 <= s <= 3 and len(ri) == 4 == len(calls) == len(river) and ri[s] < 0
    assert len(H) + 3 * len(calls[s]) == 14 and p["cut"] in H
    assert p["turn"] == len(river[s]) + 1 and sum(p["scores"]) + p["sticks"] * 1000 == 100000
    assert p["wall"] == 69 - sum(map(len, river)) + sum(map(len, calls))
    assert "2022-01-01" <= p["date"] <= "2026-12-31"
    assert (t in ("edge", "safe")) == (p["wall"] == 0)
    assert t in ("edge", "safe", "press") or max(ri) < 0
    if t == "press":
        assert max(ri) >= 0 and p["declare"] and p["wall"] >= 6
    if t not in ("safe", "edge"):
        assert not calls[s]
    if "order" in p:
        pos = [0] * 4
        passed = [[] for _ in pos]
        turn = []
        at = []
        for c in p["order"]:
            j = int(c)
            u = pos[j]
            x = river[j][u]
            if u == ri[j]:
                at.append(j)
            for k in at:
                if k != j:
                    passed[k].append(x)
            pos[j] += 1
            turn.append((j, u))
        assert pos == list(map(len, river)) and passed == p["passed"]
        assert set(at) == {j for j, n in enumerate(ri) if n >= 0}
        used = set()
        for j, cs in enumerate(calls):
            for kind, other, order, tile, a, b in cs:
                assert other != j and (other, order) not in used and river[other][order] == tile
                assert turn[turn.index((other, order)) + 1][0] == j
                used.add((other, order))
                x, y, z = sorted(map(idx, [tile, a, b]))
                assert (
                    kind == "chi"
                    and (other + 1) % 4 == j
                    and x // 9 == z // 9 < 3
                    and x + 1 == y == z - 1
                ) or (kind == "pon" and x == z)
    visible = (
        H
        + [p["indicator"]]
        + [tile for line in river for tile in line]
        + [x for ms in calls for m in ms for x in m[4:]]
    )
    assert all(x in T + ["0m", "0p", "0s"] for x in visible)
    assert all(visible.count("0" + g) <= 1 and visible.count("5" + g) <= 3 for g in "mps")
    u = idx(p["indicator"])
    assert T[{8: 0, 17: 9, 26: 18, 30: 27, 33: 31}.get(u, u + 1)] == N(p["dora"])
    rem = [4 - n for n in counts(visible)]
    assert rem == p["stock"] and min(rem) >= 0
    safe = set(map(N, H))
    plain = safe.copy()
    for j in range(4):
        if j == s:
            continue
        assert ri[j] >= 0 or not p["passed"][j]
        safe &= set(map(N, river[j] + p["passed"][j]))
        plain &= set(map(N, river[j]))
    assert safe == set(p["common"])
    old = set(map(idx, river[s]))
    c = counts(H)
    rows = p["rows"]
    assert (
        len(rows) == len(disp(c))
        and {v["t"] for v in rows} == set(map(N, H))
        and not Agari.is_agari(c)
    )
    d = min(sh(step(c, i, -1)) for i in disp(c))
    assert d == p["sh"] and sh(step(c, idx(p["cut"]), -1)) == p["shDB"]
    opts = [v for v in rows if v["s"] == d]
    for v in rows:
        i = idx(v["t"])
        b = step(c, i, -1)
        assert sh(b) == v["s"]
        if v["s"] != d:
            continue
        if d == 0:
            ks = win(b)
            assert v["fur"] == [T[k] for k in ks if k in old | {i}]
            assert v["dead"] == [T[k] for k in ks if not rem[k]]
        else:
            ks = [j for j, n in enumerate(b) if rem[j] and n < 4 and sh(step(b, j, 1)) < d]
        live = [T[k] for k in ks if rem[k]]
        assert v["out"] == live and v["n"] == sum(rem[k] for k in ks), (T[i], live, v.get("out"))
        if d == 1 and t in ("plan", "one"):
            a = f = g = 0
            branches = []
            for j in ks:
                first = step(b, j, 1)
                w = rem[j]
                nmax = 0
                m = -1
                bs = []
                ws = []
                for k in disp(first):
                    after = step(first, k, -1)
                    if sh(after) != 0:
                        continue
                    waits = win(after)
                    z = sum(rem[l] - (l == j) for l in waits)
                    nmax = max(nmax, z)
                    if (old | {i, k}).intersection(waits):
                        continue
                    if z > m:
                        m = z
                        bs = [T[k]]
                        ws = [T[l] for l in waits if rem[l] > (l == j)]
                    elif z == m:
                        bs.append(T[k])
                a += w * nmax
                f += w * max(0, m)
                g += w * (m >= 6)
                branches.append([T[j], w, max(0, m), bs, ws])
            assert [v["raw"], v["pairs"], v["wide"], v["branches"]] == [a, f, g, branches], (
                T[i],
                "branches",
            )
    assert set(p["fast"]) == best(opts, "n")
    if t in ("one", "plan"):
        assert d == 1 and best(opts, "pairs") == set(p["plan"])
        assert p["trade"] == set(p["plan"]).isdisjoint(p["fast"])
    if t in ("one", "two"):
        A = best(opts, "n")
    elif t == "plan":
        A = best(opts, "pairs")
    elif t in ("wait", "fur", "press"):
        assert d == 0
        A = best([v for v in opts if not v["fur"] and v["n"] > 0], "n")
    elif t == "safe":
        assert (
            d > 0
            and plain == set(p["plain"])
            and {v["t"] for v in opts} & safe == set(p["stay"])
            and p["stay"]
        )
        A = safe
    elif t == "edge":
        assert d == 0 and safe
        ok = {v["t"] for v in opts}
        A = (ok & safe) or ok
    else:
        raise ValueError(t)
    assert A == set(p["ans"]) and A, (A, p["ans"])


def run(path):
    if not __debug__:
        raise RuntimeError("校验需启用断言，请去掉 -O 选项。")
    if path.suffix == ".json":
        qs = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        qs = [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l]
    assert (
        len(qs)
        == len({p["id"] for p in qs})
        == len({(p["game"], p["index"]) for p in qs})
        == len({pack(counts(p["hand"])) for p in qs})
    )
    assert len(qs) == 1500 and Counter(q["date"][:4] for q in qs) == {
        str(y): 300 for y in range(2022, 2027)
    }
    bad = []
    st = time.perf_counter()
    for i, p in enumerate(qs):
        try:
            check(p)
        except (AssertionError, KeyError, IndexError, TypeError, ValueError) as e:
            import traceback

            print(
                p["id"],
                p["tag"],
                str(e)[:130],
                traceback.extract_tb(e.__traceback__)[-1].lineno,
                flush=True,
            )
            bad.append(p["id"])
        if (i + 1) % 250 == 0:
            print(i + 1, len(bad), round(time.perf_counter() - st, 2), flush=True)
    if bad:
        raise ValueError(bad)
    print("OK", len(qs), Counter(q["tag"] for q in qs))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("实战题库.jsonl"))
