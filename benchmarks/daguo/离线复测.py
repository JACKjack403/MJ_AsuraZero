"""用本机大果策略复测本目录中的无答案题面。只做离线计算，不启动游戏，不安装软件。"""

import argparse
import datetime
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

here = Path(__file__).resolve().parent
slist = ("left", "top", "right", "self")


def query(q):
    h = tuple(q["hand"])
    i = q["actor"]
    order = [(i + 3) % 4, (i + 2) % 4, (i + 1) % 4, i]
    nam = {j: n for j, n in zip(order, slist)}
    dora = (tiles._IDS[q["dora"]],)
    river = q["river"]
    ri = q["ri"]
    seen = [0] * 4
    seq = {}
    for ix, c in enumerate(q["order"]):
        j = int(c)
        seq[j, seen[j]] = ix
        seen[j] += 1
    called = {j: set() for j in range(4)}
    lt = -1
    for g in q["calls"]:
        for m in g:
            _, j, u, *_ts = m
            called[j].add(u)
            lt = max(lt, seq[j, u])

    def meld(j):
        return tuple(
            (m[0], tuple(sorted(m[3:], key=lambda t: tiles._IDS[t]))) for m in q["calls"][j]
        )

    def river_part(j, stolen):
        return tuple(t for u, t in enumerate(river[j]) if (u in called[j]) == stolen)

    ms = meld(i)
    shown = tuple(t for _, g in ms for t in g)
    rivals = []
    ippa = []
    for j in order[:3]:
        dec = river[j][ri[j]] if ri[j] >= 0 else None
        if dec and ri[j] == len(river[j]) - 1 and seq[j, ri[j]] > lt:
            ippa.append(nam[j])
        rivals.append(
            Rival(
                nam[j],
                river_part(j, False),
                dec is not None,
                tuple(g for _, g in meld(j)),
                river_part(j, True),
                dec,
                tuple(q["passed"][j]),
            )
        )
    pos = Position(
        tuple(rivals),
        own=river_part(i, False),
        indicators=(q["indicator"],),
        dora=dora,
        count=0,
        dealer=nam[0],
        scores=tuple(q["scores"][j] for j in order),
        own_called=river_part(i, True),
        ippatsu=tuple(ippa),
    )
    local = tuple(river[i])
    table = decision_core.Table(
        ai.DAGUO,
        h,
        river=local,
        shown=shown,
        melds=ms,
        opened=bool(ms),
        pons=frozenset(tiles._IDS[g[0]] for m, g in ms if m == "pon"),
        position=pos,
        riichi_offer=False if ms or q["wall"] < 4 or q["scores"][i] < 1000 else None,
    )
    public = pos.visible(local, shown)
    assert [4 - v - n for v, n in zip(public, tiles._parse(h)[1])] == q["stock"], q["id"]
    wall = 69 - sum(len(r.river) for r in pos.rivals) - len(pos.own)
    assert wall == q["wall"]
    if "daguo_table" in sys.modules and hasattr(sys.modules["daguo_table"], "remaining"):
        import daguo_table

        assert daguo_table.remaining(pos, local, ms, discarding=True) == q["wall"]
    return decision_core.Request(table, "discard", allowed=tuple(range(len(h))), deep=True)


def readrows(n):
    with (here / n).open(encoding="utf-8-sig") as f:
        return [json.loads(x) for x in f if x.strip()]


def worker(a):
    global ai, tiles, decision_core, Rival, Position
    sys.path.insert(0, str(a.engine))
    import importlib

    import decision_core
    import strategy as ai
    import tiles
    from table_state import Position, Rival

    for f in sorted(a.engine.glob("daguo*.py")):
        importlib.import_module(f.stem)
    algo = decision_core.engine_for(ai.DAGUO)
    qs = readrows("仅题面.jsonl")
    assert len(qs) == 1500 and not any(
        {"ans", "cut", "tag", "rows", "shDB", "trial"} & set(q) for q in qs
    )
    qs = qs[: a.count]
    random.Random(4021 + a.trial * 23).shuffle(qs)
    out = {}
    for q in qs:
        req = query(q)
        start = perf_counter()
        r = algo.resolve(req, deadline=start + 0.24)
        ms = round(1000 * (perf_counter() - start), 3)
        if not decision_core._valid(req, r.action):
            raise ValueError(q["id"] + " 无法返回合法舍牌")
        d = r.action.decision
        out[q["id"]] = {
            "t": req.table.hand[d.index],
            "ri": bool(d.plan and d.plan.declare),
            "ms": ms,
            "mode": d.plan.mode if d.plan else None,
            "fallback": r.fallback,
            "sh": d.shanten,
        }
    a.result.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--engine", type=Path, default=here.parents[1], help="当前本机大果引擎的项目目录"
    )
    cli.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1, help="运行轮数")
    cli.add_argument("--count", type=int, default=1500, help="仅取主卷前 N 题，范围 1 至 1500")
    cli.add_argument("--trial", type=int, default=0, help=argparse.SUPPRESS)
    cli.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    a = cli.parse_args()
    a.engine = a.engine.resolve()
    if not __debug__:
        raise ValueError("请保留 Python 断言，不要使用 -O 参数。")
    if not 1 <= a.count <= 1500:
        cli.error("--count 可选 1 至 1500")
    if not (a.engine / "decision_core.py").is_file():
        cli.error("请用 --engine 指定已安装的 MJ_AsuraZero 项目目录")
    if a.trial:
        return worker(a)
    out = []
    for i in range(1, a.rounds + 1):
        with tempfile.TemporaryDirectory(prefix="dg-five-") as td:
            target = Path(td) / "result.json"
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "--trial",
                        str(i),
                        "--engine",
                        str(a.engine),
                        "--count",
                        str(a.count),
                        "--result",
                        str(target),
                    ],
                    check=True,
                    timeout=30 + math.ceil(0.26 * a.count),
                    env={**os.environ, "OPENCV_OPENCL_RUNTIME": "disabled", "PYTHONUTF8": "1"},
                )
            except subprocess.TimeoutExpired:
                raise SystemExit("本轮超过批次保护上限，子进程已终止，未继续计分。")
            v = json.loads(target.read_text(encoding="utf8"))
            out.append(v)
            print("第", i, "轮计算结束，共", len(v), "题。", flush=True)
    # 全部出牌完成才读答案。
    keys = readrows("实战题库.jsonl")[: a.count]
    for i, v in enumerate(out):
        ms = sorted(x["ms"] for x in v.values())
        assert set(v) == {q["id"] for q in keys}
        print(
            "第",
            i + 1,
            "轮 · 平均",
            round(statistics.mean(ms), 2),
            "毫秒 · P95",
            ms[math.ceil(0.95 * len(ms)) - 1],
            "毫秒 · 最大",
            max(ms),
            "毫秒 · 达到 240 毫秒",
            sum(x >= 240 for x in ms),
            "· 回退",
            sum(bool(x["fallback"]) for x in v.values()),
        )
        for group, codes in [
            ("进攻", ("one", "two", "plan", "wait", "press", "fur")),
            ("末巡共安", ("safe",)),
            ("保听边界", ("edge",)),
        ]:
            rows = [q for q in keys if q["tag"] in codes]
            if rows:
                print(
                    group,
                    sum(v[q["id"]]["t"].replace("0", "5") in q["ans"] for q in rows),
                    "/",
                    len(rows),
                )
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = here.parents[1] / "out" / "daguo-benchmark"
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / ("五年题集复测-" + stamp + ".json")
    with dest.open("x", encoding="utf8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("逐题结果保存到", dest)


if __name__ == "__main__":
    main()
