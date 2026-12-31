"""独立进程核对旧版与决策核心。只读请求，不向输出写入牌面、分数或日志。"""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module, util
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter, process_time

ROOT = Path(__file__).resolve().parents[1]
CLOCKS = ("decision_core", "strategy", "soul", "soul_calls", "soul_endgame", "soul_sim",
          "soul_stage4", "daguo_exchange", "daguo_kan", "daguo_search")


def digest(value):
    data = json.dumps(value, default=sorted, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def requests(args):
    import decision_log
    if args.history:
        for path in sorted(args.history.glob("run_*/decisions.jsonl")):
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    item = json.loads(line)
                    if args.discards and (item["request"]["kind"] != "discard"
                                         or item["requested_version"] != "daguo-v1"):
                        continue
                    # 旧请求发生回退也不把 deep 改成 False，保留最初预算。
                    yield decision_log.restore(item), item["budget_ms"]
    if args.quiz:
        spec = util.spec_from_file_location("quiz", ROOT / "benchmarks/daguo/离线复测.py")
        quiz = util.module_from_spec(spec)
        spec.loader.exec_module(quiz)
        import strategy
        import decision_core
        import tiles
        from table_state import Position, Rival
        quiz.ai, quiz.decision_core, quiz.tiles = strategy, decision_core, tiles
        quiz.Position, quiz.Rival = Position, Rival
        for q in quiz.readrows("仅题面.jsonl"):
            yield quiz.query(q), 240.


def run(args):
    old = args.side == "old"
    sys.path.insert(0, str(args.reference if old else ROOT))
    import decision_core
    import decision_log
    import rust_tiles
    import strategy
    if not old and not args.timed:
        import decision_wire as wire
    if not old and not args.ipc and not rust_tiles.decision_enabled():
        raise RuntimeError("新版决策库未启用")
    if not args.timed:
        for name in CLOCKS:
            setattr(import_module(name), "perf_counter", lambda: 1.)
    jobs = []
    wanted = set(map(int, args.rows.split(","))) if args.rows else None
    for index, (req, budget) in enumerate(requests(args), 1):
        if wanted is not None and index not in wanted:
            continue
        if not old and not args.timed:
            restored = wire.read(BytesIO(wire.pack(req)))
            if restored != req:
                raise AssertionError(("请求跨进程后改变", index))
            req = restored
        jobs.append((digest((asdict(req), budget)), req, budget))
        if args.limit and len(jobs) == args.limit:
            break
    if not jobs:
        raise ValueError("找不到输入")
    remote = None
    if args.ipc and not old:
        from decision_process import DecisionProcess
        remote = DecisionProcess()
        remote.start()
    rows = []
    engines = {lv: decision_core.engine_for(lv) for lv in strategy.LEVELS[1:]}
    if remote:
        from dataclasses import replace
        engines = {lv: replace(e, worker=remote) for lv, e in engines.items()}
    try:
        cpu = process_time()
        for key, req, budget in jobs:
            start = perf_counter()
            deadline = (start if args.timed else 1.) + budget / 1000
            res = engines[req.table.level].resolve(req, deadline=deadline)
            ms = (perf_counter() - start) * 1000
            action = res.action
            if not old and not args.timed:
                restored = wire.read(BytesIO(wire.pack(action)))
                if digest(asdict(restored)) != digest(asdict(action)):
                    raise AssertionError(("动作跨进程后改变", key))
                action = restored
            d = action.decision
            paths = d.forecast.paths if d and d.forecast else None
            rows.append([key, req.kind, digest(decision_log.selection(action)),
                         digest(asdict(action)), res.fallback, res.version, paths, ms])
        elapsed = process_time() - cpu
        if remote:
            if remote.failed or not remote.completed:
                raise AssertionError(("工作进程失效", remote.failed, remote.completed))
            elapsed += remote.cpu
    finally:
        if remote:
            remote.close()
    print(json.dumps((rows, elapsed)))


def measure(args, side, rows=None):
    flags = list(sys.argv[1:])
    if rows:
        flags = [flag for flag in flags if flag not in ("--timed", "--ipc")]
        flags.extend(["--rows", ",".join(map(str, rows))])
    env = dict(os.environ, ASURA_DECISION_WORKER=str(int(side == "new" and "--ipc" not in flags)),
               ASURA_RUST_DECISION=str(int(side == "new")), ASURA_RUST_TILES="1", ASURA_DAGUO_FAST="1", PYTHONHASHSEED="0",
               OPENCV_OPENCL_RUNTIME="disabled", PYTHONUTF8="1")
    result = subprocess.run([sys.executable, "-B", __file__, *flags, "--side", side],
                            check=True, env=env, stdout=subprocess.PIPE, timeout=1800)
    rows, cpu = json.loads(result.stdout)
    ms = sorted(row[-1] for row in rows)
    print(side, dict(Counter(row[1] for row in rows)), "回退",
          dict(Counter(row[4] for row in rows if row[4])), "平均/P95/P99 ms",
          *(round(t, 3) for t in (mean(ms), ms[math.ceil(.95*len(ms))-1],
                                   ms[math.ceil(.99*len(ms))-1])), "CPU s", round(cpu, 3), flush=True)
    return rows


def compare(args):
    first, second = ("new", "old") if args.reverse else ("old", "new")
    data = {}
    for side in (first, second):
        data[side] = measure(args, side)
    old, new = data["old"], data["new"]
    if [r[:2] for r in old] != [r[:2] for r in new]:
        raise AssertionError("两次输入不一致")
    different = [i for i, (a, b) in enumerate(zip(old, new), 1) if a[2:7] != b[2:7]]
    changed = [i for i in different if old[i-1][2] != new[i-1][2]]
    print("完整差异", len(different), different[:30], "改选", len(changed), changed[:30])
    for i in changed[:30]:
        print("序号/旧新路径数/旧新回退", i, old[i-1][6], new[i-1][6], old[i-1][4], new[i-1][4])
    if different and not args.timed:
        raise AssertionError("相同推演条件下有变化")
    if different:
        print("仅重算限时差异，验证原版与新版固定推演一致，且新版及时结果达到相同完整度。")
        a = measure(args, "old", different)
        b = measure(args, "new", different)
        if len(a) != len(different) or len(b) != len(a):
            raise AssertionError("原始记录数量已变化")
        unresolved = [i for i, x, y in zip(different, a, b)
                      if x[:-1] != y[:-1] or x[:-1] != new[i-1][:-1]]
        if unresolved:
            raise AssertionError(("不能归因于原版限时，需复查", unresolved[:30]))
        print("所有限时差异均与两版固定时钟下的完整结果相符。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT)
    parser.add_argument("--quiz", action="store_true")
    parser.add_argument("--discards", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timed", action="store_true")
    parser.add_argument("--ipc", action="store_true", help="限时模式下实测进程通信")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--side", choices=("old", "new"), help=argparse.SUPPRESS)
    parser.add_argument("--rows", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ipc and not args.timed:
        parser.error("进程通信需要真实时钟，请加 --timed")
    if args.side:
        run(args)
    else:
        compare(args)
