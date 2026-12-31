"""在隔离进程中核对原策略与大果搜索优化。默认冻结时钟并检查全部动作。"""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, median, quantiles
import subprocess
import sys
from time import process_time

ROOT = Path(__file__).resolve().parents[1]


def worker(args):
    fast = os.environ["ASURA_DAGUO_FAST"] == "1"
    sys.path.insert(0, str(ROOT if fast else args.reference))
    import daguo_exchange
    import daguo_kan
    import daguo_search
    import decision_core
    import decision_log
    import rust_tiles
    import soul
    import soul_calls
    import soul_endgame
    import soul_sim
    import soul_stage4
    import strategy

    if rust_tiles.backend is None or getattr(daguo_search, "FAST", False) != fast:
        raise RuntimeError("没有加载指定的计算路径")
    if not args.timed:
        for module in (decision_core, decision_log, strategy, soul, soul_calls, soul_endgame,
                       soul_sim, soul_stage4, daguo_exchange, daguo_kan, daguo_search):
            module.perf_counter = lambda: 1.
    rows = []
    for path in sorted(args.folder.glob("run_*/decisions.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                entry = json.loads(line)
                kind = entry["request"]["kind"]
                if args.timed and (kind != "discard" or entry["requested_version"] != "daguo-v1"):
                    continue
                start = process_time()
                res = decision_log.replay(entry)
                cpu = process_time() - start
                # 不落盘牌面和策略快照。比较完整动作，包括评分、预测、推演路径数和候补顺序。
                payload = json.dumps(asdict(res.action), sort_keys=True, default=sorted)
                rows.append((sha256(line.encode()).hexdigest(), kind, decision_log.selection(res.action),
                             res.fallback, sha256(payload.encode()).hexdigest(), res.elapsed_ms, cpu))
    if not rows:
        raise ValueError("找不到可重放的决策记录")
    print(json.dumps(rows))


def compare(args):
    results = {}
    for mode in ("10" if args.reverse else "01"):
        process = subprocess.run(
            [sys.executable, "-B", __file__, *sys.argv[1:], "--worker"],
            env=dict(os.environ, ASURA_DAGUO_FAST=mode, ASURA_RUST_TILES="1",
                     PYTHONHASHSEED="0", OPENCV_OPENCL_RUNTIME="disabled"),
            stdout=subprocess.PIPE, check=True)
        rows = results[mode] = json.loads(process.stdout)
        label = "优化" if mode == "1" else "原版"
        print(label, Counter(row[1] for row in rows), "回退", Counter(r[3] for r in rows if r[3]))
        if args.timed:
            times = [r[5] for r in rows]
            print(label, "平均/中位/P95 毫秒",
                  *(round(v, 3) for v in (mean(times), median(times), quantiles(times, n=100)[94])),
                  "重放进程 CPU 秒", round(sum(r[6] for r in rows), 3))
    old, new = results["0"], results["1"]
    if [r[0] for r in old] != [r[0] for r in new]:
        raise AssertionError("两轮输入发生变化，请使用固定快照")
    changed = [i for i, (a, b) in enumerate(zip(old, new), 1) if a[2:4] != b[2:4]]
    detail = [i for i, (a, b) in enumerate(zip(old, new), 1) if a[4] != b[4]]
    print("动作选择或回退差异", len(changed), changed[:30], "完整动作差异", len(detail), detail[:30])
    if not args.timed and (changed or detail):
        raise AssertionError("固定推演条件下结果不一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="本地 run_*/decisions.jsonl 快照目录")
    parser.add_argument("--reference", type=Path, default=ROOT, help="原版源码目录，默认使用本分支关闭优化")
    parser.add_argument("--timed", action="store_true", help="按原时间预算重放大果舍牌，单列所有差异")
    parser.add_argument("--reverse", action="store_true", help="先运行优化版")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (args.reference / "daguo_search.py").is_file():
        parser.error("原版目录缺少 daguo_search.py")
    if args.worker:
        worker(args)
    else:
        compare(args)
