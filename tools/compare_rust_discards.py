"""在两个隔离进程中对照大果舍牌。固定搜索时钟，只用于核对结果，不测实战超时。"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_worker(folder):
    import daguo_search
    import decision_core
    import decision_log
    import rust_tiles
    import soul
    import strategy

    if (rust_tiles.backend is not None) != (os.environ["ASURA_RUST_TILES"] == "1"):
        raise RuntimeError("未加载指定后端")
    rows = []
    unknown = 0
    # 仅冻结本进程中舍牌搜索使用的时钟。保留历史记录中每手不同的初始预算。
    with patch.object(decision_core, "perf_counter", lambda: 1.), \
            patch.object(strategy, "perf_counter", lambda: 1.), \
            patch.object(daguo_search, "perf_counter", lambda: 1.), \
            patch.object(soul, "perf_counter", lambda: 1.):
        for path in sorted(folder.glob("run_*/decisions.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    entry = json.loads(line)
                    if entry["request"]["kind"] != "discard":
                        continue
                    table = entry["request"]["table"]
                    if not strategy.valid(table["hand"]):
                        if strategy.decide(table["hand"], table["level"]) is not None:
                            raise AssertionError("不完整手牌不应选牌")
                        unknown += 1
                    if entry["requested_version"] != "daguo-v1":
                        continue
                    request = decision_log.restore(entry)
                    engine = decision_core.engine_for(request.table.level)
                    result = engine.resolve(request, deadline=1. + entry["budget_ms"] / 1000)
                    d = result.action.decision
                    detail = (d.shanten, d.outs, d.copies, d.furiten, d.score,
                              d.future, d.danger, d.fold) if d else None
                    rows.append((decision_log.selection(result.action), result.fallback, detail))
    if not rows:
        raise ValueError("没有找到 daguo-v1 的舍牌记录")
    return rows, unknown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="包含 run_*/decisions.jsonl 的本机目录")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_worker(args.folder), allow_nan=False))
        return
    results = []
    for mode in ("0", "1"):
        proc = subprocess.run(
            [sys.executable, __file__, str(args.folder), "--worker"],
            env=dict(os.environ, ASURA_RUST_TILES=mode, OPENCV_OPENCL_RUNTIME="disabled"),
            stdout=subprocess.PIPE, check=True,
        )
        results.append(json.loads(proc.stdout))
    (py, unknown), (rs, other) = results
    if len(py) != len(rs) or unknown != other:
        raise AssertionError("两轮读取的记录数不同，请使用固定的历史目录")
    changes = [i for i, (left, right) in enumerate(zip(py, rs), 1) if left != right]
    print(f"大果舍牌 {len(py)} 手，差异 {len(changes)} 手，全部档位的不完整手牌 {unknown} 手")
    print("Python 回退原因统计", Counter(row[1] for row in py if row[1]))
    if changes:
        raise AssertionError(f"前 10 个差异序号 {changes[:10]}")


if __name__ == "__main__":
    main()
