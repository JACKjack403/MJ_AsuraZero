"""本地决策记录与离线重算。输入只来自策略快照，不读屏幕，不发送操作。"""

import argparse
import json
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from time import perf_counter

from decision_core import Ready, Request, Table, engine_for
from table_state import Position, Rival


def selection(action):
    data = {"kind": action.kind}
    if action.decision:
        data["index"] = action.decision.index
    if action.call:
        data["meld"] = list(action.call.meld)
    if action.picks:
        data["picks"] = list(action.picks)
    return data


class DecisionLog:
    def __init__(self, path, *, zero=None):
        self.path = path
        self.zero = perf_counter() if zero is None else zero
        self.disabled = False

    def __call__(self, request, result):
        if self.disabled:
            return
        try:
            snapshot = asdict(request)
            snapshot["table"]["pons"] = sorted(request.table.pons)
            entry = {
                "schema": 1,
                "elapsed_s": round(perf_counter() - self.zero, 3),
                "request": snapshot,
                "requested_version": result.requested_version,
                "version": result.version,
                "fallback": result.fallback,
                "budget_ms": round(result.budget_ms, 3),
                "elapsed_ms": round(result.elapsed_ms, 3),
                "action": selection(result.action),
            }
            call = result.action.call
            if result.action.comparison:
                entry["call_comparison"] = dict(result.action.comparison)
            if call and call.plan:
                # 单独保存预案，旧记录的动作比对和实测出牌评估保持原义。
                entry["call_plan"] = call.plan.summary()
            d = result.action.decision
            if d:
                entry["evaluation"] = {
                    "tile": request.table.hand[d.index],
                    "shanten": d.shanten,
                    "copies": d.copies,
                    "furiten": d.furiten,
                    "score": d.score,
                    "danger": d.danger,
                    "future": d.future,
                    "fold": d.fold,
                    "plan": d.plan.summary() if d.plan else None,
                    "forecast": d.forecast.summary() if d.forecast else None,
                }
            line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        except (OSError, TypeError, ValueError):
            # 目录不可写或数据无法编码时，本局停记，避免每次决策反复重试。
            self.disabled = True


def _freeze(value):
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return {k: _freeze(v) for k, v in value.items()}
    return value


# JSON 会把元组保存为列表。复盘前要还原决策快照中的集合和嵌套类型，避免比较或缓存键失效。
def restore(entry):
    if entry["schema"] != 1:
        raise ValueError("未知决策记录版本")
    request = _freeze(entry["request"])
    table = request["table"]
    table["pons"] = frozenset(table["pons"])
    p = table["position"]
    if p is not None:
        p["rivals"] = tuple(Rival(**r) for r in p["rivals"])
        table["position"] = Position(**p)
    request["table"] = Table(**table)
    if request["ready"] is not None:
        request["ready"] = Ready(**request["ready"])
    return Request(**request)


# 只重算已记录的策略请求。这里没有屏幕、鼠标或按下前的复核信息，不能据此判断操作是否成功。
def replay(entry, engine=None):
    request = restore(entry)
    if engine is None:
        engine = engine_for(request.table.level)
    if entry["fallback"]:
        request = replace(request, deep=False)
    deadline = perf_counter() + entry["budget_ms"] / 1000
    return engine.resolve(request, deadline=deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=50, help="最多重算的条数，默认 50")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit 必须为正数")
    total = changed = 0
    with args.path.open(encoding="utf-8") as stream:
        for total, line in enumerate(islice(stream, args.limit), 1):
            try:
                entry = json.loads(line)
                actual = selection(replay(entry).action)
                expected = entry["action"]
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                parser.error(f"第 {total} 行无法读取，{exc}")
            if actual != expected:
                changed += 1
                print(f"第 {total} 行，原选择 {expected}，重算 {actual}")
    print(f"共重算 {total} 条，动作一致 {total - changed} 条，差异 {changed} 条。")


if __name__ == "__main__":
    main()
