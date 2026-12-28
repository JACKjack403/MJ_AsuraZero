"""对保存的实战截图按时间逐帧验收。位置来自人工标注，未标注手牌的帧同样写入清单。"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discard_priority import reader
from faces import crops
from hand_model import HandModel, NAMES, dora_hints, initial_read, deployed, MODEL


def frames(manifest):
    rows = json.loads(manifest.read_text("utf-8-sig"))
    folder = (ROOT / rows[0]["file"]).parent
    if [ROOT/r["file"] for r in rows] != sorted(folder.glob("*.jpg")):
        raise ValueError(f"{manifest} 没有按时间覆盖所有原图")
    events = defaultdict(list)
    for line in (folder / "river_events.jsonl").read_text("utf-8-sig").splitlines():
        event = json.loads(line)
        if event["event"] == "dora_indicators":
            events[event["round"]].append((event["seconds"], event["value"]))
    for row in rows:
        path = ROOT / row["file"]
        when = float(path.name.split("_")[0])
        # 仅回放本局当时已确认的牌桌事件，禁用未来信息和跨局缓存。
        indicators = ()
        for t, value in events[row["round"]]:
            if t <= when:
                indicators = tuple(value)
        a = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        pieces = crops(a, row["xs"])
        for x in row.get("raised_xs", []):
            y = row["raised_y"]
            pieces.append(a[y:y+71, x-22:x+23])
        truth = row["hand"] + row.get("raised_hand", [])
        if (len(truth) != len(pieces) or not set(truth).issubset(NAMES[:-1])
                or any(p.shape != (71, 45, 3) for p in pieces)):
            raise ValueError(row["file"])
        yield dict(source=manifest.stem, file=row["file"], round=row["round"], kind=row["kind"],
                   offer=row.get("offer", ""), note=row["reason"], indicators=indicators,
                   truth=truth, pieces=pieces, frame=a)


# 比对不同读取方式时使用同一批裁片。计时结果只代表本机该批输入，不能直接当作整巡响应时间。
def timed(rows, candidate, repeats):
    old = reader()
    methods = {
        "legacy": lambda a, p, d: old.read(p),
        "cnn": lambda a, p, d: [s for s, _ in candidate.predict(p)],
        "review": lambda a, p, d: candidate.read(p, old),
        "assisted": lambda a, p, d: candidate.read(p, old, d),
    }
    if candidate is deployed():
        methods["runtime"] = lambda a, p, d: initial_read(a, p, old, d)
    keys = list(methods)
    valid = [r for r in rows if r["pieces"]]
    for r in valid[:10]:
        for method in methods.values():
            method(r["frame"], r["pieces"], r["indicators"])
    for k in range(repeats):
        for i, r in enumerate(valid):
            offset = (k+i) % len(keys)
            a, p, d = r["frame"], r["pieces"], r["indicators"]
            for key in keys[offset:]+keys[:offset]:
                method = methods[key]
                start = perf_counter_ns()
                found = method(a, p, d)
                ms = (perf_counter_ns()-start)/1e6
                if len(found) != len(p) or found != r.setdefault(key, found):
                    raise ValueError(f"{key} 结果不稳定 {r['file']}")
                r.setdefault(key+"_ms", []).append(ms)
        print(f"{k+1}/{repeats}", flush=True)
    for r in rows:
        del r["pieces"], r["frame"]
        if r["truth"]:
            for key in keys:
                r[key+"_ms"] = round(median(r[key+"_ms"]), 6)
    return keys


def summary(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        if not r["truth"]:
            continue
        all_slots = list(range(len(r["truth"])))
        for name in ("all", r["source"], "kind_"+r["kind"]):
            groups[name].append((r, all_slots))
        if r["offer"]:
            groups["offers"].append((r, all_slots))
        hints = dora_hints(r["indicators"])
        for tile in hints:
            slots = [i for i, t in enumerate(r["truth"]) if t.replace("0", "5") == tile]
            if slots:
                groups["dora_"+tile].append((r, slots))
                groups["dora"].append((r, slots))
    result = {}
    for name, entries in groups.items():
        out = {}
        for key in keys:
            stats = Counter()
            times = []
            for r, slots in entries:
                exact = True
                for i in slots:
                    found = r[key][i]
                    ok = found == r["truth"][i]
                    stats["right" if ok else "unknown" if found == "?" else "wrong"] += 1
                    exact &= ok
                stats["exact"] += exact
                times.append(r[key+"_ms"])
            n = sum(stats[k] for k in ("right", "unknown", "wrong"))
            metrics = dict(n=n, correct=stats["right"], wrong=stats["wrong"], unknown=stats["unknown"],
                           accuracy=round(100*stats["right"]/n, 4))
            if not name.startswith("dora"):
                metrics.update(frames=len(entries), exact=stats["exact"], mean_ms=round(np.mean(times), 4),
                               p50_ms=round(median(times), 4), p95_ms=round(np.percentile(times, 95), 4))
            out[key] = metrics
        result[name] = out
    return result


def run(folder, manifests, repeats):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    model = folder / "hand.onnx"
    data = [r for m in manifests for r in frames(m)]
    candidate = deployed() if MODEL.exists() and MODEL.read_bytes() == model.read_bytes() else HandModel(model)
    if candidate is None:
        raise ValueError("部署模型未成功加载")
    keys = timed(data, candidate, repeats)
    if candidate.disabled:
        raise ValueError("模型在计时期间被停用")
    report = dict(total_frames=len(data), repeats=repeats,
                  sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in [model, *manifests]},
                  groups=summary(data, keys))
    (folder/"comparison.json").write_text(json.dumps(report, indent=2), "utf8")
    with (folder/"frames.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["source", "file", "round", "kind", "offer", "note", "indicators", "truth",
                  *keys, *(key+"_ms" for key in keys)]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for r in data:
            writer.writerow({k: " ".join(v) if isinstance(v, (tuple, list)) else v for k, v in r.items()})
    print(report["groups"]["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"out/hand_model")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("至少测量一次")
    run(args.folder, args.manifests, args.repeats)
