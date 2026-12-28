"""逐帧重建实战截图的桌面观察和自动牌位，用人工标注验收。无输入设备。"""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hand_model import deployed
import play_read
from position_ai import Feed
from river_log import Journal
from table_read import TableReader
import vision
from window import load


# 以清单中的人工标签作参照。逐帧保留桌面状态，才能发现定位偏差是否延续到后一次读牌。
def replay(manifest):
    rows = json.loads(manifest.read_text("utf-8-sig"))
    folder = (ROOT / rows[0]["file"]).parent
    paths = sorted(folder.glob("*.jpg"))
    if paths != [ROOT / r["file"] for r in rows]:
        raise ValueError("原图与逐帧标注不符")
    with (folder/"events.csv").open(encoding="utf-8-sig") as f:
        rounds = [(float(r["elapsed_s"]), int(r["info"])) for r in csv.DictReader(f)
                  if r["event"] == "round_start"]
    with TemporaryDirectory() as tmp:
        journal = Journal(tmp)
        previous = None
        for path, row in zip(paths, rows):
            at = float(path.name.split("_")[0])
            number = max((r for r in rounds if r[0] <= at), default=(0, 1))[1]
            if number != previous:
                reader, feed = TableReader(shura=True), Feed(track_passes=True)
                previous = number
            frame = load(path)
            if vision.controls(frame) and not vision.exchange(frame):
                rivers = reader.read(frame)
                journal.update(number, at, rivers, reader.extra, reader.status)
                feed.publish(journal, frame, reader, at)
            position = feed.read(number, at)
            indicators = position.indicators if position else ()
            opts = play_read.buttons(frame, include_pon=True)
            if set(opts) & {"chi", "pon"}:
                image, xs = play_read.offer_layout(frame)
            else:
                image, xs = play_read.drawn_layout(frame, packed=(1, 2, 4, 5, 7, 8, 10, 11, 13, 14))
            old = play_read.hand(image, xs, verify=True) if xs else ()
            new = play_read.hand(image, xs, indicators=indicators) if xs else ()
            # 只在识别完成后比较标签。换牌多张同时抬起时坐标不属于单张悬停布局。
            match = (row["hand"] and not row.get("raised_xs") and len(xs) == len(row["xs"])
                     and all(abs(x-y) <= 3 for x, y in zip(xs, row["xs"])))
            def status(labels):
                if not row["hand"] or row.get("raised_xs"):
                    return "excluded"
                if not match:
                    return "layout"
                if any(t != "?" and t != expected for t, expected in zip(labels, row["hand"])):
                    return "wrong"
                return "unknown" if "?" in labels else "exact"
            yield dict(file=row["file"], indicators=" ".join(indicators), xs=" ".join(map(str, xs)),
                       options=" ".join(opts), old=" ".join(old), new=" ".join(new),
                       kind=row["kind"], offer=row.get("offer", ""), expected=" ".join(row["hand"]),
                       legacy=status(old), assisted=status(new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"out/hand_model/rebuilt.csv")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = deployed()
    if model is None:
        raise RuntimeError("请先安装待验证模型")
    rows = [r for m in args.manifests for r in replay(m)]
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("原图", len(rows), "含当时已确认的指示牌", sum(bool(r["indicators"]) for r in rows))
    for label, group in (("全部", rows), ("摸牌", [r for r in rows if r["kind"] == "draw"]),
                         ("提示", [r for r in rows if r["offer"]])):
        print(label, {k: dict(Counter(r[k] for r in group)) for k in ("legacy", "assisted")})
    if model.disabled or any(r["assisted"] == "wrong" or
                             (r["legacy"] == "exact" and r["assisted"] != "exact") for r in rows):
        raise SystemExit("模型停用、实际牌位有错认或出现整手回退")


if __name__ == "__main__":
    main()
