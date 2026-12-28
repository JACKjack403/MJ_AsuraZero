"""独立牌河采集，仅截图，不激活窗口，不调用对局助手。"""

import os

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import vision
from river import SEATS
from river_log import Journal, describe
from table_read import TableReader
from window import OUT, Halt, Window, load


def tile_name(code):
    if code == "?":
        return "未知"
    number, suit = code
    if suit == "z":
        return ("东", "南", "西", "北", "白", "发", "中")[int(number) - 1]
    rank = "赤五" if number == "0" else "一二三四五六七八九"[int(number) - 1]
    return rank + {"m": "万", "p": "筒", "s": "索"}[suit]


SEAT_NAMES = dict(zip(SEATS, ("上家", "对家", "下家", "自家")))
KINDS = {"chi": "吃", "pon": "碰", "daiminkan": "大明杠", "kakan": "加杠", "ankan": "暗杠"}


def summary(data, confirmed=None):
    for seat, name in SEAT_NAMES.items():
        if seat in data.get("obscured", ()):
            print(f"{name}  特效遮挡，暂缓读取")
            continue
        row = data["seats"][seat]
        names = [
            tile_name(t) + ("（横）" if i in row["sideways"] else "")
            for i, t in enumerate(row["tiles"], 1)
        ]
        print(f"{name}  {len(names):2d} 张  {' '.join(names) or '—'}")
        info = data.get("melds", {}).get(seat)
        if info:
            groups = []
            for g in info["groups"]:
                tiles = " ".join(
                    "背面" if t == "?" and g["kind"] == "ankan" else tile_name(t)
                    for t in g["tiles"]
                )
                groups.append(f"{KINDS[g['kind']]}（{tiles}）")
            if not info["complete"]:
                groups.append("部分未识别")
            if groups:
                print("    副露及杠  " + "  ".join(groups))

    def names_for(codes):
        return "、".join(map(tile_name, codes)) if codes else "未识别"

    print(
        "宝牌指示牌", names_for(data.get("dora_indicators")), "  宝牌", names_for(data.get("dora"))
    )
    if data.get("shura"):
        result = (data if confirmed is None else confirmed).get("retirement", {})
        seats = "、".join(SEAT_NAMES[s] for s in result.get("retired_seats", []))
        count = result.get("retired_count")
        source = {
            "scores": "点数变化",
            "markers": "画面标记估计",
            "mixed": "标记与点数综合估计",
            "opening": "开局",
            "partial": "部分座位已确认",
        }.get(result.get("source"), "待确认")
        print("修罗之战  退场", f"{count} 人" if count is not None else "未知", source, seats)
    if data["over_four"]:
        print("疑似误读，同一牌超过四张", "、".join(map(tile_name, data["over_four"])))


# 独立观察只采集牌桌公开信息。输出中的观察值可能仍在确认，分析时需与已确认结果区分。
def live(folder):
    window = Window()
    reader = TableReader()
    journal = Journal(folder)
    print("只读观察牌桌。请在 30 秒内切到雀魂牌桌，F12、Esc 或切出窗口即可停止。", flush=True)
    start = monotonic()
    while not window.focused():
        window.check_cancel()
        if monotonic() - start > 30:
            raise Halt("未等到雀魂窗口")
        sleep(0.2)
    number = 1
    exchanging = False
    saw_board = False
    while True:
        frame = window.frame()
        now = monotonic() - start
        if vision.exchange(frame):
            if not exchanging and saw_board:
                number += 1
                reader = TableReader()
            exchanging = True
            data = None
        else:
            data = reader.read(frame)
            if data is not None:
                exchanging = False
                saw_board = True
        journal.update(
            number,
            now,
            data,
            reader.extra if not exchanging else None,
            reader.status if not exchanging else "exchange",
        )
        if journal.last_written == now:
            if data is not None:
                print(f"第 {number} 小局   {now:.1f} 秒")
                summary(describe(data, reader.extra), journal.table.confirmed)
            elif reader.status == "effect" and not exchanging:
                print("特效遮挡，保留上一次确认结果。")
            else:
                print("等待可识别的计分盘和牌河…")
        sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image", nargs="?", type=Path, help="一张完整牌桌截图，不传则只读观察前台雀魂"
    )
    args = parser.parse_args()
    folder = OUT / datetime.now().strftime("observe_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("记录目录", folder, flush=True)
    if args.image is None:
        live(folder)
        return
    frame = load(args.image)
    if frame is None:
        raise SystemExit("无法读取图片")
    reader = TableReader()
    rivers = reader.read(frame)
    if rivers is None:
        if reader.status == "effect":
            raise SystemExit("特效遮挡，请选用动画结束后的截图。")
        raise SystemExit("无法定位计分盘，请使用无遮挡的完整牌桌截图。")
    result = describe(rivers, reader.extra)
    summary(result)
    (folder / "rivers.json").write_text(
        json.dumps(
            {"status": "single_image", "observed": result, "confirmed": None},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    try:
        main()
    except (Halt, KeyboardInterrupt) as exc:
        print("观察结束", exc)
