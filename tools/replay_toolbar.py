"""只读实图和原片验证入桌判定。用法见 docs/TESTING.md，不启动游戏或发送输入。"""

import argparse
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import play_read
import vision
import web_window
from handlayout import HAND
from web_layout import DEFAULT, TableLayout
from window import load, normalize_client


def screenshot(path):
    # 19:04 的桌面截图只露出游戏左侧。按 125% 原生显示复现旧抓图假设。
    # 右侧未见区域始终留黑，禁止推断缺失牌或由此授权出牌。
    image = load(path)
    if image.shape[:2] != (1027, 2401):
        raise ValueError("需要 19:04 的蓝色牌背原始桌面截图")
    view = np.zeros((720, 1152, 3), np.uint8)
    view[:, :880] = cv2.resize(image[123:1023, 3:1103], (880, 720), interpolation=cv2.INTER_AREA)
    raw = web_window.normalize(view)
    layout = TableLayout()
    frame = layout.align(raw)
    print("raw", vision.toolbar(raw), round(vision.score(raw, "toggle", 7, 271), 3))
    print("aligned", layout.mapping, round(vision.score(frame, "toggle", 7, 271), 3))
    assert layout.mapping != DEFAULT and not layout.uncertain
    assert vision.controls(frame) and vision.own(frame)
    assert vision.switches(frame) == [True, False, False, False]
    assert vision.room_kind(frame) == vision.MATCH_ROOM
    labels = play_read.hand(frame, HAND[:12])
    assert labels == tuple("2m 4m 6m 2s 2s 7s 8s 8s 9s 1z 1z 1z".split()), labels
    assert not play_read.layout(frame)
    assert not play_read.layout(frame, packed=(1, 2, 4, 5, 7, 8, 10, 11, 13, 14))
    print("12 visible faces matched, incomplete hand rejected")


# 历史素材用于核对何时能认定已入桌。不能把画面上出现工具栏单独视为可执行操作。
def history(folder):
    counts = Counter()
    for run in sorted(folder.glob("run_*")):
        layout = TableLayout()
        for path in sorted(run.glob("*.jpg")):
            raw = load(path)
            if raw.shape[:2] != (562, 918):
                continue
            old = sum(x is not None for x in vision.switches(raw)) >= 3 and (
                vision.score(raw, "toggle", 7, 271) > .56 or vision.exchange(raw))
            frame = layout.align(raw)
            found = vision.controls(frame) and not layout.uncertain
            counts[old, found] += 1
            if old != found or layout.mapping != DEFAULT:
                print(run.name, path.name, old, found, layout.mapping)
    print("saved frames (standard bar, aligned bar)", counts)
    assert sum(counts.values()) and not counts[True, False]


def loading(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE, cv2.CAP_PROP_N_THREADS, 3])
    layout = TableLayout()
    count = 0
    try:
        if not cap.isOpened() or (cap.get(3), cap.get(4), cap.get(7)) != (2560, 1510, 403):
            raise ValueError("需要同一场对局前的加载和大厅录像")
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            frame = layout.align(normalize_client(raw))
            assert not vision.controls(frame), count
            assert layout.mapping == DEFAULT, count
            count += 1
    finally:
        cap.release()
    assert count == 403, count
    print(count, "loading and lobby frames, no toolbar detected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--loading", type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("请指定截图、日志目录或大厅录像")
    if args.screenshot:
        screenshot(args.screenshot)
    if args.history:
        history(args.history)
    if args.loading:
        loading(args.loading)
