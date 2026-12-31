"""按原始顺序复读本机录像或截图，严格对照每一帧的公开牌桌读数。"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from table_read import TableReader


def frames(path):
    if path.is_dir():
        for file in sorted(path.glob("*_frame.jpg")):
            image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(file)
            yield image
        return
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE,
        cv2.CAP_PROP_N_THREADS, 2,
    ])
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not video.isOpened() or count <= 0:
            raise ValueError("无法确定完整录像长度")
        for index in range(count):
            ok, image = video.read()
            if not ok:
                raise ValueError(f"第 {index} 帧提前结束")
            yield image
        if video.read()[0]:
            raise ValueError("实际帧数多于录像声明")
    finally:
        video.release()


def fingerprint(image, reader, rows):
    # 不把牌面、截图和点数写入基准文件。原图和完整读数一起比对，帧序也不能变。
    payload = (reader.status, reader.board, rows, reader.extra, reader.frame_notes,
               sorted(reader.effects.hidden))
    digest = sha256(image)
    digest.update(json.dumps(payload, sort_keys=True, default=repr).encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--save", type=Path)
    action.add_argument("--compare", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    expected = args.compare.read_text(encoding="ascii").splitlines() if args.compare else []
    reader = TableReader(shura=True)
    states, times, actual = Counter(), [], []
    cpu = 0.
    for image in frames(args.source):
        t, c = perf_counter(), process_time()
        rows = reader.read(image)
        cpu += process_time() - c
        times.append((perf_counter() - t) * 1000)
        states[reader.status] += 1
        actual.append(fingerprint(image, reader, rows))
        if len(times) % 1000 == 0:
            print(len(times), states, flush=True)
    if not actual or not states["visible"]:
        raise ValueError("未识别到有效牌桌")
    print(len(times), states, "CPU seconds", round(cpu, 3), "mean/median/p95 ms",
          np.round([np.mean(times), np.median(times), np.percentile(times, 95)], 3))
    if args.save:
        with args.save.open("x", encoding="ascii") as stream:
            stream.writelines(key + "\n" for key in actual)
    else:
        if len(expected) != len(actual):
            raise AssertionError((len(expected), len(actual)))
        changed = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
        print("changed frames", len(changed))
        if changed:
            raise AssertionError(changed[:20])


if __name__ == "__main__":
    main()
