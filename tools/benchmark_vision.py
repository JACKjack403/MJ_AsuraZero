"""相同帧、独立观察状态，每 20 帧交换先后顺序。计时排除解码和摘要比较。"""

import argparse
from collections import Counter
from itertools import count, islice
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
from unittest.mock import patch

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from table_read import TableReader
from tools.verify_vision import frames, fingerprint
import vision_native


def run(source, expected=None):
    cv2.setNumThreads(1)
    if vision_native.COUNTER is None:
        raise RuntimeError("未启用像素库，请先构建并检查 ASURA_BACKGROUND")
    refs = expected.read_text(encoding="ascii").splitlines() if expected else None
    readers = [TableReader(shura=True), TableReader(shura=True)]
    samples = [[], []]
    cpu = [0., 0.]
    states = Counter()
    offset = 0
    for batch_id in count():
        batch = list(islice(source, 5 if batch_id == 0 else 20))
        if not batch:
            break
        reference = None
        for mode in ((0, 1) if batch_id % 2 else (1, 0)):
            reader = readers[mode]
            results = []
            with patch.object(vision_native, "ENABLED", bool(mode)):
                for idx, image in enumerate(batch, offset):
                    start_cpu = process_time()
                    start = perf_counter()
                    rows = reader.read(image)
                    duration = perf_counter() - start
                    used = process_time() - start_cpu
                    if batch_id:
                        cpu[mode] += used
                        samples[mode].append(duration * 1000)
                    if mode:
                        states[reader.status] += 1
                    key = fingerprint(image, reader, rows)
                    if refs is not None and (idx >= len(refs) or key != refs[idx]):
                        raise AssertionError(f"第 {idx+1} 帧，模式 {mode} 与独立基准不符")
                    if reference is not None and key != reference[idx-offset]:
                        raise AssertionError(f"第 {idx+1} 帧读数不同")
                    results.append(key)
            reference = results
        offset += len(batch)
        if not batch_id % 50:
            print(offset, states, flush=True)
    if not samples[0] or not states["visible"] or (refs is not None and offset != len(refs)):
        raise ValueError("帧数不足、没有有效牌桌或未完整复读")
    print("identical frames", offset, states, "external reference", refs is not None)
    for label, times, used in zip(("before", "after"), samples, cpu):
        print(label, len(times), "process CPU s", round(used, 3), "mean/p50/p95/p99 ms",
              np.round([np.mean(times), *np.percentile(times, [50, 95, 99])], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--reference", type=Path, help="可选，verify_vision.py 在旧版生成的逐帧摘要")
    args = parser.parse_args()
    run(frames(args.source), args.reference)
