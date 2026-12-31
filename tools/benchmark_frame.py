"""在标注截图上对照同帧重复判断与手牌预处理。仅测指定函数组合，不推断整局速度。"""

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
from unittest.mock import patch

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import background_options
import end_text
import frame_reuse
import hand_model
from tools.benchmark_hand import frames
import vision


def inspect(image):
    # 模拟 Match 与 Session 两层在同一张图上复核左栏、弹窗和换牌状态。
    with frame_reuse.captured(image), frame_reuse.step(image, enabled=background_options.ENABLED) as frame:
        return tuple((vision.controls(frame), end_text.dialog_bounds(frame), vision.exchange(frame))
                     for _ in range(2))


def main(manifests):
    cv2.setNumThreads(1)
    model = hand_model.deployed()
    if model is None:
        raise RuntimeError("手牌模型不可用")
    times = {name: [[], []] for name in ("checks", "features")}
    cpu = {name: [0., 0.] for name in times}
    tiles = 0
    for index, row in enumerate(item for manifest in manifests for item in frames(manifest)):
        frame, pieces = row["frame"], row["pieces"]
        tiles += len(pieces)
        results = []
        for mode in ((0, 1) if index % 2 else (1, 0)):
            with patch.object(background_options, "ENABLED", bool(mode)):
                values = []
                for name, read, source in (("checks", inspect, frame),
                                           ("features", hand_model.features, pieces)):
                    if name == "features" and not pieces:
                        continue
                    c, t = process_time(), perf_counter()
                    value = read(source)
                    elapsed = perf_counter() - t
                    cpu[name][mode] += process_time() - c
                    times[name][mode].append(elapsed * 1000)
                    if name == "features":
                        values.extend((value.tobytes(), model.predict(pieces)))
                    else:
                        values.append(value)
                results.append(values)
        if results[0] != results[1]:
            raise AssertionError(f"第 {index+1} 张截图的识别、模型输入或预测有差异")
    if not tiles:
        raise ValueError("没有标注的手牌")
    print("identical tiles and confidence", tiles)
    for name in times:
        for mode, label in enumerate(("before", "after")):
            ms = times[name][mode]
            print(name, label, len(ms), "mean/p50/p95 ms",
                  np.round([np.mean(ms), *np.percentile(ms, [50, 95])], 4),
                  "CPU s", round(cpu[name][mode], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    main(parser.parse_args().manifests)
