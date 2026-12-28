"""只读本机实战截图和修复前的悬停样本清单。所有亮度、遮挡实验均在内存进行。"""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_read import drawn_layout, hand, layout
from turn_guard import Discard, align_hover, hover_lifts
from web_window import normalize
from window import load


def historical(source, manifest):
    with manifest.open(encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 67
    changed = already_unknown = affected = 0
    for item in records:
        path = source / item["folder"] / item["frame"]
        frame = load(path)
        x = int(item["x"])
        tile = item["original_read"]
        already_unknown += tile == "?"
        assert hand(align_hover(frame, x), [x]) == (tile,), path
        if tile != item["read_if_bottom_128"]:
            affected += 1
        for brightness in (24, 104, 105, 128, 159, 220, 255):
            sample = frame.copy()
            sample[515:518, x-15:x+16] = brightness
            result = hand(align_hover(sample, x), [x])
            assert result == (tile,), (path.name, x, brightness, result)
            if brightness == 128 and item["read_if_bottom_128"] != result[0]:
                changed += 1
    assert changed == affected == 19
    print(f"Historical positions {len(records)}, brightness comparisons {len(records)*7}, "
          f"restored {changed}, originally unknown {already_unknown}")


# 这里人为改变样本条件以探测复核边界。统计时与未经处理的历史截图分开解释。
def boundary(screenshot):
    frame = normalize(load(screenshot))
    xs = layout(frame)
    labels = hand(frame, xs)
    assert len(xs) == 14 and labels[2:5] == ("4p",)*3
    total = 0
    for x in (218, 219, 264, 309):
        index = min(range(14), key=lambda i: abs(xs[i]-x))
        centers = list(xs)
        centers[index] = x
        plan = Discard(tuple(centers), labels, x)
        for covered in (False, True):
            for brightness in (24, 104, 105, 128, 159, 195, 228, 255):
                test = frame.copy()
                col = slice(x-22, x+23)
                test[438:514, col] = frame[461:537, col]
                if covered:
                    test[438:450, col] = frame[438:450, 197:242]
                test[515:518, col] = brightness
                assert hover_lifts(test, x)[0] == 23
                assert plan.matches(test), (x, covered, brightness, plan.mismatch(test))
                total += 1
    print(f"Simulated hover checks on a real screenshot {total}")
    # 交叉变更称号下沿、称号亮度、牌背顶边与桌布。手牌与点击复核分别检查。
    plan = Discard(tuple(xs), labels, xs[2])
    x = plan.pick
    col = slice(x-22, x+23)
    total = 0
    for edge, title, back, cloth in product(
            (444, 447, 450, 451, 452), (22, 100, 170, 226),
            ((65, 65, 65), (20, 180, 240), (220, 180, 160)), (24, 105, 159, 225)):
        test = frame.copy()
        test[438:514, col] = frame[461:537, col]
        test[515:518, col] = cloth
        test[441:446, x-21:x+22] = back
        test[436:edge, x-21:x+22] = title
        adjusted, centers = drawn_layout(test)
        assert centers and hand(adjusted, centers) == labels, (edge, title, back, cloth)
        assert plan.matches(test), (edge, title, back, cloth, plan.mismatch(test))
        total += 1
    print(f"Mixed nameplate, tile edge and cloth simulations {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("screenshot", type=Path)
    args = parser.parse_args()
    historical(args.source, args.manifest)
    boundary(args.screenshot)
