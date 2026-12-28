"""从已核对的两局友人场录像抽取训练用手牌。禁止把同一段录像作为独立测试集。

帧号从零开始，手牌列号从左往右由 1 开始。每张图均为原片标准化后直接裁出的
71 × 45 BGR 像素，悬停牌仅恢复纵向位置。牌名取自时间标注和实际舍牌顺序。
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handlayout import HAND, DRAWS, _side_positions
from tools.replay_stability import TURNS
from window import load, normalize_client
import vision


VIDEO_SHA256 = "bd2960f5df694ae33fa3e9bffff806ffbea3130b2d6f0148caf762c7fe865630"
# 每巡仍能看清出牌前布局的最后采样点。预留一秒理牌后才检查余牌。
LAST = (1326, 1608, 1950, 2358, 2778, 3042, 3294, 3774, 4200, 4758, 5178, 5466,
        5730, 5994, 6258, 6642, 6900, 7158, 8436, 8700, 9084, 9498, 9786, 10056,
        10326, 10638, 10974, 11238)
# 根据 900、7800 和 8295 帧分别核对两局换牌前和第二局换牌后的一手。
EXTRA = ((900, 960, "2m6m7m7m4p5p1s4s7s8s9s4z7z"),
         (7800, 7950, "1m7m8m1p2p3p1s4s6s7s5z6z6z"),
         (8250, 8328, "7m8m1p2p3p4s6s7s2z4z6z6z7z"))
# 第 4320、4326、4332 帧首列的绿色光标覆盖了三万的部分数字。
# 4290 和 4338 两帧首列清楚，且这段时间没有再次出牌或理牌。三张仅作
# 有上下文确认的训练样本，不能作为对孤立遮挡图直接放行的依据。
OCCLUDED = {f"client:{i}:1": "3m" for i in (4320, 4326, 4332)}


def split(text):
    return [text[i:i+2] for i in range(0, len(text), 2)]


def intervals():
    for start, end, text in EXTRA:
        yield start, end, split(text), False
    for (start, end, code, text), last in zip(TURNS, LAST, strict=True):
        hand = split(text)
        yield start, last, hand, start not in (8340, 9450)
        rest = hand.copy()
        rest.remove(code)
        rest.sort(key=lambda label: ("mpsz".index(label[1]), label[0]))
        yield last+60, end-6, rest, False


def video_frames(path, selected):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    if digest.hexdigest() != VIDEO_SHA256:
        raise ValueError("原片与帧号标注不匹配")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE, cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 13810:
            raise ValueError("需要原始 13810 帧录像")
        for i in range(max(selected)+1):
            if not cap.grab():
                raise ValueError(f"第 {i} 帧解码失败")
            if i in selected:
                ok, raw = cap.retrieve()
                if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i+1:
                    raise ValueError(f"第 {i} 帧定位失败")
                frame = normalize_client(raw)
                yield i, frame, vision.own(frame)
    finally:
        cap.release()


def face_score(tile, expected, samples):
    """只核对已标注牌是否可见。禁止用模板预测更换标签。"""
    core = tile[5:-6, 4:-4]
    b, g, r = cv2.split(core)
    light = cv2.min(cv2.min(b, g), r)
    if light.mean() < 110 or (light >= 245).mean() > .29:
        return None
    if expected == "5z":
        if light.mean() < 192 or light.std() > 9:
            return None
        return 1.
    score = max(cv2.matchTemplate(tile[3:-4, 2:-2], target, cv2.TM_CCOEFF_NORMED).max()
                for target in samples[expected])
    return float(score) if score >= .70 else None


def collect(frames, selected):
    labels = {name for _, _, hand, _ in intervals() for name in hand}
    samples = {k: [load(p)[5:-6, 4:-4] for p in (ROOT / "samples" / "tiles").glob(f"{k}*.png")]
               for k in labels}
    seen = defaultdict(list)
    kinds = Counter()
    sources, images, names = [], [], []
    for i, frame, own in frames:
        if i not in selected:
            continue
        hand, draw = selected[i]
        if draw and not own:
            continue
        count = len(hand)
        xs = HAND[:count-1] + [DRAWS[(14-count)//3]] if draw else HAND[:count]
        centers, lifts = _side_positions(frame, xs)
        if np.any(abs(centers-np.array(xs)) > 2) or np.any(lifts < 0):
            continue
        crops = [frame[469-y:540-y, x-22:x+23] for x, y in zip(centers, lifts)]
        scores = [face_score(c, label, samples) for c, label in zip(crops, hand)]
        if scores.count(None) > 1:
            continue
        for col, (tile, label, height, score) in enumerate(zip(crops, hand, lifts, scores), 1):
            if score is None:
                continue
            core = tile[5:-6, 4:-4]
            shine = (core.min(axis=2) >= 240).sum()
            kind = ("悬停" if height else "落下") + ("反光" if shine >= 60 else "亮点" if shine >= 12 else "普通")
            key = label, kind
            # 同种手牌和状态中剔除近重复画面，限制常见牌占比。
            if len(seen[key]) >= 12 or any(cv2.absdiff(core, prev).mean() < 1.7 for prev in seen[key]):
                continue
            seen[key].append(core.copy())
            kinds[kind] += 1
            images.append(tile.copy())
            names.append(label)
            sources.append(f"client:{i}:{col}")
    print("状态", dict(kinds))
    print("牌种", dict(sorted(Counter(names).items())))
    missing = labels - set(names)
    if missing:
        raise ValueError(f"标注中有未采集的牌种 {sorted(missing)}")
    return dict(images=np.stack(images), labels=np.array(names), sources=np.array(sources))


def schedule():
    return {i: (hand, draw) for start, end, hand, draw in intervals()
            for i in range(start, end+1) if i % 6 == 0}


# 裁片的牌名依赖录屏时间段与标注对齐。先核对导出的样本，再用它们训练分类器。
def audit(data, output):
    labels = dict(zip(data["sources"].tolist(), data["labels"].tolist(), strict=True))
    if any(labels.get(source) != name for source, name in OCCLUDED.items()):
        raise ValueError("局部遮挡样本发生变化，请重新核对原片")
    # 在本次抽取的时间区间里，换牌画面不计宝牌。首局指示牌为六索，
    # 第二局一筒，加杠后又翻出八索。后者对应的九索没有在我方手中出现。
    dora = {code: [k for k, label in labels.items()
                   if label == code and first <= int(k.split(":")[1]) < end]
            for code, first, end in (("7s", 1280, 7250), ("2p", 8250, 11340), ("9s", 9100, 11340))}
    record = {
        "video_sha256": VIDEO_SHA256,
        "samples": len(labels),
        "counts": dict(sorted(Counter(labels.values()).items())),
        "visible_dora": dora,
        "training_only_occluded": OCCLUDED,
        "review": "第 4320、4326、4332 帧首列有绿色光标。以 4290、4338 两侧清晰帧确认三万，仅作训练样本。",
    }
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"含局部遮挡且由前后画面核对的样本 {len(OCCLUDED)} 张")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "hand_model" / "train_video.npz")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    selected = schedule()
    data = collect(video_frames(args.video, selected), selected)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    audit(data, args.output.with_suffix(".audit.json"))
    np.savez_compressed(args.output, **data)
    print(f"已写入 {len(data['labels'])} 张实拍训练样本至 {args.output}")
