"""从早期实战截图中提取训练裁片。只读列明的来源，较晚的两场整场留出。"""

from collections import Counter, defaultdict
from pathlib import Path
import json
import os
import sys

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from faces import FaceReader, crops
from play_read import drawn_layout, offer_layout
from table_read import dora_for
import vision
from window import load

OUT = ROOT / "out" / "hand_model"
TILES = ROOT / "samples" / "tiles"
TRAIN = ("114306", "114341", "114410", "114430", "114629", "114636", "114753",
         "114909", "114926", "115043", "153758", "154121", "154651", "154732",
         "155048", "155053", "155106", "155111")
RED_MAN = ("143251",)


# 按实战来源保留整场留出集，避免把同一手牌相邻帧分散到训练与验收两边。
def extract(times, name):
    legacy = FaceReader(TILES)
    refs = defaultdict(list)
    for f in sorted(TILES.glob("*.png")):
        refs[f.stem.split("_")[0]].append(cv2.blur(load(f), (3, 3))[10:-10, 6:-6])
    samples, sources, labels, bonus = [], [], [], []
    counts = Counter()
    diversity = defaultdict(list)
    for stamp in times:
        folder, = (ROOT / "out").glob(f"run_20261222_{stamp}_*")
        journal = folder / "river_events.jsonl"
        events = [json.loads(line) for line in journal.read_text("utf-8-sig").splitlines()] if journal.exists() else []
        changes = [(e["seconds"], [dora_for(c) for c in e.get("value", [])])
                   for e in events if e["event"] in ("round_start", "dora_indicators")]
        for path in sorted(folder.glob("*.jpg")):
            a = load(path)
            if not vision.controls(a) or vision.choosing_discard(a) or vision.exchange(a):
                continue
            b, xs = drawn_layout(a)
            if not xs:
                b, xs = offer_layout(a)
            if len(xs) < 4:
                continue
            pieces = crops(b, xs)
            at = float(path.name.split("_")[0])
            dora = next((names for t, names in reversed(changes) if t <= at), ())
            # 弱标注只用于训练。只取和原始样本对齐、可辨的牌，不靠模型预测测试真值。
            for idx, (piece, label) in enumerate(zip(pieces, legacy.read(pieces))):
                if label not in refs or counts[label] >= 100:
                    continue
                key = cv2.resize(piece[5:-5, 3:-3], (10, 15), interpolation=cv2.INTER_AREA)
                bank = diversity[label]
                if any(cv2.norm(key, other, cv2.NORM_L1) < 1.8 * key.size for other in bank):
                    continue
                if label == "5z":
                    if piece[6:-6, 5:-5].std() > 7:
                        continue
                else:
                    area = cv2.blur(piece, (3, 3))[6:-6, 2:-2]
                    score = max(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED).max() for ref in refs[label])
                    if score < .89:
                        continue
                bank.append(key)
                samples.append(piece.copy())
                labels.append(label)
                sources.append(f"{folder.name}/{path.name}:{idx}")
                counts[label] += 1
                bonus.append(label.replace("0", "5") in dora)
    if not samples:
        raise ValueError("无可用训练图片")
    np.savez_compressed(OUT / name, images=samples, labels=labels, sources=sources, bonus=bonus)
    print(name, len(samples), sorted(counts.items()), flush=True)
    print("indicator bonus", Counter(l.replace("0", "5") for l, d in zip(labels, bonus) if d), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    extract(TRAIN, "train_screens.npz")
    extract(RED_MAN, "train_red.npz")
