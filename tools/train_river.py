"""离线重建 river.onnx。训练专用 torch CPU、onnx 不属于运行依赖。"""

import hashlib
import os
import sys
from pathlib import Path
from zipfile import ZipFile

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
LABELS = [f"{n}{s}" for s in "mpsz" for n in range(1, 8 if s == "z" else 10)] + ["0m", "0p", "0s"]
PACK_SHA = "c9c225c2d5312e801c4c7f7888e1afafc7913ceb7ab96fab9fef3fe3ade341f9"


def samples(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PACK_SHA:
        raise ValueError("请使用说明中的 cvmaj 样本版本")
    data = []
    labels = []

    def add(label, buf, own=False):
        a = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if own:
            a = a[6:70]
        data.append(cv2.resize(a, (24, 32), interpolation=cv2.INTER_AREA))
        labels.append(LABELS.index(label))

    with ZipFile(archive) as z:
        for path in sorted(z.namelist()):
            label = Path(path).parent.name
            if "/label/" in path and path.endswith(".png") and label in LABELS:
                add(label, z.read(path))
    for path in sorted((ROOT / "samples" / "tiles").glob("*.png")):
        add(path.stem.split("_")[0], path.read_bytes(), True)
    images = torch.from_numpy(np.array(data)).permute(0, 3, 1, 2).float()
    return (220 - images) / 150, torch.tensor(labels)


# 训练增强用于模拟牌河小图的外观变化。标签仍来自原样本，增强图不能充当独立实战验收素材。
def augment(images):
    n = len(images)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0].uniform_(0.90, 1.17)
    theta[:, 1, 1].uniform_(0.87, 1.18)
    theta[:, 0, 1].uniform_(-0.10, 0.10)
    theta[:, 1, 0].uniform_(-0.05, 0.05)
    theta[:, 0, 2].uniform_(-0.17, 0.17)
    theta[:, 1, 2].uniform_(-0.17, 0.17)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    x = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    low = F.interpolate(x, (16, 12), mode="bilinear", align_corners=False)
    mix = torch.rand(n, 1, 1, 1) * 0.95
    x = x * (1 - mix) + F.interpolate(low, (32, 24), mode="bilinear", align_corners=False) * mix
    x = x * torch.empty(n, 1, 1, 1).uniform_(0.68, 1.15)
    x += torch.empty(n, 1, 1, 1).uniform_(-0.06, 0.23) + torch.randn(n, 3, 1, 1) * 0.035
    x += torch.randn_like(x) * 0.03
    # 牌缝、牌背和桌布不作为字形的依据。
    x[:, :, :2, :] = 0
    x[:, :, -2:, :] = 0
    x[:, :, :, :2] = 0
    x[:, :, :, -2:] = 0
    return x


def train(path):
    torch.set_num_threads(3)
    torch.manual_seed(427)
    x, y = samples(path)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(384, 80),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(80, len(LABELS)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1400, eta_min=0.0003)
    weights = 1 / torch.bincount(y)[y].float()
    for i in range(1400):
        ids = torch.multinomial(weights, 96, replacement=True)
        logits = net(augment(x[ids]))
        loss = F.cross_entropy(logits, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if i % 250 == 0:
            print(i, round(loss.item(), 4), flush=True)
    net.eval()
    torch.onnx.export(
        net,
        x[:1],
        str(ROOT / "models" / "river.onnx"),
        opset_version=13,
        input_names=["tiles"],
        output_names=["scores"],
        dynamic_axes={"tiles": {0: "batch"}, "scores": {0: "batch"}},
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        data = Path(sys.argv[2]).read_bytes()
        if (
            hashlib.sha256(data).hexdigest()
            != "6d81971d9fa1b71503c9ee0fed1852fc27783fb51b05b12396d1d1aa8011f9af"
        ):
            raise ValueError("需要 cvmaj 原始 ingame01.png")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(frame[209:357, 528:752], cv2.COLOR_BGR2GRAY)
        hud = cv2.cvtColor(frame[89:128, 8:213], cv2.COLOR_BGR2GRAY)
        np.savez_compressed(ROOT / "models" / "river_anchor.npz", gray=gray, hud=hud)
