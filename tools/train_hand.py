"""只读事先划分好的训练裁片，CPU 训练，导出动态批次 ONNX。"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hand_model import NAMES, features
from tools.extract_hand_screens import TRAIN, RED_MAN


def dataset(folder):
    data, names, provenance = [], [], {}
    for file in ("train_video.npz", "train_screens.npz", "train_red.npz"):
        path = folder / file
        with np.load(path, allow_pickle=False) as z:
            images, labels, keys = z["images"], z["labels"].tolist(), z["sources"].tolist()
            if not (len(images) == len(labels) == len(keys) and len(keys)):
                raise ValueError(file)
            if file == "train_video.npz":
                prefixes = ("client:",)
            else:
                prefixes = tuple(f"run_20261222_{s}_" for s in TRAIN + RED_MAN)
            if not all(k.startswith(prefixes) for k in keys):
                raise ValueError("训练来源不在允许的对局清单内")
            data.extend(images)
            names.extend(labels)
            provenance[file] = dict(count=len(keys), labels=dict(Counter(labels)),
                                    sha256=sha256(path.read_bytes()).hexdigest())
    real = Counter(names)
    if set(real) != set(NAMES[:-1]):
        raise ValueError(f"缺少真实类别 {set(NAMES[:-1])-set(real)}")
    for path in sorted((ROOT / "samples/tiles").glob("*.png")):
        data.append(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))
        names.append(path.stem.split("_")[0])
    provenance["reference_count"] = len(data) - sum(real.values())
    print("real", sum(real.values()), sorted(real.items()), flush=True)
    x = torch.from_numpy(features(data)).contiguous(memory_format=torch.channels_last)
    return x, torch.tensor([NAMES.index(n) for n in names]), provenance


def augment(x, y, force_light=False):
    """所有牌种独立抽取曝光、斜向扫光、压暗和压缩，牌名不决定光效。"""
    n = len(x)
    def rand():
        return torch.rand(n, 1, 1, 1)

    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0].uniform_(.93, 1.09)
    theta[:, 1, 1].uniform_(.94, 1.08)
    theta[:, 0, 1].uniform_(-.025, .025)
    theta[:, 1, 0].uniform_(-.025, .025)
    theta[:, 0, 2].uniform_(-.102, .102)
    theta[:, 1, 2].uniform_(-.106, .106)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = torch.lerp(x, F.avg_pool2d(x, 3, 1, 1), rand().square() * .65)
    # 输入是 (220-BGR)/150，压暗、曝光均对实际像素做。
    pixels = 220 - 150*x
    pixels = pixels * (.84 + .23*rand()) + (rand()-.5)*14 + torch.randn(n, 3, 1, 1)*3
    yy = torch.arange(32).view(1, 1, 32, 1) - 15.5
    xx = torch.arange(24).view(1, 1, 1, 24) - 11.5
    slope = (.25 + .75*rand()) * torch.where(rand() < .5, -1., 1.)
    dist = (xx - slope*yy + (rand()-.5)*38).abs()
    light = (1 - dist/(2.5 + 7.5*rand())).clamp(min=0)
    strength = (.40 + .59*rand()) * (1. if force_light else (rand()<.55))
    pixels = pixels + (255 - pixels)*strength*light
    if not force_light:
        pixels *= torch.where(rand()<.20, .44 + .38*rand(), 1.)
        # 单独学习明确无法辨认的裁片。白板的有效性仍由原识别器复核。
        bad = rand() < .06
        noise = torch.randn_like(x)*45 + torch.rand(n, 3, 1, 1)*190
        pixels = torch.where(bad, noise, pixels)
        y = torch.where(bad.flatten(), len(NAMES)-1, y)
    pixels = (pixels + torch.randn_like(x)*2.4).clamp(0, 255)
    x = (220-pixels)/150
    x[:, :, :1] = x[:, :, -1:] = 0
    x[:, :, :, :1] = x[:, :, :, -1:] = 0
    return x.contiguous(memory_format=torch.channels_last), y


# 推理端按一手中实际可切出的数量组批。导出时要保留批次维度的灵活性。
def export(net, path):
    # 固定网络只需标准算子。显式声明 opset 和 IR，兼容项目锁定的 ORT。
    tensors, nodes = [], []
    name = "tiles"
    for i, layer in enumerate(net):
        args = [name]
        attrs = {}
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            for j, value in enumerate((layer.weight, layer.bias)):
                key = f"param_{i}_{j}"
                tensors.append(numpy_helper.from_array(value.detach().cpu().numpy(), name=key))
                args.append(key)
            if isinstance(layer, nn.Conv2d):
                op, attrs = "Conv", dict(pads=[1, 1, 1, 1], kernel_shape=[3, 3])
            else:
                op, attrs = "Gemm", dict(transB=1)
        elif isinstance(layer, nn.MaxPool2d):
            op, attrs = "MaxPool", dict(kernel_shape=[2, 2], strides=[2, 2])
        elif isinstance(layer, nn.Flatten):
            op = "Flatten"
        elif isinstance(layer, nn.ReLU):
            op = "Relu"
        elif isinstance(layer, nn.Dropout):
            continue
        else:
            raise ValueError(layer)
        name = "scores" if i == len(net)-1 else f"activation_{i}"
        nodes.append(helper.make_node(op, args, [name], **attrs))
    vi = helper.make_tensor_value_info
    graph = helper.make_graph(nodes, "hand_faces", [vi("tiles", TensorProto.FLOAT, ["n", 3, 32, 24])],
                              [vi(name, TensorProto.FLOAT, ["n", len(NAMES)])], tensors)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    helper.set_model_props(model, {"classes": ",".join(NAMES), "format": "hand-v1"})
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def train(folder, steps):
    torch.set_num_threads(3)
    torch.manual_seed(7319)
    cv2.setNumThreads(1)
    x, y, provenance = dataset(folder)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(384, 96), nn.ReLU(), nn.Dropout(.10),
        nn.Linear(96, len(NAMES)),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    weights = 1 / torch.bincount(y)[y].float()
    for step in range(steps):
        ids = torch.multinomial(weights, 96, replacement=True)
        frames, targets = augment(x[ids], y[ids])
        loss = F.cross_entropy(net(frames), targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if step % 250 == 0:
            print(step, round(loss.item(), 4), flush=True)
    net.eval()
    out = folder / "hand.onnx"
    export(net, out)
    with torch.inference_mode():
        test_x = x[:37]
        np.savez(folder / "export_check.npz", x=test_x.numpy(), y=net(test_x).numpy())
        ids = torch.cat([torch.where(y==i)[0].repeat(100)[:100] for i in range(len(NAMES)-1)])
        stress, truth = augment(x[ids], y[ids], force_light=True)
        np.savez_compressed(folder / "stress.npz", x=stress.numpy(), y=truth.numpy())
    provenance.update(seed=7319, steps=steps, torch=str(torch.__version__), onnx=onnx.__version__,
                      sha256=sha256(out.read_bytes()).hexdigest())
    (folder / "training.json").write_text(json.dumps(provenance, indent=2), "utf8")
    print(out, provenance["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"out/hand_model")
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    train(args.folder, args.steps)
