"""用现有手牌样本在牌河牌心搜索字形及偏移。相关系数不作为分类置信度。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _samples(height, width):
    folder = Path(__file__).resolve().parent / "samples" / "tiles"
    paths = sorted(folder.glob("[0-9][mpsz].png"))
    if len(paths) != 37:
        return None
    images = []
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[0] < 70:
            return None
        patch = cv2.resize(image[6:70], (width, height), interpolation=cv2.INTER_AREA)
        images.append(cv2.GaussianBlur(patch, (5, 5), .85))
    return [p.stem for p in paths], np.vstack(images)


@dataclass(frozen=True)
class Reference:
    name: str
    score: float
    margin: float
    dx: int
    dy: int


# 模板用于复核小图中的可见笔画。调用方还需检查偏移和分类器是否一致，不能只取最相似的名称。
def match(tile):
    """只比较中间笔画。相同牌名的不同位移合并，次高分必须来自另一种牌。"""
    h, w = tile.shape[:2]
    samples = _samples(h, w)
    if samples is None:
        return None
    names, bank = samples
    core = tile[4:-4, 4:-4]
    scores = cv2.matchTemplate(bank, core, cv2.TM_CCOEFF_NORMED)
    # 搜索范围仅限单张模板内的 ±4 像素，不让相邻模板拼成新的候选。
    scores = scores[np.arange(len(names))[:, None] * h + np.arange(9)]
    values = scores.max(axis=(1, 2))
    second, first = values.argsort()[-2:]
    y, x = np.unravel_index(scores[first].argmax(), scores[first].shape)
    return Reference(names[first], float(values[first]), float(values[first] - values[second]),
                     int(x)-4, int(y)-4)
