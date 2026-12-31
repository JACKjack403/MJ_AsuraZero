"""批量识别当前手牌。模型只处理裁片，宝牌信息不能单独决定牌名。"""

from functools import lru_cache
import logging
from pathlib import Path

import cv2
import numpy as np

import background_options
import vision_native

NAMES = tuple(f"{i}{s}" for s in "mpsz" for i in range(1, 8 if s == "z" else 10)) + (
    "0m", "0p", "0s", "?")
MODEL = Path(__file__).resolve().parent / "models" / "hand.onnx"


def features(pieces):
    if (background_options.ENABLED and isinstance(pieces, (tuple, list)) and pieces
            and all(p.shape == (71, 45, 3) and p.dtype == np.uint8 for p in pieces)):
        small = np.empty((len(pieces), 32, 24, 3), np.uint8)
        for i, piece in enumerate(pieces):
            cv2.resize(piece[5:69, 2:43], (24, 32), dst=small[i], interpolation=cv2.INTER_AREA)
        return vision_native.tile_tensor(small, 1)
    small = np.stack([cv2.resize(p[5:69, 2:43], (24, 32), interpolation=cv2.INTER_AREA)
                      for p in pieces])
    x = (220 - small.astype(np.float32)) / 150
    x[:, :1] = x[:, -1:] = 0
    x[:, :, :1] = x[:, :, -1:] = 0
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def dora_hints(indicators):
    """只用牌桌观察器连续确认的指示牌。与训练样本中出现过哪些宝牌无关。"""
    if (not isinstance(indicators, (tuple, list)) or not 1 <= len(indicators) <= 5
            or any(c not in NAMES[:-1] for c in indicators)):
        return frozenset()
    from table_read import dora_for
    return frozenset(map(dora_for, indicators))


def _agreement(crop, refs):
    # 用原识别器的彩色模板独立检查模型提名的类别，避免每张都遍历整个库。
    area = cv2.blur(crop, (3, 3))[6:-6, 3:-3]
    return max((cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED).max()
                for ref in refs), default=0.)


def click_effect(piece):
    b, g, _ = cv2.split(piece[5:-5, 3:-3])
    return cv2.countNonZero(cv2.inRange(cv2.subtract(b, g), 24, 255)) > 20


def _glare_view(piece):
    """用邻域白底估算局部曝光，保留相对色差。没有扫光或遮挡过大时不使用。"""
    paper = piece.min(axis=2)
    yy, xx = np.nonzero(paper[5:-5, 3:-3] >= 240)
    if (len(xx) < 55 or len(xx) > 820 or np.ptp(xx) < 12 or np.ptp(yy) < 15
            or abs(np.corrcoef(xx, yy)[0, 1]) < .60):
        return None
    white = cv2.dilate(paper, np.ones((5, 5), np.uint8)).astype(np.float32)[:, :, None]
    gain = 1 + 1.6 * np.clip((white - 228) / 25, 0, 1)
    return np.clip(220 + (piece - np.maximum(220, white)) * gain, 0, 235).astype(np.uint8)


def _visible_ink(piece, refs):
    """对宝牌把扫光连同边缘遮掉后，仍要能从真实可见区域认回笔画。"""
    area = cv2.blur(piece, (3, 3))[6:-6, 3:-3]
    light = cv2.dilate(piece.min(axis=2), np.ones((5, 5), np.uint8))[6:-6, 3:-3]
    for ref in refs:
        _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, ref, cv2.TM_CCOEFF_NORMED))
        h, w = ref.shape[:2]
        mask = (light[y:y+h, x:x+w] < 240).astype(np.uint8)
        ink = ref.min(axis=2) < 160
        if mask.mean() < .50 or (ink & (mask != 0)).sum() < max(45, .42*ink.sum()):
            continue
        score = cv2.matchTemplate(area[y:y+h, x:x+w], ref, cv2.TM_CCOEFF_NORMED, mask=mask)[0, 0]
        if np.isfinite(score) and score >= .935:
            return True
    return False


class HandModel:
    def __init__(self, path):
        import onnxruntime as ort
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])
        self.disabled = False
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("classes") != ",".join(NAMES) or meta.get("format") != "hand-v1":
            raise ValueError("手牌模型的牌名或输入版本不匹配")

    def predict(self, pieces):
        logits = self.session.run(["scores"], {"tiles": features(pieces)})[0]
        if logits.shape != (len(pieces), len(NAMES)) or not np.isfinite(logits).all():
            raise ValueError("手牌模型输出异常")
        prob = 1 / np.exp(logits-logits.max(axis=1, keepdims=True)).sum(axis=1)
        return [(NAMES[i], float(p)) for i, p in zip(logits.argmax(axis=1), prob)]

    # 批量分类只提供初读候选。保留原裁片，供模板交叉核对、弱光复读和无法确认时返回未知。
    def read(self, pieces, legacy, indicators=()):
        if not pieces or any(not isinstance(p, np.ndarray) or p.shape != (71, 45, 3)
                             or p.dtype != np.uint8 for p in pieces):
            return legacy.read(pieces)
        hints = dora_hints(indicators)
        votes = self.predict(pieces)
        labels = []
        for piece, (name, prob) in zip(pieces, votes):
            # 空白、赤五与普通五必须单独核实，宝牌规则不区分五的颜色。
            sensitive = name[0] in "05" or name == "?"
            blocked = click_effect(piece)
            refs = legacy.patches.get(name, ())
            score = _agreement(piece, refs) if not sensitive and not blocked else 0.
            if prob >= .995 and score >= .90:
                labels.append(name)
                continue
            check = legacy.read([piece])[0]
            if check != "?":
                labels.append("?" if prob >= .995 and name not in (check, "?") else check)
                continue
            # 指示牌只触发补读。原图和去光后都须同名，且模板必须支持该牌。
            if not sensitive and not blocked and name in hints and prob >= .95 and score >= .58:
                corrected = _glare_view(piece)
                if (corrected is not None and _agreement(corrected, refs) >= .78
                        and _visible_ink(piece, refs)):
                    again, strength = self.predict([corrected])[0]
                    if again == name and strength >= .995:
                        check = name
            labels.append(check)
        return labels


@lru_cache(maxsize=1)
def deployed():
    try:
        return HandModel(MODEL)
    except Exception as exc:
        logging.getLogger(__name__).warning("手牌模型不可用，继续使用原识别器 (%s)", type(exc).__name__)
        return None


def initial_read(frame, pieces, legacy, indicators=()):
    # 立直选牌的暗牌即使能辨认也不能作为可操作输入。
    import vision
    if vision.choosing_discard(frame):
        return legacy.read(pieces)
    return recognize(pieces, legacy, indicators)


# 模型不可用时沿用原识别器。入口统一处理故障，避免一手牌中的每张裁片反复加载模型。
def recognize(pieces, legacy, indicators=()):
    model = deployed()
    if model is not None and not model.disabled:
        try:
            return model.read(pieces, legacy, indicators)
        except Exception as exc:
            logging.getLogger(__name__).warning("手牌推理失败，改用原识别器 (%s)", type(exc).__name__)
            model.disabled = True
    return legacy.read(pieces)


def supports_obscured(piece, expected):
    """仅供已核实余牌与点击前原图一致时复查当帧，不能独立生成牌名。"""
    model = deployed()
    if model is None or model.disabled:
        return False
    try:
        name, strength = model.predict([piece])[0]
        return name == expected and strength >= .995
    except Exception as exc:
        logging.getLogger(__name__).warning("点击特效复核失败，停用手牌模型 (%s)", type(exc).__name__)
        model.disabled = True
        return False
