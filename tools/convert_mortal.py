"""只转换指定 Akagi 4p 压缩包。构建依赖 onnx 1.17，运行时只需现有 onnxruntime。"""

import pickle
import sys
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import helper as h
from onnx import numpy_helper

ARCHIVE = "757d3cceca9212e7f88e7614157bd404dd8dee682d3007428f66e02d2f6ff670"


def tensors(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("需要 Akagi-MjaiBot-Mortal v0.1.0 的 release4p.zip")
    checkpoint = ZipFile(BytesIO(ZipFile(BytesIO(raw)).read("mortal.pth")))
    root = checkpoint.namelist()[0].split("/")[0]

    # 仅还原该文件的连续数字张量，不导入模型脚本或 torch。
    class Weights(pickle.Unpickler):
        def find_class(self, module, name):
            return {
                ("collections", "OrderedDict"): OrderedDict,
                ("torch", "FloatStorage"): "<f4",
                ("torch", "LongStorage"): "<i8",
                ("torch._utils", "_rebuild_tensor_v2"): rebuild,
            }[module, name]

        def persistent_load(self, token):
            _, dtype, key, _, size = token
            return np.frombuffer(checkpoint.read(f"{root}/data/{key}"), dtype, size)

    def rebuild(storage, offset, shape, stride, *_):
        a = storage.reshape(shape)
        if offset or any(
            n > 1 and s != t * a.itemsize for n, s, t in zip(shape, a.strides, stride)
        ):
            raise ValueError("不支持非连续张量")
        return a

    state = Weights(BytesIO(checkpoint.read(f"{root}/data.pkl"))).load()
    return {**state["mortal"], **state["current_dqn"]}


def convert(weights):
    nodes, params = [], {}

    def op(kind, *inputs, **kw):
        output = "x" + str(len(nodes))
        nodes.append(h.make_node(kind, inputs, [output], **kw))
        return output

    def layer(kind, x, prefix, *keys, **kw):
        inputs = []
        for key in keys:
            name = prefix + "." + key
            params[name] = numpy_helper.from_array(weights[name], name)
            inputs.append(name)
        return op(kind, x, *inputs, **kw)

    def linear(x, p):
        return layer("Gemm", x, p, "weight", "bias", transB=1)

    def norm(x, p):
        return op(
            "Mish",
            layer(
                "BatchNormalization",
                x,
                p,
                "weight",
                "bias",
                "running_mean",
                "running_var",
                epsilon=0.001,
            ),
        )

    def conv(x, p):
        return layer("Conv", x, p, "weight", pads=[1, 1])

    params["axis"] = numpy_helper.from_array(np.array([2], np.int64), "axis")
    x = conv("obs", "encoder.net.0")
    for block in (1, 2):
        prefix = f"encoder.net.{block}."
        p = prefix + "res_unit."
        r = conv(norm(x, p + "0"), p + "2")
        r = conv(norm(r, p + "3"), p + "5")
        p = prefix + "ca.shared_mlp."
        scores = []
        for pool in ("ReduceMean", "ReduceMax"):
            pooled = op(pool, r, "axis", keepdims=0)
            scores.append(linear(op("Mish", linear(pooled, p + "0")), p + "2"))
        attention = op("Unsqueeze", op("Sigmoid", op("Add", *scores)), "axis")
        x = op("Add", x, op("Mul", r, attention))
    x = layer(
        "Conv", norm(x, "encoder.net.3"), "encoder.net.5", "weight", "bias", pads=[1, 1]
    )
    x = linear(op("Flatten", op("Mish", x)), "encoder.net.8")
    out = linear(op("Mish", x), "net")
    graph = h.make_graph(
        nodes,
        "Akagi-Mortal-4p-v4",
        [h.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, 1012, 34])],
        [h.make_tensor_value_info(out, onnx.TensorProto.FLOAT, [1, 47])],
        list(params.values()),
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)])
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    onnx.save(convert(tensors(sys.argv[1])), sys.argv[2])
