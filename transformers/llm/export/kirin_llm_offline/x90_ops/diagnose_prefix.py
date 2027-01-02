#!/usr/bin/env python3
"""Compare controlled W4A16 arithmetic faults with the fixed X90 device self-test."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh


def projection(root, graph):
    model = onnx.load(root / graph / "model.onnx").graph
    params = {v.name: nh.to_array(v) for v in model.initializer}
    proj = next(node for node in model.node if node.op_type == "X90W4A16")
    packed, metadata = (params[name] for name in proj.input[1:])
    # One tile covers 64 output channels and 32 groups of 64 weights per channel.
    scale, correction = metadata.reshape(-1, 32, 2, 64).transpose(2, 0, 3, 1).reshape(2, -1, 32).astype("f")
    if graph.startswith("f"):
        return scale[:62080] * correction[:62080]
    gain = next(params[node.input[1]] for node in model.node if node.op_type == "Mul"
                and node.input[1] in params and params[node.input[1]].shape == (2048,))
    p = packed.reshape(-1, 32, 8, 64, 4).transpose(0, 3, 1, 2, 4).reshape(6144, 32, 32)
    codes = np.stack([p & 15, p >> 4], axis=-1).reshape(6144, 32, 64).astype(np.int8)
    codes[codes >= 8] -= 16
    return gain, (codes * scale[..., None]).reshape(6144, 2048), scale * correction


def half(x):
    return x.astype(np.float16).astype(np.float32)


def relative(x, ref):
    return np.linalg.norm(x - ref, axis=-1) / np.linalg.norm(ref, axis=-1)


def compare(root, prefix, factor):
    data = np.fromfile(prefix, "<f2").astype(np.float32)
    if data.size != 131624:
        raise ValueError("Expected build_x90_prefix.py reference data")
    logits = data[-3880:].reshape(4, 970)
    head = data[-3880 - 2048:-3880].reshape(32, 64)
    for i in range(4):
        offset = projection(root, f"f{i}")
        y = half(offset @ head.sum(axis=-1))
        print(f"f{i} offset_only logits_l2={relative(y[::64], logits[i]):.6f}",
              f"token={62080 * i + y.argmax()} score={y.max():.6f}")

    x = data[:6144].reshape(3, 2048)
    ref = data[6144:24576].reshape(3, 6144)
    gain, dot, offset = projection(root, "d0a")
    normal = 1 / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + 1.e-6)
    for name, multiplier in (("rms", normal), ("fixed_gain", factor)):
        a = half(half(x * multiplier) * gain)
        correction = a.reshape(3, 32, 64).sum(axis=2) @ offset.T
        print(name, "qkv_l2", relative(half(a @ dot.T + correction), ref),
              "offset_only", relative(half(correction), ref))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--fixed-gain", type=float, default=1000., help="Substitute a constant for inverse RMS")
    args = parser.parse_args()
    compare(args.export, args.prefix, args.fixed_gain)
