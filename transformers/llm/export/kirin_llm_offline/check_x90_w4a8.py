"""Replay a selected embedded W4 ELF with real packed weights in CAModelV300."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parent / "x90_ops"))
from verify import SDK, simulate
from reference import check, golden


def validate(root, out, sdk, shape, token):
    folder = root / "build"
    graph = onnx.load(root / "model.onnx").graph
    constants = {v.name: v for v in graph.initializer}
    out.mkdir(parents=True)
    if root.name.startswith("e"):
        (binary,) = (folder / "kernel_meta").glob("te_x90w4embedding*.o")
        index = np.zeros(1024, np.int32)
        index[0] = token
        w, p = [nh.to_array(constants[key]) for key in ("w", "meta")]
        ref = nh.to_array(onnx.load(root / "host.onnx").graph.initializer[0])[token]
        bits = 16
    else:
        m, k, n = shape
        if n < k or (m > 8 and n != k):
            raise ValueError("Use equal K,N for multi-tile replay with Kit's in-place simulator")
        log = (folder / "omg.log").read_text(errors="replace")
        (name,) = set(re.findall(rf"X90_PROJECTION {m} {k} {n} (\w+)", log))
        binary = folder / "kernel_meta" / (name + ".o")
        # Follow the lowering order, since different shapes can have equal byte counts.
        matrices = json.loads((root / "matrices.json").read_text())
        shapes = [
            (v["m"], min(2048, v["k"] - start), (v["n"] + 255) // 256 * 256)
            for v in matrices
            for start in range(0, v["k"], 2048)
        ]
        projections = [node for node in graph.node if node.op_type == "X90W4A8"]
        if len(projections) != len(shapes):
            raise ValueError("Unexpected projection count")
        node = projections[shapes.index((m, k, n))]
        w, p = [nh.to_array(constants[key]) for key in node.input[1:]]
        packed = w.reshape(n // 256, k // 64, 256, 32).transpose(0, 2, 1, 3).reshape(n, k // 64, 32)
        code = np.stack((packed & 15, packed >> 4), axis=-1).reshape(n, k // 64, 64).astype(np.int8)
        code[code >= 8] -= 16
        scale, correction = p.reshape(n // 256, k // 64, 2, 256).transpose(2, 0, 3, 1).reshape(2, n, k // 64)
        x = np.random.default_rng(88).normal(size=(m, k)).astype(np.float16)
        ref = golden(x, code, scale, correction, 8)
        index = np.pad(x.ravel(), (0, m * (n - k)), constant_values=np.nan)
        bits = 8
    if binary.read_bytes() not in (folder / "model.omc").read_bytes():
        raise ValueError("Wrong kernel")
    kernel = json.loads(binary.with_suffix(".json").read_text())["kernelName"]
    y, ticks = simulate(sdk, out, binary, kernel, [index, w, p], ref.size, bits)
    stats = check(y.reshape(ref.shape), ref, ref)
    result = dict(rounded=stats["vs_rounded"], exact=stats["fp16_exact"], count=ref.size, ticks=ticks)
    print(result)
    (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sdk", type=Path, default=Path(os.getenv("SDK", SDK)))
    parser.add_argument("--shape", type=int, nargs=3, default=(4, 2048, 6144))
    parser.add_argument("--token", type=int, choices=range(62080), metavar="ID", default=42)
    args = parser.parse_args()
    validate(args.graph.resolve(), args.out.resolve(), args.sdk.resolve(), args.shape, args.token)
