#!/usr/bin/env python3
"""Exercise the normalization kernels embedded in a paged X90 W4A16 export."""

import argparse
import json
from pathlib import Path

import numpy as np

from norm import compiled_norms
from verify import SDK, simulate


def check_graph(sdk, export, work, graph, prefix):
    folder = export / graph / "build"
    model = (folder / "model.omc").read_bytes()
    count = 0
    for kind, rows, width, binary in compiled_norms(folder):
        if binary.read_bytes() not in model:
            raise ValueError(f"{binary} missing from OMC")
        case = work / f"{graph}-{kind}-{rows}-{width}-{count}"
        case.mkdir(parents=True)
        x = (np.random.default_rng(40).normal(size=(rows, width)) * 0.008).astype(np.float16)
        if rows > 3:
            x[-1] = 0
            x[-2] *= 1000
        if width == 2048:
            # A four-row tile has only one spare row after the fixed prefix.
            x[:3] = prefix[:rows]
        ref = x.astype(np.float64)
        if kind == "X90LayerNorm":
            ref -= ref.mean(axis=1, keepdims=True)
        squares = (ref ** 2).sum(axis=1, keepdims=True)
        ref /= np.sqrt(squares / (1 if kind == "X90UnitNorm" else width) + 1.e-6)
        ref = ref.astype(np.float16).astype(np.float32)
        entry = json.loads(binary.with_suffix(".json").read_text())["kernelName"]
        y, ticks = simulate(sdk, case, binary, entry, [x.ravel()], x.size, 16, normalization=True)
        delta = y.reshape(x.shape).astype(np.float32) - ref
        relative = np.linalg.norm(delta, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1.e-12)
        print(case.name, "max_row_relative_l2", relative.max(), "ticks", ticks, flush=True)
        if not np.all(relative < 1.e-3):
            raise ValueError(f"Bad normalization in {case}")
        count += 1
    if not count:
        raise ValueError(f"No compiled normalization kernels in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("prefix", type=Path, help="Reference blob from build_x90_prefix.py")
    parser.add_argument("out", type=Path, help="New directory for CAModel results")
    parser.add_argument("--sdk", type=Path, default=Path(SDK))
    parser.add_argument("--graphs", nargs="+", default=["d0a", "v0a", "p0a", "vision"])
    args = parser.parse_args()
    prefix = np.fromfile(args.prefix, "<f2", count=6144).reshape(3, 2048)
    for graph in args.graphs:
        check_graph(args.sdk.resolve(), args.export.resolve(), args.out.resolve(), graph, prefix)
