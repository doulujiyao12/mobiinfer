#!/usr/bin/env python3
"""Replay every row through the single-token kernel and measure speculative verification cost."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource

import numpy as np

from verify import SDK, simulate


def load(root, bits):
    stats = json.loads((root / "metrics.json").read_text())
    m, k, n = (stats[key] for key in ("m", "k", "n"))
    omc = stats.get("npu_partitions") == 1
    first = 0 if omc else 1

    def data(index, dtype):
        return np.fromfile(root / f"data/input_{first + index}.bin", dtype)

    x = data(0, np.float16)[:m * k].reshape(m, k)
    y = np.fromfile(root / "output/result_output.bin", np.float16).reshape(m, n)
    errors = np.asarray(stats["row_relative_l2"])
    if (stats["bits"] != bits or errors.shape != (m,) or not np.isfinite(errors).all() or errors.max() > 1e-4
            or not np.isfinite(y).all() or stats["ticks"] <= 0):
        raise ValueError(f"Invalid run in {root}")
    if omc:
        binary, = (root / "kernel_meta").glob("*.o")
        name = json.loads(binary.with_suffix(".json").read_text())["kernelName"]
    else:
        name = f"x90_w4a{bits}"
        binary = root / (name + ".o")
    if hashlib.sha256(binary.read_bytes()).hexdigest() != stats["kernel_sha256"]:
        raise ValueError(f"Kernel changed in {root}")
    return stats, x, y, data(1, np.uint8), data(2, np.float16), binary, name


def summarize(ticks, serial):
    """Break-even committed tokens per target pass, excluding draft and scheduler costs."""
    average = sum(serial) / len(serial)
    return dict(m=len(serial), ticks=ticks, ticks_per_row=ticks / len(serial), serial_ticks=serial,
                speedup=sum(serial) / ticks, break_even_tokens=ticks / average)


def replay_rows(baseline, inputs, sdk, out, jobs):
    stats, x, _, packed, meta, binary, name = baseline
    bits = stats["bits"]
    if len(x) != 1 or inputs[-1].tobytes() != x[-1].tobytes():
        raise ValueError("M=1 must use the final token in the verification window")

    def replay(i):
        if i == len(inputs) - 1:
            return stats["ticks"], baseline[2][-1]
        root = out / f"w4a{bits}" / f"row-{i}"
        root.mkdir(parents=True)
        x, n = inputs[i], stats["n"]
        args = [np.pad(x, (0, n - x.size), constant_values=np.nan)] if stats.get("npu_partitions") else [
            np.full(n, np.nan, np.float16), x]
        y, ticks = simulate(sdk, root, binary, name, [*args, packed, meta], n, bits)
        return ticks, y

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pairs = list(pool.map(replay, range(len(inputs))))
    return [t for t, _ in pairs], [y for _, y in pairs]


def sweep(roots, bits, sdk, out, jobs):
    runs = sorted((load(root.resolve() / f"w4a{bits}", bits) for root in roots), key=lambda t: len(t[1]))
    stats, _, _, packed, meta, *_ = runs[0]
    _, inputs, expected, *_ = runs[-1]
    widths = [len(run[1]) for run in runs]
    if widths[0] != 1 or len(set(widths)) != len(widths):
        raise ValueError("Pass one M=1 baseline and distinct verification widths")
    for record, x, y, w, p, *_ in runs:
        if record.get("pad_text", False) != stats.get("pad_text", False):
            raise ValueError("Different OMC linker settings")
        for key in ("n", "k", "refine", "npu_partitions", "source_sha256"):
            if record.get(key) != stats.get(key):
                raise ValueError(f"Different {key} at M={len(x)}")
        for label, a, b in (("weights", packed, w), ("metadata", meta, p),
                            ("activation", inputs[-len(x):], x), ("output", expected[-len(y):], y)):
            if a.tobytes() != b.tobytes():
                raise ValueError(f"Different {label} at M={len(x)}")

    serial, outputs = replay_rows(runs[0], inputs, sdk, out, jobs)
    if len(serial) != len(inputs) or len(outputs) != len(inputs):
        raise ValueError("Incomplete single-row replay")
    for i, y in enumerate(outputs):
        if y.tobytes() != expected[i].tobytes():
            raise ValueError(f"W4A{bits} row {i} differs from serial decoding")
    return [dict(bits=bits, k=s["k"], n=s["n"], max_row_l2=max(s["row_relative_l2"]),
                 kernel=s["kernel_sha256"], **summarize(s["ticks"], serial[-s["m"]:])) for s, *_ in runs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bits", nargs="+", type=int, choices=(8, 16), default=[8, 16])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--sdk", type=Path, default=Path(os.getenv("SDK", SDK)))
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if len(args.runs) < 2 or args.jobs < 1:
        parser.error("Need at least two runs and a positive job count")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for bits in args.bits:
        results = sweep(args.runs, bits, args.sdk.resolve(), out, args.jobs)
        (out / f"w4a{bits}.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        for r in results:
            print(f"W4A{bits} M={r['m']} ticks={r['ticks']} serial_speedup={r['speedup']:.3f} "
                  f"break_even_tokens={r['break_even_tokens']:.3f}", flush=True)


if __name__ == "__main__":
    main()
