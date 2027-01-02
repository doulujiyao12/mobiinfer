"""Build a weight-free upgrade for the exact W4A8 download and a fresh W4A16 export."""

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import onnx

from package_x90_compact import NAMES, weight_range
from package_qwen35_w4a8 import PAGED_GRAPHS


def reorder(raw, groups, stride):
    data = np.frombuffer(raw, np.uint8)
    if stride == 32:
        # Four tiles of 64 rows, each transposed in units of eight INT4 values.
        return data.reshape(-1, groups, 4, 64, 8, 4).transpose(0, 2, 1, 4, 3, 5).tobytes()
    # Scale and zero point correction stay in their original FP16 representation.
    return data.reshape(-1, groups, 2, 4, 128).transpose(0, 3, 1, 2, 4).tobytes()


def record(src, old, new):
    start, size = weight_range(old)
    prefix, length = weight_range(new)
    if size != length:
        raise ValueError(f"Weight partition size changed for {src.name}")
    weights = old[start:start + size]
    target = bytearray(weights)
    graph = onnx.load(src / "model.onnx").graph
    tensors = {t.name: t for t in graph.initializer}
    matrices = json.loads((src / "matrices.json").read_text())
    shapes = [((m["n"] + 255) // 256, min(2048, m["k"] - k) // 64)
              for m in matrices for k in range(0, m["k"], 2048)]
    nodes = [n for n in graph.node if n.op_type == "X90W4A8"]
    spans = set()
    for node, (tiles, groups) in zip(nodes, shapes, strict=True):
        for key, stride in zip(node.input[1:], (32, 4), strict=True):
            raw = tensors[key].raw_data
            offset = weights.find(raw)
            if offset < 0 or len(raw) != tiles * 256 * groups * stride:
                raise ValueError(f"Unbound tensor {src.name}/{key}")
            target[offset:offset + len(raw)] = reorder(raw, groups, stride)
            spans.add((offset, tiles, groups, stride))
    if not spans or target != new[prefix:prefix + size]:
        raise ValueError(f"Reordered weights differ from compiled W4A16 for {src.name}")
    end = 0
    for offset, tiles, groups, stride in sorted(spans):
        if offset < end:
            raise ValueError(f"Overlapping spans for {src.name}")
        end = offset + tiles * 256 * groups * stride
    table = b"".join(struct.pack("<4I", *span) for span in sorted(spans))
    metadata = zlib.compress(new[:prefix] + new[prefix + size:], 9)
    header = struct.pack("<8s9I", src.name.encode(), len(old), zlib.crc32(old), start, size,
                         len(new), zlib.crc32(new), prefix, len(spans), len(metadata))
    return header + table + metadata


def build(export, original, rebuilt, output):
    records = []
    for name in PAGED_GRAPHS:
        src = original / name
        dst = rebuilt / name
        if (src / "ports.txt").read_bytes() != (dst / "ports.txt").read_bytes():
            raise ValueError(f"Changed I/O for {name}")
        old = (src / "model.omc").read_bytes()
        new = (dst / "model.omc").read_bytes()
        if name in NAMES:
            records.append(record(export / name, old, new))
            print(name, len(records[-1]), flush=True)
        elif old != new:
            raise ValueError(f"Changed shared graph {name}")
    for asset in ("vision/cosine.bin", "vision/sine.bin", "vision/mask.bin"):
        if (original / asset).read_bytes() != (rebuilt / asset).read_bytes():
            raise ValueError(f"Changed vision input {asset}")
    if len(records) != len(NAMES):
        raise ValueError("Missing W4A16 projection graphs")
    output.write_bytes(b"X90A1" + b"".join(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Original W4A8 compiler workspace with ONNX and matrices.json")
    parser.add_argument("original", type=Path, help="Original W4A8 PC model directory")
    parser.add_argument("rebuilt", type=Path, help="Verified W4A16 device or PC model directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.export, args.original, args.rebuilt, args.output)
