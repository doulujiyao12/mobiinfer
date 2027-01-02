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


def gaps(spans, length):
    end = 0
    for offset, size in sorted(spans):
        if offset < end or offset + size > length:
            raise ValueError("Overlapping or out-of-range tensor")
        if offset != end:
            yield end, offset
        end = offset + size
    if end != length:
        yield end, length


def record(src, old, new):
    if b"x90_rms_norm__kernel0" in new:
        raise ValueError(f"{src.name}: rebuild the W4A16 graph with named RMS kernels before repacking")
    start, size = weight_range(old)
    prefix, length = weight_range(new)
    weights = old[start:start + size]
    target = new[prefix:prefix + length]
    graph = onnx.load(src / "model.onnx").graph
    tensors = {t.name: t for t in graph.initializer}
    matrices = json.loads((src / "matrices.json").read_text())
    shapes = [((m["n"] + 255) // 256, min(2048, m["k"] - k) // 64)
              for m in matrices for k in range(0, m["k"], 2048)]
    nodes = [n for n in graph.node if n.op_type == "X90W4A8"]
    spans, source_ranges, target_ranges = set(), set(), set()
    for node, (tiles, groups) in zip(nodes, shapes, strict=True):
        for key, stride in zip(node.input[1:], (32, 4), strict=True):
            raw = tensors[key].raw_data
            offset = weights.find(raw)
            dest = target.find(reorder(raw, groups, stride))
            if offset < 0 or dest < 0 or len(raw) != tiles * 256 * groups * stride:
                raise ValueError(f"Unbound tensor {src.name}/{key}")
            source_ranges.add((offset, len(raw)))
            target_ranges.add((dest, len(raw)))
            spans.add((dest, offset, tiles, groups, stride))
    if not spans:
        raise ValueError(f"Missing projection weights in {src.name}")

    # Removing the FP16 normalization columns changes the size and order of
    # constants. Locate unchanged blocks in the original partition. Merge
    # neighboring copies, leaving only new bytes and graph metadata to deflate.
    block = 256
    blocks = {}
    for lo, hi in gaps(source_ranges, size):
        for i in range(lo, hi - block + 1, block):
            blocks[weights[i:i + block]] = i
    copies = []
    for lo, hi in gaps(target_ranges, length):
        for i in range(lo, hi - block + 1, block):
            data = target[i:i + block]
            offset = blocks.get(data)
            if offset is None or not any(data):
                continue
            if copies and copies[-1][0] + copies[-1][2] == i and copies[-1][1] + copies[-1][2] == offset:
                copies[-1][2] += block
            else:
                copies.append([i, offset, block, 0, 0])
    spans.update(map(tuple, copies))
    target_ranges.update((dest, count) for dest, _, count, _, _ in copies)
    extra = b"".join(target[lo:hi] for lo, hi in gaps(target_ranges, length))
    table = b"".join(struct.pack("<5I", *span) for span in sorted(spans))
    metadata = zlib.compress(new[:prefix] + extra + new[prefix + length:], 9)
    header = struct.pack("<8s10I", src.name.encode(), len(old), zlib.crc32(old), start, size,
                         len(new), zlib.crc32(new), prefix, length, len(spans), len(metadata))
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
    output.write_bytes(b"X90A2" + b"".join(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Original W4A8 compiler workspace with ONNX and matrices.json")
    parser.add_argument("original", type=Path, help="Original W4A8 PC model directory")
    parser.add_argument("rebuilt", type=Path, help="Verified W4A16 device or PC model directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.export, args.original, args.rebuilt, args.output)
