#!/usr/bin/env python3
"""校验 CANN 9.2.0 编译出的 OM/OMC 产物的算子内核与量化标记。"""
import glob
import os
import sys

MARKERS = [
    "QuantBatchMatmulV3",
    "MatMuls16s4Gen",
    "MatMulV2_",
    "BatchMatMulV2_",
    "GemmV3_",
    "MatMul_",
    "ascendc",
]


def inspect_file(path: str):
    with open(path, "rb") as f:
        data = f.read()
    counts = {m: data.count(m.encode()) for m in MARKERS}
    has_quant = counts["QuantBatchMatmulV3"] > 0 or counts["MatMuls16s4Gen"] > 0
    has_ascendc = counts["ascendc"] > 0
    if has_quant and has_ascendc:
        verdict = "AscendC 量化内核路径 (OK)"
    elif (counts["MatMulV2_"] > 0 or counts["BatchMatMulV2_"] > 0 or counts["GemmV3_"] > 0) and has_ascendc:
        verdict = "AscendC 浮点内核路径 (无量化算子)"
    elif has_ascendc:
        verdict = "含 AscendC 标记 (需结合日志确认)"
    else:
        verdict = "无 AscendC 标记 (疑似未落 AscendC)"
    return len(data), counts, verdict


def main(argv):
    targets = []
    for a in argv:
        if os.path.isdir(a):
            targets += sorted(glob.glob(os.path.join(a, "*.omc")))
            targets += sorted(glob.glob(os.path.join(a, "*.om")))
        else:
            targets.append(a)
    if not targets:
        print("Usage: check_omc_ops_cann920.py <file_or_dir> [...]")
        return 2

    hdr = f"{'size_MB':>8}  " + "  ".join(f"{m[:14]:>14}" for m in MARKERS) + "  verdict"
    print(hdr)
    print("-" * len(hdr))
    for t in targets:
        if not os.path.exists(t):
            print(f"{'MISSING':>8}  {t}")
            continue
        size, counts, verdict = inspect_file(t)
        row = "  ".join(f"{counts[m]:>14d}" for m in MARKERS)
        print(f"{size / (1024 * 1024):8.2f}  {row}  {verdict}")
        print(f"          {t}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
