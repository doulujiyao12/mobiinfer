#!/usr/bin/env python3
"""Compile, simulate and measure a Kirin X90 projection in a fresh experiment directory."""
import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
from pathlib import Path

import numpy as np

from omc import align_text, compile_model, run
from reference import check, golden, pack, quantize, validate

HERE = Path(__file__).resolve().parent
SDK = "/temp/huawei-sdk/cann-9.2.0-7.0.1.1/sdk/cann-9.2.0"
HEADERS = "/temp/huawei-sdk/DDK-tools-next-6.1.1.0/tools/tools_ascendc/include/ddk"


def standalone(sdk, root, bits, m, k, n):
    compiler = sdk / "tools/bisheng_compiler/bin"
    platform = sdk / "omg/tools/platform/kirinx90/config/kirinx90.json"
    options = json.loads(platform.read_text())["soc_info"]["arch_compile_options"]
    name = f"x90_w4a{bits}"
    log = root / "build.log"
    run([compiler / "bisheng", "-x", "cce", "-O2", "--cce-aicore-only", "--cce-aicore-arch=dav-l300",
         "-std=c++17", *options, f"-DX90_M={m}", f"-DX90_K={k}", f"-DX90_N={n}", f"-DX90_BITS={bits}", "-c",
         root / "linear.cpp", "-o", "linear.obj"], root, os.environ, log)
    align_text(root)
    binary = root / f"{name}.o"
    run([compiler / "ld.lld", "-m", "aicorelinux", "-T", "align.ld", "linear.obj", "-static", "-o", binary],
        root, os.environ, log)
    return binary, name


def tensor(name, value, output=False):
    return dict(name=name, dtype=value.dtype.name, format="ND", shape=[value.size], ignore=False,
                param_type="output" if output else "input", data_file=name + ".bin", data_type="data_file")


def simulate(sdk, root, binary, kernel, inputs, n, bits, *, normalization=False):
    tools = sdk / "omg/tools"
    sim = tools / "platform/kirinx90/simulator"
    package = tools / "tools_ascendc/package"
    compiler = sdk / "tools/bisheng_compiler/bin"
    asm = subprocess.check_output([compiler / "llvm-objdump", "-d", binary], text=True)
    (root / "kernel.asm").write_text(asm)
    instruction = "MMAD.s8s4" if bits == 8 else "VCVTIF.s42f16"
    if normalization:
        if len(inputs) != 1 or inputs[0].size != n:
            raise ValueError("Row normalization requires a single shape-preserving input")
        instruction = "VSQRT.f32"
    if instruction not in asm:
        raise RuntimeError(f"Expected {instruction} in {binary}")
    for folder in ["model/conf", "data", "output", "camodel_log"]:
        (root / folder).mkdir(parents=True)
    (root / "model/conf/modelVersion.txt").write_text("CAModelV300\n")
    spec = dict(inputs=[], outputs=[tensor("result_output", np.empty(n, np.float16), True)])
    for i, a in enumerate(inputs):
        label = f"input_{i}"
        a.tofile(root / "data" / (label + ".bin"))
        spec["inputs"].append(tensor(label, a))
    (root / "case.json").write_text(json.dumps(spec, indent=2))
    run(["g++", "-std=c++11", "-fPIC", "-shared", f"-DX90_ARG_COUNT={2 if normalization else 4}",
         HERE / "launch_args.cpp", "-o", "args.so"],
        root, os.environ, root / "build.log")
    env = dict(os.environ, CAMODEL_LOG_PATH=str(root / "camodel_log"), ASCEND_SLOG_PRINT_TO_STDOUT="1",
               LD_LIBRARY_PATH=f"{sim}:{tools}/tools_omg/master/lib64:{tools}/platform/kirinx90/lib64")
    log = root / "camodel.log"
    run([package / "npu_kernel_launch", "-f", binary, "--gen_kernel_name", kernel, "-n", kernel,
         "-j", root / "case.json", "-i", root / "data", "-o", root / "output", "-k", "0", "-w", "32",
         "-b", "1", "-q", "570", "-d", "0", "-m", "AiCore", "-a", root / "args.so",
         "--disable_default_args", "-c"], root, env, log, timeout=1800)
    content = log.read_text(errors="replace")
    if ("chosenModel: CAModelV300" not in content or "Kernel Run Success" not in content
            or re.search(r"\[error\]|illegal instruction|assertion .*failed", content, re.I)):
        hint = ""
        if "illegal instruction" in content.lower() and binary.parent.name == "kernel_meta":
            hint = " Compare the failing PC with .text. For a fetch beyond SEND try --omc --pad-text."
        raise RuntimeError(f"Simulator diagnostics failed, see {log}.{hint}")
    trace = root / "camodel_log/core0.cubecore0.instr_log.dump"
    with trace.open("rb") as stream:
        stream.seek(max(0, trace.stat().st_size - 1024))
        tick = re.search(rb"tick: (\d+),.*done", stream.read())
    if not tick:
        raise RuntimeError("No CAModel completion event")
    y = np.fromfile(root / "output/result_output.bin", dtype=np.float16)
    return y, int(tick[1])


def deploy(root, target, x, ref):
    target.mkdir(parents=True)
    shutil.copyfile(root / "model.omc", target / "model.omc")
    x.astype("<f4").tofile(target / "x.bin")
    ref.astype(np.float16).astype("<f4").tofile(target / "y.bin")
    (target / "ports.txt").write_text(
        f"in x float32 2 {len(x)} {x.shape[1]} x\nout y float32 2 {len(ref)} {ref.shape[1]} projection\n"
    )


def experiment(args, x, w, bits):
    n, k = w.shape
    m = len(x)
    name = f"w4a{bits}"
    root = args.out / name
    root.mkdir(parents=True)
    shutil.copyfile(HERE / "linear.cpp", root / "linear.cpp")
    q, s, c = quantize(w, args.refine)
    packed, meta = pack(q, s, c, bits)
    ref = golden(x, q, s, c, bits)
    original = np.einsum("nk,mk->mn", w, x, dtype=np.float64)
    ref.tofile(root / "reference.f64")
    if args.omc:
        # Kit 7.0.1.1 reuses input 0 for the simulator output. It is safe here because
        # the entire activation is moved into UB before the first output store.
        if n < k:
            raise ValueError("In-place CAModel replay of the OMC entry requires N >= K")
        binary, kernel = compile_model(args.sdk, args.headers, root, bits, m, k, n, packed, meta, args.pad_text)
        inputs = [np.pad(x.ravel(), (0, m * (n - k)), constant_values=np.nan), packed, meta]
    else:
        binary, kernel = standalone(args.sdk, root, bits, m, k, n)
        inputs = [np.full(m * n, np.nan, np.float16), x, packed, meta]
    y, ticks = simulate(args.sdk, root, binary, kernel, inputs, m * n, bits)
    stats = check(y.reshape(m, n), ref, original)
    stats.update(m=m, ticks_per_row=ticks / m, k=k, n=n, bits=bits, refine=args.refine, ticks=ticks,
                 packed_bytes=packed.nbytes, metadata_bytes=meta.nbytes,
                 kernel_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                 source_sha256=hashlib.sha256((root / "linear.cpp").read_bytes()).hexdigest(),
                 fixture=str(args.fixture) if args.fixture else args.case)
    if args.omc:
        stats.update(pad_text=args.pad_text, omc_bytes=(root / "model.omc").stat().st_size, npu_partitions=1)
        deploy(root, args.out / "device" / name, x, ref)
    (root / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(name, json.dumps(stats), flush=True)
    return stats


def synthetic(case, n, k, m):
    rng = np.random.default_rng(88)
    x = rng.normal(size=k).astype(np.float16)
    w = rng.normal(size=(n, k)).astype(np.float32)
    # Keep the weights and last token identical across verification widths.
    x = np.vstack((rng.normal(size=(m - 1, k)).astype(np.float16), x))
    if case == "edge":
        # Contains every nibble, alternating signs, asymmetric offsets and a zero group.
        x[-1, :4] = [2, 1, -2, -1]
        x[-1, 4:64] = 0
        x[-1, 64:128] = 0
        w[::4] = np.arange(k) % 16 - 8
        w[1::4] = np.arange(k) % 16
        w[2::4] = -(np.arange(k) % 16)
        w[3::4, :64] = 0
    elif case == "zero":
        x.fill(0)
    return x, w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=Path(os.getenv("SDK", SDK)))
    parser.add_argument("--headers", type=Path, default=Path(HEADERS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bits", type=int, nargs="+", choices=(8, 16), default=[8, 16])
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--case", choices=("random", "edge", "zero"), default="random")
    parser.add_argument("--rows", type=int, choices=range(1, 9), default=1, help="Last M consecutive tokens")
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--n", type=int, help="Output width (default full fixture, synthetic 512)")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--omc", action="store_true")
    parser.add_argument("--pad-text", action="store_true", help="Align the OMC device text for V300 vector prefetch")
    args = parser.parse_args()
    if args.pad_text and not args.omc:
        parser.error("--pad-text requires --omc (standalone builds are already aligned)")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args.out = args.out.resolve()
    args.sdk = args.sdk.resolve()
    args.headers = args.headers.resolve()
    if args.fixture:
        with np.load(args.fixture) as sample:
            x, w = np.atleast_2d(sample["x"]), sample["w"]
            if args.rows > len(x) or (args.n is not None and not 0 < args.n <= len(w)):
                parser.error("Fixture too small for requested shape")
            x, w = x[-args.rows:], w[:args.n]
    else:
        x, w = synthetic(args.case, 512 if args.n is None else args.n, args.k, args.rows)
    validate(x, w)
    args.out.mkdir(parents=True, exist_ok=False)
    for bits in args.bits:
        experiment(args, x, w, bits)


if __name__ == "__main__":
    main()
