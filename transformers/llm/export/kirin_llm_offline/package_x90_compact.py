"""Recompile X90 projections and package only the non-weight sections for the PC plugin."""

import argparse
import json
import re
import struct
import subprocess
import zlib
from pathlib import Path

from check_qwen35_x90 import _main_graph, validate_ports

NAMES = ([f"{s}{i}{half}" for s in "pvd" for i in range(6) for half in "ab"]
         + [f"{s}{i}" for s in "hf" for i in range(4)] + ["ma", "mb", "mp", "vision"])


def native_ports(src):
    """Move only existing boundary casts out of the model. Keep FP32 inputs such as hidden and mask."""
    original = src / "build/model.omc"
    graph = _main_graph(original)
    entry = json.loads((src / "manifest.json").read_text())
    aliases = validate_ports(original, entry)
    inputs = set()
    outputs = set()
    for op in graph.op:
        if op.type != "CastT":
            continue
        if len(op.input_desc) != 1 or len(op.output_desc) != 1:
            raise ValueError(f"Unexpected cast in {original}")
        types = op.input_desc[0].dtype, op.output_desc[0].dtype
        if types == (1, 2) and op.name.startswith("graphop_data_cast_"):
            inputs.add(op.input[0].removesuffix(":0"))
        elif types == (2, 1) and op.name.startswith("netoutput_cast_"):
            outputs.add(op.src_name[0])
        else:
            raise ValueError(f"Unexpected cast {op.name} in {original}")
    options = []
    for side, selected in (("input", inputs), ("output", outputs)):
        names = []
        for p in entry[side + "s"]:
            name = p["name"]
            if (aliases[name] if side == "output" else name) in selected:
                p["dtype"] = "float16"
                names.append(name + ":FP16")
        if not names or len(names) != len(selected):
            raise ValueError(f"Ambiguous {side} casts in {original}")
        options.append(f"--{side}_type=" + ";".join(names))
    return entry, options


def weight_range(data):
    if data[:4] != b"IMOD" or struct.unpack_from("<I", data, 256) != (3,):
        raise ValueError("Expected a three-part embedded OMC")
    model, weights, tasks = struct.iter_unpack("<III", data[260:296])
    if (model[:2] != (0, 0) or weights[:2] != (1, model[2]) or not weights[2]
            or tasks[:2] != (2, model[2] + weights[2]) or 296 + tasks[1] + tasks[2] != len(data)):
        raise ValueError("Unsupported partition layout")
    return 296 + weights[1], weights[2]


def boundary(path):
    graph = _main_graph(path)
    (subgraph,) = [op for op in graph.op if op.type == "GraphOp"]
    (net,) = [op for op in graph.op if op.type == "NetOutput"]
    casts = {op.name + ":0": op.input[0] for op in graph.op if op.type == "CastT"}
    # OMG can reorder GraphOp inputs. Resolve each edge back to its named
    # Data or NetOutput port, including same-shaped pairs like sine/cosine.
    inputs = sorted((casts.get(edge, edge), d.dtype, tuple(d.shape.dim))
                    for edge, d in zip(subgraph.input, subgraph.input_desc, strict=True))
    outputs = []
    for edge, logical in zip(net.input, net.input_desc, strict=True):
        name, index = casts.get(edge, edge).rsplit(":", 1)
        if name != subgraph.name:
            raise ValueError(f"{path} output does not come from the NPU subgraph")
        d = subgraph.output_desc[int(index)]
        outputs.append((logical.name, d.dtype, tuple(d.shape.dim)))
    return (inputs, outputs), len(casts)


def pack_graph(src, dest, original, sdk, native_io=False):
    old = original.read_bytes()
    new = (dest / "model.omc").read_bytes()
    if old != (src / "build/model.omc").read_bytes():
        raise ValueError(f"{original} differs from original export")
    start, size = weight_range(old)
    end = start + size
    offset, length = weight_range(new)
    if (length != size or (not native_io and offset != start) or len(new) > len(old)
            or old[start:end] != new[offset:offset + size]):
        raise ValueError(f"{src.name} weights changed")
    entry = json.loads((src / "manifest.json").read_text())
    target = dest / "model.omc"
    expected = native_ports(src)[0] if native_io else entry
    if validate_ports(original, entry) != validate_ports(target, expected):
        raise ValueError(f"{src.name} port aliases changed")
    if native_io:
        old_io, casts = boundary(original)
        new_io, remaining = boundary(target)
        if not casts or remaining or old_io != new_io:
            raise ValueError(f"{src.name} unexpected GraphOp boundary or remaining CastT")
        print(src.name, "removed_casts", casts, flush=True)
    log = (dest / "omg.log").read_text(errors="replace")
    parts = re.findall(r"partition type NPU:(\d+), CPU:(\d+), GPU:(\d+), ISP:(\d+)", log)
    if set(parts) != {("1", "0", "0", "0")} or "OMG generate offline model success" not in log:
        raise ValueError(f"{src.name} is not a single NPU partition")
    tools = sdk / "tools/bisheng_compiler/bin"

    def code(obj):
        return subprocess.check_output([tools / "llvm-objcopy", "-O", "binary", "--only-section=.text", obj, "-"])

    objects = list((dest / "kernel_meta").glob("te_x90w4a8*.o"))
    if not objects or len(objects) != len(list((src / "build/kernel_meta").glob("te_x90w4a8*.o"))):
        raise ValueError(f"{src.name} kernel count mismatch")
    for obj in objects:
        before = src / "build/kernel_meta" / obj.name
        asm = subprocess.check_output([tools / "llvm-objdump", "-d", obj], text=True)
        if ("MMAD.s8s4" not in asm or obj.read_bytes() not in new or before.read_bytes() not in old
                or obj.stat().st_size >= before.stat().st_size or code(obj) != code(before)):
            raise ValueError(f"{obj} code mismatch")
    # Leave the entire packed weight partition on the device. The decoder
    # reconstructs this exact OMG output in a private mapping of the original.
    payload = zlib.compress(new[:offset] + new[offset + size:], 9)
    print(src.name, len(objects), "kernels", len(payload), "bytes", flush=True)
    record = struct.pack("<8s7I", src.name.encode(), len(old), zlib.crc32(old), offset, size,
                         len(new), zlib.crc32(new), len(payload))
    return record + (struct.pack("<I", start) if native_io else b"") + payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--compile", choices=NAMES, metavar="GRAPH")
    parser.add_argument("--native-io", action="store_true", help="Match OMC ports to compiled GraphOp precision")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.compile:
        from qwen35_w4a8 import compile_graph, HEADERS

        src = (args.export / args.compile).resolve()
        compile_graph(src, args.sdk.resolve(), Path(HEADERS),
                      compact_build=(args.rebuilt / args.compile / "build").resolve(),
                      io_options=native_ports(src)[1] if args.native_io else ())
        return
    if not args.model or not args.out:
        parser.error("--model and --out are required for packaging")
    records = [pack_graph(args.export / g, args.rebuilt / g / "build", args.model / g / "model.omc", args.sdk, args.native_io)
               for g in NAMES]
    args.out.write_bytes((b"X90C2" if args.native_io else b"X90C1") + b"".join(records))


if __name__ == "__main__":
    main()
