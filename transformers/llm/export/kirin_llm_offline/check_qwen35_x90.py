"""Check compiled X90 graphs, compare host ONNX and export device test data."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from experiment import VISUAL_ROUTE, sha256

sys.path.insert(0, str(VISUAL_ROUTE))
from build_kirin_offline import validate_compile_log


sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "project/harmony"))
from kirin_omc_ports import _main_graph


def validate_ports(path, entry):
    graph = _main_graph(path)
    inputs = [(op.name, op.output_desc[0]) for op in graph.op if op.type == "Data"]
    (net,) = [op for op in graph.op if op.type == "NetOutput"]
    outputs = [(d.name, d) for d in net.input_desc]
    for expected, actual in [(entry["inputs"], inputs), (entry["outputs"], outputs)]:
        if len(expected) != len(actual):
            raise ValueError("OMC port count")
        for item, (name, desc) in zip(expected, actual):
            if (
                item["name"] != name
                or item["shape"] != list(desc.shape.dim)
                or desc.dtype != {"float32": 1, "float16": 2, "int32": 7}[item["dtype"]]
            ):
                raise ValueError(f"{path}: port mismatch {item} vs {name}, {desc}")
    return dict(zip((p[0] for p in outputs), net.src_name))


def prepare(folder, dest):
    (entry,) = json.loads((folder / "manifest.json").read_text())["graphs"]
    if not entry.get("w4_grid_fp16_storage"):
        raise ValueError("Requires dequantized ONNX, not DOPT LUT codes")
    path = folder / entry["onnx"]
    if sha256(path) != entry["onnx_sha256"]:
        raise ValueError("ONNX changed")
    samples = np.load(folder / "sample.npz")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inputs = {p["name"]: samples[p["name"]] for p in entry["inputs"]}
    outputs = [p["name"] for p in entry["outputs"]]
    values = session.run(outputs, inputs)
    for name, value in zip(outputs, values):
        ref = samples[name]
        error = np.linalg.norm(value - ref) / max(np.linalg.norm(ref), 1e-8)
        print(folder.name, name, float(error), flush=True)
        if ref.shape != value.shape or not np.isfinite(error) or error > 0.001:
            raise ValueError("ORT mismatch")
    validate_compile_log((folder / "compile_external.log").read_text(errors="replace"))
    aliases = validate_ports(folder / entry["omc"], entry)
    (weight,) = entry["external_weights"]
    if Path(weight["file"]).name != "SubGraph_0.weight":
        raise ValueError("Unexpected weight name")
    dest.mkdir(parents=True, exist_ok=True)
    for file, digest in [(entry["omc"], entry["omc_sha256"]), (weight["file"], weight["sha256"])]:
        src = folder / file
        if sha256(src) != digest:
            raise ValueError("Artifact changed")
        dst = dest / src.name
        if not dst.is_file() or sha256(dst) != digest:
            shutil.copyfile(src, dst)
        if sha256(dst) != digest:
            raise ValueError("Copy mismatch")
    with (dest / "ports.txt").open("w") as stream:
        for side, ports in [("in", entry["inputs"]), ("out", entry["outputs"])]:
            for p in ports:
                name = p["name"]
                data = samples[name]
                if list(data.shape) != p["shape"] or str(data.dtype) != p["dtype"] or not np.isfinite(data).all():
                    raise ValueError(name)
                print(side, name, data.dtype, data.ndim, *data.shape, aliases.get(name, name), file=stream)
                data.tofile(dest / (name + ".bin"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for name in args.names:
        prepare(args.root / "portable" / name, args.root / "device" / name)
