"""Build tiny synthetic X90 checks for PC startup failure diagnostics."""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from omc import configure_linker, project, run
from verify import HEADERS, SDK, experiment, synthetic

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "project/harmony"))
from kirin_omc_ports import _main_graph


def mixed(args):
    # Mirror h0's FP32 -> FP16 -> custom -> FP32 -> Slice around the
    # very same synthetic W4A8 projection used in the isolated check.
    src = args.out / "w4a8"
    folder = args.out / "mixed"
    folder.mkdir()
    shutil.copyfile(src / "linear.cpp", folder / "linear.cpp")
    model = onnx.load(src / "model.onnx")
    graph = model.graph
    graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
    graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    graph.output[0].type.tensor_type.shape.dim[1].dim_value = 240
    graph.node[0].input[0] = "x_half"
    graph.node[0].output[0] = "out_half"
    graph.node.insert(0, helper.make_node("Cast", ["x"], ["x_half"], name="cast_x", to=TensorProto.FLOAT16))
    graph.node.append(helper.make_node("Cast", ["out_half"], ["wide"], name="wide", to=TensorProto.FLOAT))
    for name, value in [("start", 0), ("end", 240), ("axis", 1)]:
        graph.initializer.append(numpy_helper.from_array(np.array([value], dtype=np.int64), name))
    graph.node.append(helper.make_node("Slice", ["wide", "start", "end", "axis"], ["y"], name="slice"))
    onnx.save(model, folder / "model.onnx")
    _, omg, env = project(args.sdk, args.headers, folder, 8, 3, 256, 256)
    configure_linker(folder, args.sdk, env)
    log = folder / "omg.log"
    run([omg, f"--model={folder}/model.onnx", "--framework=5", f"--output={folder}/model",
         "--input_shape=x:3,256", "--target=omc", "--platform=kirinx90", "--weight_data_type=FP16"], folder, env, log)
    text = log.read_text(errors="replace")
    parts = re.findall(r"partition type NPU:(\d+), CPU:(\d+), GPU:(\d+), ISP:(\d+)", text)
    if set(parts) != {("1", "0", "0", "0")} or "OMG generate offline model success" not in text:
        raise RuntimeError(f"Expected one NPU partition in {log}")
    verify_mixed(args.sdk, src, folder)
    target = args.out / "device/mixed"
    target.mkdir()
    shutil.copyfile(folder / "model.omc", target / "model.omc")
    original = args.out / "device/w4a8"
    shutil.copyfile(original / "x.bin", target / "x.bin")
    np.fromfile(original / "y.bin", "<f4").reshape(3, 256)[:, :240].tofile(target / "y.bin")


def verify_mixed(sdk, src, folder):
    def program(root):
        (obj,) = (root / "kernel_meta").glob("te_x90w4a8*.o")
        if obj.read_bytes() not in (root / "model.omc").read_bytes():
            raise RuntimeError(f"Missing W4A8 kernel in {root}")
        return subprocess.check_output([sdk / "tools/bisheng_compiler/bin/llvm-objcopy", "-O", "binary",
                                        "--only-section=.text", obj, "-"])

    if program(src) != program(folder):
        raise RuntimeError("Mixed and isolated W4A8 instructions differ")
    if ("executor_strided_slice_" not in (folder / "omg.log").read_text(errors="replace") or
            sum(op.type == "CastT" for op in _main_graph(folder / "model.omc").op) != 2):
        raise RuntimeError("Expected two boundary casts and a strided slice")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, default=Path(SDK))
    parser.add_argument("--headers", type=Path, default=Path(HEADERS))
    parser.set_defaults(refine=False, pad_text=True, omc=True, fixture=None, case="edge")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.sdk = args.sdk.resolve()
    args.headers = args.headers.resolve()
    args.out.mkdir(parents=True)
    x, w = synthetic(args.case, 256, 256, 3)
    for bits in (8, 16):
        experiment(args, x, w, bits)
    mixed(args)
    for name in ("w4a8", "w4a16", "mixed"):
        path = args.out / "device" / name / "model.omc"
        graph = _main_graph(path)
        (data,) = [op for op in graph.op if op.type == "Data"]
        (net,) = [op for op in graph.op if op.type == "NetOutput"]
        width, alias = (240, "slice") if name == "mixed" else (256, "projection")
        if (data.name != "x" or list(data.output_desc[0].shape.dim) != [3, 256] or
                list(net.input_desc[0].shape.dim) != [3, width] or list(net.src_name) != [alias]):
            raise ValueError(f"Unexpected ports in {path}")
        print(name, path.stat().st_size, alias)


if __name__ == "__main__":
    main()
