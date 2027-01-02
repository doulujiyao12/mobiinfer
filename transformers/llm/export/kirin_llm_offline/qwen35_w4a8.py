"""Static W4A8 and W4A16 graphs for Qwen3.5-2B and its native MTP predictor on Kirin X90."""

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper as h, numpy_helper as nh
from transformers import AutoConfig

import qwen35_x90 as base
from package_qwen35_w4a8 import GRAPHS, PAGED_GRAPHS, TILE
from check_qwen35_x90 import validate_ports
from qwen35_blocks import target, predictor
import qwen35_paged

sys.path.insert(0, str(Path(__file__).resolve().parent / "x90_ops"))
from omc import project, run, configure_linker
from reference import quantize, pack
from norm import NORMS, compiled_norms, fuse_norms, normalize_before_query_slice, validate_norm_dispatch
from verify import SDK, HEADERS

OPS = Path(__file__).resolve().parent / "x90_ops"


def export(model, sample, ins, outs, path):
    import visual_plugin_quant_matmul_route as route

    torch.onnx.export(model, sample, str(path), opset_version=12, dynamo=False, input_names=ins, output_names=outs)
    graph, removed = route._compress_onnx(onnx.load(path))
    graph, valid = route.onnxsim_simplify(
        graph,
        tensor_size_threshold="1024KB",
        skipped_optimizers=["fuse_matmul_add_bias_into_gemm", "fuse_qkv", "eliminate_duplicate_initializer"],
    )
    if not valid:
        raise RuntimeError("Simplification failed")
    graph = route._fix_onnx_names(route._uncompress_onnx(graph, removed))
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def shape(tensor):
    return [dim.dim_value for dim in tensor.type.tensor_type.shape.dim]


class Lower:
    """Start from the same frozen graph for both the NPU and CPU reference."""

    def __init__(self, graph, device, bits=8):
        self.model = graph
        self.device = device
        if bits not in (8, 16):
            raise ValueError("Expected W4A8 or W4A16")
        self.bits = bits
        self.nodes = []
        self.constants = []
        self.matrices = []
        self.index = 0

    def name(self):
        self.index += 1
        return "w4_" + str(self.index)

    def const(self, value):
        name = self.name()
        self.constants.append(nh.from_array(np.asarray(value), name))
        return name

    def op(self, kind, *inputs, output=None, **attrs):
        name = output or self.name()
        self.nodes.append(h.make_node(kind, inputs, [name], name=self.name(), **attrs))
        return name

    def reshape(self, x, dims):
        return self.op("Reshape", x, self.const(np.asarray(dims, np.int64)))

    def cut(self, x, start, end):
        return self.op("Slice", x, self.const([start]), self.const([end]), self.const([1]))

    def project(self, x, w, m):
        # Quantize a few output tiles at a time, including the tied vocabulary head.
        n, k = w.shape
        padded = (n + 255) // 256 * 256
        pieces, params = [], []
        for offset in range(0, n, 2048):
            block = w[offset : offset + 2048]
            if len(block) % 256:
                block = np.pad(block, ((0, -len(block) % 256), (0, 0)))
            q, s, c = quantize(block, refine=True)
            if self.device:
                packed, meta = pack(q, s, c, self.bits)
                pieces.append(packed)
                params.append(meta)
            else:
                pieces.append(((q.astype(np.float32) + c[..., None]) * s[..., None]).reshape(-1, k))
        a = self.op("Cast", x, to=10)
        if self.device:
            y = self.op(f"X90W4A{self.bits}", a, self.const(np.concatenate(pieces)), self.const(np.concatenate(params)))
        else:
            a = self.op("Cast", a, to=1)
            if self.bits == 8:
                a = self.reshape(a, [m, k // 64, 64])
                peak = self.op("ReduceMax", self.op("Abs", a), axes=[2], keepdims=1)
                peak = self.op("Max", peak, self.const(np.float32(1e-10)))
                maximum = self.const(np.float32(127.0))
                code = self.op("Round", self.op("Div", self.op("Mul", a, maximum), peak))
                deq = self.op("Mul", code, self.op("Div", peak, maximum))
                a = self.reshape(deq, [m, k])
            mat = self.const(np.ascontiguousarray(np.concatenate(pieces).T))
            y = self.op("Cast", self.op("MatMul", a, mat), to=10)
        out = self.op("Cast", y, to=1)
        return self.cut(out, 0, n) if padded != n else out

    def convert(self):
        g = self.model.graph
        shapes = {t.name: shape(t) for t in [*g.input, *g.value_info, *g.output]}
        initial = {t.name: t for t in g.initializer}
        for node in g.node:
            if node.op_type not in ("MatMul", "Gemm") or node.input[1] not in initial:
                self.nodes.append(node)
                continue
            tensor = initial[node.input[1]]
            if len(tensor.dims) != 2 or min(tensor.dims) < 64:
                # Keep the two sensitive 16-wide decay/update gates and normalization columns floating point.
                self.nodes.append(node)
                continue
            attr = {a.name: h.get_attribute_value(a) for a in node.attribute}
            if attr.get("transA", 0) or attr.get("alpha", 1) != 1 or attr.get("beta", 1) != 1:
                raise ValueError(node.name)
            w = nh.to_array(tensor)
            if not attr.get("transB", 0):
                w = w.T
            n, k = w.shape
            dims = shapes[node.input[0]]
            m = int(np.prod(dims[:-1]))
            if not (m in (1, 4, TILE, 152, 608) and dims[-1] == k and k % 64 == 0):
                raise ValueError((node.name, dims, w.shape))
            x = self.reshape(node.input[0], [m, k])
            y = None
            for start in range(0, k, 2048):
                stop = min(k, start + 2048)
                part = self.cut(x, start, stop) if k > 2048 else x
                value = self.project(part, w[:, start:stop], m)
                y = value if y is None else self.op("Add", y, value)
            if len(node.input) == 3:
                y = self.op("Add", y, node.input[2])
            self.op("Reshape", y, self.const([*dims[:-1], n]), output=node.output[0])
            self.matrices.append(dict(name=node.name, m=m, k=k, n=n))
        used = {key for node in self.nodes for key in node.input}
        del g.node[:]
        del g.value_info[:]
        del g.initializer[:]
        g.node.extend(self.nodes)
        g.initializer.extend(v for key, v in initial.items() if key in used)
        g.initializer.extend(self.constants)
        if not self.matrices or any(
            len(t.dims) == 2 and min(t.dims) >= 256 and list(t.dims) != [608, 1024]
            for t in g.initializer
            if t.name in initial
        ):
            raise ValueError("Unbound weight matrix")
        if not self.device:
            onnx.checker.check_model(self.model)
        return self.matrices


def embedding_graph(root, name):
    # Each packed byte holds one lane from two consecutive groups. A 256-byte
    # vector carries four such pairs in the P0..P3 byte positions.
    model, cases, ins, outs = base.language(name)
    table = model.weight.detach().numpy()
    codes, metadata, dequantized = [], [], []
    for start in range(0, len(table), 2048):
        q, scale, correction = quantize(table[start : start + 2048], refine=True)
        p = q.reshape(-1, 4, 4, 2, 64)
        packed = ((p[:, :, :, 0] & 15) | (p[:, :, :, 1] << 4)).transpose(0, 1, 3, 2)
        codes.append(packed.copy().view("u1"))
        metadata.append(np.concatenate((scale, correction), axis=1))
        decoded = (q.astype(np.float32) + correction[..., None]) * scale[..., None]
        dequantized.append(decoded.reshape(-1, 2048).astype(np.float16))
    token = h.make_tensor_value_info("token", 6, [1, 1])
    y = h.make_tensor_value_info("embedding", 1, [1, 2048])

    def save(filename, nodes, constants):
        initializers = [nh.from_array(value, key) for key, value in constants.items()]
        graph = h.make_graph(nodes, name, [token], [y], initializers)
        onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 12)], ir_version=8), root / filename)

    save(
        "model.onnx",
        [
            h.make_node("X90W4Embedding", ["token", "w", "meta"], ["row"], name="lookup"),
            h.make_node("Cast", ["row"], ["embedding"], to=1, name="convert"),
        ],
        {"w": np.concatenate(codes).ravel(), "meta": np.concatenate(metadata).ravel()},
    )
    save(
        "host.onnx",
        [
            h.make_node("Gather", ["table", "token"], ["row"]),
            h.make_node("Reshape", ["row", "dims"], ["flat"]),
            h.make_node("Cast", ["flat"], ["embedding"], to=1),
        ],
        {"table": np.concatenate(dequantized), "dims": np.array([1, 2048], np.int64)},
    )
    sample = cases[0]
    entry = dict(inputs=ports(ins, sample), outputs=ports(outs, [model(*sample).reshape(1, 2048)]))
    (root / "manifest.json").write_text(json.dumps(entry))
    ref_run(root, {"token": sample[0].numpy()}, outs)


def compile_graph(root, sdk, headers, *, compact_build=None, io_options=(), bits=8):
    folder = compact_build if compact_build is not None else root / "build"
    folder.mkdir(parents=True)
    embedding = root.name.startswith("e")
    source = "embedding.cpp" if embedding else "linear.cpp"
    shutil.copyfile(OPS / source, folder / source)
    norms = ()
    if bits == 16 and not embedding:
        ops = {n.op_type for n in onnx.load(root / "model.onnx").graph.node}
        norms = tuple(name for name in NORMS if name in ops)
        if norms:
            shutil.copyfile(OPS / "norm.cpp", folder / "norm.cpp")
    _, omg, env = project(sdk, headers, folder, bits, None, None, None, embedding=embedding, norms=norms)
    configure_linker(folder, sdk, env, compact=compact_build is not None)
    entry = json.loads((root / "manifest.json").read_text())
    inputs = ";".join(p["name"] + ":" + ",".join(map(str, p["shape"])) for p in entry["inputs"])
    log = folder / "omg.log"
    run(
        [
            omg,
            f"--model={root}/model.onnx",
            "--framework=5",
            f"--output={folder}/model",
            f"--input_shape={inputs}",
            *io_options,
            "--target=omc",
            "--platform=kirinx90",
            "--weight_data_type=FP16",
        ],
        folder,
        env,
        log,
        timeout=1200,
    )
    text = log.read_text(errors="replace")
    parts = re.findall(r"partition type NPU:(\d+), CPU:(\d+), GPU:(\d+), ISP:(\d+)", text)
    if set(parts) != {("1", "0", "0", "0")} or "OMG generate offline model success" not in text:
        raise ValueError(f"Not a single NPU partition in {log}")
    if norms:
        validate_norm_dispatch(folder)
    print("Compiled", root.name, flush=True)


def ref_run(root, inputs, args):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(root / "host.onnx"), opts, providers=["CPUExecutionProvider"])
    arrays = dict(inputs)
    arrays.update(zip(args, session.run(args, inputs)))
    for name, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(name)
    np.savez(root / "sample.npz", **arrays)


def ports(names, tensors):
    return [dict(name=n, shape=list(v.shape), dtype=str(v.numpy().dtype)) for n, v in zip(names, tensors)]


def freeze(root, name, hf):
    if name == "vision":
        model, cases, ins, outs = base.vision()
    elif name == "mtp":
        model, cases, ins, outs = predictor(hf)
    elif name not in GRAPHS:
        model, cases, ins, outs = qwen35_paged.sample(name, hf)
    elif name[0] in "dv":
        model, cases, ins, outs = target(int(name[1]), 1 if name[0] == "d" else 4, hf)
    else:
        model, _, ins, outs = base.language("h" + name[1])
        m = 1 if name[0] == "h" else 4
        cases = [(hf["hidden"][-1][:, -m:],)]
    sample = cases[-1]
    values = base.tensors(model(*sample))
    input_arrays = {key: x.numpy() for key, x in zip(ins, sample)}
    np.savez(root / "float.npz", **input_arrays, **{key: x.numpy() for key, x in zip(outs, values)})
    (root / "manifest.json").write_text(json.dumps(dict(inputs=ports(ins, sample), outputs=ports(outs, values))))
    export(model, sample, ins, outs, root / "float.onnx")
    print("Frozen", name, flush=True)


def lower(root, device, bits=8):
    if root.name.startswith("att"):
        shutil.copyfile(root / "float.onnx", root / ("model.onnx" if device else "host.onnx"))
        (root / "matrices.json").write_text("[]")
        return
    lowerer = Lower(onnx.load(root / "float.onnx"), device, bits)
    matrices = lowerer.convert()
    if device and bits == 16:
        fuse_norms(lowerer.model.graph)
        normalize_before_query_slice(lowerer.model.graph)
    path = root / ("model.onnx" if device else "host.onnx")
    onnx.save(lowerer.model, path)
    audit = json.dumps(matrices, indent=2)
    if device:
        (root / "matrices.json").write_text(audit)
    elif (root / "matrices.json").read_text() != audit:
        raise ValueError("Different bindings")
    print("Bound", root.name, device, len(matrices), flush=True)


def audit(root, sdk, device, bits=8):
    graph = onnx.load(root / "model.onnx").graph
    folder = root / "build"
    omc = folder / "model.omc"
    entry = json.loads((root / "manifest.json").read_text())
    aliases = validate_ports(omc, entry)
    embedding = root.name.startswith("e")
    kernels = list((folder / "kernel_meta").glob("te_x90w4*.o"))
    if not kernels and not root.name.startswith("att"):
        raise ValueError("Missing custom kernels")
    data = omc.read_bytes()
    for obj in kernels:
        asm = subprocess.check_output([sdk / "tools/bisheng_compiler/bin/llvm-objdump", "-d", obj], text=True)
        instruction = "VCVTIF.s42f16" if embedding or bits == 16 else "MMAD.s8s4"
        if instruction not in asm or obj.read_bytes() not in data or (bits == 16 and "MMAD.s8s4" in asm):
            raise ValueError(obj)
    expected = "X90W4Embedding" if embedding else f"X90W4A{bits}"
    operators = {n.op_type for n in graph.node if n.op_type.startswith("X90")}
    if bits == 16 and operators.intersection(NORMS):
        validate_norm_dispatch(folder)
        checked = set()
        for norm, _, _, obj in compiled_norms(folder):
            asm = subprocess.check_output([sdk / "tools/bisheng_compiler/bin/llvm-objdump", "-d", obj], text=True)
            if "VCADD.f32" not in asm or "VSQRT.f32" not in asm or obj.read_bytes() not in data:
                raise ValueError(f"Invalid normalization binary {obj}")
            checked.add(norm)
        if checked != operators.intersection(NORMS):
            raise ValueError(f"Normalization kernels disagree with graph in {root}")
        operators -= checked
    if operators != (set() if root.name.startswith("att") else {expected}):
        raise ValueError(f"Unexpected operators in {root}: {operators}")
    weights = {n.input[i] for n in graph.node if n.op_type == expected for i in (1, 2)}
    for value in graph.initializer:
        if value.name in weights:
            if value.raw_data not in data:
                raise ValueError("Packed data missing: " + value.name)
            weights.remove(value.name)
    if weights:
        raise ValueError(weights)
    samples = np.load(root / "sample.npz")
    device.mkdir(parents=True, exist_ok=True)
    with (device / "ports.txt").open("w") as stream:
        for side, plist in [("in", entry["inputs"]), ("out", entry["outputs"])]:
            for p in plist:
                n = p["name"]
                a = samples[n]
                if list(a.shape) != p["shape"] or str(a.dtype) != p["dtype"] or not np.isfinite(a).all():
                    raise ValueError(n)
                print(side, n, a.dtype, a.ndim, *a.shape, aliases.get(n, n), file=stream)
                a.tofile(device / (n + ".bin"))
    shutil.copyfile(omc, device / "model.omc")
    print("Verified", device, len(kernels), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/temp/models/Qwen3.5-2B"))
    parser.add_argument("--sdk", type=Path, default=Path(os.getenv("SDK", SDK)))
    parser.add_argument("--headers", type=Path, default=Path(HEADERS))
    parser.add_argument("--activation-bits", choices=(8, 16), type=int, default=8)
    parser.add_argument("name", choices=sorted(set(GRAPHS + PAGED_GRAPHS)))
    stages = ["freeze", "model", "compile", "host", "audit"]
    parser.add_argument("--stages", nargs="+", default=stages, choices=stages)
    args = parser.parse_args()
    torch.set_num_threads(4)
    base.config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    tc, vc = base.config.text_config, base.config.vision_config
    if (
        base.config.model_type != "qwen3_5"
        or tc.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 6
        or (
            tc.hidden_size,
            tc.vocab_size,
            tc.intermediate_size,
            tc.num_key_value_heads,
            tc.head_dim,
            tc.mtp_num_hidden_layers,
        )
        != (2048, 248320, 6144, 2, 256, 1)
        or not tc.tie_word_embeddings
        or (vc.hidden_size, vc.depth, vc.patch_size, vc.spatial_merge_size) != (1024, 24, 16, 2)
    ):
        parser.error("Expected a Qwen3.5-2B checkpoint with tied embeddings and a single MTP layer")
    args.compiler_work_dir = args.output.resolve()
    args.portable = True
    base.args = args
    root = args.compiler_work_dir / args.name
    for stage in args.stages:
        if stage == "freeze":
            root.mkdir(parents=True)
            hf = torch.load(args.output / "hf.pt", weights_only=True)
            if args.name.startswith("e"):
                embedding_graph(root, args.name)
            else:
                freeze(root, args.name, hf)
        elif stage == "compile":
            compile_graph(root, args.sdk, args.headers, bits=args.activation_bits)
        elif stage in ("host", "model"):
            if args.name.startswith("e"):
                continue
            lower(root, stage == "model", args.activation_bits)
            gc.collect()
            if stage == "host":
                entry = json.loads((root / "manifest.json").read_text())
                a = np.load(root / "float.npz")
                ref_run(root, {p["name"]: a[p["name"]] for p in entry["inputs"]}, [p["name"] for p in entry["outputs"]])
        elif stage == "audit":
            audit(root, args.sdk, args.compiler_work_dir / "device" / args.name, args.activation_bits)
        else:
            raise ValueError(stage)


if __name__ == "__main__":
    main()
