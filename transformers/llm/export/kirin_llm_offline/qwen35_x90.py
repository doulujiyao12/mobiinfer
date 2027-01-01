#!/usr/bin/env python3
"""Qwen3.5-2B X90 static, batch-one, W4A16 experimental build."""

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import onnx
from torch import nn
from safetensors import safe_open
from transformers import AutoConfig
from experiment import VISUAL_ROUTE, save_json, sha256
from static_kv import StaticVisionFull
from w4a16 import cache_quantized_weights, encoded_copy, lower_linear_gemm
from external_weights import compile_external

sys.path.insert(0, str(VISUAL_ROUTE))


def load(module, prefix):
    with safe_open(str(next(args.model.glob("*.safetensors"))), framework="pt") as f:
        module.load_state_dict({k: f.get_tensor(prefix + k).float() for k in module.state_dict()}, strict=True)
    return module.eval()


class FixedVision(nn.Module):
    def __init__(self, visual, indices, weights):
        super().__init__()
        self.full = StaticVisionFull(visual)
        self.register_buffer("positions", (self.full.pre.position(indices) * weights.unsqueeze(-1)).sum(1))
        for layer in list(self.full.blocks.layers) + [self.full.post.merger]:
            for key, child in list(layer.named_children()):
                if isinstance(child, nn.LayerNorm):
                    setattr(layer, key, StaticNorm(child))

    def forward(self, patches, cosine, sine, mask):
        pre = self.full.pre
        x = nn.functional.linear(patches, pre.weight, pre.bias) + self.positions
        return self.full.post(*self.full.blocks(x.unsqueeze(0), cosine, sine, mask))


class StaticNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        width = x.shape[-1]
        center = x - x @ torch.full((width, 1), 1.0 / width)
        return normalize(center, self.norm.eps) * self.norm.weight + self.norm.bias


def vision():
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from PIL import Image

    vc = config.vision_config
    vc._attn_implementation = "eager"
    v = load(Qwen3_5VisionModel(vc), "model.visual.")
    grid = torch.tensor([[1, 38, 16]])
    i, w = get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
    )
    r = v.rotary_pos_emb(get_vision_position_ids(grid, 2)).reshape(608, -1).repeat(1, 2)[None, None]
    cases = []
    for path in sorted((VISUAL_ROUTE / "calib_images").glob("*.jpg"))[:5]:
        image = Image.open(path).convert("RGB").resize((256, 608), Image.Resampling.BICUBIC)
        p = torch.from_numpy(np.asarray(image).astype(np.float32) / 127.5 - 1)
        p = p.permute(2, 0, 1)[None].repeat(2, 1, 1, 1).reshape(1, 2, 3, 19, 2, 16, 8, 2, 16)
        cases.append(
            (
                p.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(608, 1536),
                i.int(),
                w,
                r.cos(),
                r.sin(),
                torch.zeros(1, 1, 608, 608),
            )
        )
    if args.portable:
        ref = StaticVisionFull(v)(*cases[-1])[0]
        model = FixedVision(v, i.int(), w)
        cases = [(c[0], *c[3:]) for c in cases]
        err = (model(*cases[-1])[0] - ref).norm() / ref.norm()
        print("vision float relative L2", float(err))
        if not err < 0.001:
            raise ValueError("Visual lowering mismatch")
        return model, cases, ["patches", "cosine", "sine", "mask"], ["image"]
    return StaticVisionFull(v), cases, ["patches", "indices", "weights", "cosine", "sine", "mask"], ["image"]


def calibration():
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    tc = config.text_config
    tc._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": "你好，1加1等于多少？"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer.encode(tokens, add_special_tokens=False, return_tensors="pt")
    model = load(Qwen3_5TextModel(tc), "model.language_model.")
    out = model(ids, use_cache=False, output_hidden_states=True)
    data = {"ids": ids, "hidden": [h.clone() for h in out.hidden_states]}
    torch.save(data, args.compiler_work_dir / "hf.pt")
    print("HF reference", ids, len(data["hidden"]))


CAPACITY = 512


def rms(x, norm):
    return normalize(x, norm.eps) * (1 + norm.weight)


def normalize(x, eps, mean=True):
    # Use a constant column product instead of unsupported ND ReduceMean/Sqrt.
    width = x.shape[-1]
    flat = x.reshape(-1, width)
    coef = torch.full((width, 1), 1.0 / width if mean else 1.0)
    variance = (flat * flat) @ coef
    return (flat * (variance + eps).pow(-0.5)).reshape_as(x)


def delta(att, x, history, state):
    # Keep just three previous unfiltered projections for the four-tap convolution.
    buf = torch.cat((history, att.in_proj_qkv(x)), dim=1)
    mixed = sum(buf[:, i, :] * att.conv1d.weight[:, 0, i] for i in range(4))
    q, k, v = nn.functional.silu(mixed).reshape(3, 16, 128).unbind(0)
    q, k = normalize(q, 1e-6, False), normalize(k, 1e-6, False)
    q, k, v = [u.reshape(16, 1, 128) for u in (q, k, v)]
    beta = att.in_proj_b(x).sigmoid().reshape(16, 1, 1)
    t = att.in_proj_a(x) + att.dt_bias
    # Stable softplus avoids exp overflow on the FP16 path.
    sp = t.relu() + torch.log(1 + torch.exp(-t.abs()))
    decay = torch.exp(-att.A_log.exp() * sp).reshape(16, 1, 1)
    state = (state.reshape(1, 16, 128, 128) * decay.reshape(1, 16, 1, 1)).reshape(16, 128, 128)
    update = (v - torch.matmul(k, state)) * beta
    state = state + torch.matmul(k.transpose(1, 2), update)
    y = torch.matmul(q * (128**-0.5), state).reshape(1, 1, 16, 128)
    y = normalize(y, att.norm.variance_epsilon) * att.norm.weight
    y = y * nn.functional.silu(att.in_proj_z(x).reshape(1, 1, 16, 128))
    return att.out_proj(y.reshape(1, 1, 2048)), buf[:, 1:], state


def attention(att, x, keys, values, cos, sin, mask):
    def rotate(t):
        a, b, tail = torch.split(t, [32, 32, 192], dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin, tail), dim=-1)

    q, gate = att.q_proj(x).reshape(1, 8, 512).chunk(2, dim=-1)
    q = rotate(rms(q, att.q_norm)).reshape(2, 4, 256)
    k = rotate(rms(att.k_proj(x).reshape(1, 2, 256), att.k_norm)).reshape(2, 1, 256)
    v = att.v_proj(x).reshape(2, 1, 256)
    # GQA: four queries share each KV head. Current token always occupies the final column.
    kt = torch.cat([keys, k], 1)
    vt = torch.cat([values, v], 1)
    p = (torch.matmul(q * 0.25, kt.transpose(1, 2) * 0.25) + mask).softmax(-1)
    y = torch.matmul(p, vt).reshape(1, 8, 256) * gate.sigmoid()
    return att.o_proj(y.reshape(1, 1, 2048)), k, v


class Decoder(nn.Module):
    def __init__(self, start):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

        tc = config.text_config
        self.layers = nn.ModuleList(
            [load(Qwen3_5DecoderLayer(tc, i), f"model.language_model.layers.{i}.") for i in range(start, start + 4)]
        )
        self.final = load(Qwen3_5RMSNorm(2048), "model.language_model.norm.") if start == 20 else None

    def forward(self, hidden, conv, recurrent, keys, values, cos, sin, mask):
        histories, states = [], []
        for i, layer in enumerate(self.layers):
            x = rms(hidden, layer.input_layernorm)
            if i < 3:
                y, c, s = delta(layer.linear_attn, x, conv[i : i + 1], recurrent[i])
                histories.append(c)
                states.append(s.unsqueeze(0))
            else:
                y, k, v = attention(layer.self_attn, x, keys, values, cos, sin, mask)
            hidden = hidden + y
            hidden = hidden + layer.mlp(rms(hidden, layer.post_attention_layernorm))
        if self.final is not None:
            hidden = rms(hidden, self.final)
        return hidden, torch.cat(histories), torch.cat(states), k, v


def language(name):
    hidden = torch.load(args.compiler_work_dir / "hf.pt", weights_only=True)["hidden"]
    index = int(name[1:])
    if name[0] in "he":
        width = 62080
        with safe_open(str(next(args.model.glob("*.safetensors"))), framework="pt") as f:
            w = f.get_slice("model.language_model.embed_tokens.weight")[index * width : (index + 1) * width].float()
        if name.startswith("e"):
            model = nn.Embedding.from_pretrained(w)
            return model, [(torch.tensor([[42]], dtype=torch.int32),)], ["token"], ["embedding"]
        model = nn.Sequential(nn.Linear(2048, width, bias=False))
        model[0].weight = nn.Parameter(w)
        return model, [(hidden[-1][:, :-1],), (hidden[-1][:, -1:],)], ["hidden"], ["logits"]
    start = 4 * index
    model = Decoder(start).eval()
    c = torch.zeros(3, 3, 6144)
    s = torch.zeros(3, 16, 128, 128)
    keys = torch.zeros(2, CAPACITY - 1, 256)
    values = torch.zeros_like(keys)
    rows, outputs = [], []
    for t, token in enumerate(hidden[start].split(1, 1)):
        phase = (t / (1e7 ** (torch.arange(32) / 32))).reshape(1, 1, 32)
        mask = torch.zeros(1, 1, CAPACITY)
        mask[:, :, t:-1] = -10000
        inp = (token, c, s, keys.clone(), values.clone(), phase.cos(), phase.sin(), mask)
        y, c, s, k, v = model(*inp)
        outputs.append(y)
        rows.append(inp)
        keys[:, t : t + 1] = k
        values[:, t : t + 1] = v
    expected = hidden[start + 4]
    err = float((torch.cat(outputs, 1) - expected).norm() / expected.norm())
    print(name, "HF relative L2", err)
    if err > 0.001 or not np.isfinite(err):
        raise ValueError("Float recurrence differs from HF")
    return (
        model,
        rows,
        ["hidden", "conv", "recurrent", "keys", "values", "cosine", "sine", "mask"],
        ["result", "conv_next", "recurrent_next", "key_next", "value_next"],
    )


def quantize(model, samples, folder):
    import visual_plugin_quant_matmul_route as route

    route.require_dopt()
    from dopt.dopt_lm import do_opt as sdk

    path = str(folder / "strategy.json")
    sdk.generate_config_file(model, path)
    policy = json.loads(Path(path).read_text())
    for name, layer in policy["layer_strategy"].items():
        layer["quant_strategy"] = "float"
        if layer["type"] == str(nn.Linear):
            layer.update(
                quant_strategy="Quant_act_weight_eco",
                weight={"bit": 4, "group_size": 64},
                input={"bit": 16, "unsigned_quant": False, "input_algo": "min_max"},
                output={"bit": 16, "per_channel": True, "input_algo": "min_max"},
            )
    save_json(path, policy)
    q = sdk.optimize_model(copy.deepcopy(model), path).eval()
    sdk.set_quant_state(q, True, True)
    sdk.set_calibrate_state(q, True)
    for j, sample in enumerate(samples):
        q(*sample)
        if not j:
            for m in q.modules():
                if hasattr(getattr(m, "quant_op", None), "weight_quantizer"):
                    m.quant_op.weight_quantizer.set_calibrate_state(False)
    sdk.set_calibrate_state(q, False)
    sdk.set_quant_state(q, True, True)
    route.ensure_route_layout(str(folder))
    audit = route.serialize_quantized_weights(q, str(folder), True)
    if not audit["layers"] or not all(m["dtype"] == "UINT4" and m["lut_mode"] for m in audit["layers"]):
        raise ValueError("Expected audited UINT4 LUT matrices")
    save_json(folder / "audit.json", audit)
    fake = torch.load(folder / "quant_output/fake_quant_weight.pth", weights_only=True, map_location="cpu")
    ref = cache_quantized_weights(q)
    return ref, encoded_copy(ref, fake, route._FLinearMatmul), fake, audit


def tensors(x):
    return (x,) if torch.is_tensor(x) else tuple(x)


def export(name, model, cases, inputs, outputs):
    import visual_plugin_quant_matmul_route as route

    folder = args.output / name
    folder.mkdir(parents=True, exist_ok=True)
    sample = cases[-1]
    expected = tensors(model(*sample))
    ref, encoded, fake, audit = quantize(model, cases[:-1], folder)
    actual = tensors(ref(*sample))
    delta = [float((x - y).norm() / x.norm().clamp_min(1e-8)) for x, y in zip(expected, actual)]
    print("relative L2", name, delta)
    if not all(np.isfinite(delta)):
        raise ValueError("Non-finite reference")
    np.savez(folder / "sample.npz", **dict(zip(inputs + outputs, sample + actual)))
    path = folder / "model.onnx"
    torch.onnx.export(
        encoded, sample, str(path), opset_version=12, dynamo=False, input_names=inputs, output_names=outputs
    )
    route.process_onnx_for_omg(str(path), fp16=False)
    graph = lower_linear_gemm(onnx.load(str(path)))
    arrays = {a.name: onnx.numpy_helper.to_array(a) for a in graph.graph.initializer}
    import hashlib

    def signature(x):
        return hashlib.sha256(np.ascontiguousarray(x)).digest()

    by_weight = {}
    for node in graph.graph.node:
        if node.op_type == "MatMul" and node.input[1] in arrays:
            by_weight.setdefault(signature(arrays[node.input[1]]), []).append(node)
    for layer in audit["layers"]:
        key = layer["name"]
        weight = fake[key + ".weight"].numpy().T
        matches = by_weight.get(signature(weight), [])
        if len(matches) != 1 or not np.array_equal(arrays[matches[0].input[1]], weight):
            raise ValueError("Ambiguous W4 binding: " + key)
        matches[0].name = key
    onnx.save(graph, str(path))
    onnx.checker.check_model(str(path))

    def ports(names, values):
        return [dict(name=k, shape=list(v.shape), dtype=str(v.numpy().dtype)) for k, v in zip(names, values)]

    entry = dict(
        name=name,
        onnx="model.onnx",
        onnx_sha256=sha256(path),
        external_data_sha256={},
        inputs=ports(inputs, sample),
        outputs=ports(outputs, actual),
        relative_l2=delta,
        quantization=dict(parameters="quant_output/quant_params_file", parameters_sha256=audit["quant_params_sha256"]),
    )
    save_json(folder / "manifest.json", {"graphs": [entry]})


def portable(name, model, cases, inputs, outputs):
    # Weight-only fallback for platforms rejecting native UINT4 MatMul.
    # The OMC consumes FP16 weights, never raw quantizer codes.
    import visual_plugin_quant_matmul_route as route

    folder = args.output / name
    folder.mkdir(parents=True, exist_ok=True)
    sample = cases[-1]
    expected = tensors(model(*sample))
    matrices = {}
    for key, layer in model.named_modules():
        if not isinstance(layer, nn.Linear) and not (name.startswith("e") and isinstance(layer, nn.Embedding)):
            continue
        w = layer.weight.view(-1, 64)
        # Group-wise affine min/max grid; include zero to keep zero exact.
        lo, hi = w.amin(1, True).clamp_max(0), w.amax(1, True).clamp_min(0)
        scale = ((hi - lo) / 15).clamp_min(1e-7)
        zero = (-lo / scale).round()
        code = (w / scale + zero).round().clamp(0, 15)
        w.copy_((code - zero) * scale)
        matrices[key or "embedding"] = list(layer.weight.shape)
    actual = tensors(model(*sample))
    delta = [float((x - y).norm() / x.norm().clamp_min(1e-8)) for x, y in zip(expected, actual)]
    print(name, "W4 grid relative L2", delta)
    if not all(np.isfinite(delta)):
        raise ValueError("Non-finite output")
    np.savez(folder / "sample.npz", **dict(zip(inputs + outputs, sample + actual)))
    path = folder / "model.onnx"
    torch.onnx.export(
        model, sample, str(path), opset_version=12, dynamo=False, input_names=inputs, output_names=outputs
    )
    graph = onnx.load(str(path))
    graph, removed = route._compress_onnx(graph)
    graph, ok = route.onnxsim_simplify(
        graph,
        tensor_size_threshold="1024KB",
        skipped_optimizers=["fuse_matmul_add_bias_into_gemm", "fuse_qkv", "eliminate_duplicate_initializer"],
    )
    if not ok:
        raise ValueError("Simplification failed")
    graph = route._fix_onnx_names(route._uncompress_onnx(graph, removed))
    onnx.save(graph, str(path))

    def ports(names, values):
        return [dict(name=k, shape=list(v.shape), dtype=str(v.numpy().dtype)) for k, v in zip(names, values)]

    entry = dict(
        name=name,
        onnx="model.onnx",
        onnx_sha256=sha256(path),
        external_data_sha256={},
        inputs=ports(inputs, sample),
        outputs=ports(outputs, actual),
        relative_l2=delta,
        w4_grid_fp16_storage=matrices,
    )
    save_json(folder / "manifest.json", {"graphs": [entry]})


def compile_graph(name):
    folder = args.output / name
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    compile_external(
        SimpleNamespace(args=args, output=folder, manifest=manifest, save=lambda: save_json(path, manifest))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--model", type=Path, default=Path("/temp/models/Qwen3.5-2B"))
    parser.add_argument("--output", type=Path, default=Path("/temp/work/q35x90"))
    parser.add_argument(
        "--ddk", type=Path, default=Path(os.getenv("SDK", "/temp/huawei-sdk/cann-9.2.0-7.0.1.1/sdk/cann-9.2.0")) / "omg"
    )
    parser.add_argument("--portable", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--export-only", action="store_true")
    stage.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.compiler_work_dir = args.output
    if args.portable:
        args.output = args.output / "portable"
        args.output.mkdir(parents=True, exist_ok=True)
    args.platform = "kirinx90"
    torch.set_num_threads(8)
    torch.manual_seed(35)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if (
        config.model_type != "qwen3_5"
        or config.text_config.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 6
        or config.text_config.hidden_size != 2048
        or config.text_config.vocab_size != 248320
    ):
        parser.error("This experiment requires Qwen3.5-2B with 24 mixed-attention layers")
    with torch.no_grad():
        for name in args.names:
            if name not in {"calibration", "vision"} and name not in [f"d{i}" for i in range(6)] + [
                f"{k}{i}" for k in ("h", "e") for i in range(4)
            ]:
                parser.error("Use calibration, vision, d0-d5, h0-h3 or e0-e3")
            if not args.portable and name.startswith("e"):
                parser.error("Embedding probes require --portable")
            if name == "calibration":
                calibration()
                continue
            if not args.compile_only:
                if (args.output / name / "external/external.omc").exists():
                    parser.error("Use a fresh output directory for rebuilding")
                (portable if args.portable else export)(name, *(vision() if name == "vision" else language(name)))
            if not args.export_only:
                compile_graph(name)
