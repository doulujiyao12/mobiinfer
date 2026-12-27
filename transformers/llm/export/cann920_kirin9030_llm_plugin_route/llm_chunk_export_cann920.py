#!/usr/bin/env python3
"""CANN 9.2.0 + Kirin9030 Multi-Gear Dynamic-Shape LLM Decoder Chunk Exporter.

Implements the State-Delta KV Cache architecture designed for MNN's CANN `.omc`
`OpType_Plugin`:
  - External dynamic inputs (dynamic dim `q_len`, compiled with --dynamic_dims):
      hidden_states : [1, q_len, hidden_size]
      rotary_cos    : [1, 1, q_len, head_dim]
      rotary_sin    : [1, 1, q_len, head_dim]
      local_mask    : [1, 1, q_len, q_len]
  - Internal persistent state inputs (STATIC max_ctx, managed by Plugin ION KV):
      past_kv_mask  : [1, 1, 1, max_ctx]
      past_k_<i>    : [1, num_kv_heads, max_ctx, head_dim]
      past_v_<i>    : [1, num_kv_heads, max_ctx, head_dim]
  - Outputs:
      hidden_states_out : [1, q_len, hidden_size]
      new_k_<i>         : [1, num_kv_heads, q_len, head_dim]
      new_v_<i>         : [1, num_kv_heads, q_len, head_dim]

Strictly <= 4D tensors throughout, zero dynamic Expand/ScatterND, zero baked
trace seq_len constants in Reshape nodes, and full dopt_lm W8A8/W8A16 support.
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
from packaging.version import Version

try:
    from onnxsim import simplify as onnxsim_simplify
except Exception:
    onnxsim_simplify = None


def _ensure_yaspin_stub():
    if "yaspin" in sys.modules:
        return
    try:
        import yaspin  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    stub = types.ModuleType("yaspin")

    class _DummySpinner:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def ok(self, *args, **kwargs):
            pass

        def fail(self, *args, **kwargs):
            pass

    stub.yaspin = lambda *args, **kwargs: _DummySpinner()
    sys.modules["yaspin"] = stub


_ensure_yaspin_stub()

try:
    from dopt_lm.do_opt import (
        generate_config_file,
        generate_quant_params,
        optimize_model,
        set_calibrate_state,
        set_quant_state,
    )
    DOPT_IMPORT_ERROR = None
except ModuleNotFoundError:
    try:
        from dopt.dopt_lm.do_opt import (
            generate_config_file,
            generate_quant_params,
            optimize_model,
            set_calibrate_state,
            set_quant_state,
        )
        DOPT_IMPORT_ERROR = None
    except ModuleNotFoundError as exc:
        DOPT_IMPORT_ERROR = exc


SIZE_1MB = 1024 * 1024
COMPRESS_NODE_TYPES = ("Conv", "Gemm", "MatMul")
_CONST_VAL = 0.01
MASK_NEG_INF = -32700.0


def require_dopt():
    if DOPT_IMPORT_ERROR is not None:
        raise RuntimeError(
            "dopt_lm is required for quantized mode; source env_cann920.sh first."
        ) from DOPT_IMPORT_ERROR


def rms_norm_explicit(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def rotate_half_4d(x: torch.Tensor, half_dim: int) -> torch.Tensor:
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv_4d(x: torch.Tensor, kv_heads: int, groups: int, head_dim: int) -> torch.Tensor:
    """Strictly 4D GQA head repeat compatible with dynamic sequence length."""
    if groups == 1:
        return x
    # x: [1, kv_heads, S, head_dim] -> [kv_heads, 1, S, head_dim]
    x_4d = x.reshape(kv_heads, 1, -1, head_dim)
    x_rep = torch.cat([x_4d] * groups, dim=1)
    return x_rep.reshape(1, kv_heads * groups, -1, head_dim)


class FLinearMatmul(nn.Module):
    """Plain 2D MatMul projection whose ONNX node name matches nn.Linear."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.data.clone(), requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(x, self.weight.t())
        if self.bias is not None:
            out = out + self.bias
        return out


class StateDeltaAttention(nn.Module):
    def __init__(self, hf_attn: nn.Module, text_cfg, prepare_export: bool = False):
        super().__init__()
        self.hidden_size = int(text_cfg.hidden_size)
        self.num_heads = int(text_cfg.num_attention_heads)
        self.num_kv_heads = int(text_cfg.num_key_value_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = int(text_cfg.head_dim)
        self.half_head_dim = self.head_dim // 2
        self.scaling = 1.0 / math.sqrt(float(self.head_dim))
        self.rms_eps = float(text_cfg.rms_norm_eps)

        wrap = FLinearMatmul if prepare_export else copy.deepcopy
        self.q_proj = wrap(hf_attn.q_proj)
        self.k_proj = wrap(hf_attn.k_proj)
        self.v_proj = wrap(hf_attn.v_proj)
        self.o_proj = wrap(hf_attn.o_proj)

        self.has_qk_norm = hasattr(hf_attn, "q_norm") and hasattr(hf_attn, "k_norm")
        if self.has_qk_norm:
            self.q_norm_weight = nn.Parameter(hf_attn.q_norm.weight.data.clone(), requires_grad=False)
            self.k_norm_weight = nn.Parameter(hf_attn.k_norm.weight.data.clone(), requires_grad=False)
            self.q_norm_eps = float(getattr(hf_attn.q_norm, "variance_epsilon", self.rms_eps))
            self.k_norm_eps = float(getattr(hf_attn.k_norm, "variance_epsilon", self.rms_eps))

    def _proj_2d(self, proj: nn.Module, x_3d: torch.Tensor, out_dim: int) -> torch.Tensor:
        x_2d = x_3d.reshape(-1, proj.in_features)
        y_2d = proj(x_2d)
        return y_2d.reshape(1, -1, out_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        local_mask: torch.Tensor,
        past_kv_mask: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ):
        q = self._proj_2d(self.q_proj, hidden_states, self.num_heads * self.head_dim)
        k = self._proj_2d(self.k_proj, hidden_states, self.num_kv_heads * self.head_dim)
        v = self._proj_2d(self.v_proj, hidden_states, self.num_kv_heads * self.head_dim)

        q = q.reshape(1, -1, self.num_heads, self.head_dim)
        k = k.reshape(1, -1, self.num_kv_heads, self.head_dim)
        v = v.reshape(1, -1, self.num_kv_heads, self.head_dim)

        if self.has_qk_norm:
            q = rms_norm_explicit(q, self.q_norm_weight, self.q_norm_eps)
            k = rms_norm_explicit(k, self.k_norm_weight, self.k_norm_eps)

        # [1, H, q_len, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # RoPE with precomputed [1, 1, q_len, D] cos/sin (supports both RoPE & Qwen3-VL MRoPE)
        q = q * rotary_cos + rotate_half_4d(q, self.half_head_dim) * rotary_sin
        k = k * rotary_cos + rotate_half_4d(k, self.half_head_dim) * rotary_sin

        new_k = k
        new_v = v

        # Two-segment masked score calculation avoids dynamic Expand on masks
        past_k_rep = repeat_kv_4d(past_k, self.num_kv_heads, self.num_kv_groups, self.head_dim)
        new_k_rep = repeat_kv_4d(new_k, self.num_kv_heads, self.num_kv_groups, self.head_dim)

        past_scores = torch.matmul(q, past_k_rep.transpose(2, 3)) * self.scaling + past_kv_mask
        cur_scores = torch.matmul(q, new_k_rep.transpose(2, 3)) * self.scaling + local_mask
        attn_weights = torch.cat((past_scores, cur_scores), dim=-1)
        attn_probs = torch.softmax(attn_weights, dim=-1)

        full_v = torch.cat((past_v, new_v), dim=2)
        full_v_rep = repeat_kv_4d(full_v, self.num_kv_heads, self.num_kv_groups, self.head_dim)
        attn_out = torch.matmul(attn_probs, full_v_rep)

        attn_out = attn_out.transpose(1, 2).reshape(1, -1, self.num_heads * self.head_dim)
        out = self._proj_2d(self.o_proj, attn_out, self.hidden_size)
        return out, new_k, new_v


class StateDeltaMLP(nn.Module):
    def __init__(self, hf_mlp: nn.Module, text_cfg, prepare_export: bool = False):
        super().__init__()
        self.hidden_size = int(text_cfg.hidden_size)
        self.intermediate_size = int(text_cfg.intermediate_size)
        wrap = FLinearMatmul if prepare_export else copy.deepcopy
        self.gate_proj = wrap(hf_mlp.gate_proj)
        self.up_proj = wrap(hf_mlp.up_proj)
        self.down_proj = wrap(hf_mlp.down_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.hidden_size)
        gate = self.gate_proj(x_2d)
        up = self.up_proj(x_2d)
        act = gate * torch.sigmoid(gate) * up
        down = self.down_proj(act)
        return down.reshape(1, -1, self.hidden_size)


class StateDeltaDecoderLayer(nn.Module):
    def __init__(self, hf_layer: nn.Module, text_cfg, prepare_export: bool = False):
        super().__init__()
        self.rms_eps = float(text_cfg.rms_norm_eps)
        self.input_ln_weight = nn.Parameter(
            hf_layer.input_layernorm.weight.data.clone(), requires_grad=False
        )
        self.post_ln_weight = nn.Parameter(
            hf_layer.post_attention_layernorm.weight.data.clone(), requires_grad=False
        )
        self.self_attn = StateDeltaAttention(hf_layer.self_attn, text_cfg, prepare_export=prepare_export)
        self.mlp = StateDeltaMLP(hf_layer.mlp, text_cfg, prepare_export=prepare_export)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        local_mask: torch.Tensor,
        past_kv_mask: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ):
        residual = hidden_states
        h = rms_norm_explicit(hidden_states, self.input_ln_weight, self.rms_eps)
        attn_out, new_k, new_v = self.self_attn(
            h, rotary_cos, rotary_sin, local_mask, past_kv_mask, past_k, past_v
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        h = rms_norm_explicit(hidden_states, self.post_ln_weight, self.rms_eps)
        mlp_out = self.mlp(h)
        hidden_states = residual + mlp_out
        return hidden_states, new_k, new_v


class Qwen3StateDeltaChunk(nn.Module):
    def __init__(
        self,
        hf_layers,
        text_cfg,
        start_layer: int,
        end_layer: int,
        prepare_export: bool = False,
        deepstack_layer_indices=None,
    ):
        super().__init__()
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = end_layer - start_layer
        self.deepstack_local_indices = [
            g - start_layer
            for g in (deepstack_layer_indices or [])
            if start_layer <= g < end_layer
        ]
        self.deepstack_pos_map = {
            local_idx: pos for pos, local_idx in enumerate(self.deepstack_local_indices)
        }
        self.layers = nn.ModuleList(
            [
                StateDeltaDecoderLayer(hf_layers[i], text_cfg, prepare_export=prepare_export)
                for i in range(start_layer, end_layer)
            ]
        )

    def forward(self, hidden_states, rotary_cos, rotary_sin, local_mask, *rest):
        num_ds = len(self.deepstack_local_indices)
        deepstacks = rest[:num_ds]
        past_kv_mask = rest[num_ds]
        past_kvs = rest[num_ds + 1 :]
        new_ks = []
        new_vs = []
        h = hidden_states
        for idx, layer in enumerate(self.layers):
            past_k = past_kvs[2 * idx]
            past_v = past_kvs[2 * idx + 1]
            h, nk, nv = layer(h, rotary_cos, rotary_sin, local_mask, past_kv_mask, past_k, past_v)
            if idx in self.deepstack_pos_map:
                h = h + deepstacks[self.deepstack_pos_map[idx]]
            new_ks.append(nk)
            new_vs.append(nv)
        outputs = [h]
        for idx in range(self.num_layers):
            outputs.append(new_ks[idx])
            outputs.append(new_vs[idx])
        return tuple(outputs)


def make_causal_local_mask(q_len: int, dtype=torch.float32) -> torch.Tensor:
    mask = torch.zeros((1, 1, q_len, q_len), dtype=dtype)
    if q_len > 1:
        upper = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool), diagonal=1)
        mask[0, 0, upper] = MASK_NEG_INF
    return mask


def make_past_kv_mask(valid_len: int, max_ctx: int, dtype=torch.float32) -> torch.Tensor:
    mask = torch.full((1, 1, 1, max_ctx), MASK_NEG_INF, dtype=dtype)
    if valid_len > 0:
        mask[:, :, :, :valid_len] = 0.0
    return mask


def load_hf_language_model(model_path: str):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.float32, trust_remote_code=True
    )
    model.eval()
    return model, tokenizer


def build_real_calibration_samples(
    hf_model,
    tokenizer,
    start_layer: int,
    end_layer: int,
    max_ctx: int,
    prefill_len: int,
    num_prompts: int = 4,
    deepstack_layer_indices=None,
):
    """Run real text prompts through HF Qwen3-VL text backbone to collect realistic
    Prefill (q_len=prefill_len) + Decode (q_len=1) calibration inputs for [start_layer, end_layer)."""
    lm = hf_model.model.language_model
    text_cfg = hf_model.config.text_config
    num_layers = end_layer - start_layer
    kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(text_cfg.head_dim)

    prompts = [
        "Explain how heterogeneous NPU and CPU scheduling works for mobile large language models with static KV caches and multi-gear prefill bucketing.",
        "请详细分析华为麒麟9030芯片上使用CANN离线编译动态多档位模型进行大模型推理的内存优化、KV Cache零拷贝和量化策略选择。",
        "Write a clean C++ plugin kernel that manages fixed-length FP16 KV cache tensors, supports prefill chunk padding without polluting history states, and handles speculative rollback.",
        "In a multimodal vision-language agent running on a smartphone, the visual encoder outputs image tokens that are concatenated with text prompt tokens before entering the transformer decoder.",
    ][:num_prompts]

    samples = []
    with torch.no_grad():
        for p_idx, text in enumerate(prompts):
            ids = tokenizer(text, return_tensors="pt")["input_ids"]
            # Pad or repeat to reach prefill_len + 2 tokens (prefill + 2 decode steps)
            need_len = prefill_len + 2
            while ids.shape[1] < need_len:
                ids = torch.cat([ids, ids], dim=1)
            ids = ids[:, :need_len]

            prefill_ids = ids[:, :prefill_len]
            pos_1d = torch.arange(0, prefill_len, dtype=torch.long).unsqueeze(0)
            pos_3d = pos_1d.unsqueeze(0).expand(3, 1, prefill_len)
            h = lm.embed_tokens(prefill_ids)
            cos, sin = lm.rotary_emb(h, pos_3d)
            # HF Qwen3VL rotary_emb returns [1, q_len, head_dim]
            cos_4d = cos.unsqueeze(1)
            sin_4d = sin.unsqueeze(1)

            # Advance through layers < start_layer so chunk receives authentic activations
            local_mask = make_causal_local_mask(prefill_len)
            past_kv_mask_0 = make_past_kv_mask(0, max_ctx)
            if start_layer > 0:
                prefix_chunk = Qwen3StateDeltaChunk(lm.layers, text_cfg, 0, start_layer, prepare_export=False)
                prefix_kvs = []
                for _ in range(start_layer):
                    prefix_kvs.append(torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32))
                    prefix_kvs.append(torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32))
                prefix_out = prefix_chunk(h, cos_4d, sin_4d, local_mask, past_kv_mask_0, *prefix_kvs)
                h = prefix_out[0]

            empty_kvs = []
            for _ in range(num_layers):
                empty_kvs.append(torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32))
                empty_kvs.append(torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32))

            num_ds_local = len([
                g for g in (deepstack_layer_indices or []) if start_layer <= g < end_layer
            ])
            pre_ds = []
            for di in range(num_ds_local):
                if p_idx % 2 == 1:
                    gen = torch.Generator().manual_seed(1000 + p_idx * 10 + di)
                    pre_ds.append(torch.randn((1, prefill_len, int(text_cfg.hidden_size)), generator=gen, dtype=torch.float32) * 0.15)
                else:
                    pre_ds.append(torch.zeros((1, prefill_len, int(text_cfg.hidden_size)), dtype=torch.float32))

            samples.append(
                {
                    "tag": f"prompt{p_idx}_prefill{prefill_len}",
                    "q_len": prefill_len,
                    "hidden_states": h.clone(),
                    "rotary_cos": cos_4d.clone(),
                    "rotary_sin": sin_4d.clone(),
                    "local_mask": local_mask.clone(),
                    "deepstacks": pre_ds,
                    "past_kv_mask": past_kv_mask_0.clone(),
                    "past_kvs": empty_kvs,
                }
            )

            # Also produce 1 authentic Decode (q_len=1) sample with populated KV cache!
            chunk_ref = Qwen3StateDeltaChunk(
                lm.layers,
                text_cfg,
                start_layer,
                end_layer,
                prepare_export=False,
                deepstack_layer_indices=deepstack_layer_indices,
            )
            out_prefill = chunk_ref(h, cos_4d, sin_4d, local_mask, *pre_ds, past_kv_mask_0, *empty_kvs)
            populated_kvs = []
            for li in range(num_layers):
                pk = torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32)
                pv = torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32)
                pk[:, :, :prefill_len, :] = out_prefill[1 + 2 * li]
                pv[:, :, :prefill_len, :] = out_prefill[2 + 2 * li]
                populated_kvs.extend([pk, pv])

            dec_id = ids[:, prefill_len : prefill_len + 1]
            dec_pos = torch.tensor([[[prefill_len]]], dtype=torch.long).expand(3, 1, 1)
            dec_h = lm.embed_tokens(dec_id)
            dec_cos, dec_sin = lm.rotary_emb(dec_h, dec_pos)
            dec_cos_4d = dec_cos.unsqueeze(1)
            dec_sin_4d = dec_sin.unsqueeze(1)
            dec_local_mask = make_causal_local_mask(1)
            dec_past_mask = make_past_kv_mask(prefill_len, max_ctx)
            if start_layer > 0:
                # Re-use prefix KV from above
                prefix_pop_kvs = []
                for li in range(start_layer):
                    pk = torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32)
                    pv = torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32)
                    pk[:, :, :prefill_len, :] = prefix_out[1 + 2 * li]
                    pv[:, :, :prefill_len, :] = prefix_out[2 + 2 * li]
                    prefix_pop_kvs.extend([pk, pv])
                dec_h = prefix_chunk(
                    dec_h, dec_cos_4d, dec_sin_4d, dec_local_mask, dec_past_mask, *prefix_pop_kvs
                )[0]

            dec_ds = [
                torch.zeros((1, 1, int(text_cfg.hidden_size)), dtype=torch.float32)
                for _ in range(num_ds_local)
            ]
            samples.append(
                {
                    "tag": f"prompt{p_idx}_decode1_ctx{prefill_len}",
                    "q_len": 1,
                    "hidden_states": dec_h.clone(),
                    "rotary_cos": dec_cos_4d.clone(),
                    "rotary_sin": dec_sin_4d.clone(),
                    "local_mask": dec_local_mask.clone(),
                    "deepstacks": dec_ds,
                    "past_kv_mask": dec_past_mask.clone(),
                    "past_kvs": populated_kvs,
                }
            )
    return samples


def verify_parity_against_hf(
    hf_model,
    start_layer: int,
    end_layer: int,
    max_ctx: int,
    prefill_len: int,
    deepstack_layer_indices=None,
):
    """Numerically verify Qwen3StateDeltaChunk (export mode) vs official HF layers
    for BOTH Prefill (q_len=prefill_len) and Decode (q_len=1 with updated static KV)."""
    from transformers.cache_utils import DynamicCache

    lm = hf_model.model.language_model
    text_cfg = hf_model.config.text_config
    num_layers = end_layer - start_layer
    kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(text_cfg.head_dim)

    chunk = Qwen3StateDeltaChunk(
        lm.layers,
        text_cfg,
        start_layer,
        end_layer,
        prepare_export=True,
        deepstack_layer_indices=deepstack_layer_indices,
    )
    chunk.eval()
    ds_local = chunk.deepstack_local_indices
    ds_pos_map = chunk.deepstack_pos_map

    torch.manual_seed(42)
    h_prefill = torch.randn((1, prefill_len, int(text_cfg.hidden_size)), dtype=torch.float32) * 0.2
    h_decode = torch.randn((1, 1, int(text_cfg.hidden_size)), dtype=torch.float32) * 0.2
    ds_pre = [
        torch.randn((1, prefill_len, int(text_cfg.hidden_size)), dtype=torch.float32) * 0.1
        for _ in ds_local
    ]
    ds_dec = [
        torch.zeros((1, 1, int(text_cfg.hidden_size)), dtype=torch.float32)
        for _ in ds_local
    ]

    pos_pre = torch.arange(0, prefill_len, dtype=torch.long).view(1, 1, prefill_len).expand(3, 1, prefill_len)
    pos_dec = torch.tensor([[[prefill_len]]], dtype=torch.long).expand(3, 1, 1)

    with torch.no_grad():
        cos_pre, sin_pre = lm.rotary_emb(h_prefill, pos_pre)
        cos_dec, sin_dec = lm.rotary_emb(h_decode, pos_dec)

        # 1) Official HF forward with DynamicCache (eager attn for exact FP32 parity)
        orig_attn_impl = getattr(text_cfg, "_attn_implementation", None)
        text_cfg._attn_implementation = "eager"
        hf_cache = DynamicCache()
        hf_h_pre = h_prefill.clone()
        hf_causal_mask = make_causal_local_mask(prefill_len)
        for li in range(start_layer, end_layer):
            layer = lm.layers[li]
            hf_h_pre = layer(
                hf_h_pre,
                position_embeddings=(cos_pre, sin_pre),
                attention_mask=hf_causal_mask,
                past_key_values=hf_cache,
                use_cache=True,
            )
            local_li = li - start_layer
            if local_li in ds_pos_map:
                hf_h_pre = hf_h_pre + ds_pre[ds_pos_map[local_li]]

        hf_h_dec = h_decode.clone()
        hf_dec_mask = torch.zeros((1, 1, 1, prefill_len + 1), dtype=torch.float32)
        for li in range(start_layer, end_layer):
            layer = lm.layers[li]
            hf_h_dec = layer(
                hf_h_dec,
                position_embeddings=(cos_dec, sin_dec),
                attention_mask=hf_dec_mask,
                past_key_values=hf_cache,
                use_cache=True,
            )
            local_li = li - start_layer
            if local_li in ds_pos_map:
                hf_h_dec = hf_h_dec + ds_dec[ds_pos_map[local_li]]
        if orig_attn_impl is not None:
            text_cfg._attn_implementation = orig_attn_impl

        # 2) Our State-Delta chunk forward: Prefill -> State writeback -> Decode
        past_kvs = []
        for _ in range(num_layers):
            past_kvs.append(torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32))
            past_kvs.append(torch.zeros((1, kv_heads, max_ctx, head_dim), dtype=torch.float32))

        pre_out = chunk(
            h_prefill,
            cos_pre.unsqueeze(1),
            sin_pre.unsqueeze(1),
            make_causal_local_mask(prefill_len),
            *ds_pre,
            make_past_kv_mask(0, max_ctx),
            *past_kvs,
        )
        sd_h_pre = pre_out[0]
        # State-Delta writeback (exact plugin semantics)
        for li in range(num_layers):
            past_kvs[2 * li][:, :, :prefill_len, :] = pre_out[1 + 2 * li]
            past_kvs[2 * li + 1][:, :, :prefill_len, :] = pre_out[2 + 2 * li]

        dec_out = chunk(
            h_decode,
            cos_dec.unsqueeze(1),
            sin_dec.unsqueeze(1),
            make_causal_local_mask(1),
            *ds_dec,
            make_past_kv_mask(prefill_len, max_ctx),
            *past_kvs,
        )
        sd_h_dec = dec_out[0]

        pre_diff = float((hf_h_pre - sd_h_pre).abs().max().item())
        dec_diff = float((hf_h_dec - sd_h_dec).abs().max().item())
        pre_rel = pre_diff / (float(hf_h_pre.abs().max().item()) + 1e-6)
        dec_rel = dec_diff / (float(hf_h_dec.abs().max().item()) + 1e-6)
        pre_cos = float(
            torch.nn.functional.cosine_similarity(
                hf_h_pre.double().flatten(), sd_h_pre.double().flatten(), dim=0
            ).item()
        )
        dec_cos = float(
            torch.nn.functional.cosine_similarity(
                hf_h_dec.double().flatten(), sd_h_dec.double().flatten(), dim=0
            ).item()
        )

    result = {
        "prefill_max_abs_diff": pre_diff,
        "prefill_max_rel_diff": pre_rel,
        "prefill_cosine": pre_cos,
        "decode_max_abs_diff": dec_diff,
        "decode_max_rel_diff": dec_rel,
        "decode_cosine": dec_cos,
    }
    print(f"[PARITY vs HF] {json.dumps(result)}")
    if pre_rel > 1e-4 or dec_rel > 1e-4 or pre_cos < 0.99999 or dec_cos < 0.99999:
        raise RuntimeError(f"HF parity check failed: {result}")
    return result


def patch_dopt_config(cfg_path: str, quant_mode: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if quant_mode == "w8a8":
        strategy = "Quant_aigc_ptq"
        act_bit = 8
        weight_bit = 8
    elif quant_mode == "w8a16":
        strategy = "Quant_INT16-8"
        act_bit = 16
        weight_bit = 8
    else:
        raise ValueError(f"Unsupported quant_mode for dopt: {quant_mode}")

    patched = []
    for layer_name, spec in cfg.get("layer_strategy", {}).items():
        if not isinstance(spec, dict):
            continue
        spec["quant_strategy"] = strategy
        spec["weight"] = {
            "bit": weight_bit,
            "per_channel": True,
            "weight_algo": "min_max",
        }
        spec["input"] = {
            "bit": act_bit,
            "per_channel": False,
            "input_algo": "min_max",
        }
        if quant_mode == "w8a8":
            spec["input"]["unsigned_quant"] = True
        patched.append(layer_name)

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return {"quant_mode": quant_mode, "strategy": strategy, "patched_count": len(patched), "patched": patched}


def _del_nodes(graph, nodes):
    idxs = sorted([i for i, n in enumerate(graph.node) if n in nodes], reverse=True)
    for i in idxs:
        del graph.node[i]


def _del_inits(graph, names):
    idxs = sorted([i for i, t in enumerate(graph.initializer) if t.name in names], reverse=True)
    for i in idxs:
        del graph.initializer[i]


def _compress_onnx(onnx_model):
    graph = onnx_model.graph
    name2init = {i.name: i for i in graph.initializer}
    new_nodes, new_inits, removed = [], [], []
    global _CONST_VAL
    for node in graph.node:
        if node.op_type not in COMPRESS_NODE_TYPES:
            continue
        w = node.input[1] if len(node.input) > 1 else None
        if not w or w not in name2init:
            continue
        init = name2init[w]
        if init.data_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
            continue
        shape = list(init.dims)
        dtype_bytes = {onnx.TensorProto.FLOAT: 4, onnx.TensorProto.FLOAT16: 2}[init.data_type]
        if int(np.prod(shape)) * dtype_bytes <= SIZE_1MB:
            continue
        cname = f"csz_{w}"
        sinit = onnx.helper.make_tensor(cname + "_shape", onnx.TensorProto.INT64, [len(shape)], shape)
        val = onnx.helper.make_tensor("value", onnx.TensorProto.FLOAT, [1], [float(_CONST_VAL)])
        cnode = onnx.helper.make_node("ConstantOfShape", inputs=[sinit.name], outputs=[w], value=val)
        _CONST_VAL += 0.003
        removed.append(init)
        new_nodes.append(cnode)
        new_inits.append(sinit)
    _del_inits(graph, [i.name for i in removed])
    for node in reversed(new_nodes):
        graph.node.insert(0, node)
    graph.initializer.extend(new_inits)
    return onnx_model, removed


def _uncompress_onnx(onnx_model, removed):
    onnx_model.graph.initializer.extend(removed)
    replaced = {i.name for i in removed}
    del_nodes = [
        n for n in onnx_model.graph.node if n.op_type == "ConstantOfShape" and n.output[0] in replaced
    ]
    _del_nodes(onnx_model.graph, del_nodes)
    return onnx_model


def _fix_onnx_names(onnx_model):
    """Map PyTorch hierarchical ONNX node names like /layers.0/self_attn/q_proj/MatMul
    to dopt_lm layer names like layers.0.self_attn.q_proj."""
    used = set()
    for node in onnx_model.graph.node:
        if node.op_type in ("MatMul", "Gemm"):
            name = node.name or ""
            if "/" not in name:
                continue
            if name.startswith("/"):
                name = name[1:]
            parts = name.split("/")
            if len(parts) <= 1:
                continue
            new_name = ".".join(parts[:-1])
            if new_name in used:
                idx = 1
                while f"{new_name}_{idx}" in used:
                    idx += 1
                new_name = f"{new_name}_{idx}"
            used.add(new_name)
            node.name = new_name
    return onnx_model


def postprocess_dynamic_onnx(onnx_path: str, fp16_weights: bool, trace_q_len: int, run_sim: bool = True):
    model = onnx.load(onnx_path)
    matmul_weights = set()
    for node in model.graph.node:
        if node.op_type in COMPRESS_NODE_TYPES and len(node.input) >= 2:
            matmul_weights.add(node.input[1])

    if run_sim and onnxsim_simplify is not None:
        model, removed = _compress_onnx(model)
        skipped = ["fuse_matmul_add_bias_into_gemm", "fuse_qkv", "eliminate_duplicate_initializer"]
        model, check = onnxsim_simplify(
            model,
            tensor_size_threshold="1024KB",
            skipped_optimizers=skipped,
        )
        print(f"[ONNX] onnxsim simplify check={check}")
        model = _uncompress_onnx(model, removed)

    if fp16_weights:
        converted = 0
        for init in model.graph.initializer:
            if init.name not in matmul_weights:
                continue
            if init.data_type != onnx.TensorProto.FLOAT:
                continue
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.data_type = onnx.TensorProto.FLOAT16
            init.raw_data = arr.tobytes()
            for field in ("float_data", "int32_data"):
                try:
                    init.ClearField(field)
                except ValueError:
                    pass
            converted += 1
        print(f"[ONNX] converted {converted} MatMul weights to FP16")

    model = _fix_onnx_names(model)

    # Dynamic-axis integrity check: ensure no Reshape constant baked trace_q_len!
    inits_by_name = {i.name: i for i in model.graph.initializer}
    const_nodes = {}
    for n in model.graph.node:
        if n.op_type == "Constant":
            for attr in n.attribute:
                if attr.name == "value" and attr.t is not None:
                    const_nodes[n.output[0]] = numpy_helper.to_array(attr.t)

    baked_suspects = []
    for n in model.graph.node:
        if n.op_type == "Reshape" and len(n.input) >= 2:
            sname = n.input[1]
            arr = None
            if sname in inits_by_name:
                arr = numpy_helper.to_array(inits_by_name[sname])
            elif sname in const_nodes:
                arr = const_nodes[sname]
            if arr is not None and trace_q_len in arr.tolist():
                baked_suspects.append((n.name, arr.tolist()))

    # Verify rank <= 4 on all graph inputs and outputs
    max_io_rank = 0
    for vi in list(model.graph.input) + list(model.graph.output):
        r = len(vi.type.tensor_type.shape.dim)
        max_io_rank = max(max_io_rank, r)

    # Save with external data (.pb) to support large chunks cleanly
    pb_name = os.path.basename(onnx_path)[:-5] + ".pb"
    pb_full = os.path.join(os.path.dirname(onnx_path), pb_name)
    if os.path.exists(pb_full):
        os.remove(pb_full)
    onnx.save(
        model,
        onnx_path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=pb_name,
        convert_attribute=False,
    )
    print(f"[ONNX] saved {onnx_path} (external={pb_name}, max_io_rank={max_io_rank}, baked_suspects={baked_suspects})")
    if baked_suspects:
        raise RuntimeError(f"Found baked trace_q_len={trace_q_len} in Reshape nodes: {baked_suspects}")

    matmul_names = [n.name for n in model.graph.node if n.op_type in ("MatMul", "Gemm")]
    return {"onnx_path": os.path.realpath(onnx_path), "matmul_nodes": matmul_names, "max_io_rank": max_io_rank}


def build_route_and_plugin_metadata(
    route_dir: str,
    onnx_path: str,
    text_cfg,
    start_layer: int,
    end_layer: int,
    max_ctx: int,
    gears: list[int],
    quant_mode: str,
    deepstack_local_indices=None,
):
    num_layers = end_layer - start_layer
    hidden = int(text_cfg.hidden_size)
    kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(text_cfg.head_dim)
    ds_local = list(deepstack_local_indices or [])
    num_ds = len(ds_local)

    # Build OMG/ATC --input_shape & --dynamic_dims strings
    input_shape_parts = [
        f"hidden_states:1,-1,{hidden}",
        f"rotary_cos:1,1,-1,{head_dim}",
        f"rotary_sin:1,1,-1,{head_dim}",
        f"local_mask:1,1,-1,-1",
    ]
    external_inputs = ["hidden_states", "rotary_cos", "rotary_sin", "local_mask"]
    for di in range(num_ds):
        input_shape_parts.append(f"deepstack_{di}:1,-1,{hidden}")
        external_inputs.append(f"deepstack_{di}")
    input_shape_parts.append(f"past_kv_mask:1,1,1,{max_ctx}")

    input_type_parts = ["past_kv_mask:FP16"]
    output_type_parts = []

    for li in range(num_layers):
        input_shape_parts.append(f"past_k_{li}:1,{kv_heads},{max_ctx},{head_dim}")
        input_shape_parts.append(f"past_v_{li}:1,{kv_heads},{max_ctx},{head_dim}")
        input_type_parts.append(f"past_k_{li}:FP16")
        input_type_parts.append(f"past_v_{li}:FP16")
        output_type_parts.append(f"new_k_{li}:FP16")
        output_type_parts.append(f"new_v_{li}:FP16")

    # 5 + num_ds dynamic dims per gear
    num_dyn = 5 + num_ds
    dynamic_dims_str = ";".join(",".join([str(g)] * num_dyn) for g in gears)

    # Also build exact MNN OpType_Plugin("CANN") metadata matching QNNBackend / CannOmcPlugin
    external_outputs = ["hidden_states_out"]
    state_inputs_interleaved = []
    state_outputs_interleaved = []
    state_shapes = []
    for li in range(num_layers):
        state_inputs_interleaved.extend([f"past_k_{li}", f"past_v_{li}"])
        state_outputs_interleaved.extend([f"new_k_{li}", f"new_v_{li}"])
        state_shapes.append([1, kv_heads, max_ctx, head_dim])
        state_shapes.append([1, kv_heads, max_ctx, head_dim])

    all_input_shape = []
    gear_outputs = {}
    for gi, g in enumerate(gears):
        all_input_shape.extend([1, g, hidden, 1, 1, g, head_dim, 1, 1, g, head_dim, 1, 1, g, g])
        for _ in range(num_ds):
            all_input_shape.extend([1, g, hidden])
        gear_outputs[f"o_{gi}_0"] = {
            "dims": [1, g, hidden],
            "dtype": "FP32",
            "format": "NCHW",
        }

    route_cfg = {
        "model": os.path.realpath(onnx_path),
        "quant_mode": quant_mode,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "num_layers": num_layers,
        "deepstack_local_indices": ds_local,
        "max_ctx": max_ctx,
        "gears": gears,
        "input_shape": ";".join(input_shape_parts),
        "dynamic_dims": dynamic_dims_str,
        "input_type": ";".join(input_type_parts),
        "output_type": ";".join(["hidden_states_out:FP32"] + output_type_parts),
        "out_nodes": ";".join(["hidden_states_out"] + state_outputs_interleaved),
    }

    plugin_meta = {
        "plugin_type": "CANN",
        "omc_filename": f"llm_chunk_{start_layer}_{end_layer}_{quant_mode}.omc",
        "external_weight_filename": f"llm_chunk_{start_layer}_{end_layer}_{quant_mode}.omc.external",
        "seq_len": gears,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "deepstack_local_indices": ds_local,
        "inputs": external_inputs,
        "outputs": external_outputs,
        "allInputShape": all_input_shape,
        "gear_outputs": gear_outputs,
        "mask_input": "past_kv_mask",
        "mask_shape": [1, 1, 1, max_ctx],
        "state": {
            "number": 2 * num_layers,
            "max_length": max_ctx,
            "axis": 2,  # [1, kv_heads, max_ctx, head_dim] -> outside=kv_heads, inside=head_dim
            "shape": state_shapes,
            "input_names": state_inputs_interleaved,
            "output_names": state_outputs_interleaved,
        },
        "onnx_input_order": external_inputs + ["past_kv_mask"] + state_inputs_interleaved,
        "onnx_output_order": external_outputs + state_outputs_interleaved,
    }

    route_cfg_path = os.path.join(route_dir, "route_config.json")
    plugin_meta_path = os.path.join(route_dir, "plugin_meta.json")
    with open(route_cfg_path, "w", encoding="utf-8") as f:
        json.dump(route_cfg, f, indent=2, ensure_ascii=False)
    with open(plugin_meta_path, "w", encoding="utf-8") as f:
        json.dump(plugin_meta, f, indent=2, ensure_ascii=False)
    return route_cfg_path, plugin_meta_path


def main():
    parser = argparse.ArgumentParser(description="Export Qwen3-VL State-Delta LLM chunk for CANN 9.2.0 Kirin9030")
    parser.add_argument("--model_path", default="/temp/models/mobi0402_2B_halfimage_rl")
    parser.add_argument("--route_dir", required=True)
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=4)
    parser.add_argument("--max_ctx", type=int, default=2048)
    parser.add_argument("--gears", default="1,64", help="Comma-separated q_len gears, e.g. 1,64")
    parser.add_argument("--quant_mode", choices=["w8a8", "w8a16", "fp16"], default="w8a8")
    parser.add_argument("--num_prompts", type=int, default=4)
    parser.add_argument("--with_deepstack", action="store_true",
                        help="Inject Qwen3-VL DeepStack visual embeddings after layers 0,1,2 (when inside [start,end))")
    parser.add_argument("--deepstack_layers", default="0,1,2",
                        help="Comma-separated global decoder layer indices receiving deepstack_0..K (default: 0,1,2)")
    parser.add_argument("--skip_parity", action="store_true")
    parser.add_argument("--no_onnxsim", action="store_true")
    args = parser.parse_args()

    deepstack_layer_indices = []
    if args.with_deepstack:
        deepstack_layer_indices = [
            int(x.strip()) for x in args.deepstack_layers.split(",") if x.strip()
        ]

    gears = [int(x.strip()) for x in args.gears.split(",") if x.strip()]
    if len(gears) < 1:
        raise ValueError("At least one gear must be provided")
    trace_q_len = max(gears)
    if trace_q_len == 1:
        trace_q_len = 16  # avoid collapsing seq dim=1 during trace

    route = Path(args.route_dir)
    for sub in ("quant_output", "onnx", "omc_output", "logs"):
        (route / sub).mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading HF model from {args.model_path} ...")
    hf_model, tokenizer = load_hf_language_model(args.model_path)
    lm = hf_model.model.language_model
    text_cfg = hf_model.config.text_config

    if not args.skip_parity:
        verify_parity_against_hf(
            hf_model,
            args.start_layer,
            args.end_layer,
            args.max_ctx,
            prefill_len=max(gears),
            deepstack_layer_indices=deepstack_layer_indices,
        )

    fake_quant_state = None
    if args.quant_mode in ("w8a8", "w8a16"):
        require_dopt()
        print(f"[INFO] Preparing dopt_lm ({args.quant_mode}) calibration for layers [{args.start_layer}, {args.end_layer}) ...")
        calib_chunk = Qwen3StateDeltaChunk(
            lm.layers,
            text_cfg,
            args.start_layer,
            args.end_layer,
            prepare_export=False,
            deepstack_layer_indices=deepstack_layer_indices,
        )
        calib_chunk.eval()
        cfg_path = str(route / f"dopt_config.layers_{args.start_layer}_{args.end_layer}.json")
        generate_config_file(calib_chunk, cfg_path)
        patch_info = patch_dopt_config(cfg_path, args.quant_mode)
        print(f"[DOPT] patched {patch_info['patched_count']} linear layers with {patch_info['strategy']}")

        samples = build_real_calibration_samples(
            hf_model,
            tokenizer,
            args.start_layer,
            args.end_layer,
            args.max_ctx,
            prefill_len=max(gears),
            num_prompts=args.num_prompts,
            deepstack_layer_indices=deepstack_layer_indices,
        )
        qmodel = optimize_model(calib_chunk, cfg_path)
        qmodel.eval()
        set_quant_state(qmodel, weight_state=True, input_state=True)
        set_calibrate_state(qmodel, True)
        with torch.no_grad():
            for s in samples:
                _ = qmodel(
                    s["hidden_states"],
                    s["rotary_cos"],
                    s["rotary_sin"],
                    s["local_mask"],
                    *s["deepstacks"],
                    s["past_kv_mask"],
                    *s["past_kvs"],
                )
                print(f"[DOPT] calibrated {s['tag']} (q_len={s['q_len']})")
        set_calibrate_state(qmodel, False)
        set_quant_state(qmodel, weight_state=True, input_state=True)

        q_out_dir = route / "quant_output"
        q_params_target = str(q_out_dir / "quant_params_file")
        fq_target = str(q_out_dir / "fake_quant_weight.pth")
        generate_quant_params(
            qmodel,
            q_params_target,
            quant_param_2=False,
            embedding_separate=False,
        )
        if not os.path.exists(q_params_target) and os.path.exists(q_params_target + "_v2"):
            shutil.copy2(q_params_target + "_v2", q_params_target)
        alt_fq = str(q_out_dir / "fakequant_weight.pth")
        if not os.path.exists(fq_target) and os.path.exists(alt_fq):
            shutil.copy2(alt_fq, fq_target)
        if not os.path.exists(fq_target):
            raise FileNotFoundError(f"Expected fake_quant_weight.pth in {q_out_dir}")
        fake_quant_state = torch.load(fq_target, map_location="cpu")
        print(f"[DOPT] generated quant_params_file={q_params_target}, fake_quant_weight={fq_target}")

    # Build export-mode chunk (plain 2D FLinearMatmul)
    export_chunk = Qwen3StateDeltaChunk(
        lm.layers,
        text_cfg,
        args.start_layer,
        args.end_layer,
        prepare_export=True,
        deepstack_layer_indices=deepstack_layer_indices,
    )
    export_chunk.eval()
    if fake_quant_state is not None:
        missing, unexpected = export_chunk.load_state_dict(fake_quant_state, strict=False)
        print(f"[EXPORT] loaded fake_quant_state: missing={len(missing)}, unexpected={len(unexpected)}")

    num_layers = args.end_layer - args.start_layer
    num_ds = len(export_chunk.deepstack_local_indices)
    hidden = int(text_cfg.hidden_size)
    kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(text_cfg.head_dim)

    dummy_inputs = [
        torch.zeros((1, trace_q_len, hidden), dtype=torch.float32),
        torch.ones((1, 1, trace_q_len, head_dim), dtype=torch.float32),
        torch.zeros((1, 1, trace_q_len, head_dim), dtype=torch.float32),
        make_causal_local_mask(trace_q_len),
    ]
    input_names = ["hidden_states", "rotary_cos", "rotary_sin", "local_mask"]
    output_names = ["hidden_states_out"]
    dynamic_axes = {
        "hidden_states": {1: "q_len"},
        "rotary_cos": {2: "q_len"},
        "rotary_sin": {2: "q_len"},
        "local_mask": {2: "q_len", 3: "q_len"},
        "hidden_states_out": {1: "q_len"},
    }
    for di in range(num_ds):
        dummy_inputs.append(torch.zeros((1, trace_q_len, hidden), dtype=torch.float32))
        ds_name = f"deepstack_{di}"
        input_names.append(ds_name)
        dynamic_axes[ds_name] = {1: "q_len"}

    dummy_inputs.append(make_past_kv_mask(0, args.max_ctx))
    input_names.append("past_kv_mask")
    for li in range(num_layers):
        dummy_inputs.append(torch.zeros((1, kv_heads, args.max_ctx, head_dim), dtype=torch.float32))
        dummy_inputs.append(torch.zeros((1, kv_heads, args.max_ctx, head_dim), dtype=torch.float32))
        input_names.extend([f"past_k_{li}", f"past_v_{li}"])
        output_names.extend([f"new_k_{li}", f"new_v_{li}"])
        dynamic_axes[f"new_k_{li}"] = {2: "q_len"}
        dynamic_axes[f"new_v_{li}"] = {2: "q_len"}

    onnx_path = str(route / "onnx" / f"llm_chunk_{args.start_layer}_{args.end_layer}_{args.quant_mode}.onnx")
    export_kwargs = dict(
        opset_version=12,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False,
    )
    if Version(torch.__version__) >= Version("2.4.0"):
        export_kwargs["dynamo"] = False

    print(f"[EXPORT] tracing dynamic ONNX with trace_q_len={trace_q_len}, max_ctx={args.max_ctx} ...")
    with torch.no_grad():
        torch.onnx.export(export_chunk, tuple(dummy_inputs), onnx_path, **export_kwargs)

    info = postprocess_dynamic_onnx(
        onnx_path,
        fp16_weights=(args.quant_mode == "fp16"),
        trace_q_len=trace_q_len,
        run_sim=not args.no_onnxsim,
    )

    # Check alignment between ONNX MatMul node names and quant_params_file if quantized
    if args.quant_mode in ("w8a8", "w8a16"):
        qp_text = open(route / "quant_output" / "quant_params_file", "r", encoding="utf-8").read()
        matched = [n for n in info["matmul_nodes"] if f'"{n}"' in qp_text or f" {n} " in qp_text or n in qp_text]
        print(f"[ALIGN] ONNX MatMul nodes={len(info['matmul_nodes'])}, matched in quant_params_file={len(matched)}")

    route_cfg_path, plugin_meta_path = build_route_and_plugin_metadata(
        str(route),
        onnx_path,
        text_cfg,
        args.start_layer,
        args.end_layer,
        args.max_ctx,
        gears,
        args.quant_mode,
        deepstack_local_indices=export_chunk.deepstack_local_indices,
    )
    print(f"[DONE] route_config={route_cfg_path}")
    print(f"[DONE] plugin_meta ={plugin_meta_path}")


if __name__ == "__main__":
    main()
