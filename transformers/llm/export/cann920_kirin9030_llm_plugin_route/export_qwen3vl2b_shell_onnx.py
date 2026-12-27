#!/usr/bin/env python3
"""Export the CPU pre-processing (interleaved mRoPE + mask clamp + DeepStack split)
and CPU post-processing (logits_index slice + Final RMSNorm + lm_head) ONNX shells
for Qwen3-VL-2B so they can be spliced around the 7 Kirin 9030 CANN `.omc`
OpType_Plugin("CANN") chunks into a single `llm.mnn` + `llm.mnn.weight`.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from packaging.version import Version


class Qwen3VLPreMropeShell(nn.Module):
    """Computes Qwen3-VL interleaved 3D mRoPE cos/sin, reshapes input_ids, clamps
    attention_mask for Kirin 9030 FP16 softmax safety, and splits deepstack_embeds."""

    def __init__(self, text_cfg, mask_min: float = -32700.0):
        super().__init__()
        self.hidden_size = int(text_cfg.hidden_size)
        self.head_dim = int(text_cfg.head_dim)
        self.half_dim = self.head_dim // 2
        self.mask_min = float(mask_min)

        rope_theta = float(getattr(text_cfg, "rope_theta", 5000000.0))
        rope_scaling = getattr(text_cfg, "rope_scaling", None) or {}
        if "rope_theta" in rope_scaling:
            rope_theta = float(rope_scaling["rope_theta"])
        mrope_section = list(rope_scaling.get("mrope_section", [24, 20, 20]))
        mrope_interleaved = bool(rope_scaling.get("mrope_interleaved", True))
        if not mrope_interleaved:
            raise ValueError("Expected interleaved mRoPE for Qwen3-VL")

        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        # Reindex table mapping flattened [T_0..63, H_0..63, W_0..63] -> interleaved [64]
        freq_idx = torch.arange(0, 3 * self.half_dim, dtype=torch.int64).reshape(3, self.half_dim)
        reindex = freq_idx[0].clone()
        for dim, offset in ((1, 1), (2, 2)):
            length = int(mrope_section[dim]) * 3
            reindex[offset:length:3] = freq_idx[dim, offset:length:3]

        self.register_buffer("inv_freq", inv_freq.reshape(1, 1, self.half_dim))
        self.register_buffer("mrope_reindex", reindex)

    def forward(
        self,
        input_ids: torch.Tensor,         # [seq_len, 1, hidden_size] FP32
        attention_mask: torch.Tensor,    # [1, 1, seq_len, seq_len] FP32
        position_ids: torch.Tensor,      # [3, seq_len] INT32
        deepstack_embeds: torch.Tensor,  # [3, seq_len, hidden_size] FP32
    ):
        h_in = input_ids.reshape(1, -1, self.hidden_size)
        local_mask = torch.clamp(attention_mask, min=self.mask_min)

        # Interleaved 3D mRoPE matching HF Qwen3VLTextRotaryEmbedding
        pos_f = position_ids.to(torch.float32).unsqueeze(-1)  # [3, seq_len, 1]
        freqs = pos_f * self.inv_freq                         # [3, seq_len, half_dim]
        freqs = freqs.transpose(0, 1).reshape(-1, 3 * self.half_dim)  # [seq_len, 3*half_dim]
        freqs = torch.index_select(freqs, 1, self.mrope_reindex)      # [seq_len, half_dim]
        emb = torch.cat((freqs, freqs), dim=-1)                       # [seq_len, head_dim]
        rotary_cos = torch.cos(emb).unsqueeze(0).unsqueeze(0)         # [1, 1, seq_len, head_dim]
        rotary_sin = torch.sin(emb).unsqueeze(0).unsqueeze(0)         # [1, 1, seq_len, head_dim]

        ds0 = deepstack_embeds[0:1, :, :]
        ds1 = deepstack_embeds[1:2, :, :]
        ds2 = deepstack_embeds[2:3, :, :]
        return h_in, rotary_cos, rotary_sin, local_mask, ds0, ds1, ds2


class Qwen3VLPostHeadShell(nn.Module):
    """Slices final hidden states by logits_index, applies Final RMSNorm, and runs lm_head."""

    def __init__(self, hf_norm: nn.Module, hf_lm_head: nn.Linear, rms_eps: float):
        super().__init__()
        self.rms_eps = float(rms_eps)
        self.norm_weight = nn.Parameter(hf_norm.weight.data.clone().float(), requires_grad=False)
        self.lm_head = nn.Linear(hf_lm_head.in_features, hf_lm_head.out_features, bias=False)
        self.lm_head.weight.data.copy_(hf_lm_head.weight.data.float())
        self.lm_head.weight.requires_grad_(False)

    def forward(
        self,
        hidden_states_in: torch.Tensor,  # [1, seq_len, hidden_size] FP32
        logits_index: torch.Tensor,      # [1] INT32 (-1 for last token, 0 for all tokens)
    ):
        idx_long = logits_index.to(torch.int64)
        # Match MNN llmexport.py convention: hidden_states[:, logits_index_long:, :]
        h = hidden_states_in[:, idx_long:, :]
        var = (h * h).mean(dim=-1, keepdim=True)
        h_norm = h * torch.rsqrt(var + self.rms_eps) * self.norm_weight
        logits = self.lm_head(h_norm)
        return logits, h_norm


def verify_shells_against_hf(hf_model, pre_shell: Qwen3VLPreMropeShell, post_shell: Qwen3VLPostHeadShell):
    lm = hf_model.model.language_model
    text_cfg = hf_model.config.text_config
    hidden = int(text_cfg.hidden_size)
    seq_len = 16

    torch.manual_seed(123)
    # Authentic non-equal 3D multimodal mRoPE positions (text + 2x4 vision grid + text)
    pos_t = [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 7, 8, 9, 10, 11]
    pos_h = [0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 7, 8, 9, 10, 11]
    pos_w = [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    pos_2d = torch.tensor([pos_t, pos_h, pos_w], dtype=torch.int32)
    pos_3d_hf = pos_2d.to(torch.long).unsqueeze(1)  # [3, 1, seq_len]

    inp = torch.randn((seq_len, 1, hidden), dtype=torch.float32)
    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32)
    mask[0, 0, torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)] = -3.4e38
    ds = torch.randn((3, seq_len, hidden), dtype=torch.float32)

    with torch.no_grad():
        hf_cos, hf_sin = lm.rotary_emb(inp.reshape(1, seq_len, hidden), pos_3d_hf)
        h_in, cos, sin, local_mask, ds0, ds1, ds2 = pre_shell(inp, mask, pos_2d, ds)
        cos_diff = (cos.squeeze(1) - hf_cos).abs().max().item()
        sin_diff = (sin.squeeze(1) - hf_sin).abs().max().item()
        mask_min_val = local_mask.min().item()
        print(f"[PARITY-PRE] 3D mRoPE cos_max_diff={cos_diff:.3e} sin_max_diff={sin_diff:.3e} mask_min={mask_min_val:.1f}")
        assert cos_diff < 1e-5 and sin_diff < 1e-5, f"mRoPE mismatch: cos={cos_diff} sin={sin_diff}"
        assert mask_min_val >= -32700.5

        # Verify post_shell for BOTH logits_index=[-1] and logits_index=[0]
        h_test = torch.randn((1, seq_len, hidden), dtype=torch.float32)
        hf_norm_all = lm.norm(h_test)
        hf_logits_all = hf_model.lm_head(hf_norm_all)

        logits_last, norm_last = post_shell(h_test, torch.tensor([-1], dtype=torch.int32))
        logits_all, norm_all = post_shell(h_test, torch.tensor([0], dtype=torch.int32))

        d_last = (logits_last - hf_logits_all[:, -1:, :]).abs().max().item()
        d_all = (logits_all - hf_logits_all).abs().max().item()
        print(f"[PARITY-POST] last_max_diff={d_last:.3e} shape={list(logits_last.shape)} | all_max_diff={d_all:.3e} shape={list(logits_all.shape)}")
        assert d_last < 1e-4 and d_all < 1e-4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/temp/models/mobi0402_2B_halfimage_rl")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForImageTextToText
    print(f"[INFO] Loading HF model from {args.model_path} ...")
    hf_model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.float32, trust_remote_code=True
    )
    hf_model.eval()
    lm = hf_model.model.language_model
    text_cfg = hf_model.config.text_config
    hidden = int(text_cfg.hidden_size)

    pre_shell = Qwen3VLPreMropeShell(text_cfg)
    pre_shell.eval()
    post_shell = Qwen3VLPostHeadShell(lm.norm, hf_model.lm_head, float(text_cfg.rms_norm_eps))
    post_shell.eval()

    verify_shells_against_hf(hf_model, pre_shell, post_shell)

    trace_seq = 8
    export_extra = {"dynamo": False} if Version(torch.__version__) >= Version("2.4.0") else {}

    pre_onnx = str(out_dir / "pre_mrope.onnx")
    with torch.no_grad():
        torch.onnx.export(
            pre_shell,
            (
                torch.zeros((trace_seq, 1, hidden), dtype=torch.float32),
                torch.zeros((1, 1, trace_seq, trace_seq), dtype=torch.float32),
                torch.arange(trace_seq, dtype=torch.int32).unsqueeze(0).expand(3, trace_seq).contiguous(),
                torch.zeros((3, trace_seq, hidden), dtype=torch.float32),
            ),
            pre_onnx,
            opset_version=12,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask", "position_ids", "deepstack_embeds"],
            output_names=[
                "h_in",
                "rotary_cos",
                "rotary_sin",
                "local_mask",
                "deepstack_0",
                "deepstack_1",
                "deepstack_2",
            ],
            dynamic_axes={
                "input_ids": {0: "seq_len"},
                "attention_mask": {2: "seq_len", 3: "seq_len"},
                "position_ids": {1: "seq_len"},
                "deepstack_embeds": {1: "seq_len"},
                "h_in": {1: "seq_len"},
                "rotary_cos": {2: "seq_len"},
                "rotary_sin": {2: "seq_len"},
                "local_mask": {2: "seq_len", 3: "seq_len"},
                "deepstack_0": {1: "seq_len"},
                "deepstack_1": {1: "seq_len"},
                "deepstack_2": {1: "seq_len"},
            },
            **export_extra,
        )
    print(f"[EXPORT] Wrote {pre_onnx}")

    post_onnx = str(out_dir / "post_lm_head.onnx")
    with torch.no_grad():
        torch.onnx.export(
            post_shell,
            (
                torch.zeros((1, trace_seq, hidden), dtype=torch.float32),
                torch.tensor([-1], dtype=torch.int32),
            ),
            post_onnx,
            opset_version=12,
            do_constant_folding=True,
            input_names=["hidden_states_in", "logits_index"],
            output_names=["logits", "hidden_states"],
            dynamic_axes={
                "hidden_states_in": {1: "seq_len"},
                "logits": {1: "out_len"},
                "hidden_states": {1: "out_len"},
            },
            **export_extra,
        )
    print(f"[EXPORT] Wrote {post_onnx}")


if __name__ == "__main__":
    main()
