#!/usr/bin/env python3
"""将 modelv4/calib 下的真实 bin 校准输入转换为 visual_quant_export_cann920.py 所需的 npz 格式。"""
import argparse
import json
from pathlib import Path
import numpy as np


def parse_shape(shape_str: str):
    return tuple(int(x.strip()) for x in shape_str.split(",") if x.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src_calib_dir",
        default="/home/ma-user/workspace/fdh/mobiinfer/transformers/llm/export/modelv4/calib",
    )
    parser.add_argument(
        "--dst_npz_dir",
        default="/home/ma-user/workspace/fdh/mobinfer-temp/calib_inputs",
    )
    parser.add_argument("--chunks", type=int, default=6)
    args = parser.parse_args()

    src = Path(args.src_calib_dir)
    dst = Path(args.dst_npz_dir)
    dst.mkdir(parents=True, exist_ok=True)

    meta_path = src / "calib_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing calib_meta.json: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sample_idx = int(meta.get("sample_idx", 0))
    dtype = np.float32 if meta.get("dtype", "f32") == "f32" else np.float16

    for i in range(args.chunks):
        h_file = src / meta[f"chunk{i}_hidden_file"]
        r_file = src / meta[f"chunk{i}_rotary_file"]
        m_file = src / meta[f"chunk{i}_mask_file"]

        h_shape = parse_shape(meta[f"chunk{i}_hidden_shape"])
        r_shape = parse_shape(meta[f"chunk{i}_rotary_shape"])
        m_shape = parse_shape(meta[f"chunk{i}_mask_shape"])

        hidden = np.fromfile(h_file, dtype=dtype).reshape(h_shape)
        rotary = np.fromfile(r_file, dtype=dtype).reshape(r_shape)
        mask = np.fromfile(m_file, dtype=dtype).reshape(m_shape)

        out_npz = dst / f"chunk_{i:02d}_sample_{sample_idx:03d}.npz"
        np.savez(
            out_npz,
            hidden_states_in=hidden,
            rotary_pos_emb=rotary,
            attention_mask=mask,
        )
        print(f"[calib] wrote {out_npz} (hidden={hidden.shape}, rotary={rotary.shape}, mask={mask.shape})")


if __name__ == "__main__":
    main()
