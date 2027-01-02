"""Export only the runtime assets used by the HarmonyOS PC-NPU application."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from package_qwen35_w4a8 import PAGED_GRAPHS, activation_bits, digest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from utils.tokenizer import LlmTokenizer


def stage(device, source, target):
    expected = {line.split(maxsplit=1)[1]: line.split()[0] for line in (device / "SHA256SUMS").read_text().splitlines()}
    for name in ("models.json", "graphs.txt"):
        if digest(device / name) != expected[name]:
            raise ValueError(f"Model manifest failed verification: {name}")
    manifest = json.loads((device / "models.json").read_text())
    if (device / "graphs.txt").read_text().split() != PAGED_GRAPHS or set(manifest) != set(PAGED_GRAPHS):
        raise ValueError("Only the X90 paged build is supported")
    bits = activation_bits(manifest)
    target.mkdir(parents=True, exist_ok=False)
    assets = [f"{graph}/{name}" for graph in PAGED_GRAPHS for name in ("model.omc", "ports.txt")]
    assets += ["vision/cosine.bin", "vision/sine.bin", "vision/mask.bin"]
    for name in assets:
        path = target / name
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(device / name, path)
        if digest(path) != expected[name]:
            raise ValueError(f"Model file failed verification: {name}")
    tok = LlmTokenizer(str(source), "qwen3_5")
    tok.stop_ids = [248044, 248046]
    tok.export_mtok(str(target), str(source / "tokenizer.json"))
    config = dict(
        format=f"kirin_x90_paged_w4a{bits}_v1",
        backend="pc_npu",
        soc="kirinx90",
        model="Qwen3.5-2B",
        tokenizer_file="tokenizer.mtok",
        page_size=512,
        decode="mtp",
        model_budget_mib=2048,
        image_width=256,
        image_height=608,
    )
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (target / "configuration.json").write_text('{"task":"image-text-to-text","framework":"other"}\n')
    shutil.copyfile(HERE.parents[3] / "LICENSE.txt", target / "LICENSE")
    activation = "FP16" if bits == 16 else "动态 INT8"
    (target / "README.md").write_text(f"""---
license: apache-2.0
base_model:
- Qwen/Qwen3.5-2B
tags:
- qwen3_5
- quantized
- omc
- HarmonyOS
---

# Qwen3.5-2B · Kirin X90 · W4A{bits}

由 Qwen/Qwen3.5-2B 权重和分词器转换，面向鸿蒙 PC 的实验性离线模型。
主要线性投影使用分组 INT4 权重和{activation} 激活。包含 ViT、分页预填充、
单行解码、原生 MTP 预测与四行验证。使用配套 PC-NPU 运行库，保持目录结构不变。
目标芯片为麒麟 X90。只提供推理资产，不包含应用、SDK、输入样例或原始 checkpoint。
具体系统版本、设备兼容性、精度和性能需真机确认。

Derived from Qwen/Qwen3.5-2B under the Apache License 2.0.
Modifications include weight quantization, graph partitioning, compilation for Kirin X90
and conversion of the tokenizer to the MNN binary format.
""")
    print(
        len(assets), "verified graph assets", sum(p.stat().st_size for p in target.rglob("*") if p.is_file()), "bytes"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--model", type=Path, default=Path("/temp/models/Qwen3.5-2B"))
    args = parser.parse_args()
    stage(args.device, args.model, args.target)
