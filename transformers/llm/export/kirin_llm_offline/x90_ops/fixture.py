"""Capture a real decode activation at the first Qwen3.5-2B up projection."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("/temp/models/Qwen3.5-2B"))
    parser.add_argument("--prompt", default="你好，1加1等于多少？")
    parser.add_argument("--rows", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qwen35_x90 import delta, rms

    torch.set_num_threads(4)
    tc = AutoConfig.from_pretrained(args.model, local_files_only=True).text_config
    tc._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) < args.rows:
        parser.error("The prompt is too short for --rows")
    rows = []
    layer = Qwen3_5DecoderLayer(tc, 0).eval()
    prefix = "model.language_model."
    with safe_open(str(next(args.model.glob("*.safetensors"))), framework="pt") as f:
        layer.load_state_dict({k: f.get_tensor(prefix + "layers.0." + k).float() for k in layer.state_dict()})
        embeddings = f.get_slice(prefix + "embed_tokens.weight")
        conv = torch.zeros(1, 3, 6144)
        state = torch.zeros(16, 128, 128)
        for token in tokens:
            hidden = embeddings[token:token + 1].float().unsqueeze(0)
            x = rms(hidden, layer.input_layernorm)
            y, conv, state = delta(layer.linear_attn, x, conv, state)
            rows.append(rms(hidden + y, layer.post_attention_layernorm).flatten().half())
        x = torch.stack(rows[-args.rows:]).squeeze(0)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.output, x=x.numpy(), w=layer.mlp.up_proj.weight.detach().float().numpy(),
             token_ids=np.asarray(tokens, dtype=np.int32))


if __name__ == "__main__":
    main()
