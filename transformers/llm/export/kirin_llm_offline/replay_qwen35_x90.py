"""Prepare an X90 sample prompt, run host ONNX replay or decode device IDs."""

import argparse
import ctypes as ct
import json
import os
import traceback
from pathlib import Path

import numpy as np


def prompt(args, tokenizer):
    content = []
    if args.image:
        content.append({"type": "image", "image": str(args.image)})
    content.append({"type": "text", "text": args.text})
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(template, add_special_tokens=False)
    if ids.count(248056) != int(bool(args.image)):
        raise ValueError("Unexpected number of image placeholders")
    if args.image:
        from PIL import Image

        idx = ids.index(248056)
        ids[idx : idx + 1] = [248056] * 152
        im = Image.open(args.image).convert("RGB").resize((256, 608), Image.Resampling.BICUBIC)
        pixels = np.asarray(im).astype(np.float32) / 127.5 - 1.0
        chw = np.stack([pixels.transpose(2, 0, 1)] * 2)
        patches = chw.reshape(1, 2, 3, 19, 2, 16, 8, 2, 16).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        patches.copy().tofile(str(args.prompt) + ".patches")
    if args.limit < 1:
        raise ValueError("Please specify a positive token limit")
    if len(ids) + args.limit - 1 > 262144:
        import warnings
        warnings.warn("Exceeds Qwen3.5-2B's native 262144 positions. Long-context quality is unverified.")
    args.prompt.write_text(" ".join(map(str, ids)) + "\n")


def replay(root, prompt_path, limit, mode=None, pc_library=None, pc_config=None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 6
    if mode:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sessions = {}
    ptr = ct.POINTER(ct.c_void_p)
    signature = ct.CFUNCTYPE(ct.c_int, ct.c_char_p, ptr, ptr)

    @signature
    def forward(key, src, dst):
        try:
            name = key.decode().replace("llm_decode_", "" if mode else "d")
            if name not in sessions:
                folder = root / name if mode else root / "portable" / name
                manifest = json.loads((folder / "manifest.json").read_text())
                graph = manifest if mode else manifest["graphs"][0]
                model = folder / ("host.onnx" if mode else "model.onnx")
                session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
                sessions[name] = session, graph
            session, graph = sessions[name]
            feed = {}
            for i, p in enumerate(graph["inputs"]):
                dtype = np.dtype(p["dtype"])
                buf = (ct.c_byte * (dtype.itemsize * int(np.prod(p["shape"])))).from_address(src[i])
                feed[p["name"]] = np.frombuffer(buf, dtype=dtype).reshape(p["shape"])
            values = session.run([p["name"] for p in graph["outputs"]], feed)
            for i, (p, array) in enumerate(zip(graph["outputs"], values)):
                if array.dtype != np.float32 or list(array.shape) != p["shape"]:
                    raise ValueError(p["name"])
                array = np.ascontiguousarray(array)
                ct.memmove(dst[i], array.ctypes.data, array.nbytes)
            return 0
        except Exception:
            traceback.print_exc()
            return 1

    if pc_library:
        library = ct.CDLL(str(pc_library.resolve()))
        call = library.pc_test
        call.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, signature]
        if call(os.fsencode(pc_config.resolve()), prompt_path.encode(), limit, forward):
            raise RuntimeError("App replay failed")
        return

    library = ct.CDLL(str(root.resolve() / "replay.so"))
    call = library.replay_w4a8 if mode else library.replay
    call.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, signature] + ([ct.c_char_p] if mode else [])
    if call(os.fsencode(root / "device"), os.fsencode(prompt_path), limit, forward, *([mode.encode()] if mode else [])):
        raise RuntimeError("Replay failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/temp/work/q35x90"))
    parser.add_argument("--model", type=Path, default=Path("/temp/models/Qwen3.5-2B"))
    parser.add_argument("--text", default="你好，1加1等于多少？")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--decode", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--w4a8", "--w4a16", choices=("greedy", "block", "lookup", "mtp", "mtp1"))
    parser.add_argument("--pc-library", type=Path, help="Host-only test library built by pc_npu/build_host_test.sh")
    parser.add_argument("--pc-config", type=Path, help="Packaged X90 config.json")
    args = parser.parse_args()
    if args.pc_library:
        if not args.pc_config:
            parser.error("--pc-library requires --pc-config")
        image = f"<img><hw>608,256</hw>{args.image.resolve()}</img>\n" if args.image else ""
        replay(args.root, image + args.text, args.limit, "mtp", args.pc_library, args.pc_config)
    elif args.replay:
        if not args.prompt:
            parser.error("--replay requires --prompt")
        replay(args.root, args.prompt, args.limit, args.w4a8)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        if args.decode:
            print(tokenizer.decode([int(x) for x in args.decode.read_text().split()]))
        elif args.prompt:
            prompt(args, tokenizer)
        else:
            parser.error("Specify --prompt or --decode")
