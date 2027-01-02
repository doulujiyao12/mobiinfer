"""Build W4A16 controls for the chat prefix and a fixed offline PC self-test."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

PREFIX = (248045, 846, 198)  # <|im_start|>user\n
FIXTURE = PREFIX + (144810, 10992, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271)
WIDTH = 2048


def build(root, output):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.log_severity_level = 3

    def run(name, *inputs):
        folder = root / name
        session = ort.InferenceSession(str(folder / "host.onnx"), opts, providers=["CPUExecutionProvider"])
        ports = json.loads((folder / "manifest.json").read_text())
        feed = {p["name"]: v for p, v in zip(ports["inputs"], inputs, strict=True)}
        return session.run([p["name"] for p in ports["outputs"]], feed)

    count = len(FIXTURE)
    hidden = np.zeros((1, 16, WIDTH), np.float32)
    for i, token in enumerate(FIXTURE):
        shard, index = divmod(token, 62080)
        hidden[0, i] = run(f"e{shard}", np.array([[index]], np.int32))[0][0]
    refs = [hidden[0, :len(PREFIX)].copy()]
    last = []
    phase = np.arange(16)[:, None, None] / 1e7 ** (np.arange(32)[None, None, :] / 32.0)
    active = np.zeros((16, 16, 1, 1), np.float32)
    active[:count] = 1
    mask = (np.arange(512) > np.arange(16).repeat(4)[:, None].clip(max=count - 1))[None].astype("f") * -10000

    def page(a):
        return np.pad(a[:, :count].astype("f2").astype("f"), ((0, 0), (0, 512 - count), (0, 0)))

    for group in range(6):
        residual, gate, query, key, value, conv, _ = run(
            f"p{group}a", hidden, np.zeros((3, 3, 6144), "f"), np.zeros((3, 16, 128, 128), "f"),
            np.cos(phase).astype("f"), np.sin(phase).astype("f"), active
        )
        if group == 0:
            # First layer QKV before convolution, isolates the initial RMSNorm and W4A16 projection.
            refs.append(conv[0, 3:3 + len(PREFIX)])
        mixed = run("att16", query, page(key), page(value), mask)[0]
        hidden = run(f"p{group}b", residual, gate, mixed)[0]
        refs.extend((residual[0, :len(PREFIX)], hidden[0, :len(PREFIX)]))
        last.extend((residual[0, count - 1], hidden[0, count - 1]))
    data = np.concatenate([x.flatten() for x in refs]).astype("<f2")
    if data.size != 16 * len(PREFIX) * WIDTH or not np.all(np.isfinite(data)):
        raise ValueError("Bad X90 reference")
    # Deterministic synthetic patches for the optional hardware self-test.
    patches = ((np.arange(608 * 1536) % 257 - 128) / 128).astype("f").reshape(608, 1536)
    with np.load(root / "vision/sample.npz") as inputs:
        image = run("vision", patches, inputs["cosine"], inputs["sine"], inputs["mask"])[0]
    sample = image.ravel()[::64].astype("<f2")
    if sample.size != 4864 or not np.all(np.isfinite(sample)):
        raise ValueError("Bad ViT reference")
    # Replay the *same* FP16-rounded final row independently on h and f.
    tail = np.stack(last).astype("<f2")
    vector = tail[-1].reshape(1, 1, WIDTH).astype("f")
    logits = np.concatenate([run(f"h{i}", vector)[0].ravel() for i in range(4)])
    if not np.all(np.isfinite(logits)) or logits.size != 4 * 62080 or logits.argmax() != 109266:
        raise ValueError("Unexpected Qwen3.5-2B reference logits")
    if not np.all(np.isfinite(tail)):
        raise ValueError("Nonfinite hidden states")
    output.write_bytes(data.tobytes() + sample.tobytes() + tail.tobytes() + logits[::64].astype("<f2").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.export, args.output)
