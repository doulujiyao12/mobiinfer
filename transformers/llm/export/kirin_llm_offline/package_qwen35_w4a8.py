"""Validate and seal a Kirin X90 W4A8 or W4A16 device directory after export."""

import argparse
import hashlib
import json
import re
import shutil
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPHS = [f"{family}{i}" for family in "dvhfe" for i in range(6 if family in "dv" else 4)] + ["vision", "mtp"]


PAGE = 512
TILE = 16
TARGET_ROWS = {"p": TILE, "d": 1, "v": 4}
ATTENTION_ROWS = (1, 4, TILE, 64, 128, PAGE)
SPLIT = [f"{prefix}{i}{end}" for prefix in TARGET_ROWS for i in range(6) for end in ("a", "b")]
PAGED_GRAPHS = (
    SPLIT
    + ["ma", "mb", "mp"]
    + [f"att{m}" for m in ATTENTION_ROWS]
    + [g for g in GRAPHS if g[0] in "ehf" or g == "vision"]
)


def write_vocab(tokenizer, path):
    # Reverse the standard ByteLevel alphabet, including tokens that end in
    # a partial UTF-8 sequence. Decoding tokens independently would lose bytes.
    config = json.loads(tokenizer.read_text())
    if config["decoder"]["type"] != "ByteLevel":
        raise ValueError("Expected Qwen3.5 ByteLevel tokenizer")
    alphabet = {}
    extra = 256
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or 174 <= byte:
            alphabet[chr(byte)] = byte
        else:
            alphabet[chr(extra)] = byte
            extra += 1
    items = [b""] * 248320
    for token, index in config["model"]["vocab"].items():
        items[index] = bytes(alphabet[c] for c in token)
    for token in config["added_tokens"]:
        items[token["id"]] = token["content"].encode()
    if items[248056] != b"<|image_pad|>" or items[248046] != b"<|im_end|>" or max(map(len, items)) > 4096:
        raise ValueError("Incompatible vocabulary")
    offsets = [0]
    for value in items:
        offsets.append(offsets[-1] + len(value))
    path.write_bytes(struct.pack(f"<{len(offsets)}I", *offsets) + b"".join(items))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inspect_graph(root, name):
    graph = root / name
    device = root / "device" / name
    log = (graph / "build/omg.log").read_text(errors="replace")
    if "X90_NORM " in log:
        from x90_ops.norm import validate_norm_dispatch
        validate_norm_dispatch(graph / "build")
    parts = re.findall(r"partition type NPU:(\d+), CPU:(\d+), GPU:(\d+), ISP:(\d+)", log)
    if set(parts) != {("1", "0", "0", "0")} or "OMG generate offline model success" not in log:
        raise ValueError(f"{name} is not a single NPU partition")
    for line in (device / "ports.txt").read_text().splitlines():
        _, port, dtype, rank, *shape, _ = line.split()
        expected = 4
        for dim in shape:
            expected *= int(dim)
        if (
            len(shape) != int(rank)
            or dtype not in ("int32", "float32")
            or (device / (port + ".bin")).stat().st_size != expected
        ):
            raise ValueError(f"Invalid port {name}/{port}")
    n = 0 if name.startswith("e") else len(json.loads((graph / "matrices.json").read_text()))
    expected = {"vision": 99, "mtp": 8, "ma": 4, "mb": 4, "mp": 3}
    if name in SPLIT:
        count = 21 if name.endswith("a") else 4
    elif name.startswith("att"):
        count = 0
    elif name in expected:
        count = expected[name]
    else:
        count = {"d": 25, "v": 25, "h": 1, "f": 1, "e": 0}[name[0]]
    if n != count:
        raise ValueError(f"Missing W4 bindings for {name}")
    model = device / "model.omc"
    if not model.samefile(graph / "build/model.omc") and digest(model) != digest(graph / "build/model.omc"):
        raise ValueError(f"Stale OMC for {name}")
    info = dict(bytes=model.stat().st_size, npu_partitions=1, projections=n, int4_lookup=name.startswith("e"))
    if n:
        kernels = graph / "build/kernel_meta"
        bits = [b for b in (8, 16) if any(kernels.glob(f"te_x90w4a{b}_*.o"))]
        if len(bits) != 1:
            raise ValueError(f"Missing or mixed projection kernels for {name}")
        info["activation_bits"] = bits[0]
    return info


def activation_bits(manifest):
    # Original W4A8 packages predate the precision field.
    bits = {v.get("activation_bits", 8) for v in manifest.values() if v["projections"]}
    if bits not in ({8}, {16}):
        raise ValueError("Missing or mixed X90 activation precision")
    return bits.pop()


def package(root, model):
    device = root / "device"
    paged = (device / "att1/model.omc").is_file()
    graphs = PAGED_GRAPHS if paged else GRAPHS
    if {p.parent.name for p in device.glob("*/model.omc")} != set(graphs):
        raise ValueError("Unexpected graph list")
    for name in ("text.ids", "image.ids", "image.ids.patches", "x90_check"):
        if not (device / name).is_file():
            raise FileNotFoundError(device / name)
    manifest = {name: inspect_graph(root, name) for name in graphs}
    bits = activation_bits(manifest)
    write_vocab(model / "tokenizer.json", device / "vocab.bin")
    script = (HERE / "runtime/run_w4a8.sh").read_text()
    (device / "run.sh").write_text(script.replace("--w4a8", f"--w4a{bits}"))
    shutil.copyfile(HERE / ("QWEN35_PAGED.md" if paged else "QWEN35_W4A8.md"), device / "README.md")
    (device / "graphs.txt").write_text("\n".join(graphs) + "\n")
    (device / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    files = sorted(p for p in device.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    if any(p.is_symlink() for p in device.rglob("*")):
        raise ValueError("Stage a self-contained device directory without symlinks")
    checksums = [f"{digest(p)}  {p.relative_to(device)}\n" for p in files]
    (device / "SHA256SUMS").write_text("".join(checksums))
    print(len(manifest), "OMCs,", sum(v["bytes"] for v in manifest.values()), "OMC bytes,", len(files), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/temp/models/Qwen3.5-2B"))
    args = parser.parse_args()
    package(args.root, args.model)
