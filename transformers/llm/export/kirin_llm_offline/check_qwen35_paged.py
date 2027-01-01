"""Build exact-length page boundary prompts and compare X90 host or device output IDs."""

import argparse
from pathlib import Path


def prepare(root, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = encode("<|im_start|>user\n请记住一条信息：我的名字叫小明。\n")
    repeated = encode("以下是无关内容，忽略这些文字。\n")
    suffix = encode(
        "\n上文中我叫什么名字？请直接说出我的名字。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    for length in (510, 511, 512, 513, 1025, 2051, 4097):
        need = length - len(prefix) - len(suffix)
        ids = prefix + (repeated * (1 + need // len(repeated)))[:need] + suffix
        assert len(ids) == length
        (root / f"long{length}.ids").write_text(" ".join(map(str, ids)) + "\n")


def compare(root, tokenizer):
    checked = 0
    for block in sorted(root.glob("*.block.out")):
        mtp = block.with_name(block.name.replace(".block.out", ".mtp.out"))
        if not mtp.is_file():
            continue
        a, b = block.read_text().split(), mtp.read_text().split()
        if not a or a != b:
            raise ValueError(f"Token mismatch between {block} and {mtp}")
        print(block.name, len(a), "matching tokens")
        checked += 1
    for output in sorted(root.glob("long*.*.out")):
        answer = tokenizer.decode(list(map(int, output.read_text().split())), skip_special_tokens=True)
        if answer.strip() != "小明":
            raise ValueError(f"{output} returned {answer!r}")
        print(output.name, answer)
        checked += 1
    if not checked:
        raise ValueError("No paired block/mtp or long-context output found")


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("/temp/models/Qwen3.5-2B"))
    p.add_argument("mode", choices=["prepare", "compare"])
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    (prepare if args.mode == "prepare" else compare)(args.directory, tok)
