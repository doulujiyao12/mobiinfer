"""Compare two runs only when the entry type and all input bytes match."""
import argparse
import filecmp
import json
from pathlib import Path


def compare(previous, candidate):
    a, b = [json.loads((p / "metrics.json").read_text()) for p in (previous, candidate)]
    if a.get("m", 1) != b.get("m", 1):
        raise ValueError("Different verification widths")
    for key in ("bits", "n", "k", "refine", "npu_partitions"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Different {key} in {previous} and {candidate}")
    names = ["case.json", "reference.f64"]
    names.extend(Path("data") / i["data_file"] for i in json.loads((previous / "case.json").read_text())["inputs"])
    for name in names:
        if not filecmp.cmp(previous / name, candidate / name, shallow=False):
            raise ValueError(f"Experiment inputs differ in {name}")
    name = "output/result_output.bin"
    if not filecmp.cmp(previous / name, candidate / name, shallow=False):
        raise ValueError("Output changed. Inspect numerical differences before comparing performance.")
    return dict(bits=b["bits"], previous_ticks=a["ticks"], candidate_ticks=b["ticks"],
                reduction_percent=100 * (1 - b["ticks"] / a["ticks"]), speedup=a["ticks"] / b["ticks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    for entry in ("w4a8", "w4a16"):
        print(json.dumps(compare(args.previous / entry, args.candidate / entry)))
