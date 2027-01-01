#!/usr/bin/env bash
# Isolate every compiler invocation and never mix two checkpoints in a run.
set -euo pipefail
: "${OH:?Set OH to the OpenHarmony native SDK directory}"
root=$(realpath -m "${1:?Provide a new output directory}")
model=$(realpath "${2:-/temp/models/Qwen3.5-2B}")
mkdir "$root"
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
python qwen35_x90.py --model "$model" --output "$root" calibration
python -c 'from package_qwen35_w4a8 import PAGED_GRAPHS; print(*PAGED_GRAPHS, sep="\n")' > "$root/graphs.txt"
while read -r graph; do
    echo "Building $graph"
    if ! python -u qwen35_w4a8.py --model "$model" --output "$root" "$graph" > "$root/$graph.log" 2>&1; then
        tail -n 25 "$root/$graph.log" >&2
        exit 1
    fi
done < "$root/graphs.txt"
W="$root" bash runtime/build_x90_check.sh
image=$(python -c 'from pathlib import Path; print(sorted(Path("../plugin_quant_visual_matmul_route_v1/calib_images").glob("*.jpg"))[:5][-1])')
python replay_qwen35_x90.py --model "$model" --prompt "$root/device/text.ids"
python replay_qwen35_x90.py --model "$model" --prompt "$root/device/image.ids" --image "$image" --text '图片中的主要内容是什么？'
python check_qwen35_paged.py --model "$model" prepare "$root/device"
python package_qwen35_w4a8.py --root "$root" --model "$model"
(cd "$root" && tar -cf Qwen3.5-2B-X90-W4A8-paged.tar device && sha256sum Qwen3.5-2B-X90-W4A8-paged.tar > Qwen3.5-2B-X90-W4A8-paged.tar.sha256)
