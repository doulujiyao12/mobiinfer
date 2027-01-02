#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?Provide a staging directory}"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../../..")
runtime="$repo/transformers/llm/export/kirin_llm_offline/runtime"
sdk="$here/../inference_sdk"
mkdir -p "$OUT"
extra=()
source "$here/prefix.sh"
if [[ -n "${X90_W4A16_PATH:-}" ]]; then
    if [[ "$(head -c 5 "$X90_W4A16_PATH")" != X90A2 ]]; then
        echo "Regenerate X90_W4A16_PATH with package_x90_w4a16.py (X90A2 required)" >&2
        exit 1
    fi
    extra+=(-DKIRIN_X90_W4A16)
fi
"${CXX:-g++}" "${extra[@]}" -std=c++17 -O1 -fno-exceptions -fno-rtti -fPIC -shared -Wl,--no-undefined \
    -I"$repo/include" -I"$repo/source" -I"$repo/3rd_party" -I"$sdk/include" -I"$sdk/compat" -I"$runtime" \
    "$here/PcNpu.cpp" "$here/test_host.cpp" "$runtime/FullNpuCache.cpp" \
    "$sdk/compat/tokenizer/tokenizer.cpp" "$sdk/compat/tokenizer/unicode.cpp" \
    "$repo/transformers/llm/engine/src/tokenizer/unicode_data.cpp" "$repo/source/core/AutoTime.cpp" \
    -o "$OUT/pc_test.so"
