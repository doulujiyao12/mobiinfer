#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?Provide a staging directory}"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../../..")
runtime="$repo/transformers/llm/export/kirin_llm_offline/runtime"
sdk="$here/../inference_sdk"
mkdir -p "$OUT"
"${CXX:-g++}" -std=c++17 -O1 -fno-exceptions -fno-rtti -fPIC -shared -Wl,--no-undefined \
    -I"$repo/include" -I"$repo/source" -I"$repo/3rd_party" -I"$sdk/include" -I"$sdk/compat" -I"$runtime" \
    "$here/PcNpu.cpp" "$here/test_host.cpp" "$runtime/FullNpuCache.cpp" \
    "$sdk/compat/tokenizer/tokenizer.cpp" "$sdk/compat/tokenizer/unicode.cpp" \
    "$repo/transformers/llm/engine/src/tokenizer/unicode_data.cpp" "$repo/source/core/AutoTime.cpp" \
    -o "$OUT/pc_test.so"
