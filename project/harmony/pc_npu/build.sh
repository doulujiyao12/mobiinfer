#!/usr/bin/env bash
set -euo pipefail
: "${OH:?OpenHarmony native SDK directory required}"
: "${OUT:?Provide a staging directory}"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../../..")
runtime="$repo/transformers/llm/export/kirin_llm_offline/runtime"
sdk="$here/../inference_sdk"
mkdir -p "$OUT"
"$OH/llvm/bin/clang++" --target=aarch64-linux-ohos --sysroot="$OH/sysroot" \
    -DKIRIN_NNRT_ONLY -std=c++17 -O2 -fno-exceptions -fno-rtti -fvisibility=hidden \
    -I"$repo/include" -I"$repo/source" -I"$repo/3rd_party" -I"$sdk/include" -I"$sdk/compat" -I"$runtime" \
    "$here/PcNpu.cpp" "$runtime/FullNpuCache.cpp" "$runtime/NnrtBackend.cpp" \
    "$sdk/compat/tokenizer/tokenizer.cpp" "$sdk/compat/tokenizer/unicode.cpp" \
    "$repo/transformers/llm/engine/src/tokenizer/unicode_data.cpp" "$repo/source/core/AutoTime.cpp" \
    -fPIC -shared -static-libstdc++ -lneural_network_core -ldl -lhilog_ndk.z -s \
    -Wl,--no-undefined -Wl,--exclude-libs,ALL -Wl,--version-script="$here/exports.map" \
    -Wl,-soname,libmobi_pc_npu.so -o "$OUT/libmobi_pc_npu.so"
cp "$here/mobi_pc_npu.h" "$OUT/"
(cd "$OUT" && sha256sum libmobi_pc_npu.so mobi_pc_npu.h > SHA256SUMS)
