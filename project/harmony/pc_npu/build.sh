#!/usr/bin/env bash
set -euo pipefail
: "${OH:?OpenHarmony native SDK directory required}"
: "${OUT:?Provide a staging directory}"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../../..")
runtime="$repo/transformers/llm/export/kirin_llm_offline/runtime"
sdk="$here/../inference_sdk"
mkdir -p "$OUT"
extra=()
source "$here/prefix.sh"
if [[ -n "${X90_CONTROLS:-}" ]]; then
    controls=$(realpath "$X90_CONTROLS")
    asm="$OUT/controls.S"
    echo '.section .rodata' > "$asm"
    for name in w4a8 w4a16 mixed; do
        for file in model x y; do
            suffix=bin
            if [[ $file == model ]]; then suffix=omc; fi
            data="$controls/$name/$file.$suffix"
            bytes=$(stat -c %s "$data")
            case "$name/$file" in
                */model) (( bytes > 0 && bytes < 262144 ));;
                mixed/y) (( bytes == 2880 ));;
                *) (( bytes == 3072 ));;
            esac
            label="x90_${name}_$file"
            cat >> "$asm" <<EOF
.balign 64
.global $label, ${label}_size
.hidden $label, ${label}_size
$label:
.incbin "$data"
${label}_end:
.balign 4
${label}_size:
.long ${label}_end - $label
EOF
        done
    done
    extra+=(-DKIRIN_X90_PROBES "$asm")
fi
if [[ -n "${X90_W4A16_PATH:-}" ]]; then
    if [[ "$(head -c 5 "$X90_W4A16_PATH")" != X90A2 ]]; then
        echo "Regenerate X90_W4A16_PATH with package_x90_w4a16.py (X90A2 required)" >&2
        exit 1
    fi
    cat > "$OUT/w4a16.S" <<EOF
.section .rodata
.global x90_w4a16_begin, x90_w4a16_length
.hidden x90_w4a16_begin, x90_w4a16_length
x90_w4a16_begin:
.incbin "$(realpath "$X90_W4A16_PATH")"
x90_w4a16_end:
.balign 4
x90_w4a16_length:
.long x90_w4a16_end - x90_w4a16_begin
EOF
    extra+=(-DKIRIN_X90_W4A16 "$OUT/w4a16.S" -lz)
fi
if [[ -n "${X90_COMPACT_PATH:-}" ]]; then
    test -s "$X90_COMPACT_PATH"
    cat > "$OUT/compact.S" <<EOF
.section .rodata
.global x90_compact_begin, x90_compact_length
.hidden x90_compact_begin, x90_compact_length
x90_compact_begin:
.incbin "$(realpath "$X90_COMPACT_PATH")"
x90_compact_end:
.balign 4
x90_compact_length:
.long x90_compact_end - x90_compact_begin
EOF
    extra+=(-DKIRIN_X90_COMPACT "$OUT/compact.S" -lz)
fi
"$OH/llvm/bin/clang++" --target=aarch64-linux-ohos --sysroot="$OH/sysroot" \
    -DKIRIN_NNRT_ONLY -std=c++17 -O2 -fno-exceptions -fno-rtti -fvisibility=hidden \
    -I"$repo/include" -I"$repo/source" -I"$repo/3rd_party" -I"$sdk/include" -I"$sdk/compat" -I"$runtime" \
    "$here/PcNpu.cpp" "$runtime/FullNpuCache.cpp" "$runtime/NnrtBackend.cpp" \
    "$sdk/compat/tokenizer/tokenizer.cpp" "$sdk/compat/tokenizer/unicode.cpp" \
    "$repo/transformers/llm/engine/src/tokenizer/unicode_data.cpp" "$repo/source/core/AutoTime.cpp" \
    "${extra[@]}" -fPIC -shared -static-libstdc++ -lneural_network_core -ldl -lhilog_ndk.z -s \
    -Wl,--no-undefined -Wl,--exclude-libs,ALL -Wl,--version-script="$here/exports.map" \
    -Wl,-soname,libmobi_pc_npu.so -o "$OUT/libmobi_pc_npu.so"
cp "$here/mobi_pc_npu.h" "$OUT/"
(cd "$OUT" && sha256sum libmobi_pc_npu.so mobi_pc_npu.h > SHA256SUMS)
