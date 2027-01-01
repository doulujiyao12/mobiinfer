#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
: "${OH:?Set OH to the OpenHarmony native SDK directory}"
: "${W:?Set W to the export working directory}"
mkdir -p "$W/device"
flags=(-std=c++17 -O2 -fno-exceptions -fno-rtti)
"$OH/llvm/bin/clang++" --target=aarch64-linux-ohos --sysroot="$OH/sysroot" "${flags[@]}" \
    -DKIRIN_NNRT_ONLY x90_check.cpp FullNpuCache.cpp NnrtBackend.cpp \
    -lneural_network_core -ldl -static-libstdc++ -s -o "$W/device/x90_check"
g++ "${flags[@]}" -DX90_HOST_REPLAY -shared -fPIC x90_check.cpp FullNpuCache.cpp -o "$W/replay.so"
