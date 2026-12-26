#!/usr/bin/env bash
# =============================================================================
# Build HarmonyOS NEXT arm64-v8a libMNN.so with MNN_WITH_PLUGIN=ON (CANN `.omc`
# OpType_Plugin support) and sync library + headers into `mobiinfra-oh`.
#
# Usage (on a host with DevEco Studio / HarmonyOS Command-Line Tools installed):
#   export HARMONY_HOME=/path/to/sdk/default/openharmony
#   bash project/harmony/build_64_cann_plugin.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build_oh_cann_plugin}"
APP_DIR="${REPO_ROOT}/mobiinfra-oh"

if [ -z "${HARMONY_HOME:-}" ]; then
    echo "[ERROR] HARMONY_HOME is not set. Example:" >&2
    echo "  export HARMONY_HOME=/path/to/command-line-tools/sdk/default/openharmony" >&2
    exit 1
fi

TOOLCHAIN="${HARMONY_HOME}/native/build/cmake/ohos.toolchain.cmake"
if [ ! -f "${TOOLCHAIN}" ]; then
    echo "[ERROR] OHOS toolchain not found: ${TOOLCHAIN}" >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${REPO_ROOT}" \
  -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOHOS_ARCH="arm64-v8a" \
  -DOHOS_STL=c++_static \
  -DOHOS_PLATFORM_LEVEL=20 \
  -DMNN_USE_LOGCAT=true \
  -DMNN_BUILD_BENCHMARK=OFF \
  -DMNN_USE_SSE=OFF \
  -DMNN_SUPPORT_BF16=OFF \
  -DMNN_BUILD_TEST=OFF \
  -DMNN_BUILD_LLM=ON \
  -DMNN_BUILD_LLM_OMNI=ON \
  -DMNN_WITH_PLUGIN=ON \
  -DMNN_SEP_BUILD=OFF \
  -DHIAI_VERBOSE=ON \
  -DHIAI_INT8_DIAG=0 \
  -DMNN_HIAI_CACHE_OM_BY_CHUNK=ON \
  -DMNN_HIAI_FREE_CONST_HOST=1 \
  -DMNN_LOW_MEMORY=ON \
  -DMNN_SUPPORT_TRANSFORMER_FUSE=ON \
  -DMNN_BUILD_SHARED_LIBS=ON \
  -DMOBIINFER_MNN=OFF \
  -DMNN_NPU:BOOL=true \
  "$@"

JOBS="$(nproc 2>/dev/null || echo 8)"
make -j"${JOBS}" MNN

LIBMNN="${BUILD_DIR}/libMNN.so"
if [ ! -s "${LIBMNN}" ]; then
    echo "[ERROR] Built libMNN.so not found at ${LIBMNN}" >&2
    exit 1
fi

if [ -d "${APP_DIR}/entry/libs/arm64-v8a" ]; then
    cp -f "${LIBMNN}" "${APP_DIR}/entry/libs/arm64-v8a/libMNN.so"
    mkdir -p "${APP_DIR}/entry/src/main/cpp/include/MNN/plugin"
    cp -f "${REPO_ROOT}/include/MNN/plugin/CannPluginExecutor.hpp" \
          "${APP_DIR}/entry/src/main/cpp/include/MNN/plugin/CannPluginExecutor.hpp"
    cp -f "${REPO_ROOT}/source/core/KVMeta.hpp" \
          "${APP_DIR}/entry/src/main/cpp/include/MNN/KVMeta.hpp"
    echo "[SYNC] Updated ${APP_DIR}/entry/libs/arm64-v8a/libMNN.so and headers."
fi

ls -lh "${LIBMNN}"
echo "[DONE] HarmonyOS arm64-v8a libMNN.so (MNN_WITH_PLUGIN=ON) is ready."
