#!/usr/bin/env bash
# =============================================================================
# 使用新版 CANN 9.2.0 `atc` (atc_ext -> Kirin9030) 编译单个 route_dir 的 ONNX -> OMC/OM
# =============================================================================
source "$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/env_cann920.sh"
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <route_dir> [fp16|fp32]"
    exit 1
fi

cann920_setup_env

ROUTE_DIR="$(realpath "$1")"
WEIGHT_DTYPE="${2:-fp16}"
SOC_VERSION="${SOC_VERSION:-Kirin9030}"
TARGET_MODEL_TYPE="${TARGET_MODEL_TYPE:-omc}"
USE_COMPRESS_CONF="${USE_COMPRESS_CONF:-true}"
COMPILER_MODE="${COMPILER_MODE:-atc}"
KEEP_CACHE="${KEEP_CACHE:-false}"
SAVE_WEIGHTS_AS_EXTERNAL_DATA="${SAVE_WEIGHTS_AS_EXTERNAL_DATA:-false}"

ROUTE_CONFIG="${ROUTE_DIR}/route_config.json"
if [ ! -f "${ROUTE_CONFIG}" ]; then
    echo "[ERROR] 缺少 route_config.json: ${ROUTE_CONFIG}" >&2
    exit 1
fi

MODEL="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['model'])" "${ROUTE_CONFIG}")"
INPUT_SHAPE="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['input_shape'])" "${ROUTE_CONFIG}")"
QUANT_PARAMS="${ROUTE_DIR}/quant_output/quant_params_file"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${ROUTE_DIR}/omc_output/visual_plugin_matmul_quantized}"
OUTPUT_FILE="${OUTPUT_PREFIX}.${TARGET_MODEL_TYPE}"

mkdir -p "${ROUTE_DIR}/omc_output" "$(dirname "${OUTPUT_PREFIX}")"
cd "${ROUTE_DIR}/omc_output"

echo "============================================================"
echo "  CANN 9.2.0 Compile (${COMPILER_MODE})"
echo "  SOC_VERSION       : ${SOC_VERSION}"
echo "  TARGET_MODEL_TYPE : ${TARGET_MODEL_TYPE}"
echo "  USE_COMPRESS_CONF : ${USE_COMPRESS_CONF}"
echo "  MODEL             : ${MODEL}"
echo "  INPUT_SHAPE       : ${INPUT_SHAPE}"
echo "  OUTPUT_PREFIX     : ${OUTPUT_PREFIX}"
echo "============================================================"

if [ "${COMPILER_MODE}" = "atc" ]; then
    atc_args=(
        --model="${MODEL}"
        --framework=5
        --output="${OUTPUT_PREFIX}"
        --soc_version="${SOC_VERSION}"
        --input_shape="${INPUT_SHAPE}"
        --weight_data_type="${WEIGHT_DTYPE^^}"
        --save_weights_as_external_data="${SAVE_WEIGHTS_AS_EXTERNAL_DATA}"
        --target="${TARGET_MODEL_TYPE}"
    )
    if [ "${USE_COMPRESS_CONF}" = "true" ]; then
        if [ ! -s "${QUANT_PARAMS}" ]; then
            echo "[ERROR] 量化配置文件缺失或为空: ${QUANT_PARAMS}" >&2
            exit 1
        fi
        atc_args+=(--compress_conf="${QUANT_PARAMS}")
    fi
    if [ "${KEEP_CACHE}" = "true" ]; then
        atc_args+=(--keep-cache)
    fi

    echo "[CMD] atc ${atc_args[*]}"
    atc "${atc_args[@]}"
elif [ "${COMPILER_MODE}" = "omg" ]; then
    PLATFORM_LOWER="$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')"
    OMG_BIN="${CANN_HOME}/omg/tools/tools_omg/omg"
    ASCENDC_ENV="${CANN_HOME}/omg/tools/tools_ascendc/set_ascendc_env.sh"
    if [ -f "${ASCENDC_ENV}" ]; then
        set +e +u
        # shellcheck disable=SC1090
        source "${ASCENDC_ENV}"
        set -euo pipefail
    fi
    omg_args=(
        --model "${MODEL}"
        --framework 5
        --output "${OUTPUT_PREFIX}"
        --input_shape="${INPUT_SHAPE}"
        --weight_data_type="${WEIGHT_DTYPE^^}"
        --save_weights_as_external_data="${SAVE_WEIGHTS_AS_EXTERNAL_DATA}"
        --target="${TARGET_MODEL_TYPE}"
        --platform="${PLATFORM_LOWER}"
    )
    if [ "${USE_COMPRESS_CONF}" = "true" ]; then
        if [ ! -s "${QUANT_PARAMS}" ]; then
            echo "[ERROR] 量化配置文件缺失或为空: ${QUANT_PARAMS}" >&2
            exit 1
        fi
        omg_args+=(--compress_conf "${QUANT_PARAMS}")
    fi
    echo "[CMD] ${OMG_BIN} ${omg_args[*]}"
    "${OMG_BIN}" "${omg_args[@]}"
else
    echo "[ERROR] Unknown COMPILER_MODE: ${COMPILER_MODE}" >&2
    exit 1
fi

if [ ! -s "${OUTPUT_FILE}" ]; then
    echo "[ERROR] 编译结束但未生成预期文件: ${OUTPUT_FILE}" >&2
    ls -la "$(dirname "${OUTPUT_PREFIX}")" || true
    exit 1
fi

echo "[SUCCESS] Generated: ${OUTPUT_FILE} ($(ls -lh "${OUTPUT_FILE}" | awk '{print $5}'))"
