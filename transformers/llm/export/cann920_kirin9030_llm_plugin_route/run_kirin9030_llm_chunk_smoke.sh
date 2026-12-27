#!/usr/bin/env bash
# =============================================================================
# End-to-end smoke script: Qwen3-VL-2B 4-layer Text Decoder chunk
#   1. Parity check vs HF + dopt_lm quant + dynamic ONNX export
#   2. CANN 9.2.0 Kirin9030 multi-gear (per_gear default: seq=1 + seq=64) .omc compile
#   3. Kernel marker (`QuantBatchMatmulV3` + `ascendc`) & external weight verification
# =============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
source "${SCRIPT_DIR}/../cann920_kirin9030_vit_route/env_cann920.sh"
cann920_setup_env
set -euo pipefail

QUANT_MODE="${QUANT_MODE:-w8a8}"
START_LAYER="${START_LAYER:-0}"
END_LAYER="${END_LAYER:-4}"
MAX_CTX="${MAX_CTX:-2048}"
GEARS="${GEARS:-1,64}"
NUM_PROMPTS="${NUM_PROMPTS:-4}"
COMPILER_MODE="${COMPILER_MODE:-atc}"
GEAR_COMPILE_MODE="${GEAR_COMPILE_MODE:-per_gear}"
SAVE_WEIGHTS_AS_EXTERNAL_DATA="${SAVE_WEIGHTS_AS_EXTERNAL_DATA:-false}"
SKIP_EXPORT="${SKIP_EXPORT:-0}"

ROUTE_DIR="${ROUTE_DIR:-${OUT_ROOT}/kirin9030_llm_plugin/chunk_${START_LAYER}_${END_LAYER}_${QUANT_MODE}_${COMPILER_MODE}}"
mkdir -p "${ROUTE_DIR}/omc_output"

if [ "${SKIP_EXPORT}" != "1" ]; then
    echo "[1/2] Export + Quantize (${QUANT_MODE}) layers [${START_LAYER}, ${END_LAYER}), gears=${GEARS}, max_ctx=${MAX_CTX}"
    python "${SCRIPT_DIR}/llm_chunk_export_cann920.py" \
        --model_path "${HF_MODEL}" \
        --route_dir "${ROUTE_DIR}" \
        --start_layer "${START_LAYER}" \
        --end_layer "${END_LAYER}" \
        --max_ctx "${MAX_CTX}" \
        --gears "${GEARS}" \
        --quant_mode "${QUANT_MODE}" \
        --num_prompts "${NUM_PROMPTS}"
else
    echo "[1/2] SKIP_EXPORT=1: reusing existing ONNX & quant_params_file in ${ROUTE_DIR}"
fi

echo "[2/2] Compile Kirin9030 .omc (${COMPILER_MODE} / ${GEAR_COMPILE_MODE})"
COMPILER_MODE="${COMPILER_MODE}" \
GEAR_COMPILE_MODE="${GEAR_COMPILE_MODE}" \
SAVE_WEIGHTS_AS_EXTERNAL_DATA="${SAVE_WEIGHTS_AS_EXTERNAL_DATA}" \
bash "${SCRIPT_DIR}/compile_llm_multigear_kirin9030.sh" "${ROUTE_DIR}" \
    2>&1 | tee "${ROUTE_DIR}/omc_output/compile.log"
