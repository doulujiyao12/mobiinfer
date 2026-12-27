#!/usr/bin/env bash
# =============================================================================
# Compile State-Delta LLM chunk ONNX -> Kirin9030 `.omc` (CANN 9.2.0)
#
# Supports two GEAR_COMPILE_MODE values:
#   - per_gear (default, verified on CANN 9.2.0 kirin9030.run):
#       Compiles each gear (e.g. seq=1 decode + seq=64 prefill) into its own
#       W8A8/W8A16/FP16 `.omc` hitting AscendC `QuantBatchMatmulV3` kernels,
#       and records `gear_omc_paths` + `gear_external_weight_paths` in
#       `plugin_meta.json`. At runtime, `CannOmcPlugin` + `HarmonyCannPluginExecutor`
#       share the EXACT SAME zero-copy ION persistent KV Cache & `past_kv_mask`
#       across all gears.
#       (Note: CANN 9.2.0 kirin9030.run's `npu_ascendc_opinfo.json` and
#       `libai_npucore_ascendc_kernel.so` ship `QuantBatchMatmulV3` but omit
#       `LlmQuantBatchMatmulV3`, which `--dynamic_dims` + `--compress_conf`
#       triggers.)
#   - dynamic_dims (forward-compatible single-OMC multi-gear mode):
#       Invokes `atc --dynamic_dims=...` into a single `.omc` file once a
#       `kirin9030.run` package ships `LlmQuantBatchMatmulV3`.
# =============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
source "${SCRIPT_DIR}/../cann920_kirin9030_vit_route/env_cann920.sh"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <route_dir>"
    exit 1
fi

cann920_setup_env
set -euo pipefail

ROUTE_DIR="$(realpath "$1")"
ROUTE_CONFIG="${ROUTE_DIR}/route_config.json"
PLUGIN_META="${ROUTE_DIR}/plugin_meta.json"
if [ ! -f "${ROUTE_CONFIG}" ]; then
    echo "[ERROR] Missing route_config.json: ${ROUTE_CONFIG}" >&2
    exit 1
fi

SOC_VERSION="${SOC_VERSION:-Kirin9030}"
TARGET_MODEL_TYPE="${TARGET_MODEL_TYPE:-omc}"
COMPILER_MODE="${COMPILER_MODE:-atc}"
GEAR_COMPILE_MODE="${GEAR_COMPILE_MODE:-per_gear}"
SAVE_WEIGHTS_AS_EXTERNAL_DATA="${SAVE_WEIGHTS_AS_EXTERNAL_DATA:-false}"
KEEP_CACHE="${KEEP_CACHE:-false}"
USE_FP16_KV_IO="${USE_FP16_KV_IO:-true}"

read_cfg() {
    python -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "${ROUTE_CONFIG}" "$1"
}

MODEL="$(read_cfg model)"
QUANT_MODE="$(read_cfg quant_mode)"
START_LAYER="$(read_cfg start_layer)"
END_LAYER="$(read_cfg end_layer)"
INPUT_SHAPE="$(read_cfg input_shape)"
DYNAMIC_DIMS="$(read_cfg dynamic_dims)"
INPUT_TYPE="$(read_cfg input_type)"
OUTPUT_TYPE="$(read_cfg output_type)"
OUT_NODES="$(read_cfg out_nodes)"

QUANT_PARAMS="${ROUTE_DIR}/quant_output/quant_params_file"
OMC_DIR="${ROUTE_DIR}/omc_output"
mkdir -p "${OMC_DIR}"

USE_COMPRESS_CONF="false"
if [ "${QUANT_MODE}" = "w8a8" ] || [ "${QUANT_MODE}" = "w8a16" ]; then
    USE_COMPRESS_CONF="true"
    if [ ! -s "${QUANT_PARAMS}" ]; then
        echo "[ERROR] Missing quant_params_file: ${QUANT_PARAMS}" >&2
        exit 1
    fi
fi

echo "============================================================"
echo "  Kirin9030 LLM Chunk Compile (${COMPILER_MODE} / ${GEAR_COMPILE_MODE})"
echo "  SOC_VERSION     : ${SOC_VERSION}"
echo "  TARGET          : ${TARGET_MODEL_TYPE}"
echo "  QUANT_MODE      : ${QUANT_MODE} (compress_conf=${USE_COMPRESS_CONF})"
echo "  LAYERS          : [${START_LAYER}, ${END_LAYER})"
echo "  DYNAMIC_DIMS    : ${DYNAMIC_DIMS}"
echo "  EXTERNAL_DATA   : ${SAVE_WEIGHTS_AS_EXTERNAL_DATA}"
echo "  USE_FP16_KV_IO  : ${USE_FP16_KV_IO}"
echo "  MODEL           : ${MODEL}"
echo "  OMC_DIR         : ${OMC_DIR}"
echo "============================================================"

find_compiled_omc() {
    local prefix="$1"
    local base
    base="$(basename "${prefix}")"
    if [ -s "${prefix}/${base}.${TARGET_MODEL_TYPE}" ]; then
        echo "${prefix}/${base}.${TARGET_MODEL_TYPE}"
    elif [ -s "${prefix}.${TARGET_MODEL_TYPE}" ]; then
        echo "${prefix}.${TARGET_MODEL_TYPE}"
    else
        echo ""
    fi
}

if [ "${GEAR_COMPILE_MODE}" = "per_gear" ]; then
    GEARS_CSV="$(python -c "import json,sys; print(','.join(str(x) for x in json.load(open(sys.argv[1]))['gears']))" "${ROUTE_CONFIG}")"
    IFS=',' read -r -a GEAR_LIST <<< "${GEARS_CSV}"

    COMPILED_OMCS=()
    REL_OMC_PATHS=()
    REL_WEIGHT_PATHS=()

    for G in "${GEAR_LIST[@]}"; do
        GEAR_DIR="${OMC_DIR}/gear_${G}"
        mkdir -p "${GEAR_DIR}"
        GEAR_PREFIX="${GEAR_DIR}/llm_chunk_${START_LAYER}_${END_LAYER}_${QUANT_MODE}_g${G}"
        STATIC_SHAPE="${INPUT_SHAPE//-1/${G}}"

        echo "------------------------------------------------------------"
        echo "  Compiling gear seq_len=${G} -> ${GEAR_PREFIX}"
        echo "------------------------------------------------------------"
        atc_args=(
            --model="${MODEL}"
            --framework=5
            --output="${GEAR_PREFIX}"
            --soc_version="${SOC_VERSION}"
            --input_shape="${STATIC_SHAPE}"
            --weight_data_type=FP16
            --save_weights_as_external_data="${SAVE_WEIGHTS_AS_EXTERNAL_DATA}"
            --target="${TARGET_MODEL_TYPE}"
        )
        if [ "${USE_FP16_KV_IO}" = "true" ]; then
            atc_args+=(--input_type="${INPUT_TYPE}")
        fi
        if [ "${USE_COMPRESS_CONF}" = "true" ]; then
            atc_args+=(--compress_conf="${QUANT_PARAMS}")
        fi
        if [ "${KEEP_CACHE}" = "true" ]; then
            atc_args+=(--keep-cache)
        fi

        echo "[CMD] atc ${atc_args[*]}"
        (cd "${GEAR_DIR}" && atc "${atc_args[@]}")

        OMC_PATH="$(find_compiled_omc "${GEAR_PREFIX}")"
        if [ -z "${OMC_PATH}" ]; then
            echo "[ERROR] Compiled .omc not found for gear ${G} under ${GEAR_DIR}" >&2
            ls -la "${GEAR_DIR}" || true
            exit 1
        fi
        COMPILED_OMCS+=("${OMC_PATH}")
        REL_OMC="$(python -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" "${OMC_PATH}" "${OMC_DIR}")"
        REL_OMC_PATHS+=("${REL_OMC}")

        WEIGHT_CAND="$(dirname "${OMC_PATH}")/SubGraph_0.weight"
        if [ -s "${WEIGHT_CAND}" ]; then
            REL_W="$(python -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" "${WEIGHT_CAND}" "${OMC_DIR}")"
        else
            REL_W=""
        fi
        REL_WEIGHT_PATHS+=("${REL_W}")
        ls -lh "$(dirname "${OMC_PATH}")"
    done

    # Update plugin_meta.json with actual compiled per-gear paths
    if [ -f "${PLUGIN_META}" ]; then
        python - "${PLUGIN_META}" "${GEAR_COMPILE_MODE}" "${REL_OMC_PATHS[*]}" "${REL_WEIGHT_PATHS[*]}" <<'PY'
import json, sys
meta_path, mode, omcs_str, weights_str = sys.argv[1:5]
meta = json.load(open(meta_path, "r", encoding="utf-8"))
meta["gear_compile_mode"] = mode
meta["gear_omc_paths"] = [x for x in omcs_str.split() if x]
meta["gear_external_weight_paths"] = weights_str.split(" ") if weights_str.strip() else []
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print(f"[META] updated {meta_path}: gear_omc_paths={meta['gear_omc_paths']}")
PY
    fi

    echo "[VERIFY] Checking Kirin9030 AscendC quantized kernel markers across all gears:"
    python "${SCRIPT_DIR}/../cann920_kirin9030_vit_route/check_omc_ops_cann920.py" "${COMPILED_OMCS[@]}"

elif [ "${GEAR_COMPILE_MODE}" = "dynamic_dims" ]; then
    OUTPUT_PREFIX="${OUTPUT_PREFIX:-${OMC_DIR}/llm_chunk_${START_LAYER}_${END_LAYER}_${QUANT_MODE}}"
    cd "${OMC_DIR}"
    atc_args=(
        --model="${MODEL}"
        --framework=5
        --output="${OUTPUT_PREFIX}"
        --soc_version="${SOC_VERSION}"
        --input_shape="${INPUT_SHAPE}"
        --dynamic_dims="${DYNAMIC_DIMS}"
        --weight_data_type=FP16
        --save_weights_as_external_data="${SAVE_WEIGHTS_AS_EXTERNAL_DATA}"
        --target="${TARGET_MODEL_TYPE}"
    )
    if [ "${USE_FP16_KV_IO}" = "true" ]; then
        atc_args+=(--input_type="${INPUT_TYPE}")
    fi
    if [ "${USE_COMPRESS_CONF}" = "true" ]; then
        atc_args+=(--compress_conf="${QUANT_PARAMS}")
    fi
    if [ "${KEEP_CACHE}" = "true" ]; then
        atc_args+=(--keep-cache)
    fi
    echo "[CMD] atc ${atc_args[*]}"
    atc "${atc_args[@]}"

    OMC_PATH="$(find_compiled_omc "${OUTPUT_PREFIX}")"
    if [ -z "${OMC_PATH}" ]; then
        echo "[ERROR] Missing expected dynamic_dims output under ${OUTPUT_PREFIX}" >&2
        exit 1
    fi
    ls -lh "$(dirname "${OMC_PATH}")"
    python "${SCRIPT_DIR}/../cann920_kirin9030_vit_route/check_omc_ops_cann920.py" "${OMC_PATH}"
else
    echo "[ERROR] Unsupported GEAR_COMPILE_MODE: ${GEAR_COMPILE_MODE}" >&2
    exit 1
fi
