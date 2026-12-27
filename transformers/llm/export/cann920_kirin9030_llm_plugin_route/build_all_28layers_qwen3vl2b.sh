#!/usr/bin/env bash
# =============================================================================
# Batch export & compile all 28 layers (7 x 4-layer chunks) of Qwen3-VL-2B
# for Kirin 9030 CANN 9.2.0 W8A8 multi-gear (.omc, embedded weights) with
# exact Qwen3-VL DeepStack injection in Chunk 0 (layers 0, 1, 2).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
USER_OUT_ROOT="${OUT_ROOT:-}"
source "${SCRIPT_DIR}/../cann920_kirin9030_vit_route/env_cann920.sh"
cann920_setup_env

MODEL_PATH="${MODEL_PATH:-/temp/models/mobi0402_2B_halfimage_rl}"
OUT_ROOT="${USER_OUT_ROOT:-/home/ma-user/workspace/fdh/mobinfer-temp/kirin9030_llm_plugin/qwen3vl_2b_full28_w8a8}"
QUANT_MODE="${QUANT_MODE:-w8a8}"
GEARS="${GEARS:-1,64}"
MAX_CTX="${MAX_CTX:-2048}"
LAYERS_PER_CHUNK="${LAYERS_PER_CHUNK:-4}"
TOTAL_LAYERS="${TOTAL_LAYERS:-28}"
NUM_PROMPTS="${NUM_PROMPTS:-4}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"

export GEAR_COMPILE_MODE="${GEAR_COMPILE_MODE:-per_gear}"
export SAVE_WEIGHTS_AS_EXTERNAL_DATA="${SAVE_WEIGHTS_AS_EXTERNAL_DATA:-false}"
export USE_FP16_KV_IO="${USE_FP16_KV_IO:-true}"

mkdir -p "${OUT_ROOT}"
MANIFEST_DIR="${OUT_ROOT}/flat_omc"
mkdir -p "${MANIFEST_DIR}"

echo "============================================================"
echo "  Qwen3-VL-2B Full 28-Layer Kirin9030 W8A8 OMC Batch Build"
echo "  MODEL_PATH       : ${MODEL_PATH}"
echo "  OUT_ROOT         : ${OUT_ROOT}"
echo "  QUANT_MODE       : ${QUANT_MODE}"
echo "  GEARS            : ${GEARS}"
echo "  MAX_CTX          : ${MAX_CTX}"
echo "  EXTERNAL_DATA    : ${SAVE_WEIGHTS_AS_EXTERNAL_DATA}"
echo "============================================================"

ALL_OMCS=()
CHUNK_DIRS=()
CHUNK_IDX=0

for ((S=0; S<TOTAL_LAYERS; S+=LAYERS_PER_CHUNK)); do
    E=$((S + LAYERS_PER_CHUNK))
    if [ "${E}" -gt "${TOTAL_LAYERS}" ]; then
        E="${TOTAL_LAYERS}"
    fi
    ROUTE_DIR="${OUT_ROOT}/chunk_${CHUNK_IDX}_layers_${S}_${E}"
    CHUNK_DIRS+=("${ROUTE_DIR}")

    G1_OMC="${ROUTE_DIR}/omc_output/gear_1/llm_chunk_${S}_${E}_${QUANT_MODE}_g1/llm_chunk_${S}_${E}_${QUANT_MODE}_g1.omc"
    G64_OMC="${ROUTE_DIR}/omc_output/gear_64/llm_chunk_${S}_${E}_${QUANT_MODE}_g64/llm_chunk_${S}_${E}_${QUANT_MODE}_g64.omc"
    if [ "${SKIP_EXISTING}" = "true" ] && [ -s "${G1_OMC}" ] && [ -s "${G64_OMC}" ] && [ -s "${ROUTE_DIR}/plugin_meta.json" ]; then
        echo "[SKIP] Chunk ${CHUNK_IDX} layers [${S}, ${E}) already compiled."
    else
        echo ""
        echo ">>> [CHUNK ${CHUNK_IDX}] Exporting layers [${S}, ${E}) ..."
        EXPORT_ARGS=(
            --model_path "${MODEL_PATH}"
            --route_dir "${ROUTE_DIR}"
            --start_layer "${S}"
            --end_layer "${E}"
            --max_ctx "${MAX_CTX}"
            --gears "${GEARS}"
            --quant_mode "${QUANT_MODE}"
            --num_prompts "${NUM_PROMPTS}"
        )
        if [ "${S}" -eq 0 ]; then
            EXPORT_ARGS+=(--with_deepstack --deepstack_layers "0,1,2")
        fi
        python "${SCRIPT_DIR}/llm_chunk_export_cann920.py" "${EXPORT_ARGS[@]}"

        echo ">>> [CHUNK ${CHUNK_IDX}] Compiling Kirin9030 multi-gear .omc ..."
        bash "${SCRIPT_DIR}/compile_llm_multigear_kirin9030.sh" "${ROUTE_DIR}"
    fi

    for G in ${GEARS//,/ }; do
        SRC_OMC="${ROUTE_DIR}/omc_output/gear_${G}/llm_chunk_${S}_${E}_${QUANT_MODE}_g${G}/llm_chunk_${S}_${E}_${QUANT_MODE}_g${G}.omc"
        if [ ! -s "${SRC_OMC}" ]; then
            SRC_OMC="${ROUTE_DIR}/omc_output/gear_${G}/llm_chunk_${S}_${E}_${QUANT_MODE}_g${G}.omc"
        fi
        if [ ! -s "${SRC_OMC}" ]; then
            echo "[ERROR] Missing compiled OMC for chunk ${CHUNK_IDX} gear ${G}" >&2
            exit 1
        fi
        DST_OMC="${MANIFEST_DIR}/llm_chunk_${S}_${E}_${QUANT_MODE}_g${G}.omc"
        cp -f "${SRC_OMC}" "${DST_OMC}"
        chmod 0644 "${DST_OMC}"
        ALL_OMCS+=("${DST_OMC}")
    done

    CHUNK_IDX=$((CHUNK_IDX + 1))
done

python - "${OUT_ROOT}" "${CHUNK_DIRS[@]}" <<'PY'
import json, os, sys
out_root = sys.argv[1]
chunk_dirs = sys.argv[2:]
chunks = []
for idx, cdir in enumerate(chunk_dirs):
    meta = json.load(open(os.path.join(cdir, "plugin_meta.json"), "r", encoding="utf-8"))
    flat_omcs = [os.path.basename(p) for p in meta.get("gear_omc_paths", [])]
    meta["chunk_index"] = idx
    meta["flat_gear_omc_paths"] = flat_omcs
    meta["route_dir"] = cdir
    chunks.append(meta)

manifest = {
    "model_type": "qwen3_vl",
    "num_chunks": len(chunks),
    "total_layers": sum(c["end_layer"] - c["start_layer"] for c in chunks),
    "chunks": chunks,
}
mpath = os.path.join(out_root, "all_chunks_manifest.json")
with open(mpath, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
print(f"[MANIFEST] Wrote {mpath} ({len(chunks)} chunks, {manifest['total_layers']} layers)")
PY

echo ""
echo "============================================================"
echo "  Verifying all ${#ALL_OMCS[@]} Kirin9030 W8A8 .omc files"
echo "============================================================"
python "${SCRIPT_DIR}/../cann920_kirin9030_vit_route/check_omc_ops_cann920.py" "${ALL_OMCS[@]}"
ls -lh "${MANIFEST_DIR}"
echo "[ALL DONE] 28-layer Qwen3-VL-2B Kirin9030 W8A8 build completed!"
