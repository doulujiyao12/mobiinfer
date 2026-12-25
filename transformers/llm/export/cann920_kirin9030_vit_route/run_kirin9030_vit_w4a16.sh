#!/usr/bin/env bash
# =============================================================================
# 新版 CANN 9.2.0 + CANN-Kit-tools 7.0.1.1 + Kirin9030
# 端到端链路: ViT 6-chunk W4A16 (NPU 离线 OMC) + 主干 Text LLM (CPU MNN)
# 默认使用 /home/ma-user/workspace/fdh/calib_inputs_16 (16 样本)
# =============================================================================
source "$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/env_cann920.sh"
set -uo pipefail

cann920_setup_env

CHUNKS="${CHUNKS:-0 1 2 3 4 5}"
NUM_SAMPLES="${NUM_SAMPLES:-16}"
TARGET_MODEL_TYPE="${TARGET_MODEL_TYPE:-omc}"
COMPILER_MODE="${COMPILER_MODE:-atc}"
FORCE_REBUILD="${FORCE_REBUILD:-false}"
ASSEMBLE_DEPLOY="${ASSEMBLE_DEPLOY:-true}"
KEEP_CACHE="${KEEP_CACHE:-false}"

WORK_ROOT="${OUT_ROOT}/kirin9030_vit_w4a16_${COMPILER_MODE}_${TARGET_MODEL_TYPE}"
COLLECT_DIR="${WORK_ROOT}/collected_om"
DEPLOY_DIR="${OUT_ROOT}/deploy_kirin9030_vit_w4a16_cpu_llm"

mkdir -p "${WORK_ROOT}" "${COLLECT_DIR}"

echo "============================================================"
echo "  CANN 9.2.0 Kirin9030 ViT W4A16 (NPU) + Text LLM (CPU)"
echo "  CANN_HOME         : ${CANN_HOME}"
echo "  DOPT_PY3_ROOT     : ${DOPT_PY3_ROOT}"
echo "  HF_MODEL          : ${HF_MODEL}"
echo "  CALIB_NPZ_DIR     : ${CALIB_NPZ_DIR}"
echo "  WORK_ROOT         : ${WORK_ROOT}"
echo "  CHUNKS            : ${CHUNKS}"
echo "  NUM_SAMPLES       : ${NUM_SAMPLES}"
echo "  COMPILER / TARGET : ${COMPILER_MODE} / ${TARGET_MODEL_TYPE}"
echo "============================================================"

if ! ls "${CALIB_NPZ_DIR}"/chunk_00_sample_*.npz >/dev/null 2>&1; then
    echo "[step 1] 未找到现成 npz，从 modelv4/calib 自动转换 -> ${CALIB_NPZ_DIR}"
    python "${CANN920_SCRIPT_DIR}/prepare_calib_npz_from_modelv4.py" \
        --src_calib_dir "${BASE_MNN_MODEL_DIR}/calib" \
        --dst_npz_dir "${CALIB_NPZ_DIR}" \
        --chunks "${NPU_CHUNKS}"
fi

FAILED=()
for i in ${CHUNKS}; do
    ROUTE_DIR="${WORK_ROOT}/chunk_${i}"
    ONNX_FILE="${ROUTE_DIR}/onnx/visual_blocks_npu_${i}.onnx"
    QUANT_PARAMS="${ROUTE_DIR}/quant_output/quant_params_file"
    OUT_FILE="${ROUTE_DIR}/omc_output/visual_plugin_matmul_quantized.${TARGET_MODEL_TYPE}"
    COMPILE_LOG="${ROUTE_DIR}/omc_output/compile_${COMPILER_MODE}_${SOC_VERSION}_${TARGET_MODEL_TYPE}.log"

    echo ""
    echo "------------------------------------------------------------"
    echo "  [chunk ${i}] route: ${ROUTE_DIR}"
    echo "------------------------------------------------------------"

    if [ "${FORCE_REBUILD}" = "true" ] || [ ! -s "${ONNX_FILE}" ] || [ ! -s "${QUANT_PARAMS}" ]; then
        echo "[chunk ${i}] DOPT W4A16 prepare + calibrate + export-onnx (num_samples=${NUM_SAMPLES}) ..."
        if ! python "${CANN920_SCRIPT_DIR}/visual_quant_export_cann920.py" \
            --route_dir "${ROUTE_DIR}" \
            --model_path "${HF_MODEL}" \
            --chunk_index "${i}" \
            --npu_chunks "${NPU_CHUNKS}" \
            --quant_strategy ${QUANT_STRATEGY:-Quant_INT16-4_Group} \
            --weight_bit 4 \
            --weight_algo min_max \
            --act_bit 16 \
            --input_algo min_max \
            --group_size 128 \
            --num_samples "${NUM_SAMPLES}" \
            --use_qwen3_style_rotary \
            --input_dir "${CALIB_NPZ_DIR}" \
            --force_regen \
            all; then
            echo "[chunk ${i}] ERROR: 量化/导出 ONNX 失败"
            FAILED+=("chunk_${i}:quant_export")
            continue
        fi
    else
        echo "[chunk ${i}] 复用已有 ONNX 与 quant_params_file"
    fi

    if [ "${FORCE_REBUILD}" = "true" ] || [ ! -s "${OUT_FILE}" ]; then
        echo "[chunk ${i}] 编译 (${COMPILER_MODE}, ${SOC_VERSION}, target=${TARGET_MODEL_TYPE}, W4A16) ..."
        mkdir -p "${ROUTE_DIR}/omc_output"
        if ! SOC_VERSION="${SOC_VERSION}" \
             TARGET_MODEL_TYPE="${TARGET_MODEL_TYPE}" \
             USE_COMPRESS_CONF=true \
             COMPILER_MODE="${COMPILER_MODE}" \
             KEEP_CACHE="${KEEP_CACHE}" \
             bash "${CANN920_SCRIPT_DIR}/compile_atc_kirin9030.sh" "${ROUTE_DIR}" fp16 \
                 > "${COMPILE_LOG}" 2>&1; then
            echo "[chunk ${i}] ERROR: 编译失败，日志最后 40 行 (${COMPILE_LOG}):"
            tail -n 40 "${COMPILE_LOG}" || true
            FAILED+=("chunk_${i}:compile")
            continue
        fi
    else
        echo "[chunk ${i}] 复用已有产物: ${OUT_FILE}"
    fi

    cp -f "${OUT_FILE}" "${COLLECT_DIR}/visual_blocks_npu_${i}.om"
    echo "[chunk ${i}] OK -> ${COLLECT_DIR}/visual_blocks_npu_${i}.om ($(ls -lh "${OUT_FILE}" | awk '{print $5}'))"
done

echo ""
echo "============================================================"
echo "  算子与内核校验"
echo "============================================================"
python "${CANN920_SCRIPT_DIR}/check_omc_ops_cann920.py" "${COLLECT_DIR}" || true

if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo "[FAIL] 以下步骤失败: ${FAILED[*]}"
    exit 1
fi

if [ "${ASSEMBLE_DEPLOY}" = "true" ]; then
    ALL_SIX=1
    for i in 0 1 2 3 4 5; do
        [ -s "${COLLECT_DIR}/visual_blocks_npu_${i}.om" ] || ALL_SIX=0
    done
    if [ "${ALL_SIX}" -eq 1 ]; then
        echo ""
        echo "[step 3] 组装完整部署目录 (主干 Text LLM=CPU, ViT 6-chunk=Kirin9030 NPU W4A16):"
        echo "         ${DEPLOY_DIR}"
        mkdir -p "${DEPLOY_DIR}"
        for f in config.json llm_config.json llm.mnn llm.mnn.weight embeddings_bf16.bin \
                 tokenizer.mtok visual_pre.mnn visual_pre.mnn.weight \
                 visual_post.mnn visual_post.mnn.weight \
                 visual_blocks_npu_0.mnn visual_blocks_npu_0.mnn.weight \
                 visual_blocks_npu_1.mnn visual_blocks_npu_1.mnn.weight \
                 visual_blocks_npu_2.mnn visual_blocks_npu_2.mnn.weight \
                 visual_blocks_npu_3.mnn visual_blocks_npu_3.mnn.weight \
                 visual_blocks_npu_4.mnn visual_blocks_npu_4.mnn.weight \
                 visual_blocks_npu_5.mnn visual_blocks_npu_5.mnn.weight; do
            if [ -e "${BASE_MNN_MODEL_DIR}/${f}" ]; then
                cp -af "${BASE_MNN_MODEL_DIR}/${f}" "${DEPLOY_DIR}/${f}"
            fi
        done
        for i in 0 1 2 3 4 5; do
            cp -f "${COLLECT_DIR}/visual_blocks_npu_${i}.om" "${DEPLOY_DIR}/visual_blocks_npu_${i}.om"
            chmod 644 "${DEPLOY_DIR}/visual_blocks_npu_${i}.om"
        done
        echo "[DEPLOY READY] ${DEPLOY_DIR}"
        ls -lh "${DEPLOY_DIR}"/visual_blocks_npu_*.om
    fi
fi

echo ""
echo "[DONE] W4A16 流程全部完成。"
