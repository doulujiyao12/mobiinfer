#!/usr/bin/env bash
# =============================================================================
# Assemble a flat, ready-to-push HarmonyOS NEXT Kirin 9030 full 28-layer
# Qwen3-VL-2B multimodal deployment bundle (`model_cann_full/`):
#   - ViT W8A8 NPU chunks (`visual_pre`, `visual_blocks_npu_0..5.{mnn,weight,om}`, `visual_post`)
#   - Tokenizer + BF16 disk embeddings (`tokenizer.mtok`, `embeddings_bf16.bin`, `llm_config.json`)
#   - Packed 28-layer CANN-Plugin `llm.mnn` (CPU mRoPE + 7 x OpType_Plugin("CANN") + CPU INT4 lm_head)
#   - Compact 168 MB INT4 `llm.mnn.weight`
#   - All 14 embedded-weight Kirin 9030 W8A8 `.omc` files (`llm_chunk_{0_4..24_28}_w8a8_g{1,64}.omc`)
#   - Properly configured `config.json` (`chunk_limits: [1, 64]`, `npu_model_dir: ""`)
# =============================================================================
set -euo pipefail

FULL28_ROOT="${FULL28_ROOT:-/home/ma-user/workspace/fdh/mobinfer-temp/kirin9030_llm_plugin/qwen3vl_2b_full28_w8a8}"
SHELL_DIR="${SHELL_DIR:-/home/ma-user/workspace/fdh/mobinfer-temp/kirin9030_llm_plugin/qwen3vl_2b_shell}"
VIT_SRC_DIR="${VIT_SRC_DIR:-/home/ma-user/workspace/fdh/mobinfer-temp/deploy_kirin9030_vit_w8a8_cpu_llm}"
PACKER_BIN="${PACKER_BIN:-/home/ma-user/workspace/fdh/mobinfer-temp/build_x86_cann_full/pack_cann_llm_mnn}"
GET_INFO_BIN="${GET_INFO_BIN:-/home/ma-user/workspace/fdh/mobiinfer/build_x86/GetMNNInfo}"
OUT_BUNDLE="${OUT_BUNDLE:-/home/ma-user/workspace/fdh/mobinfer-temp/kirin9030_llm_plugin/model_cann_full}"

MANIFEST="${FULL28_ROOT}/all_chunks_manifest.json"
FLAT_OMC_DIR="${FULL28_ROOT}/flat_omc"

if [ ! -s "${MANIFEST}" ]; then
    echo "[ERROR] Missing ${MANIFEST}; run build_all_28layers_qwen3vl2b.sh first." >&2
    exit 1
fi
if [ ! -s "${SHELL_DIR}/pre_mrope.mnn" ] || [ ! -s "${SHELL_DIR}/post_lm_head.mnn" ] || [ ! -s "${SHELL_DIR}/post_lm_head.mnn.weight" ]; then
    echo "[ERROR] Missing shell MNN files under ${SHELL_DIR}." >&2
    exit 1
fi

rm -rf "${OUT_BUNDLE}"
mkdir -p "${OUT_BUNDLE}"

echo ">>> 1. Packing full 28-layer llm.mnn from ${MANIFEST} ..."
"${PACKER_BIN}" \
  "${SHELL_DIR}/pre_mrope.mnn" \
  "${SHELL_DIR}/post_lm_head.mnn" \
  "${MANIFEST}" \
  "${OUT_BUNDLE}/llm.mnn"

cp -f "${SHELL_DIR}/post_lm_head.mnn.weight" "${OUT_BUNDLE}/llm.mnn.weight"

echo ">>> 2. Copying all 14 Kirin 9030 W8A8 .omc files ..."
cp -f "${FLAT_OMC_DIR}"/llm_chunk_*_w8a8_g*.omc "${OUT_BUNDLE}/"
cp -f "${MANIFEST}" "${OUT_BUNDLE}/all_chunks_manifest.json"

echo ">>> 3. Copying Qwen3-VL-2B ViT (W8A8 NPU .om + .mnn), tokenizer, embeddings, llm_config.json ..."
for f in embeddings_bf16.bin llm_config.json tokenizer.mtok \
         visual_pre.mnn visual_pre.mnn.weight \
         visual_post.mnn visual_post.mnn.weight \
         visual_blocks_npu_0.mnn visual_blocks_npu_0.mnn.weight visual_blocks_npu_0.om \
         visual_blocks_npu_1.mnn visual_blocks_npu_1.mnn.weight visual_blocks_npu_1.om \
         visual_blocks_npu_2.mnn visual_blocks_npu_2.mnn.weight visual_blocks_npu_2.om \
         visual_blocks_npu_3.mnn visual_blocks_npu_3.mnn.weight visual_blocks_npu_3.om \
         visual_blocks_npu_4.mnn visual_blocks_npu_4.mnn.weight visual_blocks_npu_4.om \
         visual_blocks_npu_5.mnn visual_blocks_npu_5.mnn.weight visual_blocks_npu_5.om; do
    cp -f "${VIT_SRC_DIR}/${f}" "${OUT_BUNDLE}/${f}"
done

echo ">>> 4. Writing Kirin 9030 full multimodal config.json ..."
cat <<'CFG' > "${OUT_BUNDLE}/config.json"
{
    "llm_model": "llm.mnn",
    "llm_weight": "llm.mnn.weight",
    "backend_type": "cpu",
    "thread_num": 8,
    "precision": "low",
    "memory": "low",
    "chunk_limits": [1, 64],
    "npu_model_dir": "",
    "sampler_type": "mixed",
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "min_p": 0.05,
    "tfs_z": 1.0,
    "typical": 0.95,
    "repetition_penalty": 1.05,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "penalty_window": 0,
    "n_gram": 8,
    "ngram_factor": 1.0,
    "tokenizer_file": "tokenizer.mtok",
    "mllm": {
        "backend_type": "cpu",
        "thread_num": 8,
        "precision": "normal",
        "memory": "low"
    },
    "visual_split": true,
    "visual_pre_model": "visual_pre.mnn",
    "visual_blocks_model": "visual_blocks.mnn",
    "visual_post_model": "visual_post.mnn",
    "visual_blocks_backend_type": "hiai",
    "visual_blocks_chunks": [
        "visual_blocks_npu_0.mnn",
        "visual_blocks_npu_1.mnn",
        "visual_blocks_npu_2.mnn",
        "visual_blocks_npu_3.mnn",
        "visual_blocks_npu_4.mnn",
        "visual_blocks_npu_5.mnn"
    ],
    "visual_blocks_chunk_backends": [
        "npu",
        "npu",
        "npu",
        "npu",
        "npu",
        "npu"
    ],
    "visual_blocks_om_deepstack_dup": [2]
}
CFG

chmod 0644 "${OUT_BUNDLE}"/*

if [ -x "${GET_INFO_BIN}" ]; then
    echo ">>> 5. Verifying packed llm.mnn with GetMNNInfo ..."
    "${GET_INFO_BIN}" "${OUT_BUNDLE}/llm.mnn"
fi

echo ">>> 6. Bundle summary (${OUT_BUNDLE}):"
ls -lh "${OUT_BUNDLE}"
du -sh "${OUT_BUNDLE}"
echo "[DONE] Full 28-layer Qwen3-VL-2B Kirin 9030 CANN multimodal bundle ready!"
