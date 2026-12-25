#!/usr/bin/env bash
# =============================================================================
# CANN 9.2.0 + CANN-Kit-tools 7.0.1.1 + Kirin9030 统一环境配置（独立新脚本）
# 不修改旧 DDK 6.x 目录及旧 plugin_quant_visual_matmul_route_v1 脚本。
# 所有临时/输出产物统一放在 /home/ma-user/workspace/fdh/mobinfer-temp（不写 /temp）。
# =============================================================================

_CANN920_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export CANN920_SCRIPT_DIR="${_CANN920_SCRIPT_DIR}"
export EXPORT_ROOT="$(cd "${_CANN920_SCRIPT_DIR}/.." && pwd)"

# 新版 CANN 安装路径
export CANN_INSTALL_ROOT="${CANN_INSTALL_ROOT:-/home/ma-user/workspace/fdh/cann-toolkit-install}"
export CANN_HOME="${CANN_HOME:-${CANN_INSTALL_ROOT}/cann-9.2.0}"
export CANN_SET_ENV="${CANN_SET_ENV:-${CANN_HOME}/set_env.sh}"
export DOPT_PY3_ROOT="${DOPT_PY3_ROOT:-${CANN_INSTALL_ROOT}/harmony_tools/tools_dopt/dopt_pytorch_py3}"

# 模型、校准集与输出路径（严禁写 /temp）
export HF_MODEL="${HF_MODEL:-/temp/models/mobi0402_2B_halfimage_rl}"
export BASE_MNN_MODEL_DIR="${BASE_MNN_MODEL_DIR:-${EXPORT_ROOT}/modelv4}"
export OUT_ROOT="${OUT_ROOT:-/home/ma-user/workspace/fdh/mobinfer-temp}"
export CALIB_NPZ_DIR="${CALIB_NPZ_DIR:-/home/ma-user/workspace/fdh/calib_inputs_16}"
export TMPDIR="${TMPDIR:-${OUT_ROOT}/tmp}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"

# Conda 环境
export CONDA_SH="${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}"
export CONDA_ENV="${CONDA_ENV:-CANN}"

# 默认目标平台与模型参数
export SOC_VERSION="${SOC_VERSION:-Kirin9030}"
export NPU_CHUNKS="${NPU_CHUNKS:-6}"
export SEQ_LEN="${SEQ_LEN:-608}"
export HIDDEN="${HIDDEN:-1024}"
export ROTARY="${ROTARY:-64}"

mkdir -p "${OUT_ROOT}" "${TMPDIR}" 2>/dev/null || true

cann920_setup_env() {
    local _old_opts
    _old_opts="$(set +o)"
    set +e +u
    set +o pipefail 2>/dev/null || true

    if [ -f "${CONDA_SH}" ]; then
        # shellcheck disable=SC1090
        source "${CONDA_SH}"
        conda activate "${CONDA_ENV}"
    fi
    if [ ! -f "${CANN_SET_ENV}" ]; then
        echo "[ERROR] 找不到新版 CANN 环境脚本: ${CANN_SET_ENV}" >&2
        eval "${_old_opts}"
        return 1
    fi
    # shellcheck disable=SC1090
    source "${CANN_SET_ENV}"

    eval "${_old_opts}"

    export PYTHONPATH="${DOPT_PY3_ROOT}:${EXPORT_ROOT}:${CANN920_SCRIPT_DIR}:${PYTHONPATH:-}"
    mkdir -p "${TMPDIR}"
    export TMPDIR="${TMPDIR}"
}
