//
//  CannOmcPlugin.cpp
//  MNN
//
//  MNN OpType_Plugin ("CANN") for dynamic-shape LLM / VLM inference on
//  Huawei Kirin 9030 (CANN 9.2.0 `.omc`).
//
//  Mirrors MNN's QNN OpType_Plugin design (PluginShapeRaw + PluginExecuteRaw):
//    - Shape inference matches active input dimensions against `allInputShape`
//      to select `gearIndex` and populates `o_<gearIndex>_<outIdx>` shapes.
//    - Supports BOTH a single multi-gear `--dynamic_dims` `.omc` (`omc_path`)
//      AND per-gear `.omc` models (`gear_omc_paths`, e.g. separate W8A8 decode
//      and prefill `.omc` files) while sharing the EXACT SAME zero-copy ION
//      persistent KV Cache and `past_kv_mask` across all gears.
//    - Compute kernel manages persistent fixed-length KV Cache states (FP16 or
//      FP32) + `past_kv_mask` via ICannPluginExecutor, dispatches the selected
//      gear, and performs State-Delta in-place KV writeback for ONLY
//      `meta->add` valid tokens (discarding prefill padding) plus
//      `meta->remove` speculative rollback.
//

#ifdef MNN_WITH_PLUGIN

#ifndef FLATBUFFERS_LOCALE_INDEPENDENT
#define FLATBUFFERS_LOCALE_INDEPENDENT 0
#endif

#include "MNN/plugin/CannPluginExecutor.hpp"
#include "MNN/plugin/PluginContext.hpp"
#include "MNN/plugin/PluginKernel.hpp"
#include "MNN/plugin/PluginShapeInference.hpp"

#include "MNN_generated.h"
#include "core/Backend.hpp"
#include "core/KVMeta.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include "flatbuffers/flexbuffers.h"
#include "shape/SizeComputer.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace MNN {
namespace plugin {

namespace {

std::mutex& executorFactoryMutex() {
    static std::mutex mtx;
    return mtx;
}

CannPluginExecutorFactory& executorFactorySlot() {
    static CannPluginExecutorFactory factory;
    return factory;
}

// Portable IEEE-754 float32 -> float16 conversion (no __fp16 compiler dependency,
// works identically on x86_64 and arm64-v8a with -fno-exceptions -fno-rtti).
inline uint16_t float32ToFp16(float value) {
    uint32_t bits = 0;
    ::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp   = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        if (mant & 0x00001000u) {
            mant += 0x00002000u;
        }
        return static_cast<uint16_t>(sign | (mant >> 13));
    } else if (exp == 0xFF - 127 + 15) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        mant >>= 13;
        return static_cast<uint16_t>(sign | 0x7C00u | mant | (mant == 0));
    }
    if (mant & 0x00001000u) {
        mant += 0x00002000u;
        if (mant & 0x00800000u) {
            mant = 0;
            exp += 1;
        }
    }
    if (exp > 30) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline CannDataType mapMnnDataType(DataType dt) {
    switch (dt) {
        case DataType_DT_FLOAT:
            return CannDataType::FP32;
        case DataType_DT_HALF:
            return CannDataType::FP16;
        case DataType_DT_INT8:
            return CannDataType::INT8;
        case DataType_DT_UINT8:
            return CannDataType::UINT8;
        case DataType_DT_INT32:
            return CannDataType::INT32;
        case DataType_DT_INT64:
            return CannDataType::INT64;
        default:
            return CannDataType::FP32;
    }
}

inline CannDataType mapHalideType(halide_type_t ht) {
    if (ht.code == halide_type_float) {
        return ht.bits == 16 ? CannDataType::FP16 : CannDataType::FP32;
    }
    if (ht.code == halide_type_int) {
        if (ht.bits == 8) {
            return CannDataType::INT8;
        }
        if (ht.bits == 64) {
            return CannDataType::INT64;
        }
        return CannDataType::INT32;
    }
    if (ht.code == halide_type_uint && ht.bits == 8) {
        return CannDataType::UINT8;
    }
    return CannDataType::FP32;
}

inline size_t cannDataTypeBytes(CannDataType dt) {
    switch (dt) {
        case CannDataType::FP32:
        case CannDataType::INT32:
            return 4;
        case CannDataType::FP16:
            return 2;
        case CannDataType::INT8:
        case CannDataType::UINT8:
            return 1;
        case CannDataType::INT64:
            return 8;
        default:
            return 4;
    }
}

inline size_t tensorByteSize(const std::vector<int32_t>& dims, CannDataType dt) {
    size_t elems = 1;
    for (int32_t d : dims) {
        elems *= static_cast<size_t>(d > 0 ? d : 1);
    }
    return elems * cannDataTypeBytes(dt);
}

inline void writeMaskRange(void* maskBase, CannDataType dtype, int startIdx, int count, float val) {
    if (dtype == CannDataType::FP16) {
        uint16_t* p       = static_cast<uint16_t*>(maskBase);
        const uint16_t v16 = float32ToFp16(val);
        for (int i = 0; i < count; ++i) {
            p[startIdx + i] = v16;
        }
    } else {
        float* p = static_cast<float*>(maskBase);
        for (int i = 0; i < count; ++i) {
            p[startIdx + i] = val;
        }
    }
}

bool computeGearIndex(PluginContext* ctx, int& index) {
    const std::vector<Tensor*>& inputs = ctx->inputs();
    const Attribute* attrAllShape      = ctx->getAttr("allInputShape");
    if (nullptr == attrAllShape || nullptr == attrAllShape->list() || nullptr == attrAllShape->list()->i()) {
        MNN_ERROR("MNN_CANN: Plugin Op missing 'allInputShape' attribute.\n");
        return false;
    }
    int dimSum = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        dimSum += inputs[i]->dimensions();
    }
    if (dimSum == 0) {
        index = 0;
        return true;
    }
    const int totalInts = static_cast<int>(attrAllShape->list()->i()->size());
    if (totalInts < dimSum || (totalInts % dimSum) != 0) {
        MNN_ERROR("MNN_CANN: 'allInputShape' size (%d) not divisible by input rank sum (%d).\n", totalInts, dimSum);
        return false;
    }
    const int gearCount = totalInts / dimSum;
    for (int gi = 0; gi < gearCount; ++gi) {
        const int* cursor = attrAllShape->list()->i()->data() + gi * dimSum;
        bool match        = true;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const int rank = inputs[i]->dimensions();
            for (int d = 0; d < rank; ++d) {
                if (inputs[i]->length(d) != cursor[d]) {
                    match = false;
                    break;
                }
            }
            cursor += rank;
            if (!match) {
                break;
            }
        }
        if (match) {
            index = gi;
            return true;
        }
    }
    MNN_ERROR("MNN_CANN: No compiled gear matches current input shapes (gearCount=%d).\n", gearCount);
    return false;
}

std::string joinPath(const std::string& dir, const std::string& name) {
    if (name.empty()) {
        return "";
    }
    if (name[0] == '/' || dir.empty() || dir == ".") {
        return name;
    }
    if (dir.back() == '/') {
        return dir + name;
    }
    return dir + "/" + name;
}

class CannPluginShape : public InferShapeKernel {
public:
    bool compute(InferShapeContext* ctx) override {
        int gearIndex = 0;
        if (!computeGearIndex(ctx, gearIndex)) {
            return false;
        }
        const std::string prefix = "o_" + std::to_string(gearIndex) + "_";
        for (size_t i = 0; i < ctx->outputs().size(); ++i) {
            Tensor* dst           = ctx->output(static_cast<int>(i));
            const std::string key = prefix + std::to_string(i);
            const Attribute* attr = ctx->getAttr(key.c_str());
            if (nullptr == attr || nullptr == attr->tensor()) {
                MNN_ERROR("MNN_CANN: Missing output shape attr '%s'.\n", key.c_str());
                return false;
            }
            const Blob* blob = attr->tensor();
            dst->setType(blob->dataType());
            if (nullptr != blob->dims()) {
                dst->buffer().dimensions = static_cast<int>(blob->dims()->size());
                for (size_t d = 0; d < blob->dims()->size(); ++d) {
                    dst->setLength(static_cast<int>(d), blob->dims()->data()[d]);
                }
            } else {
                dst->buffer().dimensions = 0;
            }
            TensorUtils::getDescribe(dst)->dimensionFormat = blob->dataFormat();
        }
        return true;
    }
};

class CannPluginExecute : public CPUComputeKernel {
public:
    ~CannPluginExecute() override {
        if (mExecutor) {
            mExecutor->unload();
            mExecutor.reset();
        }
    }

    bool init(CPUKernelContext* ctx) override {
        auto factory = getCannPluginExecutorFactory();
        if (!factory) {
            MNN_ERROR("MNN_CANN: No ICannPluginExecutor factory registered. "
                      "Call MNN::plugin::setCannPluginExecutorFactory() before loading model.\n");
            return false;
        }
        mExecutor = factory();
        if (!mExecutor) {
            MNN_ERROR("MNN_CANN: Executor factory returned nullptr.\n");
            return false;
        }

        // 1. Parse gear sequence lengths: e.g. [1, 64]
        const Attribute* seqAttr = ctx->getAttr("seq_len");
        if (nullptr != seqAttr && nullptr != seqAttr->list() && nullptr != seqAttr->list()->i()) {
            const auto* seqList = seqAttr->list()->i();
            mSeqLens.assign(seqList->begin(), seqList->end());
        } else {
            mSeqLens = {1};
        }
        const int numGears = static_cast<int>(mSeqLens.size());

        // 2. Parse external input/output names
        const Attribute* inNamesAttr  = ctx->getAttr("inputs");
        const Attribute* outNamesAttr = ctx->getAttr("outputs");
        if (nullptr == inNamesAttr || nullptr == inNamesAttr->list() || nullptr == inNamesAttr->list()->s() ||
            nullptr == outNamesAttr || nullptr == outNamesAttr->list() || nullptr == outNamesAttr->list()->s()) {
            MNN_ERROR("MNN_CANN: Missing 'inputs' or 'outputs' string list attrs.\n");
            return false;
        }
        for (size_t i = 0; i < inNamesAttr->list()->s()->size(); ++i) {
            mExtInputNames.push_back(inNamesAttr->list()->s()->GetAsString(i)->str());
        }
        for (size_t i = 0; i < outNamesAttr->list()->s()->size(); ++i) {
            mExtOutputNames.push_back(outNamesAttr->list()->s()->GetAsString(i)->str());
        }
        const auto& mnnInputs  = ctx->inputs();
        const auto& mnnOutputs = ctx->outputs();
        if (mExtInputNames.size() != mnnInputs.size() || mExtOutputNames.size() != mnnOutputs.size()) {
            MNN_ERROR("MNN_CANN: Name attr count mismatch (inputs %zu vs %zu, outputs %zu vs %zu).\n",
                      mExtInputNames.size(), mnnInputs.size(), mExtOutputNames.size(), mnnOutputs.size());
            return false;
        }

        // 3. Parse optional KV state FlexBuffer (compatible with QNNBackend.cpp schema)
        int stateNumber = 0;
        int stateAxis   = 2;
        std::vector<std::vector<int32_t>> stateShapes;
        const Attribute* stateAttr = ctx->getAttr("state");
        if (nullptr != stateAttr && nullptr != stateAttr->tensor() && nullptr != stateAttr->tensor()->uint8s()) {
            auto root = flexbuffers::GetRoot(stateAttr->tensor()->uint8s()->data(),
                                             stateAttr->tensor()->uint8s()->size());
            auto map  = root.AsMap();
            auto keys = map.Keys();
            for (size_t i = 0; i < keys.size(); ++i) {
                const std::string k = keys[i].AsKey();
                if (k == "number") {
                    stateNumber = map.Values()[i].AsInt32();
                } else if (k == "max_length") {
                    mStateMaxSize = map.Values()[i].AsInt32();
                } else if (k == "axis") {
                    stateAxis = map.Values()[i].AsInt32();
                } else if (k == "dtype") {
                    const std::string dtStr = map.Values()[i].AsString().str();
                    mStateDtype             = (dtStr == "fp32" || dtStr == "FP32") ? CannDataType::FP32
                                                                                   : CannDataType::FP16;
                } else if (k == "shape") {
                    auto vec = map.Values()[i].AsVector();
                    for (size_t u = 0; u < vec.size(); ++u) {
                        auto sv = vec[u].AsVector();
                        std::vector<int32_t> dims;
                        dims.reserve(sv.size());
                        for (size_t v = 0; v < sv.size(); ++v) {
                            dims.push_back(sv[v].AsInt32());
                        }
                        stateShapes.push_back(std::move(dims));
                    }
                }
            }
        }
        const Attribute* kvDtypeAttr = ctx->getAttr("kv_dtype");
        if (nullptr != kvDtypeAttr && nullptr != kvDtypeAttr->s()) {
            const std::string dtStr = kvDtypeAttr->s()->str();
            mStateDtype = (dtStr == "fp32" || dtStr == "FP32") ? CannDataType::FP32 : CannDataType::FP16;
        }
        mStateAxis = stateAxis;

        // 4. Parse allInputShape to construct per-gear full NPU input/output specs
        const Attribute* allShapeAttr = ctx->getAttr("allInputShape");
        if (nullptr == allShapeAttr || nullptr == allShapeAttr->list() || nullptr == allShapeAttr->list()->i()) {
            MNN_ERROR("MNN_CANN: Missing 'allInputShape' attr.\n");
            return false;
        }
        int dimSum = 0;
        for (size_t i = 0; i < mnnInputs.size(); ++i) {
            dimSum += mnnInputs[i]->dimensions();
        }
        const int* allShapeData = allShapeAttr->list()->i()->data();
        const int totalInts     = static_cast<int>(allShapeAttr->list()->i()->size());
        if (dimSum <= 0 || totalInts != dimSum * numGears) {
            MNN_ERROR("MNN_CANN: 'allInputShape' size (%d) != dimSum (%d) * numGears (%d).\n",
                      totalInts, dimSum, numGears);
            return false;
        }

        // 5. Resolve shared `.omc` path or per-gear `.omc` paths
        std::string omcFile;
        const Attribute* omcAttr = ctx->getAttr("omc_path");
        if (nullptr != omcAttr && nullptr != omcAttr->s()) {
            omcFile = joinPath(ctx->dir_path(), omcAttr->s()->str());
        } else {
            const Attribute* pathAttr = ctx->getAttr("path");
            if (nullptr != pathAttr && nullptr != pathAttr->s()) {
                omcFile = joinPath(ctx->dir_path(), pathAttr->s()->str());
            }
        }
        std::string extWeightFile;
        const Attribute* extWAttr = ctx->getAttr("external_weight_path");
        if (nullptr != extWAttr && nullptr != extWAttr->s()) {
            extWeightFile = joinPath(ctx->dir_path(), extWAttr->s()->str());
        }

        std::vector<std::string> gearOmcPaths;
        const Attribute* gearOmcAttr = ctx->getAttr("gear_omc_paths");
        if (nullptr != gearOmcAttr && nullptr != gearOmcAttr->list() && nullptr != gearOmcAttr->list()->s()) {
            for (size_t i = 0; i < gearOmcAttr->list()->s()->size(); ++i) {
                gearOmcPaths.push_back(joinPath(ctx->dir_path(), gearOmcAttr->list()->s()->GetAsString(i)->str()));
            }
        }
        std::vector<std::string> gearExtWeightPaths;
        const Attribute* gearExtAttr = ctx->getAttr("gear_external_weight_paths");
        if (nullptr != gearExtAttr && nullptr != gearExtAttr->list() && nullptr != gearExtAttr->list()->s()) {
            for (size_t i = 0; i < gearExtAttr->list()->s()->size(); ++i) {
                gearExtWeightPaths.push_back(
                    joinPath(ctx->dir_path(), gearExtAttr->list()->s()->GetAsString(i)->str()));
            }
        }

        CannModelLoadConfig loadCfg;
        loadCfg.omcPath            = omcFile;
        loadCfg.externalWeightPath = extWeightFile;
        loadCfg.gears.resize(numGears);

        // Allocate persistent KV state & past_kv_mask buffers (shared across ALL gears)
        const bool hasState      = (stateNumber > 0 && !stateShapes.empty() && mStateMaxSize > 0);
        const size_t kvElemBytes = cannDataTypeBytes(mStateDtype);
        if (hasState) {
            mMaskBuffer = mExecutor->allocBuffer(static_cast<size_t>(mStateMaxSize) * kvElemBytes);
            if (!mMaskBuffer || !mMaskBuffer->ptr) {
                MNN_ERROR("MNN_CANN: Failed to allocate past_kv_mask buffer.\n");
                return false;
            }
            writeMaskRange(mMaskBuffer->ptr, mStateDtype, 0, mStateMaxSize, mMinMaskValue);

            mStates.resize(stateShapes.size());
            for (size_t i = 0; i < stateShapes.size(); ++i) {
                const auto& dims = stateShapes[i];
                auto& st         = mStates[i];
                st.dims          = dims;
                st.outside       = 1;
                for (int d = 0; d < mStateAxis; ++d) {
                    st.outside *= dims[d];
                }
                st.inside = 1;
                for (size_t d = static_cast<size_t>(mStateAxis + 1); d < dims.size(); ++d) {
                    st.inside *= dims[d];
                }
                const size_t fullBytes = static_cast<size_t>(st.outside) * static_cast<size_t>(mStateMaxSize) *
                                         static_cast<size_t>(st.inside) * kvElemBytes;
                st.data = mExecutor->allocBuffer(fullBytes);
                if (!st.data || !st.data->ptr) {
                    MNN_ERROR("MNN_CANN: Failed to allocate persistent KV state[%zu].\n", i);
                    return false;
                }
                ::memset(st.data->ptr, 0, fullBytes);
                st.update.resize(numGears);
                for (int g = 0; g < numGears; ++g) {
                    const size_t deltaBytes = static_cast<size_t>(st.outside) * static_cast<size_t>(mSeqLens[g]) *
                                              static_cast<size_t>(st.inside) * kvElemBytes;
                    st.update[g] = mExecutor->allocBuffer(deltaBytes);
                    if (!st.update[g] || !st.update[g]->ptr) {
                        MNN_ERROR("MNN_CANN: Failed to allocate KV update buffer[%zu][%d].\n", i, g);
                        return false;
                    }
                }
            }
            loadCfg.maskInputIndex = static_cast<int32_t>(mExtInputNames.size());
            for (size_t i = 0; i < mStates.size(); ++i) {
                loadCfg.stateInputIndices.push_back(static_cast<int32_t>(mExtInputNames.size() + 1 + i));
                loadCfg.stateOutputIndices.push_back(static_cast<int32_t>(mExtOutputNames.size() + i));
            }
        }

        // Build per-gear tensor specs and allocate external I/O buffers
        mGearExtInputs.resize(numGears);
        mGearExtOutputs.resize(numGears);
        std::vector<std::vector<std::shared_ptr<CannBuffer>>> allGearInBufs(numGears);
        std::vector<std::vector<std::shared_ptr<CannBuffer>>> allGearOutBufs(numGears);

        for (int g = 0; g < numGears; ++g) {
            auto& gear  = loadCfg.gears[g];
            gear.seqLen = mSeqLens[g];
            if (static_cast<size_t>(g) < gearOmcPaths.size()) {
                gear.omcPath = gearOmcPaths[g];
            }
            if (static_cast<size_t>(g) < gearExtWeightPaths.size()) {
                gear.externalWeightPath = gearExtWeightPaths[g];
            }
            const int* p = allShapeData + g * dimSum;

            // External inputs
            for (size_t i = 0; i < mExtInputNames.size(); ++i) {
                CannTensorSpec spec;
                spec.name      = mExtInputNames[i];
                spec.dtype     = mapHalideType(mnnInputs[i]->getType());
                const int rank = mnnInputs[i]->dimensions();
                spec.dims.assign(p, p + rank);
                p += rank;
                gear.inputSpecs.push_back(spec);

                auto buf = mExecutor->allocBuffer(tensorByteSize(spec.dims, spec.dtype));
                if (!buf || !buf->ptr) {
                    return false;
                }
                mGearExtInputs[g].push_back(buf);
                allGearInBufs[g].push_back(buf);
            }

            // Internal past_kv_mask + persistent past_k/v inputs (shared across ALL gears)
            if (hasState) {
                CannTensorSpec maskSpec;
                maskSpec.name  = "past_kv_mask";
                maskSpec.dims  = {1, 1, 1, mStateMaxSize};
                maskSpec.dtype = mStateDtype;
                gear.inputSpecs.push_back(maskSpec);
                allGearInBufs[g].push_back(mMaskBuffer);

                for (size_t i = 0; i < mStates.size(); ++i) {
                    CannTensorSpec stSpec;
                    stSpec.name  = ((i % 2 == 0) ? "past_k_" : "past_v_") + std::to_string(i / 2);
                    stSpec.dims  = mStates[i].dims;
                    stSpec.dtype = mStateDtype;
                    gear.inputSpecs.push_back(stSpec);
                    allGearInBufs[g].push_back(mStates[i].data);
                }
            }

            // External outputs from o_<g>_<i>
            for (size_t i = 0; i < mExtOutputNames.size(); ++i) {
                const std::string key = "o_" + std::to_string(g) + "_" + std::to_string(i);
                const Attribute* attr = ctx->getAttr(key.c_str());
                if (nullptr == attr || nullptr == attr->tensor()) {
                    MNN_ERROR("MNN_CANN: Missing output spec attr '%s'.\n", key.c_str());
                    return false;
                }
                const Blob* blob = attr->tensor();
                CannTensorSpec spec;
                spec.name  = mExtOutputNames[i];
                spec.dtype = mapMnnDataType(blob->dataType());
                if (nullptr != blob->dims()) {
                    for (size_t d = 0; d < blob->dims()->size(); ++d) {
                        spec.dims.push_back(blob->dims()->data()[d]);
                    }
                }
                gear.outputSpecs.push_back(spec);

                auto buf = mExecutor->allocBuffer(tensorByteSize(spec.dims, spec.dtype));
                if (!buf || !buf->ptr) {
                    return false;
                }
                mGearExtOutputs[g].push_back(buf);
                allGearOutBufs[g].push_back(buf);
            }

            // Internal State-Delta new_k/v outputs (length == gear.seqLen, NOT max_ctx!)
            if (hasState) {
                for (size_t i = 0; i < mStates.size(); ++i) {
                    CannTensorSpec deltaSpec;
                    deltaSpec.name             = ((i % 2 == 0) ? "new_k_" : "new_v_") + std::to_string(i / 2);
                    deltaSpec.dims             = mStates[i].dims;
                    deltaSpec.dims[mStateAxis] = mSeqLens[g];
                    deltaSpec.dtype            = mStateDtype;
                    gear.outputSpecs.push_back(deltaSpec);
                    allGearOutBufs[g].push_back(mStates[i].update[g]);
                }
            }
        }

        if (!mExecutor->loadModel(loadCfg)) {
            MNN_ERROR("MNN_CANN: Failed to load OMC model: %s\n", loadCfg.omcPath.c_str());
            return false;
        }
        for (int g = 0; g < numGears; ++g) {
            if (!mExecutor->bindGearBuffers(g, allGearInBufs[g], allGearOutBufs[g])) {
                MNN_ERROR("MNN_CANN: Failed to bind buffers for gear %d (seq_len=%d).\n", g, mSeqLens[g]);
                return false;
            }
        }

        mInitialized = true;
        return true;
    }

    bool resize(CPUKernelContext* ctx) override {
        if (!mInitialized) {
            return false;
        }
        int gearIndex = 0;
        if (!computeGearIndex(ctx, gearIndex)) {
            return false;
        }
        mActiveGear = gearIndex;

        // Zero-ownership NCHW staging wrappers pointing directly at the active
        // gear's ION buffers so NC4HW4 <-> NCHW conversions use MNN's
        // Backend::onCopyBuffer cleanly without extra host copies.
        const auto& inputs  = ctx->inputs();
        const auto& outputs = ctx->outputs();
        mStagingInputs.resize(inputs.size());
        mStagingOutputs.resize(outputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            mStagingInputs[i].reset(Tensor::create(inputs[i]->shape(), inputs[i]->getType(),
                                                   mGearExtInputs[mActiveGear][i]->ptr, Tensor::CAFFE));
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            mStagingOutputs[i].reset(Tensor::create(outputs[i]->shape(), outputs[i]->getType(),
                                                    mGearExtOutputs[mActiveGear][i]->ptr, Tensor::CAFFE));
        }
        return true;
    }

    bool compute(CPUKernelContext* ctx) override {
        if (!mInitialized || mActiveGear < 0 || mActiveGear >= static_cast<int>(mSeqLens.size())) {
            return false;
        }
        const auto& inputs  = ctx->inputs();
        const auto& outputs = ctx->outputs();

        // 1. Copy external inputs into the active gear's ION input buffers
        for (size_t i = 0; i < inputs.size(); ++i) {
            ctx->backend()->onCopyBuffer(inputs[i], mStagingInputs[i].get());
        }

        // 2. Apply speculative/KV rollback (meta->remove) or full reset before NPU execution
        KVMeta* meta = static_cast<KVMeta*>(ctx->backend()->getRuntime()->pMeta);
        if (nullptr != meta && !mStates.empty()) {
            if (meta->remove > 0) {
                if (static_cast<int>(meta->remove) > mStateCurrent) {
                    // Tolerate repeated reset() when meta->remove == meta->previous > mStateCurrent
                    if (meta->remove == meta->previous) {
                        if (mStateCurrent > 0) {
                            writeMaskRange(mMaskBuffer->ptr, mStateDtype, 0, mStateCurrent, mMinMaskValue);
                            mStateCurrent = 0;
                        }
                    } else {
                        MNN_ERROR("MNN_CANN: KVMeta remove (%zu) exceeds current KV length (%d).\n",
                                  meta->remove, mStateCurrent);
                        return false;
                    }
                } else {
                    mStateCurrent -= static_cast<int>(meta->remove);
                    writeMaskRange(mMaskBuffer->ptr, mStateDtype, mStateCurrent, static_cast<int>(meta->remove),
                                   mMinMaskValue);
                }
            }
        }

        // 3. Dispatch Kirin 9030 NPU `.omc` on active gear
        if (!mExecutor->execute(mActiveGear)) {
            MNN_ERROR("MNN_CANN: Executor failed on gear %d (seq_len=%d).\n",
                      mActiveGear, mSeqLens[mActiveGear]);
            return false;
        }

        // 4. Copy external outputs back to MNN graph tensors
        for (size_t i = 0; i < outputs.size(); ++i) {
            ctx->backend()->onCopyBuffer(mStagingOutputs[i].get(), outputs[i]);
        }

        // 5. State-Delta in-place KV Cache update: write ONLY meta->add valid tokens!
        //    Any trailing padded tokens in a prefill chunk are silently discarded.
        if (nullptr != meta && !mStates.empty() && meta->add > 0) {
            const int addTokens = static_cast<int>(meta->add);
            const int gearSeq   = mSeqLens[mActiveGear];
            if (addTokens > gearSeq) {
                MNN_ERROR("MNN_CANN: KVMeta add (%d) > active gear seq_len (%d).\n", addTokens, gearSeq);
                return false;
            }
            if (mStateCurrent + addTokens > mStateMaxSize) {
                MNN_ERROR("MNN_CANN: KV length %d exceeds max_ctx %d.\n",
                          mStateCurrent + addTokens, mStateMaxSize);
                return false;
            }
            writeMaskRange(mMaskBuffer->ptr, mStateDtype, mStateCurrent, addTokens, 0.0f);

            const size_t elemBytes = cannDataTypeBytes(mStateDtype);
            for (size_t i = 0; i < mStates.size(); ++i) {
                auto& st               = mStates[i];
                const size_t totalDeltaElems =
                    static_cast<size_t>(st.outside) * static_cast<size_t>(gearSeq) * static_cast<size_t>(st.inside);
                const bool deltaIsFp32ToFp16 =
                    (mStateDtype == CannDataType::FP16 &&
                     st.update[mActiveGear]->bytes == totalDeltaElems * sizeof(float));
                const size_t copyElems = static_cast<size_t>(addTokens) * static_cast<size_t>(st.inside);
                if (deltaIsFp32ToFp16) {
                    uint16_t* dstBase    = static_cast<uint16_t*>(st.data->ptr);
                    const float* srcBase = static_cast<const float*>(st.update[mActiveGear]->ptr);
                    for (int y = 0; y < st.outside; ++y) {
                        const size_t dstOff = (static_cast<size_t>(y) * static_cast<size_t>(mStateMaxSize) +
                                               static_cast<size_t>(mStateCurrent)) *
                                              static_cast<size_t>(st.inside);
                        const size_t srcOff =
                            static_cast<size_t>(y) * static_cast<size_t>(gearSeq) * static_cast<size_t>(st.inside);
                        for (size_t e = 0; e < copyElems; ++e) {
                            dstBase[dstOff + e] = float32ToFp16(srcBase[srcOff + e]);
                        }
                    }
                } else {
                    uint8_t* dstBase       = static_cast<uint8_t*>(st.data->ptr);
                    const uint8_t* srcBase = static_cast<const uint8_t*>(st.update[mActiveGear]->ptr);
                    const size_t copyBytes = copyElems * elemBytes;
                    for (int y = 0; y < st.outside; ++y) {
                        const size_t dstOff = (static_cast<size_t>(y) * static_cast<size_t>(mStateMaxSize) +
                                               static_cast<size_t>(mStateCurrent)) *
                                              static_cast<size_t>(st.inside) * elemBytes;
                        const size_t srcOff = static_cast<size_t>(y) * static_cast<size_t>(gearSeq) *
                                              static_cast<size_t>(st.inside) * elemBytes;
                        ::memcpy(dstBase + dstOff, srcBase + srcOff, copyBytes);
                    }
                }
            }
            mStateCurrent += addTokens;
        }
        return true;
    }

private:
    struct StateTensor {
        std::vector<int32_t> dims;
        std::shared_ptr<CannBuffer> data;
        std::vector<std::shared_ptr<CannBuffer>> update; // per-gear delta outputs
        int outside = 1;
        int inside  = 1;
    };

    std::shared_ptr<ICannPluginExecutor> mExecutor;
    std::vector<int32_t> mSeqLens;
    std::vector<std::string> mExtInputNames;
    std::vector<std::string> mExtOutputNames;

    std::vector<StateTensor> mStates;
    std::shared_ptr<CannBuffer> mMaskBuffer;
    CannDataType mStateDtype  = CannDataType::FP16;
    int mStateAxis            = 2;
    int mStateCurrent         = 0;
    int mStateMaxSize         = 0;
    int mActiveGear           = 0;
    bool mInitialized         = false;
    const float mMinMaskValue = -32700.0f;

    std::vector<std::vector<std::shared_ptr<CannBuffer>>> mGearExtInputs;
    std::vector<std::vector<std::shared_ptr<CannBuffer>>> mGearExtOutputs;
    std::vector<std::shared_ptr<Tensor>> mStagingInputs;
    std::vector<std::shared_ptr<Tensor>> mStagingOutputs;
};

} // namespace

void setCannPluginExecutorFactory(CannPluginExecutorFactory factory) {
    std::lock_guard<std::mutex> lock(executorFactoryMutex());
    executorFactorySlot() = std::move(factory);
}

CannPluginExecutorFactory getCannPluginExecutorFactory() {
    std::lock_guard<std::mutex> lock(executorFactoryMutex());
    return executorFactorySlot();
}

REGISTER_PLUGIN_OP(CANN, CannPluginShape);
REGISTER_PLUGIN_COMPUTE_KERNEL(CANN, CannPluginExecute);

} // namespace plugin
} // namespace MNN

extern "C" void MNN_RegisterCannPluginExecutorCreator(MNN_CannPluginExecutorCreateFn creator) {
    if (nullptr == creator) {
        MNN::plugin::setCannPluginExecutorFactory(nullptr);
        return;
    }
    MNN::plugin::setCannPluginExecutorFactory([creator]() -> std::shared_ptr<MNN::plugin::ICannPluginExecutor> {
        return std::shared_ptr<MNN::plugin::ICannPluginExecutor>(creator());
    });
}

#endif // MNN_WITH_PLUGIN
