//
//  TestCannOmcPlugin.cpp
//  End-to-end verification of MNN OpType_Plugin ("CANN") for Kirin 9030
//  dynamic-shape LLM inference:
//    - Real MNN FlatBuffer graph: CPU Add (+1.0) -> OpType_Plugin("CANN") -> CPU Mul (*2.0)
//    - Real MNN::Express::Module + RuntimeManager (EXTERNAL_NPU_FILE_DIR + KVMeta)
//    - Packs a deployable `.mnn` model referencing the compiled Kirin 9030 W8A8 `.omc`s
//    - Verifies:
//        1. Per-gear `.omc` loading + on-disk `.omc` file existence check
//        2. Zero-copy shared CannBuffer pointer identity across gears for
//           `past_kv_mask` and all 8 `past_k/v` tensors
//        3. Chunked Prefill (seq=64, meta.add=64)
//        4. Padded Prefill Tail (seq=64, meta.add=8; sentinel padded tokens discarded)
//        5. Dynamic Shape Switch Prefill (64) -> Decode (1) x 3 steps without reloading `.omc`
//        6. Speculative / KV Rollback (meta.remove=2, meta.add=1) BEFORE NPU execute
//        7. Multi-turn Switch Decode (1) -> Prefill (64)
//        8. Single-OMC `--dynamic_dims` + FP32 KV config + HarmonyCannPluginExecutor link check
//

#ifndef FLATBUFFERS_LOCALE_INDEPENDENT
#define FLATBUFFERS_LOCALE_INDEPENDENT 0
#endif

#include "MNN/Interpreter.hpp"
#include "MNN/expr/Executor.hpp"
#include "MNN/expr/ExprCreator.hpp"
#include "MNN/expr/Module.hpp"
#include "MNN/plugin/CannPluginExecutor.hpp"
#include "MNN_generated.h"
#include "core/KVMeta.hpp"
#include "flatbuffers/flexbuffers.h"
#include "project/harmony/cann_plugin/HarmonyCannPluginExecutor.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace MNN;
using namespace MNN::Express;
using namespace MNN::plugin;

#define CHECK_TRUE(cond, msg, ...)                                                          \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

inline float fp16ToFloat32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    ::memcpy(&out, &bits, sizeof(out));
    return out;
}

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

bool fileExistsNonEmpty(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    return ifs.is_open() && ifs.tellg() > 0;
}

// Deterministic mock executor simulating Kirin 9030 NPU `.omc` execution
// while asserting every contract invariant (paths, shared KV buffers, masks, gears).
class MockCannPluginExecutor : public ICannPluginExecutor {
public:
    bool requireRealOmcFiles = false;
    int loadCount            = 0;
    int executeCount         = 0;
    int lastGearExecuted     = -1;
    int lastActivePastCount  = -1;
    int validTokensToMark    = -1; // if >= 0, slots >= validTokensToMark get sentinel 999.0f
    int currentStepTag       = 1;

    CannModelLoadConfig loadedConfig;
    std::vector<std::vector<std::shared_ptr<CannBuffer>>> boundInputs;
    std::vector<std::vector<std::shared_ptr<CannBuffer>>> boundOutputs;

    std::shared_ptr<CannBuffer> allocBuffer(size_t bytes) override {
        auto buf   = std::make_shared<CannBuffer>();
        buf->bytes = bytes;
        void* mem  = nullptr;
        if (posix_memalign(&mem, 64, bytes > 0 ? bytes : 64) != 0 || !mem) {
            return nullptr;
        }
        ::memset(mem, 0, bytes);
        buf->ptr = mem;
        return std::shared_ptr<CannBuffer>(buf.get(), [buf](CannBuffer* b) {
            if (b && b->ptr) {
                free(b->ptr);
                b->ptr = nullptr;
            }
        });
    }

    bool loadModel(const CannModelLoadConfig& config) override {
        ++loadCount;
        loadedConfig = config;
        boundInputs.resize(config.gears.size());
        boundOutputs.resize(config.gears.size());
        if (requireRealOmcFiles) {
            for (size_t g = 0; g < config.gears.size(); ++g) {
                const std::string p = config.gears[g].omcPath.empty() ? config.omcPath : config.gears[g].omcPath;
                CHECK_TRUE(fileExistsNonEmpty(p), "Expected real compiled Kirin9030 .omc file at: %s", p.c_str());
                if (!config.gears[g].externalWeightPath.empty()) {
                    CHECK_TRUE(fileExistsNonEmpty(config.gears[g].externalWeightPath),
                               "Expected real external weight file at: %s",
                               config.gears[g].externalWeightPath.c_str());
                }
            }
        }
        return true;
    }

    bool bindGearBuffers(int gearIndex,
                         const std::vector<std::shared_ptr<CannBuffer>>& inputs,
                         const std::vector<std::shared_ptr<CannBuffer>>& outputs) override {
        CHECK_TRUE(gearIndex >= 0 && gearIndex < static_cast<int>(boundInputs.size()), "Invalid gearIndex");
        boundInputs[gearIndex]  = inputs;
        boundOutputs[gearIndex] = outputs;
        return true;
    }

    bool execute(int gearIndex) override {
        ++executeCount;
        lastGearExecuted = gearIndex;
        const auto& gear = loadedConfig.gears[gearIndex];
        const auto& ins  = boundInputs[gearIndex];
        const auto& outs = boundOutputs[gearIndex];

        // 1. Count currently active (unmasked == 0.0f) past KV tokens
        int activePast = 0;
        if (loadedConfig.maskInputIndex >= 0) {
            const auto& maskSpec = gear.inputSpecs[loadedConfig.maskInputIndex];
            const auto& maskBuf  = ins[loadedConfig.maskInputIndex];
            const int maxCtx     = maskSpec.dims.back();
            for (int t = 0; t < maxCtx; ++t) {
                float v = (maskSpec.dtype == CannDataType::FP16)
                              ? fp16ToFloat32(static_cast<const uint16_t*>(maskBuf->ptr)[t])
                              : static_cast<const float*>(maskBuf->ptr)[t];
                if (std::fabs(v) < 1e-3f) {
                    ++activePast;
                }
            }
        }
        lastActivePastCount = activePast;

        // 2. hidden_states_out = hidden_states + 0.01f * activePast
        const float* hIn = static_cast<const float*>(ins[0]->ptr);
        float* hOut      = static_cast<float*>(outs[0]->ptr);
        const size_t n   = outs[0]->bytes / sizeof(float);
        const float bias = 0.01f * static_cast<float>(activePast);
        for (size_t i = 0; i < n; ++i) {
            hOut[i] = hIn[i] + bias;
        }

        // 3. Produce State-Delta new_k_i / new_v_i with deterministic token markers
        //    (and sentinel 999.0f for padded positions >= validTokensToMark)
        for (size_t s = 0; s < loadedConfig.stateOutputIndices.size(); ++s) {
            const int outIdx     = loadedConfig.stateOutputIndices[s];
            const auto& spec     = gear.outputSpecs[outIdx];
            const auto& deltaBuf = outs[outIdx];
            const int kvHeads    = spec.dims[1];
            const int seqLen     = spec.dims[2];
            const int headDim    = spec.dims[3];
            for (int h = 0; h < kvHeads; ++h) {
                for (int t = 0; t < seqLen; ++t) {
                    const bool isPadded = (validTokensToMark >= 0 && t >= validTokensToMark);
                    const float marker  = isPadded
                                              ? 999.0f
                                              : (static_cast<float>(currentStepTag) * 10.0f +
                                                 static_cast<float>(s) * 0.5f +
                                                 static_cast<float>(t) * 0.01f);
                    const size_t base = (static_cast<size_t>(h) * seqLen + t) * headDim;
                    if (spec.dtype == CannDataType::FP16) {
                        uint16_t* dst = static_cast<uint16_t*>(deltaBuf->ptr);
                        const uint16_t m16 = float32ToFp16(marker);
                        for (int d = 0; d < headDim; ++d) {
                            dst[base + d] = m16;
                        }
                    } else {
                        float* dst = static_cast<float*>(deltaBuf->ptr);
                        for (int d = 0; d < headDim; ++d) {
                            dst[base + d] = marker;
                        }
                    }
                }
            }
        }
        return true;
    }

    void unload() override {}
};

// Build a real MNN FlatBuffer Net containing:
//   Inputs(hidden_states, rotary_cos, rotary_sin, local_mask)
//     -> CPU Add (hidden_states + 1.0f)
//     -> OpType_Plugin("CANN")
//     -> CPU Mul (hidden_states_out * 2.0f)
//     -> Output("final_out")
std::vector<uint8_t> buildMixedCannPluginMnn(
    int hiddenSize,
    int kvHeads,
    int headDim,
    int maxCtx,
    int numLayers,
    const std::vector<int32_t>& gears,
    const std::string& kvDtype,
    const std::string& singleOmcPath,
    const std::string& singleExtWeightPath,
    const std::vector<std::string>& gearOmcPaths,
    const std::vector<std::string>& gearExtWeightPaths) {

    NetT net;
    net.usage = Usage_INFERENCE;

    // Tensor IDs:
    // 0: hidden_states
    // 1: rotary_cos
    // 2: rotary_sin
    // 3: local_mask
    // 4: const_add_1
    // 5: hidden_pre_cpu
    // 6: hidden_states_out
    // 7: const_mul_2
    // 8: final_out
    net.tensorName = {
        "hidden_states",
        "rotary_cos",
        "rotary_sin",
        "local_mask",
        "const_add_1",
        "hidden_pre_cpu",
        "hidden_states_out",
        "const_mul_2",
        "final_out",
    };
    net.outputName = {"final_out"};

    auto addInputOp = [&](const std::string& name, int outIdx, const std::vector<int32_t>& dims) {
        std::unique_ptr<OpT> op(new OpT);
        op->name             = name;
        op->type             = OpType_Input;
        op->outputIndexes    = {outIdx};
        op->main.type        = OpParameter_Input;
        auto* inp            = new InputT;
        inp->dims            = dims;
        inp->dtype           = DataType_DT_FLOAT;
        inp->dformat         = MNN_DATA_FORMAT_NCHW;
        op->main.value       = inp;
        net.oplists.push_back(std::move(op));
    };

    const int initSeq = gears.back(); // start with prefill gear (e.g. 64)
    addInputOp("hidden_states", 0, {1, initSeq, hiddenSize});
    addInputOp("rotary_cos", 1, {1, 1, initSeq, headDim});
    addInputOp("rotary_sin", 2, {1, 1, initSeq, headDim});
    addInputOp("local_mask", 3, {1, 1, initSeq, initSeq});

    auto addScalarConst = [&](const std::string& name, int outIdx, float val) {
        std::unique_ptr<OpT> op(new OpT);
        op->name          = name;
        op->type          = OpType_Const;
        op->outputIndexes = {outIdx};
        op->main.type     = OpParameter_Blob;
        auto* blob        = new BlobT;
        blob->dims        = {1};
        blob->dataFormat  = MNN_DATA_FORMAT_NCHW;
        blob->dataType    = DataType_DT_FLOAT;
        blob->float32s    = {val};
        op->main.value    = blob;
        net.oplists.push_back(std::move(op));
    };

    addScalarConst("const_add_1", 4, 1.0f);

    // CPU Pre-Op: hidden_pre_cpu = hidden_states + 1.0f
    {
        std::unique_ptr<OpT> op(new OpT);
        op->name          = "cpu_pre_add";
        op->type          = OpType_BinaryOp;
        op->inputIndexes  = {0, 4};
        op->outputIndexes = {5};
        op->main.type     = OpParameter_BinaryOp;
        auto* bin         = new BinaryOpT;
        bin->opType       = BinaryOpOperation_ADD;
        bin->T            = DataType_DT_FLOAT;
        op->main.value    = bin;
        net.oplists.push_back(std::move(op));
    }

    // OpType_Plugin("CANN")
    {
        std::unique_ptr<OpT> op(new OpT);
        op->name          = "cann_llm_chunk_0_4";
        op->type          = OpType_Plugin;
        op->inputIndexes  = {5, 1, 2, 3};
        op->outputIndexes = {6};
        op->main.type     = OpParameter_Plugin;
        auto* plugin      = new PluginT;
        plugin->type      = "CANN";

        auto addStrAttr = [&](const std::string& k, const std::string& v) {
            std::unique_ptr<AttributeT> a(new AttributeT);
            a->key = k;
            a->s   = v;
            plugin->attr.push_back(std::move(a));
        };
        auto addStrListAttr = [&](const std::string& k, const std::vector<std::string>& vs) {
            std::unique_ptr<AttributeT> a(new AttributeT);
            a->key = k;
            a->list.reset(new ListValueT);
            a->list->s = vs;
            plugin->attr.push_back(std::move(a));
        };
        auto addIntListAttr = [&](const std::string& k, const std::vector<int32_t>& vs) {
            std::unique_ptr<AttributeT> a(new AttributeT);
            a->key = k;
            a->list.reset(new ListValueT);
            a->list->i = vs;
            plugin->attr.push_back(std::move(a));
        };

        if (!singleOmcPath.empty()) {
            addStrAttr("omc_path", singleOmcPath);
        }
        if (!singleExtWeightPath.empty()) {
            addStrAttr("external_weight_path", singleExtWeightPath);
        }
        if (!gearOmcPaths.empty()) {
            addStrListAttr("gear_omc_paths", gearOmcPaths);
        }
        if (!gearExtWeightPaths.empty()) {
            addStrListAttr("gear_external_weight_paths", gearExtWeightPaths);
        }
        addIntListAttr("seq_len", gears);
        addStrListAttr("inputs", {"hidden_states", "rotary_cos", "rotary_sin", "local_mask"});
        addStrListAttr("outputs", {"hidden_states_out"});
        addStrAttr("kv_dtype", kvDtype);

        // allInputShape flattened across gears
        std::vector<int32_t> allShapes;
        for (int32_t g : gears) {
            // hidden_states [1, g, hiddenSize]
            allShapes.insert(allShapes.end(), {1, g, hiddenSize});
            // rotary_cos [1, 1, g, headDim]
            allShapes.insert(allShapes.end(), {1, 1, g, headDim});
            // rotary_sin [1, 1, g, headDim]
            allShapes.insert(allShapes.end(), {1, 1, g, headDim});
            // local_mask [1, 1, g, g]
            allShapes.insert(allShapes.end(), {1, 1, g, g});
        }
        addIntListAttr("allInputShape", allShapes);

        // o_<gear>_0 output tensor shapes
        for (size_t gi = 0; gi < gears.size(); ++gi) {
            std::unique_ptr<AttributeT> a(new AttributeT);
            a->key = "o_" + std::to_string(gi) + "_0";
            a->tensor.reset(new BlobT);
            a->tensor->dims       = {1, gears[gi], hiddenSize};
            a->tensor->dataType   = DataType_DT_FLOAT;
            a->tensor->dataFormat = MNN_DATA_FORMAT_NCHW;
            plugin->attr.push_back(std::move(a));
        }

        // FlexBuffer "state" attribute (same schema as QNNBackend.cpp)
        {
            flexbuffers::Builder fbb;
            fbb.Map([&]() {
                fbb.Int("number", numLayers * 2);
                fbb.Int("max_length", maxCtx);
                fbb.Int("axis", 2);
                fbb.String("dtype", kvDtype);
                fbb.Vector("shape", [&]() {
                    for (int s = 0; s < numLayers * 2; ++s) {
                        fbb.Vector([&]() {
                            fbb.Int(1);
                            fbb.Int(kvHeads);
                            fbb.Int(maxCtx);
                            fbb.Int(headDim);
                        });
                    }
                });
            });
            fbb.Finish();

            std::unique_ptr<AttributeT> a(new AttributeT);
            a->key = "state";
            a->tensor.reset(new BlobT);
            a->tensor->dataType = DataType_DT_UINT8;
            a->tensor->uint8s   = fbb.GetBuffer();
            plugin->attr.push_back(std::move(a));
        }

        op->main.value = plugin;
        net.oplists.push_back(std::move(op));
    }

    addScalarConst("const_mul_2", 7, 2.0f);

    // CPU Post-Op: final_out = hidden_states_out * 2.0f
    {
        std::unique_ptr<OpT> op(new OpT);
        op->name          = "cpu_post_mul";
        op->type          = OpType_BinaryOp;
        op->inputIndexes  = {6, 7};
        op->outputIndexes = {8};
        op->main.type     = OpParameter_BinaryOp;
        auto* bin         = new BinaryOpT;
        bin->opType       = BinaryOpOperation_MUL;
        bin->T            = DataType_DT_FLOAT;
        op->main.value    = bin;
        net.oplists.push_back(std::move(op));
    }

    flatbuffers::FlatBufferBuilder builder(4096);
    auto offset = Net::Pack(builder, &net);
    builder.Finish(offset);
    const uint8_t* ptr = builder.GetBufferPointer();
    return std::vector<uint8_t>(ptr, ptr + builder.GetSize());
}

void runForwardStep(Module* module,
                    int seqLen,
                    int hiddenSize,
                    int headDim,
                    float inputVal,
                    KVMeta& meta,
                    int addTokens,
                    int removeTokens,
                    float expectedOutputVal) {
    meta.remove = static_cast<size_t>(removeTokens);
    meta.add    = static_cast<size_t>(addTokens);

    auto hVar   = _Input({1, seqLen, hiddenSize}, NCHW, halide_type_of<float>());
    auto cosVar = _Input({1, 1, seqLen, headDim}, NCHW, halide_type_of<float>());
    auto sinVar = _Input({1, 1, seqLen, headDim}, NCHW, halide_type_of<float>());
    auto mskVar = _Input({1, 1, seqLen, seqLen}, NCHW, halide_type_of<float>());

    float* hPtr = hVar->writeMap<float>();
    for (int i = 0; i < seqLen * hiddenSize; ++i) {
        hPtr[i] = inputVal;
    }
    ::memset(cosVar->writeMap<float>(), 0, static_cast<size_t>(seqLen * headDim) * sizeof(float));
    ::memset(sinVar->writeMap<float>(), 0, static_cast<size_t>(seqLen * headDim) * sizeof(float));
    ::memset(mskVar->writeMap<float>(), 0, static_cast<size_t>(seqLen * seqLen) * sizeof(float));

    auto outputs = module->onForward({hVar, cosVar, sinVar, mskVar});
    CHECK_TRUE(outputs.size() == 1 && outputs[0].get() != nullptr, "Module::onForward returned empty outputs");

    auto info = outputs[0]->getInfo();
    CHECK_TRUE(info != nullptr && info->dim.size() == 3 &&
                   info->dim[0] == 1 && info->dim[1] == seqLen && info->dim[2] == hiddenSize,
               "Output shape mismatch: expected [1, %d, %d]", seqLen, hiddenSize);

    const float* outPtr = outputs[0]->readMap<float>();
    CHECK_TRUE(outPtr != nullptr, "Failed to readMap output");
    float maxErr = 0.0f;
    for (int i = 0; i < seqLen * hiddenSize; ++i) {
        float err = std::fabs(outPtr[i] - expectedOutputVal);
        if (err > maxErr) {
            maxErr = err;
        }
    }
    CHECK_TRUE(maxErr < 1e-4f,
               "Output numerical mismatch at seqLen=%d: got=%f expected=%f maxErr=%f",
               seqLen, outPtr[0], expectedOutputVal, maxErr);
}

void testMixedGraphPerGearW8A8(const std::string& omcDir) {
    std::printf("=== [Test 1] Mixed CPU + CANN OpType_Plugin (Per-Gear Kirin9030 W8A8) ===\n");
    const int hiddenSize = 2048;
    const int kvHeads    = 8;
    const int headDim    = 128;
    const int maxCtx     = 2048;
    const int numLayers  = 4;
    const std::vector<int32_t> gears = {1, 64};
    const std::vector<std::string> gearOmcs = {
        "gear_1/llm_chunk_0_4_w8a8_g1/llm_chunk_0_4_w8a8_g1.omc",
        "gear_64/llm_chunk_0_4_w8a8_g64/llm_chunk_0_4_w8a8_g64.omc",
    };
    const std::vector<std::string> gearWeights = {
        "gear_1/llm_chunk_0_4_w8a8_g1/SubGraph_0.weight",
        "gear_64/llm_chunk_0_4_w8a8_g64/SubGraph_0.weight",
    };

    auto mnnBytes = buildMixedCannPluginMnn(hiddenSize, kvHeads, headDim, maxCtx, numLayers, gears, "fp16",
                                            "", "", gearOmcs, gearWeights);

    // Save real deployable .mnn file alongside compiled Kirin9030 .omc artifacts
    const std::string outMnnPath = omcDir + "/llm_chunk_0_4_w8a8_cann_plugin.mnn";
    {
        std::ofstream ofs(outMnnPath, std::ios::binary);
        CHECK_TRUE(ofs.is_open(), "Failed to write packed MNN file: %s", outMnnPath.c_str());
        ofs.write(reinterpret_cast<const char*>(mnnBytes.data()), static_cast<std::streamsize>(mnnBytes.size()));
    }
    std::printf("[PACK] Wrote real MNN plugin graph: %s (%zu bytes)\n", outMnnPath.c_str(), mnnBytes.size());

    auto mockExec = std::make_shared<MockCannPluginExecutor>();
    mockExec->requireRealOmcFiles = true;
    setCannPluginExecutorFactory([mockExec]() -> std::shared_ptr<ICannPluginExecutor> { return mockExec; });

    ScheduleConfig scfg;
    scfg.type = MNN_FORWARD_CPU;
    std::shared_ptr<Executor::RuntimeManager> rtm(Executor::RuntimeManager::createRuntimeManager(scfg));
    CHECK_TRUE(rtm != nullptr, "Failed to create RuntimeManager");

    KVMeta meta;
    rtm->setExternalPath(omcDir, Interpreter::EXTERNAL_NPU_FILE_DIR);
    rtm->setHintPtr(Interpreter::KVCACHE_INFO, &meta);

    Module::Config mcfg;
    mcfg.shapeMutable = true;
    mcfg.rearrange    = false;

    std::unique_ptr<Module> module(Module::load(
        {"hidden_states", "rotary_cos", "rotary_sin", "local_mask"},
        {"final_out"},
        outMnnPath.c_str(),
        rtm,
        &mcfg));
    CHECK_TRUE(module != nullptr, "Failed to load packed CANN plugin .mnn module");

    // Step 1: Prefill chunk 1 (seq=64, valid=64, past=0)
    mockExec->currentStepTag    = 1;
    mockExec->validTokensToMark = 64;
    runForwardStep(module.get(), 64, hiddenSize, headDim, 2.0f, meta, /*add=*/64, /*remove=*/0,
                   /*expected=*/(2.0f + 1.0f + 0.01f * 0.0f) * 2.0f);

    // Verify loadModel & shared ION KV buffers across gear 0 and gear 1
    CHECK_TRUE(mockExec->loadCount == 1, "Expected exactly 1 loadModel call, got %d", mockExec->loadCount);
    CHECK_TRUE(mockExec->lastGearExecuted == 1, "Expected prefill gear 1, got %d", mockExec->lastGearExecuted);
    CHECK_TRUE(mockExec->lastActivePastCount == 0, "Expected 0 active past tokens, got %d",
               mockExec->lastActivePastCount);
    const int maskIdx = mockExec->loadedConfig.maskInputIndex;
    CHECK_TRUE(maskIdx == 4, "Expected maskInputIndex=4, got %d", maskIdx);
    CHECK_TRUE(mockExec->boundInputs[0][maskIdx].get() == mockExec->boundInputs[1][maskIdx].get(),
               "past_kv_mask CannBuffer MUST be shared identically between gear 0 and gear 1!");
    CHECK_TRUE(mockExec->loadedConfig.stateInputIndices.size() == 8, "Expected 8 KV state tensors");
    for (int idx : mockExec->loadedConfig.stateInputIndices) {
        CHECK_TRUE(mockExec->boundInputs[0][idx].get() == mockExec->boundInputs[1][idx].get(),
                   "Persistent KV state buffer[%d] MUST be shared across all gears!", idx);
    }
    const uint16_t* maskPtr = static_cast<const uint16_t*>(mockExec->boundInputs[0][maskIdx]->ptr);
    for (int t = 0; t < 64; ++t) {
        CHECK_TRUE(std::fabs(fp16ToFloat32(maskPtr[t])) < 1e-3f, "Mask[%d] should be 0.0", t);
    }
    for (int t = 64; t < maxCtx; ++t) {
        CHECK_TRUE(fp16ToFloat32(maskPtr[t]) < -30000.0f, "Mask[%d] should be -32700", t);
    }
    std::printf("  [PASS] Step 1: Prefill chunk (seq=64, add=64), shared KV buffers verified\n");

    // Step 2: Padded Prefill tail (seq=64, add=8, past=64; padded slots 8..63 marked sentinel 999.0f)
    mockExec->currentStepTag    = 2;
    mockExec->validTokensToMark = 8;
    runForwardStep(module.get(), 64, hiddenSize, headDim, 3.0f, meta, /*add=*/8, /*remove=*/0,
                   /*expected=*/(3.0f + 1.0f + 0.01f * 64.0f) * 2.0f);
    CHECK_TRUE(mockExec->lastGearExecuted == 1, "Expected prefill gear 1");
    CHECK_TRUE(mockExec->lastActivePastCount == 64, "Expected activePast=64, got %d", mockExec->lastActivePastCount);
    for (int t = 0; t < 72; ++t) {
        CHECK_TRUE(std::fabs(fp16ToFloat32(maskPtr[t])) < 1e-3f, "Mask[%d] should be 0.0 after tail", t);
    }
    for (int t = 72; t < maxCtx; ++t) {
        CHECK_TRUE(fp16ToFloat32(maskPtr[t]) < -30000.0f, "Mask[%d] should remain -32700", t);
    }
    // Check KV cache state[0] (past_k_0): slot 71 must have step-2 marker, slot 72 must still be 0 (NO sentinel 999!)
    const uint16_t* k0 = static_cast<const uint16_t*>(
        mockExec->boundInputs[0][mockExec->loadedConfig.stateInputIndices[0]]->ptr);
    for (int h = 0; h < kvHeads; ++h) {
        const float v71 = fp16ToFloat32(k0[(static_cast<size_t>(h) * maxCtx + 71) * headDim]);
        const float v72 = fp16ToFloat32(k0[(static_cast<size_t>(h) * maxCtx + 72) * headDim]);
        CHECK_TRUE(std::fabs(v71 - (20.0f + 0.07f)) < 0.05f, "KV slot 71 mismatch: %f", v71);
        CHECK_TRUE(std::fabs(v72) < 1e-3f, "KV slot 72 polluted by padded token: %f", v72);
    }
    std::printf("  [PASS] Step 2: Padded prefill tail (seq=64, add=8), 56 padded tokens discarded cleanly\n");

    // Step 3: Dynamic shape switch 64 -> 1 (Decode x 3 tokens: past=72, 73, 74)
    for (int step = 0; step < 3; ++step) {
        mockExec->currentStepTag    = 3 + step;
        mockExec->validTokensToMark = 1;
        const int expectedPast      = 72 + step;
        runForwardStep(module.get(), 1, hiddenSize, headDim, 5.0f + step, meta, /*add=*/1, /*remove=*/0,
                       /*expected=*/(5.0f + step + 1.0f + 0.01f * expectedPast) * 2.0f);
        CHECK_TRUE(mockExec->lastGearExecuted == 0, "Expected decode gear 0");
        CHECK_TRUE(mockExec->lastActivePastCount == expectedPast, "Expected activePast=%d, got %d",
                   expectedPast, mockExec->lastActivePastCount);
    }
    CHECK_TRUE(mockExec->loadCount == 1, "Dynamic gear switch MUST NOT reload .omc!");
    std::printf("  [PASS] Step 3: Dynamic switch (64 -> 1) Decode x3, no .omc reload, KV len=75\n");

    // Step 4: Speculative / KV Rollback (remove=2, add=1): past rolls back 75 -> 73 BEFORE execute!
    mockExec->currentStepTag    = 9;
    mockExec->validTokensToMark = 1;
    runForwardStep(module.get(), 1, hiddenSize, headDim, 4.0f, meta, /*add=*/1, /*remove=*/2,
                   /*expected=*/(4.0f + 1.0f + 0.01f * 73.0f) * 2.0f);
    CHECK_TRUE(mockExec->lastActivePastCount == 73,
               "Rollback must clear mask BEFORE execute(): expected activePast=73, got %d",
               mockExec->lastActivePastCount);
    CHECK_TRUE(std::fabs(fp16ToFloat32(maskPtr[73])) < 1e-3f, "Mask[73] should be re-enabled after rewrite");
    CHECK_TRUE(fp16ToFloat32(maskPtr[74]) < -30000.0f, "Mask[74] must stay masked (-32700) after rollback");
    const float v73 = fp16ToFloat32(k0[73 * headDim]);
    CHECK_TRUE(std::fabs(v73 - 90.0f) < 0.2f, "Slot 73 should be overwritten with step 9 marker (90.0), got %f", v73);
    std::printf("  [PASS] Step 4: Speculative rollback (remove=2, add=1), activePast=73, slot 73 overwritten\n");

    // Step 5: Multi-turn switch back Decode (1) -> Prefill (64) (add=4, past=74 -> 78)
    mockExec->currentStepTag    = 10;
    mockExec->validTokensToMark = 4;
    runForwardStep(module.get(), 64, hiddenSize, headDim, 1.5f, meta, /*add=*/4, /*remove=*/0,
                   /*expected=*/(1.5f + 1.0f + 0.01f * 74.0f) * 2.0f);
    CHECK_TRUE(mockExec->lastGearExecuted == 1, "Expected prefill gear 1 on multi-turn");
    CHECK_TRUE(mockExec->lastActivePastCount == 74, "Expected activePast=74, got %d", mockExec->lastActivePastCount);
    CHECK_TRUE(std::fabs(fp16ToFloat32(maskPtr[77])) < 1e-3f && fp16ToFloat32(maskPtr[78]) < -30000.0f,
               "Multi-turn mask boundary should be at 78");
    std::printf("  [PASS] Step 5: Multi-turn switch (1 -> 64, add=4), KV len=78, loadCount=%d, executeCount=%d\n",
                mockExec->loadCount, mockExec->executeCount);
}

void testSingleDynamicDimsFp32KvAndHarmonyStub() {
    std::printf("=== [Test 2] Single `--dynamic_dims` OMC + FP32 KV + HarmonyOS Bridge Link ===\n");
    // Verify HarmonyCannPluginExecutor compiles and links cleanly (returns false on non-OHOS)
    HarmonyCannPluginExecutor ohExec;
    CHECK_TRUE(ohExec.allocBuffer(64) == nullptr, "Non-OHOS HarmonyCannPluginExecutor stub should return nullptr");

    auto mnnBytes = buildMixedCannPluginMnn(64, 2, 16, 128, 2, {1, 8}, "fp32",
                                            "synthetic_multigear.omc", "synthetic_multigear.omc.external",
                                            {}, {});
    auto mockExec = std::make_shared<MockCannPluginExecutor>();
    mockExec->requireRealOmcFiles = false;
    setCannPluginExecutorFactory([mockExec]() -> std::shared_ptr<ICannPluginExecutor> { return mockExec; });

    ScheduleConfig scfg;
    scfg.type = MNN_FORWARD_CPU;
    std::shared_ptr<Executor::RuntimeManager> rtm(Executor::RuntimeManager::createRuntimeManager(scfg));
    KVMeta meta;
    rtm->setExternalPath("/models/kirin9030", Interpreter::EXTERNAL_NPU_FILE_DIR);
    rtm->setHintPtr(Interpreter::KVCACHE_INFO, &meta);

    Module::Config mcfg;
    mcfg.shapeMutable = true;
    std::unique_ptr<Module> module(Module::load(
        {"hidden_states", "rotary_cos", "rotary_sin", "local_mask"},
        {"final_out"},
        mnnBytes.data(),
        mnnBytes.size(),
        rtm,
        &mcfg));
    CHECK_TRUE(module != nullptr, "Failed to load single-OMC FP32-KV module");

    runForwardStep(module.get(), 8, 64, 16, 1.0f, meta, 5, 0, (1.0f + 1.0f + 0.0f) * 2.0f);
    CHECK_TRUE(mockExec->loadedConfig.omcPath == "/models/kirin9030/synthetic_multigear.omc",
               "Unexpected omcPath: %s", mockExec->loadedConfig.omcPath.c_str());
    CHECK_TRUE(mockExec->loadedConfig.externalWeightPath == "/models/kirin9030/synthetic_multigear.omc.external",
               "Unexpected externalWeightPath: %s", mockExec->loadedConfig.externalWeightPath.c_str());

    runForwardStep(module.get(), 1, 64, 16, 2.0f, meta, 1, 0, (2.0f + 1.0f + 0.01f * 5.0f) * 2.0f);
    CHECK_TRUE(mockExec->lastActivePastCount == 5, "FP32 KV expected activePast=5, got %d",
               mockExec->lastActivePastCount);
    std::printf("  [PASS] Single-OMC `--dynamic_dims` path, FP32 KV, and HarmonyCannPluginExecutor link verified\n");
}

} // namespace

int main(int argc, char** argv) {
    const std::string omcDir = (argc > 1)
                                   ? argv[1]
                                   : "/home/ma-user/workspace/fdh/mobinfer-temp/kirin9030_llm_plugin/chunk_0_4_w8a8_atc/omc_output";
    testMixedGraphPerGearW8A8(omcDir);
    testSingleDynamicDimsFp32KvAndHarmonyStub();
    std::printf("\nALL CANN OpType_Plugin END-TO-END TESTS PASSED!\n");
    return 0;
}
