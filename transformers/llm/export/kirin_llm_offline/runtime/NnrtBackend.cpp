#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "NnrtBackend.hpp"
#include "PortBinding.hpp"
#include "EmbeddingSlices.hpp"
#include "KvTransfer.hpp"
#ifndef KIRIN_NNRT_ONLY
#include "CANNKit/hiai_helper.h"
#include "CANNKit/hiai_options.h"
#endif
#include "neural_network_runtime/neural_network_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <sys/stat.h>
#ifdef KIRIN_NNRT_ONLY
#include <fcntl.h>
#include <set>
#include <sys/mman.h>
#include <unistd.h>
#include "X90HiAi.hpp"
#ifdef KIRIN_X90_W4A16
#include "X90W4A16.hpp"
extern "C" const uint8_t x90_w4a16_begin[];
extern "C" const uint32_t x90_w4a16_length;
#endif
#ifdef KIRIN_X90_COMPACT
#include "X90Compact.hpp"
extern "C" const uint8_t x90_compact_begin[];
extern "C" const uint32_t x90_compact_length;
#endif
#endif

namespace KirinFullNpu {
namespace {
using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

std::string returnCode(OH_NN_ReturnCode ret) {
    const char* name = ret == OH_NN_SUCCESS ? "OH_NN_SUCCESS" :
                       ret == OH_NN_FAILED ? "OH_NN_FAILED" :
                       ret == OH_NN_INVALID_PARAMETER ? "OH_NN_INVALID_PARAMETER" :
                       ret == OH_NN_MEMORY_ERROR ? "OH_NN_MEMORY_ERROR" :
                       ret == OH_NN_OPERATION_FORBIDDEN ? "OH_NN_OPERATION_FORBIDDEN" : "OH_NN_RETURN_CODE";
    return std::string(name) + "(" + std::to_string(int(ret)) + ")";
}

std::string resourceSnapshot() {
    std::string result;
    for (const char* path : {"/proc/self/status", "/proc/meminfo"}) {
        std::ifstream stream(path);
        std::string line;
        while (std::getline(stream, line)) {
            for (const char* key : {"VmRSS:", "VmSize:", "MemAvailable:", "CmaFree:"}) {
                const auto length = std::strlen(key);
                if (line.compare(0, length, key) != 0) continue;
                std::istringstream value(line.substr(length));
                size_t kib = 0;
                if (value >> kib) result += " " + std::string(key, length - 1) + "_kib=" + std::to_string(kib);
            }
        }
    }
    return result;
}

#ifdef KIRIN_NNRT_ONLY
// NNRT borrows the pointer until OH_NNCompilation_Destroy. Only embedded
// OMCs qualify, so the compilation never has to outlive this mapping.
struct OfflineBuffer {
    void* data = MAP_FAILED;
    size_t size = 0;

    bool map(const std::string& path, size_t length, bool copyOnWrite = false) {
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat info {};
        if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && size_t(info.st_size) == length) {
            size = length;
            data = mmap(nullptr, size, copyOnWrite ? PROT_READ | PROT_WRITE : PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
        return data != MAP_FAILED;
    }
    ~OfflineBuffer() {
        if (data != MAP_FAILED) munmap(data, size);
    }
};
#endif

struct TensorStorage {
    NN_Tensor* handle = nullptr;
    InputSync sync;
    ~TensorStorage() { if (handle) OH_NNTensor_Destroy(&handle); }
};
struct Tensor {
    std::shared_ptr<TensorStorage> storage;
    Port port;
    size_t bytes = 0;
    // An executor's own input storage can receive deltas even when its format
    // is unavailable and it cannot safely enter the cross-executor pool.
    bool incremental = false;
};
struct DeviceGraph {
    OH_NNExecutor* executor = nullptr;
    OH_NNCompilation* compilation = nullptr;
    std::vector<Tensor> inputs, outputs;
    std::vector<size_t> inputMap, outputMap;
    size_t modelBytes = 0;
    uint64_t used = 0;
    int priority = 0;
    ~DeviceGraph() {
        inputs.clear(); outputs.clear();
        if (executor) OH_NNExecutor_Destroy(&executor);
        if (compilation) OH_NNCompilation_Destroy(&compilation);
    }
};

class NnrtBackend final : public Backend {
public:
    NnrtBackend(Log log, std::function<bool()> debug) : log(std::move(log)), debug(std::move(debug)) {}
    bool diagnosticsEnabled() const override { return log && (!debug || debug()); }
    ~NnrtBackend() override {
        release();
        if (hiaiLibrary) dlclose(hiaiLibrary);
    }
    void configure(const BackendOptions& value) override {
        resident.clear(); kvBuffers.clear(); kvBytes = 0; options = value; configured = true;
#ifdef KIRIN_X90_COMPACT
        preferCompact = false;
#endif
        restorePolicy();
        if (options.keepResident) {
            if (diagnosticsEnabled()) log("[FULL_NPU] level=cache_config policy=keep_until_unload");
            return;
        }
        if (diagnosticsEnabled()) log("[FULL_NPU] level=cache_config max_graphs=" + std::to_string(effectiveGraphs) +
                     " model_budget_bytes=" + std::to_string(options.residentModelBytes) +
                     " kv_budget_bytes=" + std::to_string(effectiveKvBytes));
    }
    bool probe(const Graph& g, std::string& error) override {
        if (g.embeddingSlices.empty()) return load(g, error) != nullptr;
        std::vector<Graph> slices;
        if (!embeddingSliceGraphs(g, slices, error)) return false;
        for (const auto& part : slices) {
            bool ok = load(part, error) != nullptr;
            resident.erase(part.name);
            if (!ok) { error = part.name + ": " + error; return false; }
        }
        return true;
    }
    bool isResident(const std::string& name) const override {
        return resident.find(name) != resident.end();
    }
    void releaseGraphs() override {
        if (options.keepResident) return;
        resident.clear();
        restorePolicy();
    }
    void release() override {
        resident.clear();
        restorePolicy();
        kvBuffers.clear();
        kvBytes = 0;
    }
    bool run(const Graph& g, const std::vector<View>& inputs,
             std::vector<std::vector<float>>& outputs, std::string& error) override {
        outputs.clear();
        if (inputs.size() != g.inputs.size()) { error = "NNRT input count mismatch"; return false; }
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (!inputs[i].data || inputs[i].dtype != g.inputs[i].dtype || inputs[i].elements != g.inputs[i].elements()) {
                error = "NNRT input view mismatch: " + g.inputs[i].name;
                return false;
            }
        }
        if (!g.embeddingSlices.empty()) {
            std::vector<Graph> slices;
            if (!embeddingSliceGraphs(g, slices, error)) return false;
            std::vector<float> assembled(g.outputs[0].elements());
            const int hidden = g.outputs[0].shape[2];
            const size_t rows = assembled.size() / hidden;
            for (size_t i = 0; i < slices.size(); ++i) {
                std::vector<std::vector<float>> partOutputs;
                bool ok = run(slices[i], inputs, partOutputs, error);
                // The host owns the copied output, so the Gather model and
                // its device buffers are no longer needed for concatenation.
                resident.erase(slices[i].name);
                if (!ok) { error = slices[i].name + ": " + error; return false; }
                const int width = slices[i].outputs[0].shape[2];
                if (partOutputs.size() != 1 || partOutputs[0].size() != rows * width) {
                    error = slices[i].name + ": embedding output size mismatch";
                    return false;
                }
                for (size_t row = 0; row < rows; ++row)
                    std::copy_n(partOutputs[0].data() + row * width, width,
                                assembled.data() + row * hidden + g.embeddingSlices[i].begin);
            }
            outputs.push_back(std::move(assembled));
            return true;
        }
        const bool verbose = diagnosticsEnabled();
        const bool cacheHit = verbose && resident.find(g.name) != resident.end();
        auto* device = load(g, error, true);
        if (!device) return false;
        size_t kvWritten = 0, kvFull = 0;
        const auto copyBegin = verbose ? Clock::now() : Clock::time_point{};
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto& dst = device->inputs[device->inputMap[i]];
            auto* buffer = OH_NNTensor_GetDataBuffer(dst.storage->handle);
            size_t allocated = 0;
            if (!buffer || OH_NNTensor_GetSize(dst.storage->handle, &allocated) != OH_NN_SUCCESS || allocated < dst.bytes) {
                error = "Missing or undersized device input buffer"; return false;
            }
            const auto& src = inputs[i];
            size_t written = 0;
            if (!syncInput(src, g.inputs[i], dst.port.dtype, buffer, dst.incremental && options.incrementalKv,
                           dst.storage->sync, written, error)) return false;
            if (verbose && src.cacheEpoch) { kvWritten += written; kvFull += dst.bytes; }
        }
        const double copyMs = verbose ? elapsedMs(copyBegin) : 0;
        std::vector<NN_Tensor*> in, out;
        for (auto& t : device->inputs) in.push_back(t.storage->handle);
        for (auto& t : device->outputs) out.push_back(t.storage->handle);
        const auto runBegin = verbose ? Clock::now() : Clock::time_point{};
        auto ret = OH_NNExecutor_RunSync(device->executor, in.data(), in.size(), out.data(), out.size());
        const double runMs = verbose ? elapsedMs(runBegin) : 0;
        if (ret != OH_NN_SUCCESS) {
            for (auto& t : device->inputs) t.storage->sync = {};
#ifdef KIRIN_NNRT_ONLY
            error = "step=OH_NNExecutor_RunSync ret=" + returnCode(ret) +
                    " resident=" + std::to_string(resident.size()) + resourceSnapshot();
#else
            error = "NNRT RunSync returned " + std::to_string(int(ret));
#endif
            return false;
        }
        const auto outputBegin = verbose ? Clock::now() : Clock::time_point{};
        outputs.clear();
        for (size_t index : device->outputMap) {
            auto& src = device->outputs[index];
            const void* buffer = OH_NNTensor_GetDataBuffer(src.storage->handle);
            size_t allocated = 0;
            if (!buffer || OH_NNTensor_GetSize(src.storage->handle, &allocated) != OH_NN_SUCCESS || allocated < src.bytes) {
                error = "Missing or undersized device output buffer"; return false;
            }
            outputs.emplace_back(src.port.elements()); auto& values = outputs.back();
            if (src.port.dtype == DType::F32) std::memcpy(values.data(), buffer, src.bytes);
            else if (src.port.dtype == DType::F16) {
                auto* raw = static_cast<const uint16_t*>(buffer);
                for (size_t j = 0; j < values.size(); ++j) values[j] = fromHalf(raw[j]);
            } else { error = "Unsupported integer output boundary"; return false; }
        }
        if (verbose && diagnosticsEnabled()) {
            log("[FULL_NPU] graph=" + g.name + " level=run_timing cache_hit=" + std::to_string(cacheHit) +
                " input_copy_ms=" + std::to_string(copyMs) + " run_sync_ms=" + std::to_string(runMs) +
                " output_copy_ms=" + std::to_string(elapsedMs(outputBegin)) +
                " kv_copied_bytes=" + std::to_string(kvWritten) + " kv_full_bytes=" + std::to_string(kvFull) +
                " persistent_kv_bytes=" + std::to_string(kvBytes));
        }
        return true;
    }
private:
    using InitWeights = OH_NN_ReturnCode (*)(OH_NNExecutor*, const char*);
    Log log;
    std::function<bool()> debug;
    void* hiaiLibrary = nullptr;
    InitWeights weightInit = nullptr;
    BackendOptions options;
    int effectiveGraphs = 1; // A standalone backend remains conservative until configured.
    bool configured = false;
    size_t effectiveKvBytes = 0, kvBytes = 0;
    uint64_t clock = 0;
    std::map<std::string, std::unique_ptr<DeviceGraph>> resident;
    std::map<std::string, std::shared_ptr<TensorStorage>> kvBuffers;

    InitWeights externalWeightApi(std::string& evidence) {
        if (weightInit) return weightInit;
#ifdef KIRIN_NNRT_ONLY
        const char* version = nullptr;
#else
        const char* version = HMS_HiAI_GetVersion();
#endif
        evidence = "hiai_version=" + std::string(version ? version : "unavailable");
        auto loaderError = []() {
            const char* value = dlerror();
            return std::string(value ? value : "symbol returned nullptr");
        };
        // HiAI may be local to the App's native module/loader namespace.
        // Match Lite's explicit library lookup; RTLD_DEFAULT alone misses
        // functions in RTLD_LOCAL libraries. Keep the handle until all
        // executors/compilations are destroyed, including on load failures.
        dlerror();
        if (!hiaiLibrary) hiaiLibrary = dlopen("libhiai_foundation.so", RTLD_LAZY | RTLD_LOCAL);
        if (hiaiLibrary) {
            evidence += " dlopen=success library=libhiai_foundation.so";
            dlerror();
            weightInit = reinterpret_cast<InitWeights>(dlsym(hiaiLibrary, "HMS_HiAIExecutor_InitWeights"));
            if (weightInit) evidence += " lookup=library_handle";
            else evidence += " library_symbol_error={" + loaderError() + "}";
        } else {
            evidence += " dlopen=failed loader_error={" + loaderError() + "}";
        }
        if (!weightInit) {
            // Supports runtimes exposing this API from the global scope and
            // the existing host call substitutes, without widening visibility.
            dlerror();
            weightInit = reinterpret_cast<InitWeights>(dlsym(RTLD_DEFAULT, "HMS_HiAIExecutor_InitWeights"));
            if (weightInit) evidence += " lookup=global_fallback";
            else evidence += " global_symbol_error={" + loaderError() + "}";
        }
        if (weightInit) {
            Dl_info provider {};
            if (dladdr(reinterpret_cast<void*>(weightInit), &provider) && provider.dli_fname)
                evidence += " provider=" + std::string(provider.dli_fname);
            evidence += " result=success";
        } else {
            evidence += " result=unresolved";
        }
        return weightInit;
    }

    int priority(const Graph& g) const {
        // If only two models fit, retain the expensive decoder while cycling
        // embedding/head. Keeping the head instead reloads the whole decoder.
        if (g.name == "lm_head") return 10000;
        if (g.name.find("llm_decode_") == 0 || g.name.find("llm_prefill_") == 0) return 100000 - g.start;
        return 0;
    }
    void restorePolicy() {
        const int graphs = configured ? std::max(1, options.maxResidentGraphs) : 1;
        const size_t budget = configured && options.incrementalKv ? options.persistentKvBytes : 0;
        effectiveGraphs = graphs;
        effectiveKvBytes = budget;
    }
    void evictOne() {
        auto victim = std::min_element(resident.begin(), resident.end(), [](const auto& a, const auto& b) {
            return a.second->priority != b.second->priority ? a.second->priority < b.second->priority :
                   a.second->used < b.second->used;
        });
        resident.erase(victim);
    }
    size_t residentBytes() const {
        size_t bytes = 0;
        for (const auto& item : resident) bytes += item.second->modelBytes;
        return bytes;
    }
    bool backoff(const Graph& g, const std::string& reason) {
        if (options.keepResident) return false;
        // Every retry removes a model or the pool, bounding recovery attempts.
        // A failed larger working set must not also discard the KV optimization
        // or poison all subsequent requests/phases with single-model residency.
        if (!resident.empty()) {
            effectiveGraphs = std::max(1, std::min(effectiveGraphs, int(resident.size())));
            evictOne();
        } else if (!kvBuffers.empty()) {
            kvBuffers.clear(); kvBytes = 0; effectiveKvBytes = 0;
        } else return false;
        if (diagnosticsEnabled()) log("[FULL_NPU] graph=" + g.name + " level=cache_backoff reason={" + reason + "}" +
                     " max_graphs=" + std::to_string(effectiveGraphs) +
                     " persistent_kv_bytes=" + std::to_string(kvBytes) +
                     " kv_budget_bytes=" + std::to_string(effectiveKvBytes) + "; retrying_after_release");
        return true;
    }

#ifdef KIRIN_NNRT_ONLY
    std::set<std::string> preferBuffer;
    X90HiAi pcApi;
    std::string apiStatus;
#ifdef KIRIN_X90_W4A16
    DeviceGraph* loadW4A16(const Graph& g, std::string& error, bool cacheKv) {
        const auto start = Clock::now();
        X90W4A16::Record r{};
        auto* payload = X90W4A16::find(x90_w4a16_begin, x90_w4a16_length, g.name, r);
        OfflineBuffer input, output;
        const char* reason = nullptr;
        if (!payload || !options.keepResident || !g.weightDir.empty()) {
            reason = "missing_or_invalid_record";
        } else if (!input.map(g.path, r.originalSize)) {
            reason = "source_map_or_size";
        } else {
            output.size = r.size;
            output.data = mmap(nullptr, output.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            reason = output.data == MAP_FAILED
                         ? "allocation_failed"
                         : X90W4A16::restore(r, payload, static_cast<const uint8_t*>(input.data), input.size,
                                             static_cast<uint8_t*>(output.data), output.size);
        }
        if (reason) {
            error = "step=repack_w4a16 graph=" + g.name + " reason=" + reason +
                    " expected_bytes=" + std::to_string(r.originalSize) + " output_bytes=" + std::to_string(r.size);
            if (diagnosticsEnabled()) log("[FULL_NPU] level=error " + error);
            return nullptr;
        }
        if (diagnosticsEnabled())
            log("[FULL_NPU] graph=" + g.name + " level=verified_omc original_crc=ok output_crc=ok variant=w4a16" +
                " repack_ms=" + std::to_string(elapsedMs(start)));
        return loadOnce(g, error, cacheKv, true, output.data, output.size, "w4a16");
    }
#endif
#ifdef KIRIN_X90_COMPACT
    bool preferCompact = false;
    DeviceGraph* loadCompact(const Graph& g, std::string& error, bool cacheKv) {
        X90Compact::Record r{};
        auto* payload = X90Compact::find(x90_compact_begin, x90_compact_length, g.name, r);
        if (!payload) return nullptr;
        OfflineBuffer view;
        std::string reason;
        if (!view.map(g.path, r.originalSize, true) ||
            !X90Compact::restore(r, payload, static_cast<uint8_t*>(view.data), view.size, reason)) {
            if (diagnosticsEnabled()) log("[FULL_NPU] graph=" + g.name + " level=compact_skipped reason=" +
                                          (reason.empty() ? "map_or_size" : reason));
            return nullptr;
        }
        const bool nativeIo = X90Compact::nativeIo(x90_compact_begin, x90_compact_length);
        if (diagnosticsEnabled())
            log("[FULL_NPU] graph=" + g.name + " level=verified_omc original_crc=ok output_crc=ok variant=" +
                (nativeIo ? "native_io" : "compact"));
        return loadOnce(g, error, cacheKv, true, view.data, r.size, nativeIo ? "native_io" : "compact");
    }
#endif
#endif
    DeviceGraph* load(const Graph& g, std::string& error, bool cacheKv = false) {
        auto previous = resident.find(g.name);
        if (previous != resident.end()) {
            previous->second->used = ++clock;
            return previous->second.get();
        }
#ifdef KIRIN_NNRT_ONLY
        if (!pcApi.initialized) {
            apiStatus = pcApi.resolve(hiaiLibrary);
            if (diagnosticsEnabled()) log("[FULL_NPU] " + apiStatus);
        }
#ifdef KIRIN_X90_PROBES
        if (g.probeData || g.probeBytes) {
            if (!g.probeData || !g.probeBytes || !g.weightDir.empty() || !g.path.empty() || !options.keepResident) {
                error = "step=validate_probe invalid embedded graph";
                return nullptr;
            }
            return loadOnce(g, error, cacheKv, true, g.probeData, g.probeBytes, "probe");
        }
#endif
#ifdef KIRIN_X90_W4A16
        // Embedding and paged attention have identical OMCs in both packages.
        if (options.repackW4A16 && g.name.compare(0, 3, "att") != 0 && g.name.compare(0, 1, "e") != 0)
            return loadW4A16(g, error, cacheKv);
#endif
#ifdef KIRIN_X90_COMPACT
        // Once proven usable, avoid two rejected builds on each subsequent
        // projection. Missing records and different model versions use NNRT.
        const bool compactFirst = options.keepResident && preferCompact && g.weightDir.empty();
        if (compactFirst) {
            error.clear();
            auto* alternate = loadCompact(g, error, cacheKv);
            if (alternate || (!error.empty() && !executorConstructionFailed(error))) return alternate;
            error.clear();
        }
#endif
        const bool buffer = g.weightDir.empty() && preferBuffer.count(g.path) != 0;
        auto* result = loadOnce(g, error, cacheKv, buffer);
        if (result || !g.weightDir.empty() || !executorConstructionFailed(error)) return result;
        // In PC mode an alternative load must leave every working executor intact.
        // The original buffer route also requests NPU-only options if available.
        const std::string firstError = error;
        error.clear();
        result = loadOnce(g, error, cacheKv, !buffer);
#ifdef KIRIN_X90_COMPACT
        if (!result && options.keepResident && !compactFirst && executorConstructionFailed(error)) {
            std::string compactError;
            result = loadCompact(g, compactError, cacheKv);
            if (result) {
                preferCompact = true;
                error.clear();
                return result;
            }
            if (!compactError.empty()) {
                if (!executorConstructionFailed(compactError)) {
                    error = compactError;
                    return nullptr;
                }
                error += " compact={" + compactError + "}";
            }
        }
#endif
        if (!result) {
            // Do not turn an explicit memory error from the second attempt into
            // a request to try another graph family.
            if (error.find("OH_NN_MEMORY_ERROR") == std::string::npos)
                error = firstError + " alternate={" + error + "}";
            else
                error += " after={" + firstError + "}";
            return nullptr;
        }
        if (buffer) preferBuffer.erase(g.path);
        else preferBuffer.insert(g.path);
        return result;
#else
        return loadOnce(g, error, cacheKv, false);
#endif
    }

    DeviceGraph* loadOnce(const Graph& g, std::string& error, bool cacheKv, bool buffer,
                          const void* embedded = nullptr, size_t embeddedBytes = 0, const char* variant = nullptr) {
        const bool verbose = diagnosticsEnabled();
        auto trace = [&](const std::string& text) { if (diagnosticsEnabled()) log("[FULL_NPU] graph=" + g.name + " " + text); };
        const auto begin = verbose ? Clock::now() : Clock::time_point{};
        struct stat fileInfo {};
        if (!embedded && (stat(g.path.c_str(), &fileInfo) != 0 || !S_ISREG(fileInfo.st_mode) || fileInfo.st_size <= 0)) {
            error = "Offline graph file missing or empty: " + g.path;
            if (verbose) trace("level=error " + error);
            return nullptr;
        }
        InitWeights initWeights = nullptr;
        size_t modelBytes = embedded ? embeddedBytes : size_t(fileInfo.st_size), weightBytes = 0;
        std::string weightEvidence;
        if (!g.weightDir.empty()) {
            if (g.weightFiles.empty()) { error = "External weight file list is empty"; return nullptr; }
            initWeights = externalWeightApi(weightEvidence);
            if (!initWeights) {
                error = "External-weight model requires HMS_HiAIExecutor_InitWeights; symbol lookup failed; " + weightEvidence;
                if (verbose) trace("level=error " + error);
                return nullptr;
            }
            for (const auto& name : g.weightFiles) {
                const auto path = g.weightDir + "/" + name;
                struct stat weights {};
                if (stat(path.c_str(), &weights) != 0 || !S_ISREG(weights.st_mode) || weights.st_size <= 0 ||
                    uint64_t(weights.st_size) > std::numeric_limits<size_t>::max() - modelBytes) {
                    error = "External weight file missing, empty or oversized: " + path;
                    if (verbose) trace("level=error " + error);
                    return nullptr;
                }
                modelBytes += size_t(weights.st_size); weightBytes += size_t(weights.st_size);
            }
        } else if (!g.weightFiles.empty()) { error = "External weight directory is missing"; return nullptr; }
        if (!options.keepResident && modelBytes > options.residentModelBytes) {
            error = "Offline graph exceeds the configured model-file budget: " + g.path;
            if (verbose) trace("level=error " + error);
            return nullptr;
        }
        // Reserve room before Build in bounded mode. Keep frequently reused LLM stages/head;
        // a pure LRU cache thrashes on a decoder cycle larger than its budget.
        while (!options.keepResident && !resident.empty() && (resident.size() >= size_t(effectiveGraphs) ||
               residentBytes() + modelBytes > options.residentModelBytes)) {
            evictOne();
        }
        const auto residentBeforeLoad = resident.size();
        auto traceLoadFailure = [&] {
            if (verbose && diagnosticsEnabled()) {
                trace("level=error reason={" + error + "} file_bytes=" + std::to_string(fileInfo.st_size) +
                      " external_weight_bytes=" + std::to_string(weightBytes) +
                      " resident_models=" + std::to_string(residentBeforeLoad) + resourceSnapshot() +
                      (weightEvidence.empty() ? "" : " " + weightEvidence));
            }
        };
#ifndef KIRIN_NNRT_ONLY
        auto compatibility = HMS_HiAICompatibility_CheckFromFile(g.path.c_str());
        if (compatibility != HIAI_COMPATIBILITY_COMPATIBLE) {
            error = "Offline graph incompatible with this device: " + g.name +
                    " compatibility=" + std::to_string(int(compatibility));
            traceLoadFailure();
            return nullptr;
        }
#endif
        size_t deviceId = 0; bool selected = false; const size_t* ids = nullptr; uint32_t count = 0;
        if (OH_NNDevice_GetAllDevicesID(&ids, &count) == OH_NN_SUCCESS && ids)
            for (uint32_t i = 0; i < count; ++i) {
                const char* name = nullptr;
                if (OH_NNDevice_GetName(ids[i], &name) == OH_NN_SUCCESS && name && std::string(name) == "HIAI_F") {
                    deviceId = ids[i]; selected = true; break;
                }
            }
        if (!selected) { error = "HIAI_F NPU device not found"; return nullptr; }
        OH_NNCompilation* compilation = nullptr;
#ifdef KIRIN_NNRT_ONLY
        const std::string source = variant ? variant : buffer ? "buffer" : "file";
        if (verbose) {
            trace("level=prepare source=" + source + " device=HIAI_F device_id=" + std::to_string(deviceId) +
                  " bytes=" + std::to_string(modelBytes) + " resident=" + std::to_string(residentBeforeLoad) +
                  " resident_file_bytes=" + std::to_string(residentBytes()));
        }
        OfflineBuffer mapping;
        if (embedded) {
            compilation = OH_NNCompilation_ConstructWithOfflineModelBuffer(embedded, embeddedBytes);
        } else if (buffer) {
            if (!mapping.map(g.path, modelBytes)) {
                error = "cannot map offline model: " + g.name;
                traceLoadFailure();
                return nullptr;
            }
            compilation = OH_NNCompilation_ConstructWithOfflineModelBuffer(mapping.data, mapping.size);
        } else
#endif
        {
            compilation = OH_NNCompilation_ConstructWithOfflineModelFile(g.path.c_str());
        }
        if (!compilation) {
            error = "step=OH_NNCompilation_ConstructWithOfflineModel" + std::string(buffer ? "Buffer" : "File") +
                    " result=nullptr graph=" + g.name;
            traceLoadFailure();
            return nullptr;
        }
        const char* step = "OH_NNCompilation_SetDevice";
        auto ret = OH_NNCompilation_SetDevice(compilation, deviceId);
        double buildMs = 0, weightMs = 0;
        auto bandRet = OH_NN_SUCCESS;
#ifdef KIRIN_NNRT_ONLY
        std::string configuration = "options=nnrt";
        if (ret == OH_NN_SUCCESS && buffer) {
            configuration = pcApi.configure(compilation);
            if (verbose) trace("level=configure source=" + source + " " + configuration);
        }
#else
        HiAI_ExecuteDevice order[] = {HiAI_ExecuteDevice::HIAI_EXECUTE_DEVICE_NPU};
        if (ret == OH_NN_SUCCESS) {
            step = "HMS_HiAIOptions_SetModelDeviceOrder";
            ret = HMS_HiAIOptions_SetModelDeviceOrder(compilation, order, 1);
        }
        if (ret == OH_NN_SUCCESS) {
            step = "HMS_HiAIOptions_SetFallbackMode";
            ret = HMS_HiAIOptions_SetFallbackMode(compilation, HIAI_FALLBACK_DISABLED);
        }
#endif
        if (ret == OH_NN_SUCCESS) {
#ifndef KIRIN_NNRT_ONLY
            // Match the existing working ViT executor. Bandwidth preference is
            // advisory there too; it must not replace a Build failure/success.
            bandRet = HMS_HiAIOptions_SetBandMode(compilation, HIAI_BANDMODE_NORMAL);
#endif
            step = "OH_NNCompilation_Build";
            const auto buildBegin = verbose ? Clock::now() : Clock::time_point{};
            ret = OH_NNCompilation_Build(compilation);
            if (verbose) buildMs = elapsedMs(buildBegin);
        }
        if (ret != OH_NN_SUCCESS) {
            error = "step=" + std::string(step) + " ret=" + returnCode(ret) + " path=" + g.path;
#ifdef KIRIN_NNRT_ONLY
            error += " source=" + source + " " + configuration;
#endif
            OH_NNCompilation_Destroy(&compilation);
            if (std::string(step) == "OH_NNCompilation_Build" &&
                (ret == OH_NN_FAILED || ret == OH_NN_MEMORY_ERROR) && backoff(g, error)) {
                error.clear(); return loadOnce(g, error, cacheKv, buffer);
            }
            traceLoadFailure();
            return nullptr;
        }
        std::unique_ptr<DeviceGraph> device(new DeviceGraph);
        const auto executorBegin = verbose ? Clock::now() : Clock::time_point{};
        device->executor = OH_NNExecutor_Construct(compilation);
        const double executorMs = verbose ? elapsedMs(executorBegin) : 0;
        if (initWeights) device->compilation = compilation;
        else OH_NNCompilation_Destroy(&compilation);
        if (!device->executor) {
            error = "step=OH_NNExecutor_Construct result=nullptr path=" + g.path;
#ifdef KIRIN_NNRT_ONLY
            if (buffer && pcApi.check) {
                const auto verdict = pcApi.check(embedded ? embedded : mapping.data, modelBytes);
                error += " compatibility=" + std::to_string(verdict);
                if (verbose) trace("level=compatibility source=" + source + " result=" + std::to_string(verdict));
            } else if (buffer) error += " compatibility=unavailable";
            error += " source=" + source + " build=ok resident=" + std::to_string(residentBeforeLoad);
            error += " " + configuration + " " + apiStatus;
            if (verbose) trace("level=construct_failed source=" + source + " build=ok build_ms=" +
                               std::to_string(buildMs) + " executor_construct_ms=" + std::to_string(executorMs) +
                               " resident=" + std::to_string(residentBeforeLoad) + resourceSnapshot());
#endif
            device.reset();
            if (backoff(g, error)) { error.clear(); return loadOnce(g, error, cacheKv, buffer); }
            traceLoadFailure();
            return nullptr;
        }
        if (initWeights) {
            const auto weightBegin = verbose ? Clock::now() : Clock::time_point{};
            ret = initWeights(device->executor, g.weightDir.c_str());
            if (verbose) weightMs = elapsedMs(weightBegin);
            if (ret != OH_NN_SUCCESS) {
                error = "step=HMS_HiAIExecutor_InitWeights ret=" + returnCode(ret) + " directory=" + g.weightDir;
                device.reset();
                if ((ret == OH_NN_MEMORY_ERROR || ret == OH_NN_FAILED) && backoff(g, error)) {
                    error.clear(); return loadOnce(g, error, cacheKv, buffer);
                }
                traceLoadFailure();
                return nullptr;
            }
        }
        size_t incrementalKvBytes = 0;
        int unknownKvFormats = 0;
        const auto tensorsBegin = verbose ? Clock::now() : Clock::time_point{};
        for (bool input : {true, false}) {
            size_t count = 0;
            ret = input ? OH_NNExecutor_GetInputCount(device->executor, &count) : OH_NNExecutor_GetOutputCount(device->executor, &count);
            if (ret != OH_NN_SUCCESS || !count) { error = "Cannot query NNRT port count"; return nullptr; }
            auto& tensors = input ? device->inputs : device->outputs;
            for (size_t i = 0; i < count; ++i) {
                NN_TensorDesc* desc = input ? OH_NNExecutor_CreateInputTensorDesc(device->executor, i) : OH_NNExecutor_CreateOutputTensorDesc(device->executor, i);
                Tensor tensor; const char* name = nullptr; OH_NN_DataType type = OH_NN_UNKNOWN;
                int32_t* dims = nullptr; size_t rank = 0, bytes = 0;
                bool valid = desc && OH_NNTensorDesc_GetName(desc, &name) == OH_NN_SUCCESS && name &&
                    OH_NNTensorDesc_GetDataType(desc, &type) == OH_NN_SUCCESS &&
                    OH_NNTensorDesc_GetShape(desc, &dims, &rank) == OH_NN_SUCCESS && dims && rank &&
                    OH_NNTensorDesc_GetByteSize(desc, &bytes) == OH_NN_SUCCESS;
                if (valid) {
                    tensor.port.name = name; tensor.port.shape.assign(dims, dims + rank);
                    if (type == OH_NN_FLOAT32) tensor.port.dtype = DType::F32;
                    else if (type == OH_NN_FLOAT16) tensor.port.dtype = DType::F16;
                    else if (type == OH_NN_INT8) tensor.port.dtype = DType::I8;
                    else if (type == OH_NN_INT32) tensor.port.dtype = DType::I32;
                    else valid = false;
                    valid = valid && tensor.port.elements() && bytes == tensor.port.elements() * elementSize(tensor.port.dtype);
                }
                if (valid) {
                    std::string cacheKey;
                    if (input && cacheKv && options.incrementalKv) {
                        for (const auto& logical : g.inputs) {
                            const auto& name = logical.name;
                            bool kv = name.find("past_key_") == 0 || name.find("past_value_") == 0 ||
                                      name.find("sink_key_") == 0 || name.find("sink_value_") == 0 ||
                                      name.find("recent_key_") == 0 || name.find("recent_value_") == 0;
                            if (kv && logical.shape.size() == 4 && named(tensor.port.name, name)) {
                                tensor.incremental = true;
                                if (verbose) incrementalKvBytes += bytes;
                                OH_NN_Format format{};
                                auto formatRet = OH_NNTensorDesc_GetFormat(desc, &format);
                                if (formatRet == OH_NN_SUCCESS && effectiveKvBytes) {
                                    auto canonical = tensor.port; canonical.name = name;
                                    cacheKey = std::to_string(deviceId) + " format=" + std::to_string(int(format)) + " " + description(canonical);
                                } else if (verbose && formatRet != OH_NN_SUCCESS) {
                                    ++unknownKvFormats;
                                }
                                break;
                            }
                        }
                        auto found = kvBuffers.find(cacheKey);
                        if (found != kvBuffers.end()) tensor.storage = found->second;
                    }
                    if (!tensor.storage) {
                        tensor.storage = std::make_shared<TensorStorage>();
                        tensor.storage->handle = OH_NNTensor_Create(deviceId, desc);
                        if (tensor.storage->handle && !cacheKey.empty() && bytes <= effectiveKvBytes - kvBytes) {
                            kvBuffers[cacheKey] = tensor.storage; kvBytes += bytes;
                        }
                    }
                }
                if (desc) OH_NNTensorDesc_Destroy(&desc);
                if (!valid || !tensor.storage || !tensor.storage->handle) {
                    error = "Invalid device tensor descriptor/allocation";
#ifdef KIRIN_NNRT_ONLY
                    error += std::string(" step=") + (valid ? "OH_NNTensor_Create" : "descriptor") +
                             " port=" + std::to_string(i) + (input ? " input" : " output") +
                             " bytes=" + std::to_string(bytes);
                    traceLoadFailure();
#endif
                    device.reset();
                    if (valid && backoff(g, error)) { error.clear(); return loadOnce(g, error, cacheKv, buffer); }
                    return nullptr;
                }
                tensor.bytes = bytes; tensors.push_back(tensor);
            }
        }
        std::vector<Port> inputPorts, outputPorts;
        for (const auto& t : device->inputs) inputPorts.push_back(t.port);
        for (const auto& t : device->outputs) outputPorts.push_back(t.port);
        const bool inputsBound = bindPorts(g.inputs, inputPorts, {}, device->inputMap, error);
        if (!inputsBound || !bindPorts(g.outputs, outputPorts, g.aliases, device->outputMap, error)) {
            if (verbose && diagnosticsEnabled()) {
                std::string ports;
                for (const auto& port : inputsBound ? outputPorts : inputPorts) {
                    if (!ports.empty()) ports += ", ";
                    ports += description(port);
                }
                trace("level=error step=bind_ports direction=" + std::string(inputsBound ? "output" : "input") +
                      " reason={" + error + "} device_ports={" + ports + "}");
            }
            return nullptr;
        }
        if (verbose && diagnosticsEnabled()) {
#ifdef KIRIN_NNRT_ONLY
            const std::string ready = "level=graph_ready source=" + source + " build=ok executor=ok";
#else
            const std::string ready = "level=graph_ready cpu_fallback=disabled";
#endif
            trace(ready + " load_ms=" + std::to_string(elapsedMs(begin)) +
                  " build_ms=" + std::to_string(buildMs) + " executor_construct_ms=" + std::to_string(executorMs) +
                  " init_weights_ms=" + std::to_string(weightMs) + " prepare_tensors_ms=" + std::to_string(elapsedMs(tensorsBegin)) +
                  " file_bytes=" + std::to_string(modelBytes - weightBytes) + " external_weight_bytes=" + std::to_string(weightBytes) +
                  " resident_models=" + std::to_string(residentBeforeLoad) +
                  (options.keepResident ? " policy=keep_until_unload" : " effective_max_graphs=" + std::to_string(effectiveGraphs)) +
                  " incremental_input_bytes=" + std::to_string(incrementalKvBytes) + " persistent_pool_bytes=" + std::to_string(kvBytes) +
                  " unknown_kv_formats=" + std::to_string(unknownKvFormats) +
                  (bandRet != OH_NN_SUCCESS ? " band_mode_ret=" + returnCode(bandRet) : "") +
                  (weightEvidence.empty() ? "" : " " + weightEvidence));
        }
        device->modelBytes = modelBytes; device->used = ++clock; device->priority = priority(g);
        auto* result = device.get(); resident[g.name] = std::move(device); return result;
    }
};
} // namespace
std::unique_ptr<Backend> createNnrtBackend(Log log, std::function<bool()> debug) {
    return std::unique_ptr<Backend>(new NnrtBackend(std::move(log), std::move(debug)));
}
} // namespace KirinFullNpu
