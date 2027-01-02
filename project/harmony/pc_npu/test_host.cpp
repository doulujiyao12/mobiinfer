// Host only. Replace NNRT with ONNX Runtime while using the same exported plugin ABI.
#include "mobi_pc_npu.h"
#include "X90HostReplay.hpp"
#include <cassert>
#include <set>

namespace {
thread_local Forward callback = nullptr;
// PC_TEST_REJECT=p0a,v0a simulates a service that builds but cannot
// construct those executors. This switch is absent from the OHOS binary.
class FaultReplay final : public Backend {
public:
    explicit FaultReplay(Forward fn) : replay(fn) {}
    void configure(const BackendOptions& options) override {
        assert(options.keepResident);
        if (const char* repack = std::getenv("PC_TEST_REPACK"))
            assert(options.repackW4A16 == (std::string(repack) == "1"));
    }
    void releaseGraphs() override {}
    void release() override { assert(false && "a PC request must not drop the model cache"); }
    bool isResident(const std::string& name) const override { return cached.count(name) != 0; }
    bool probe(const Graph& g, std::string& error) override { return available(g, error) && replay.probe(g, error); }
    bool run(const Graph& g, const std::vector<View>& input, Buffers& output, std::string& error) override {
        if (!available(g, error))
            return false;
        const char* failed = std::getenv("PC_TEST_RUN_FAIL");
        const auto key = g.name.find("llm_decode_") == 0 ? g.name.substr(11) : g.name;
        if (failed && (std::string(",") + failed + ",").find("," + key + ",") != std::string::npos) {
            error = "step=OH_NNExecutor_RunSync ret=OH_NN_FAILED(1) resident=" + std::to_string(cached.size());
            return false;
        }
        if (!replay.run(g, input, output, error))
            return false;
        const char* corrupt = std::getenv("PC_TEST_CORRUPT");
        if (corrupt && g.name == corrupt)
            std::fill(output[0].begin(), output[0].end(), 0.f);
        return true;
    }

private:
    bool available(const Graph& g, std::string& error) {
        if (cached.count(g.name))
            return true;
        const char* reject = std::getenv("PC_TEST_REJECT");
        std::string name = g.name.find("llm_decode_") == 0 ? g.name.substr(11) : g.name;
        if (reject && (std::string(",") + reject + ",").find("," + name + ",") != std::string::npos) {
            error = "step=OH_NNExecutor_Construct result=nullptr path=" + g.path;
            return false;
        }
        cached.insert(g.name);
        return true;
    }
    std::set<std::string> cached;
    HostReplay replay;
};

struct Response {
    std::string stream, result;
};
} // namespace

std::unique_ptr<Backend> KirinFullNpu::createNnrtBackend(Log, std::function<bool()>) {
    return std::unique_ptr<Backend>(new FaultReplay(callback));
}

extern "C" int pc_test(const char* config, const char* text, int limit, Forward fn) {
    callback = fn;
    const auto* api = mobi_pc_api_v1();
    Response response;
    MobiPerfV1 perf{};
    MobiRequestV1 r{MOBI_LOAD,
                    {config, strlen(config)},
                    "pc_npu",
                    limit,
                    0,
                    &response,
                    [](void* p, const char* s, size_t n) { static_cast<Response*>(p)->stream.append(s, n); },
                    [](void* p, const char* s, size_t n) { static_cast<Response*>(p)->result.assign(s, n); },
                    &perf};
    if (!api->execute(&r) || response.result != "ok") {
        fprintf(stderr, "Failed to load: %s\n", response.result.c_str());
        return 1;
    }
    MobiString history[] = {{"Hi", 2}, {"Hello", 5}};
    if (strcmp(api->restore(history, 2), "ok") || !strcmp(api->restore(history, 1), "ok"))
        return 2;
    api->reset();
    if (std::getenv("PC_TEST_SELF")) {
        r.operation = MOBI_PC_SELF_TEST;
        r.request_id = api->reserve(r.operation);
        if (!r.request_id || !api->cancel(r.operation) || !api->execute(&r) ||
            response.result.find("status=CANCELLED") == std::string::npos || api->busy())
            return 6;
        r.request_id = api->reserve(r.operation);
        if (!r.request_id || !api->execute(&r) || api->busy() || !response.stream.empty())
            return 7;
        printf("%s", response.result.c_str());
        api->unload();
        const bool failed = std::getenv("PC_TEST_CORRUPT") || std::getenv("PC_TEST_RUN_FAIL");
        if (std::getenv("PC_TEST_RUN_FAIL") &&
            (response.result.find("step=OH_NNExecutor_RunSync/OH_NN_FAILED(1) call_ms=") == std::string::npos ||
             response.result.find("case=isolated_ma ok result=run_finite") == std::string::npos))
            return 9;
        return response.result.find(failed ? "status=FAIL" : "status=PASS") == std::string::npos ? 8 : 0;
    }
    r.operation = MOBI_CHAT;
    r.input = {text, strlen(text)};
    r.request_id = api->reserve(r.operation);
    if (!r.request_id || !api->busy() || api->reserve(MOBI_COMPLETE_TEXT) || !api->cancel(r.operation) ||
        !api->execute(&r) || !response.result.empty() || !response.stream.empty() || api->busy())
        return 3;
    r.request_id = api->reserve(r.operation);
    if (!r.request_id || !api->execute(&r) || api->busy() || !perf.available || perf.generated_tokens < 1 ||
        response.stream.empty() || response.stream != response.result) {
        fprintf(stderr, "Failed to generate: %s\n", response.result.c_str());
        return 4;
    }
    if (std::getenv("PC_TEST_REPEAT")) {
        const auto expected = response.result;
        api->reset();
        response = {};
        r.request_id = api->reserve(r.operation);
        if (!r.request_id || !api->execute(&r) || api->busy() || response.result != expected ||
            response.stream != expected)
            return 5;
    }
    api->unload();
    printf("prompt=%d generated=%d\n%s\n", perf.prompt_tokens, perf.generated_tokens, response.result.c_str());
    return 0;
}
