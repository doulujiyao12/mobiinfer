#include "mobi_pc_npu.h"
#include "X90Graph.hpp"
#include "X90W4A8.hpp"
#include "Utf8Stream.hpp"
#include "PcImage.hpp"
#include "PcControls.hpp"
#include "PcQuality.hpp"
#include "rapidjson/document.h"
#include "tokenizer/tokenizer.hpp"
#include <mutex>
#include <atomic>
#include <deque>
#include <set>
#include <sys/stat.h>

// Keep tokenizer timing private. The phone SDK owns its own logging switch.
#ifdef __OHOS__
#include <hilog/log.h>
extern "C" int MNNInferenceDebugLoggingEnabled(void) {
    return 0;
}
#endif

namespace {
using Tokenizer = MNN::Transformer::Tokenizer;
const char* const kVision = "<|vision_start|><|image_pad|><|vision_end|>";

struct Requests {
    std::atomic<uint64_t> serial{0}, active{0}, cancelled{0};
    std::atomic<uint32_t> operation{0};
    std::atomic<bool> running{false};
};
Requests& requests() {
    static Requests state;
    return state;
}

uint64_t reserve(uint32_t operation) {
    auto& r = requests();
    uint64_t id = ++r.serial, empty = 0;
    if (!r.active.compare_exchange_strong(empty, id))
        return 0;
    r.operation = operation;
    return id;
}
void abandon(uint32_t, uint64_t id) {
    if (id)
        requests().active.compare_exchange_strong(id, 0);
}
int cancel(uint32_t op) {
    auto& r = requests();
    auto id = r.active.load();
    if (!id || r.operation != op)
        return 0;
    r.cancelled = id;
    return 1;
}
int busy() {
    return requests().active != 0 || requests().running;
}

// Failed auto-loads can precede the app's stderr capture. Keep a bounded
// snapshot per load, including the first target and the latest failure.
struct Diagnostics {
    std::mutex mutex;
    std::deque<std::string> lines;

    void add(const std::string& line) {
        std::string safe = line.substr(0, 2048);
        for (const char* key : {"path=", "device_id="}) {
            size_t pos = 0;
            while ((pos = safe.find(key, pos)) != std::string::npos) {
                pos += std::strlen(key);
                safe.replace(pos, safe.find_first_of(" }\n", pos) - pos, "<hidden>");
            }
        }
        std::lock_guard<std::mutex> guard(mutex);
        if (line.find("load runtime=") == 0)
            lines.clear();
        if (lines.size() == 320)
            lines.erase(lines.begin() + 40);
        lines.emplace_back("[PC-NPU] " + safe + "\n");
    }
};
Diagnostics& diagnostics() {
    static Diagnostics state;
    return state;
}

void trace(const std::string& message) {
    // The phone SDK's [FULL_NPU] observer has no PC model config or RunSync events.
    const char* line = message.c_str();
    if (message.compare(0, 11, "[FULL_NPU] ") == 0)
        line += 11;
    diagnostics().add(line);
    std::fprintf(stderr, "[PC-NPU] %s\n", line);
}

class Device final : public Backend {
public:
    PcQuality::Check quality;
    bool testing = false;
    std::string evidence;
    int checks = 0;
    double hotMs = 0;
    size_t hotCalls = 0;
    double familyMs[26] = {};
    std::unique_ptr<Backend> nn;
    uint64_t request = 0;
    std::string diagnostic, rejected;
    std::set<std::string> pendingFirstRun;
    bool traceLoad = false;
    size_t loads = 0, hits = 0;
    void beginAttempt() {
        loads = hits = 0;
        checks = 0;
        hotCalls = 0;
        hotMs = 0;
        std::fill_n(familyMs, 26, 0.);
        evidence.clear();
        diagnostic.clear();
        rejected.clear();
    }
    bool stopped() const { return request && requests().cancelled == request; }
    bool probe(const Graph& g, std::string& error) override {
        traceLoad = true;
        bool ok = nn->probe(g, error);
        traceLoad = false;
        if (ok)
            pendingFirstRun.insert(g.name);
        trace("probe=" + g.name + (ok ? " ok" : " failed " + error));
        return ok;
    }
    void release() override { nn->release(); }
    void releaseGraphs() override { nn->releaseGraphs(); }
    bool run(const Graph& g, const std::vector<View>& inputs, Buffers& outputs, std::string& error) override {
        if (stopped()) {
            error = "cancelled";
            return false;
        }
        traceLoad = !nn->isResident(g.name);
        if (traceLoad)
            ++loads;
        else
            ++hits;
        traceLoad = traceLoad || pendingFirstRun.count(g.name);
        const auto start = std::chrono::steady_clock::now();
        bool ok = nn->run(g, inputs, outputs, error);
        if (!traceLoad) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            hotMs += ms;
            if (testing) {
                const char key = g.name.compare(0, 11, "llm_decode_") == 0 ? g.name[11] : g.name[0];
                if (key >= 'a' && key <= 'z')
                    familyMs[key - 'a'] += ms;
            }
            ++hotCalls;
        }
        if (ok && traceLoad) {
            pendingFirstRun.erase(g.name);
            trace("graph=" + g.name + " level=run_ok");
        }
        traceLoad = false;
        if (ok && quality.enabled) {
            std::string record;
            const bool valid = quality.inspect(g, inputs, outputs, record);
            quality.failed |= !valid;
            if (!record.empty() || !valid) {
                ++checks;
                record = "graph=" + g.name + " quality=" + (valid ? "ok" : "mismatch") + record;
                trace(record);
                if (testing && evidence.size() < 8192)
                    evidence += record + "\n";
            }
            if (!valid && !testing) {
                ok = false;
                error = "step=check_numeric " + record;
                rejected = g.name.find("llm_decode_") == 0 ? g.name.substr(11) : g.name;
            }
        }
        if (!ok) {
            const bool runFailure = error.find("step=OH_NNExecutor_RunSync ") == 0;
            if (runFailure) {
                const auto now = std::chrono::system_clock::now().time_since_epoch();
                error += " call_ms=" + std::to_string(std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start).count()) +
                         " unix_ms=" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
            }
            if (executorConstructionFailed(error) ||
                (runFailure && !testing && quality.enabled && PcControls::field(error, "ret") == "OH_NN_FAILED(1)"))
                rejected = g.name.find("llm_decode_") == 0 ? g.name.substr(11) : g.name;
            diagnostic = g.name + " " + error;
            trace("graph_failed=" + diagnostic);
            return false;
        }
        return true;
    }
};

bool regular(const std::string& path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

bool files(const std::string& root, std::string& message) {
    std::vector<std::string> names = {"vision", "ma", "mb", "mp"};
    for (int m : X90W4::kWidths)
        names.push_back("att" + std::to_string(m));
    for (const char* s : {"e", "h", "f"})
        for (int i = 0; i < 4; ++i)
            names.push_back(s + std::to_string(i));
    for (const char* s : {"p", "v", "d"})
        for (int i = 0; i < 6; ++i)
            for (const char* end : {"a", "b"})
                names.push_back(s + std::to_string(i) + end);
    for (const auto& name : names) {
        Graph g;
        if (!loadGraph(root, name, g, true) || !regular(g.path)) {
            message = "missing graph or bad ports: " + name;
            return false;
        }
    }
    for (const auto* file : {"tokenizer.mtok", "vision/cosine.bin", "vision/sine.bin", "vision/mask.bin"})
        if (!regular(root + "/" + file)) {
            message = std::string("missing ") + file;
            return false;
        }
    return true;
}

struct Session {
    std::mutex mutex;
    std::string root, mode, agent;
    Device device;
    int prefillTile = X90W4::kTile;
    bool useW4A16 = false;
    std::unique_ptr<Tokenizer> tok;
    std::vector<std::string> turns;
    Buffer lastImage;
    std::string restoredImage;

    void reset() {
        turns.clear();
        agent.clear();
        lastImage.clear();
        restoredImage.clear();
    }
    void unload() {
        reset();
        tok.reset();
        device.quality.begin(false, {});
        device.beginAttempt();
        device.nn.reset();
        device.pendingFirstRun.clear();
        device.request = 0;
        prefillTile = X90W4::kTile;
        root.clear();
        Buffer().swap(lastImage);
    }

    void controls(std::string& summary) {
#ifdef KIRIN_X90_PROBES
        // These tiny, synthetic graphs run only after the real target widths
        // have failed. Never execute a probe in a successful inference path.
        using namespace PcControls;
        const Control checks[] = {
            {"w4a8", x90_w4a8_model, x90_w4a8_model_size, x90_w4a8_x, x90_w4a8_y, 256, "projection"},
            {"w4a16", x90_w4a16_model, x90_w4a16_model_size, x90_w4a16_x, x90_w4a16_y, 256, "projection"},
            {"mixed", x90_mixed_model, x90_mixed_model_size, x90_mixed_x, x90_mixed_y, 240, "slice"},
        };
        for (const auto& control : checks) {
            if (useW4A16 && std::strcmp(control.name, "w4a16") != 0)
                continue;
            if (device.stopped())
                break;
            std::string details;
            auto result = check(device, control, details);
            summary += " " + std::string(control.name) + "=" + result;
            trace("control=" + std::string(control.name) + " result=" + result + " " + details);
        }
#endif
        // Single projection, small multi-projection, attention and embedding controls.
        for (const auto* name : {"h0", "mp", "p0b", "att1", "e0"}) {
            if (device.stopped())
                break;
            Graph graph;
            std::string error;
            bool parsed = loadGraph(root, name, graph, true);
            bool ready = parsed && device.probe(graph, error);
            summary += " " + std::string(name) + "=" + (ready ? "ok" : parsed ? PcControls::stage(error) : "bad_ports");
        }
        trace("diagnosis=" + summary);
    }

    bool prepareTarget(std::string& message) {
        // Construct the first projection before loading any embeddings. Keep
        // exactly the scheduler's names so that successful probes are reused.
        std::string tried, evidence;
        for (int rows : {X90W4::kTile, 4, 1}) {
            if (mode == "greedy" && rows != 1)
                continue;
            const bool mtp = rows != 1 && (mode == "mtp" || mode == "mtp1");
            const char* name = rows == X90W4::kTile ? "p0a" : rows == 4 ? "v0a" : "d0a";
            Graph graph;
            if (!loadGraph(root, name, graph, true)) {
                message = std::string("bad ports: ") + name;
                return false;
            }
            if (rows == 1 || (rows == 4 && mtp))
                graph.name = "llm_decode_" + graph.name;
            std::string error;
            if (device.probe(graph, error)) {
                prefillTile = rows;
                trace("preflight=ok scope=construct_only prefill_rows=" + std::to_string(rows));
                return true;
            }
            if (!executorConstructionFailed(error)) {
                message = graph.name + " " + error;
                return false;
            }
            if (tried.empty()) {
                for (const auto* key : {"hiai_version", "compatibility", "resident"}) {
                    const auto value = PcControls::field(error, key);
                    if (!value.empty())
                        evidence += " " + std::string(key) + "=" + value;
                }
            }
            tried += (tried.empty() ? "" : " -> ") + std::string(name);
        }
        message = "OH_NNExecutor_Construct failed before embedding on " + tried + evidence;
        message += useW4A16 ? " activation=w4a16" : " activation=w4a8";
        controls(message);
#ifdef __OHOS__
        // This summary has graph IDs, SDK status and counters only. Emit it
        // even when the app's optional stderr capture is off.
        OH_LOG_Print(LOG_APP, LOG_ERROR, 0x0000, "MobiPcNpu", "x90-resident-v8 %{public}s", message.c_str());
#endif
        return false;
    }

    bool load(const std::string& config, std::string& message) {
        unload();
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        trace("load runtime=x90-resident-v8 policy=keep_until_unload unix_ms=" +
              std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now).count()));
        auto slash = config.rfind('/');
        if (slash == std::string::npos || config.substr(slash) != "/config.json") {
            message = "expected a path to config.json";
            return false;
        }
        std::ifstream input(config);
        std::string json((std::istreambuf_iterator<char>(input)), {});
        rapidjson::Document doc;
        doc.Parse(json.c_str());
        const std::string format = doc.IsObject() && doc.HasMember("format") && doc["format"].IsString()
                                       ? doc["format"].GetString() : "";
        const bool direct = format == "kirin_x90_paged_w4a16_v1";
        if (!direct && format != "kirin_x90_paged_w4a8_v1") {
            message = "select the Kirin X90 paged W4A16 or W4A8 model";
            return false;
        }
#ifdef KIRIN_X90_W4A16
        constexpr bool canRepack = true;
#else
        constexpr bool canRepack = false;
#endif
        useW4A16 = direct || canRepack;
        if (doc.HasMember("activation_bits")) {
            const auto& bits = doc["activation_bits"];
            if (!bits.IsInt() || (bits.GetInt() != 8 && bits.GetInt() != 16) ||
                (direct && bits.GetInt() != 16) || (!direct && !canRepack && bits.GetInt() == 16)) {
                message = "activation_bits incompatible with X90 package or plugin";
                return false;
            }
            useW4A16 = bits.GetInt() == 16;
        }
        mode = doc.HasMember("decode") && doc["decode"].IsString() ? doc["decode"].GetString() : "mtp";
        // v1 downloads preset MTP. On X90 W4A16, each verification also
        // transfers four recurrent snapshots per layer. Default to one row.
        if (useW4A16 && mode == "mtp")
            mode = "block";
        if (doc.HasMember("pc_decode") && doc["pc_decode"].IsString())
            mode = doc["pc_decode"].GetString();
        if (mode != "mtp" && mode != "block" && mode != "mtp1" && mode != "lookup" && mode != "greedy") {
            message = "unsupported decode mode";
            return false;
        }
        root = config.substr(0, slash);
        if (!files(root, message))
            return false;
#ifdef KIRIN_X90_COMPACT
        constexpr const char* compact = "enabled";
#else
        constexpr const char* compact = "disabled";
#endif
        trace("mode=" + mode + " activation=" + (useW4A16 ? "w4a16" : "w4a8") +
              " weights=" + (direct ? "direct" : useW4A16 ? "repack_w4a8" : "original") + " alternate=" + compact);
        device.nn = createNnrtBackend(trace, [this] { return device.traceLoad; });
        if (!device.nn) {
            message = "NNRT unavailable";
            return false;
        }
        BackendOptions options;
        // Ignore the old 2048 MiB file budget in existing PC downloads.
        options.keepResident = true;
        options.repackW4A16 = useW4A16 && !direct;
        options.incrementalKv = false;
        device.nn->configure(options);
        Graph probe;
        if (!prepareTarget(message) || !loadGraph(root, "e0", probe, true) || !device.probe(probe, message)) {
            unload();
            return false;
        }
        tok.reset(Tokenizer::createTokenizer(root + "/tokenizer.mtok"));
        if (!tok || tok->encode("<|image_pad|>") != std::vector<int>({X90W4::kImage})) {
            unload();
            message = "incompatible tokenizer";
            return false;
        }
        message = "ok";
        return true;
    }

    static void removeVision(std::string& text) {
        size_t pos;
        while ((pos = text.find(kVision)) != std::string::npos)
            text.erase(pos, std::strlen(kVision));
    }

    bool selfTest(const MobiRequestV1& r, std::string& answer);

    bool infer(const MobiRequestV1& r, std::string input, std::string& answer) {
        if (r.operation == MOBI_LOAD)
            return load(input, answer);
        if (!tok) {
            answer = "no PC-NPU model loaded";
            return false;
        }
        if (r.operation == MOBI_PC_SELF_TEST)
            return selfTest(r, answer);
        if (r.operation == MOBI_AGENT_PREFILL) {
            agent = input;
            answer = "ok: PC-NPU prefix stored";
            return true;
        }
        if (r.operation == MOBI_AGENT_RESET) {
            agent.clear();
            answer = "ok";
            return true;
        }
        const bool chat = r.operation == MOBI_CHAT, step = r.operation == MOBI_AGENT_STEP;
        if (chat && input == "/reset") {
            reset();
            answer = "reset done";
            return true;
        }
        if (r.operation == MOBI_COMPLETE_TEXT && !agent.empty()) {
            answer = "agent is active";
            return false;
        }
        if (!chat && !step && r.operation != MOBI_COMPLETE_TEXT && r.operation != MOBI_GENERATE &&
            r.operation != MOBI_PROFILE) {
            answer = "unsupported PC-NPU operation";
            return false;
        }
        if (step)
            input = agent + input;
        if (r.operation == MOBI_PROFILE) {
            auto top = input.rfind("|top=");
            if (top != std::string::npos)
                input.resize(top);
        }
        std::string image;
        if (!splitImage(input, image)) {
            answer = "PC-NPU supports one local JPEG or PNG per message";
            return false;
        }
        auto history = chat ? turns : std::vector<std::string>{};
        Buffer patches;
        if (!image.empty()) {
            if (!imagePatches(image, patches)) {
                answer = "image decode failed";
                return false;
            }
            for (auto& item : history)
                removeVision(item);
        }
        // History restoration is synchronous on the UI thread. Decode its latest image
        // here in async work, and keep the text usable if the image was removed.
        if (chat && patches.empty() && !restoredImage.empty()) {
            if (!imagePatches(restoredImage, patches)) {
                for (auto& item : history)
                    removeVision(item);
            }
        }
        std::string text;
        for (size_t i = 0; i < history.size(); ++i) {
            text += i % 2 ? "<|im_start|>assistant\n" : "<|im_start|>user\n";
            text += history[i] + "<|im_end|>\n";
        }
        if (step && input.find("<|im_start|>") != std::string::npos)
            text = input;
        else
            text += "<|im_start|>user\n" + input + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto ids = tok->encode(text);
        auto where = std::find(ids.begin(), ids.end(), X90W4::kImage);
        const Buffer* vision = nullptr;
        if (where != ids.end()) {
            vision = !patches.empty() ? &patches : chat ? &lastImage : nullptr;
            if (!vision || vision->empty() || std::count(ids.begin(), ids.end(), X90W4::kImage) != 1) {
                answer = "missing or multiple images";
                return false;
            }
            ids.insert(where, X90W4::kPatches - 1, X90W4::kImage);
        }
        device.request = r.request_id;
        if (device.stopped())
            return true;
        using Clock = std::chrono::steady_clock;
        auto begin = Clock::now(), first = begin;
        int generated = 0;
        int lastId = -1, repeat = 0, maxRepeat = 0;
        auto progress = [&](const char* phase) {
            const auto now = Clock::now();
            const double elapsed = std::chrono::duration<double>(now - first).count();
            trace(std::string("phase=") + phase + " generated=" + std::to_string(generated) +
                  " first_ms=" + std::to_string(std::chrono::duration<double, std::milli>(first - begin).count()) +
                  " decode_tokens_s=" + std::to_string(generated > 1 && elapsed > 0 ? (generated - 1) / elapsed : 0.) +
                  " max_repeat=" + std::to_string(maxRepeat) + " hot_graph_ms=" + std::to_string(device.hotMs) +
                  " hot_calls=" + std::to_string(device.hotCalls) + " checks=" + std::to_string(device.checks) +
                  " graph_loads=" + std::to_string(device.loads) + " cache_hits=" + std::to_string(device.hits));
        };
        std::string pending;
        auto flush = [&](bool finish) {
            auto piece = takeUtf8(pending, finish);
            if (piece.empty() || device.stopped())
                return;
            answer += piece;
            if (r.token)
                r.token(r.context, piece.data(), piece.size());
        };
        auto emit = [&](int id) {
            if (X90W4::stop(id) || device.stopped())
                return;
            if (!generated++)
                first = Clock::now();
            repeat = id == lastId ? repeat + 1 : 1;
            lastId = id;
            maxRepeat = std::max(maxRepeat, repeat);
            if (generated == 1 || generated % 8 == 0)
                progress("generating");
            pending += tok->decode(id);
            flush(false);
        };
        const size_t length = ids.size();
        int limit = r.operation == MOBI_PROFILE ? 32 : r.max_new_tokens > 0 ? r.max_new_tokens : 768;
        int tile = prefillTile;
        std::string tried;
        for (;;) {
            device.beginAttempt();
            device.quality.begin(useW4A16, ids);
            const std::string decode = tile == 1 && mode != "greedy" ? "block" : mode;
            trace("request=" + std::to_string(r.request_id) + " prompt_tokens=" + std::to_string(length) +
                  " prefill_rows=" + std::to_string(mode == "greedy" ? 1 : tile) + " decode=" + decode);
            // Each attempt owns fresh recurrent, KV and draft state. Do not replay
            // an already streamed prefix, cancellations or unclassified errors.
            bool ok = X90W4::Runner(device, root, tile).generateTokens(ids, vision, limit, decode, emit);
            if (device.stopped()) {
                progress("cancelled");
                return true;
            }
            if (ok) {
                prefillTile = tile;
                break;
            }
            const auto& failed = device.rejected;
            const bool target =
                failed.size() == 3 && failed[1] >= '0' && failed[1] <= '5' && (failed[2] == 'a' || failed[2] == 'b');
            const char family = tile == X90W4::kTile ? 'p' : tile == 4 ? 'v' : 'd';
            if (generated || mode == "greedy" || !target || failed.front() != family ||
                (tile == 1 && PcControls::field(device.diagnostic, "step") != "OH_NNExecutor_Construct")) {
                answer =
                    device.diagnostic.empty() ? "graph execution failed or model ports mismatch" : device.diagnostic;
                if (!tried.empty())
                    answer += " after " + tried;
                return false;
            }
            tried += (tried.empty() ? "" : " -> ") + failed;
            if (tile == 1) {
                answer = "OH_NNExecutor_Construct failed on " + tried;
                controls(answer);
                return false;
            }
            tile = tile == X90W4::kTile && !device.quality.failed ? 4 : 1;
            trace("retry failed=" + failed + " next_prefill_rows=" + std::to_string(tile) +
                  " reason=" + PcControls::stage(device.diagnostic));
        }
        flush(true);
        progress("complete");
        if (!generated || answer.empty()) {
            answer = "empty generation";
            return false;
        }
        if (chat) {
            history.push_back(input);
            history.push_back(answer);
            turns.swap(history);
            restoredImage.clear();
            if (!patches.empty())
                lastImage.swap(patches);
        }
        const auto prefill = std::chrono::duration_cast<std::chrono::microseconds>(first - begin).count();
        const auto decode = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - first).count();
        trace("done rows=" + std::to_string(mode == "greedy" ? 1 : tile) + " generated=" + std::to_string(generated) +
              " first_ms=" + std::to_string(prefill / 1000.) + " graph_loads=" + std::to_string(device.loads) +
              " cache_hits=" + std::to_string(device.hits));
        if (r.perf)
            *r.perf = {1, int(length), generated, 0, 0, prefill, decode, 0};
        if (r.operation == MOBI_PROFILE)
            answer = "PC-NPU rows=" + std::to_string(mode == "greedy" ? 1 : tile) +
                     " prompt=" + std::to_string(length) + " generated=" + std::to_string(generated) +
                     " first_ms=" + std::to_string(prefill / 1000.) +
                     " decode_tokens_s=" + std::to_string((generated - 1) * 1e6 / std::max<int64_t>(1, decode)) + "\n" +
                     answer;
        return true;
    }
};

#include "PcSelfTest.hpp"

Session& session() {
    static Session state;
    return state;
}
int execute(const MobiRequestV1* r) {
    if (!r || !r->result || (!r->input.bytes && r->input.length))
        return 0;
    auto& s = session();
    std::lock_guard<std::mutex> guard(s.mutex);
    requests().running = true;
    std::string answer;
    bool ok = s.infer(*r, std::string(r->input.bytes ? r->input.bytes : "", r->input.length), answer);
    if (r->operation == MOBI_LOAD)
        trace(ok ? "load_result=ok execution=pending" : "load_result=failed reason={" + answer + "}");
    if (!ok)
        answer = "error: PC-NPU: " + answer;
    r->result(r->context, answer.data(), answer.size());
    abandon(r->operation, r->request_id);
    requests().running = false;
    return ok;
}
void reset() {
    auto& s = session();
    std::lock_guard<std::mutex> guard(s.mutex);
    s.reset();
}
void unload() {
    auto& s = session();
    std::lock_guard<std::mutex> guard(s.mutex);
    s.unload();
}
const char* restore(const MobiString* messages, uint32_t count) {
    if ((count && !messages) || count % 2 || busy())
        return "error: busy or invalid chat history";
    auto& s = session();
    std::lock_guard<std::mutex> guard(s.mutex);
    if (!s.tok)
        return "error: model not loaded";
    std::vector<std::string> history;
    std::string image;
    size_t last = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (!messages[i].bytes)
            return "error: invalid message";
        std::string text(messages[i].bytes, messages[i].length), path;
        if (i % 2 == 0 && !splitImage(text, path))
            return "error: invalid image tag";
        if (!path.empty()) {
            if (!image.empty())
                Session::removeVision(history[last]);
            image = std::move(path);
            last = history.size();
        }
        history.push_back(std::move(text));
    }
    s.reset();
    s.turns.swap(history);
    s.restoredImage = std::move(image);
    return "ok";
}
} // namespace

extern "C" MOBI_API const MobiPcApi* mobi_pc_api_v1() {
    static const MobiPcApi api = {1, reserve, abandon, execute, cancel, busy, reset, unload, restore};
    return &api;
}

extern "C" MOBI_API void mobi_pc_logs_v1(void* context, MobiWrite write) {
    auto& state = diagnostics();
    std::string snapshot;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        if (!write) {
            state.lines.clear();
            return;
        }
        for (const auto& line : state.lines)
            snapshot += line;
    }
    write(context, snapshot.data(), snapshot.size());
}
