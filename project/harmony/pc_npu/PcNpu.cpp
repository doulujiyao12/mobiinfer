#include "mobi_pc_npu.h"
#include "X90Graph.hpp"
#include "X90W4A8.hpp"
#include "Utf8Stream.hpp"
#include "PcImage.hpp"
#include "rapidjson/document.h"
#include "tokenizer/tokenizer.hpp"
#include <mutex>
#include <atomic>
#include <sys/stat.h>

// Keep tokenizer timing private. The phone SDK owns its own logging switch.
#ifdef __OHOS__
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

// The app's SDK already sends stderr to Runtime Logs and HiLog when Debug is on.
// Keep this bounded to graph transitions and failures. Do not log prompts or output.
void trace(const std::string& message) {
    std::fprintf(stderr, "[PC-NPU] %s\n", message.c_str());
}

class Device final : public Backend {
public:
    std::unique_ptr<Backend> nn;
    uint64_t request = 0;
    std::string diagnostic, rejected;
    bool traceLoad = false;
    size_t loads = 0, hits = 0;
    void beginAttempt() {
        loads = hits = 0;
        diagnostic.clear();
        rejected.clear();
    }
    bool stopped() const { return request && requests().cancelled == request; }
    bool probe(const Graph& g, std::string& error) override {
        traceLoad = true;
        bool ok = nn->probe(g, error);
        traceLoad = false;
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
        bool ok = nn->run(g, inputs, outputs, error);
        traceLoad = false;
        if (!ok) {
            if (executorConstructionFailed(error))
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
        device.nn.reset();
        prefillTile = X90W4::kTile;
        root.clear();
        Buffer().swap(lastImage);
    }

    bool load(const std::string& config, std::string& message) {
        unload();
        auto slash = config.rfind('/');
        if (slash == std::string::npos || config.substr(slash) != "/config.json") {
            message = "expected a path to config.json";
            return false;
        }
        std::ifstream input(config);
        std::string json((std::istreambuf_iterator<char>(input)), {});
        rapidjson::Document doc;
        doc.Parse(json.c_str());
        if (!doc.IsObject() || !doc.HasMember("format") || !doc["format"].IsString() ||
            std::strcmp(doc["format"].GetString(), "kirin_x90_paged_w4a8_v1") != 0) {
            message = "select the Kirin X90 paged W4A8 model";
            return false;
        }
        mode = doc.HasMember("decode") && doc["decode"].IsString() ? doc["decode"].GetString() : "mtp";
        if (mode != "mtp" && mode != "block" && mode != "mtp1" && mode != "lookup" && mode != "greedy") {
            message = "unsupported decode mode";
            return false;
        }
        root = config.substr(0, slash);
        if (!files(root, message))
            return false;
        // The published config still contains the legacy 2048 MiB file budget.
        // The PC application loads on demand and keeps all working graphs.
        trace("load runtime=x90-resident-v2 mode=" + mode + " policy=keep_until_unload");
        device.nn = createNnrtBackend(trace, [this] { return device.traceLoad; });
        if (!device.nn) {
            message = "NNRT unavailable";
            return false;
        }
        BackendOptions options;
        options.keepResident = true;
        options.incrementalKv = false;
        device.nn->configure(options);
        Graph probe;
        if (!loadGraph(root, "e0", probe, true) || !device.probe(probe, message)) {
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

    bool infer(const MobiRequestV1& r, std::string input, std::string& answer) {
        if (r.operation == MOBI_LOAD)
            return load(input, answer);
        if (!tok) {
            answer = "no PC-NPU model loaded";
            return false;
        }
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
            pending += tok->decode(id);
            flush(false);
        };
        const size_t length = ids.size();
        int limit = r.operation == MOBI_PROFILE ? 32 : r.max_new_tokens > 0 ? r.max_new_tokens : 768;
        int tile = prefillTile;
        std::string tried;
        for (;;) {
            device.beginAttempt();
            const std::string decode = tile == 1 && mode != "greedy" ? "block" : mode;
            trace("request=" + std::to_string(r.request_id) + " prompt_tokens=" + std::to_string(length) +
                  " prefill_rows=" + std::to_string(mode == "greedy" ? 1 : tile) + " decode=" + decode);
            // Each attempt owns fresh recurrent, KV and draft state. Do not replay
            // an already streamed prefix, cancellations or numerical/runtime errors.
            bool ok = X90W4::Runner(device, root, tile).generateTokens(ids, vision, limit, decode, emit);
            if (device.stopped())
                return true;
            if (ok) {
                prefillTile = tile;
                break;
            }
            const auto& failed = device.rejected;
            const bool target =
                failed.size() == 3 && failed[1] >= '0' && failed[1] <= '5' && (failed[2] == 'a' || failed[2] == 'b');
            const char family = tile == X90W4::kTile ? 'p' : tile == 4 ? 'v' : 'd';
            if (generated || mode == "greedy" || !target || failed.front() != family) {
                answer =
                    device.diagnostic.empty() ? "graph execution failed or model ports mismatch" : device.diagnostic;
                if (!tried.empty())
                    answer += " after " + tried;
                return false;
            }
            tried += (tried.empty() ? "" : " -> ") + failed;
            if (tile == 1) {
                answer = "OH_NNExecutor_Construct failed on " + tried;
                // Compare small W4A8 and attention graphs without evicting any loaded executors.
                for (const auto* name : {"p0b", "att1"}) {
                    if (device.stopped())
                        return true;
                    Graph graph;
                    std::string error;
                    bool ready = loadGraph(root, name, graph, true) && device.probe(graph, error);
                    answer += " " + std::string(name) + (ready ? "=ok" : "=failed");
                }
                trace(answer);
                return false;
            }
            tile = tile == X90W4::kTile ? 4 : 1;
            trace("retry failed=" + failed + " next_prefill_rows=" + std::to_string(tile));
        }
        flush(true);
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
