// Standalone X90 NNRT smoke test. Input files come from the paired host exporter.
#include "X90Graph.hpp"

static bool check(Backend& backend, const Graph& g, const std::string& directory, bool linear, int repeats) {
    Buffers in, out;
    if (linear && (g.inputs.size() != 1 || g.outputs.size() != 1 || g.inputs[0].shape.size() != 2 ||
                   g.outputs[0].shape.size() != 2 || g.inputs[0].shape[0] != g.outputs[0].shape[0] ||
                   g.inputs[0].shape[0] < 1 || g.inputs[0].shape[0] > 8))
        return false;
    const int rows = linear ? g.inputs[0].shape[0] : 1;
    for (const auto& p : g.inputs) {
        in.emplace_back(p.elements());
        if (!readFile(directory + "/" + p.name + ".bin", in.back()))
            return false;
    }
    if (!run(backend, g, in, out))
        return false;
    for (size_t i = 0; i < out.size(); ++i) {
        const auto& p = g.outputs[i];
        Buffer ref(p.elements());
        if (!readFile(directory + "/" + p.name + ".bin", ref))
            return false;
        const size_t width = ref.size() / rows;
        for (int row = 0; row < rows; ++row) {
            double diff = 0, norm = 0;
            for (size_t j = row * width; j < (row + 1) * width; ++j) {
                double d = out[i][j] - ref[j];
                diff += d * d;
                norm += double(ref[j]) * ref[j];
            }
            double relative = std::sqrt(diff / std::max(norm, linear ? 1e-24 : 1e-12));
            std::cout << g.name << " " << p.name;
            if (linear)
                std::cout << " row=" << row;
            std::cout << " relative_L2=" << relative << std::endl;
            if (!std::isfinite(relative) || relative > (linear ? 1e-4 : 0.05))
                return false;
        }
    }
    if (!repeats)
        return true;

    // Run the same resident graph. Exclude file I/O, warmup and output checks
    // from the timing, but include NNRT copies, conversion and RunSync.
    std::vector<double> samples;
    samples.reserve(repeats);
    Buffers next;
    for (int i = -3; i < repeats; ++i) {
        double ms = 0;
        if (!run(backend, g, in, next, &ms) || next != out)
            return false;
        if (i >= 0)
            samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    const double median = (samples[(repeats - 1) / 2] + samples[repeats / 2]) / 2;
    const double p95 = samples[(95 * repeats + 99) / 100 - 1];
    std::cout << g.name << " rows=" << rows << " repeats=" << repeats << " p50_ms=" << median
              << " p95_ms=" << p95 << " p50_ms_per_row=" << median / rows << std::endl;
    return true;
}

// Batch-one greedy replay with the same state update for prefill and decode.
static bool generate(Backend& backend, const std::string& root, const std::string& prompt, int limit) {
    constexpr int width = 2048, shard = 62080, capacity = 512, imageId = 248056;
    std::ifstream file(prompt);
    std::vector<int> tokens;
    int imageStart = -1, imageCount = 0;
    for (int id; file >> id;) {
        if (id < 0 || id >= 4 * shard || tokens.size() >= capacity)
            return false;
        if (id == imageId) {
            if (imageStart < 0)
                imageStart = int(tokens.size());
            if (int(tokens.size()) != imageStart + imageCount++)
                return false;
        }
        tokens.push_back(id);
    }
    if (!file.eof() || tokens.empty() || (imageCount && imageCount != 152) || limit < 1 ||
        tokens.size() + limit - 1 > capacity)
        return false;

    Buffers image;
    if (imageCount) {
        Graph graph;
        if (!loadGraph(root, "vision", graph))
            return false;
        Buffers inputs;
        for (const auto& p : graph.inputs) {
            inputs.emplace_back(p.elements());
            std::string path = p.name == "patches" ? prompt + ".patches" : graph.weightDir + "/" + p.name + ".bin";
            if (!readFile(path, inputs.back()))
                return false;
        }
        if (!run(backend, graph, inputs, image) || image.size() != 1 || image[0].size() != 152 * width)
            return false;
        backend.release();
    }
    Graph decoders[6], embed[4], heads[4];
    Buffers slots[6];
    for (int i = 0; i < 6; ++i) {
        auto& g = decoders[i];
        if (!loadGraph(root, "d" + std::to_string(i), g))
            return false;
        g.name = "llm_decode_" + std::to_string(i);
        g.start = i * 4;
        for (const auto& p : g.inputs)
            slots[i].emplace_back(p.elements());
        if (slots[i].size() != 8 || slots[i][3].size() != 2 * 511 * 256 || slots[i][4].size() != slots[i][3].size() ||
            slots[i][5].size() != 32 || slots[i][6].size() != 32 || slots[i][7].size() != capacity)
            return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (!loadGraph(root, "e" + std::to_string(i), embed[i]) || !loadGraph(root, "h" + std::to_string(i), heads[i]))
            return false;
    }

    int generated = 0;
    for (int pos = 0; pos < int(tokens.size()); ++pos) {
        int id = tokens[pos];
        Buffers result;
        Buffer hidden;
        int base = pos, row = 0, col = 0;
        if (id == imageId) {
            int patch = pos - imageStart;
            base = imageStart;
            row = patch / 8;
            col = patch % 8;
            auto begin = image[0].begin() + patch * width;
            hidden.assign(begin, begin + width);
        } else {
            if (imageCount && pos >= imageStart + imageCount)
                base -= 152 - 19;
            int32_t idx = id % shard;
            Buffer token(1);
            std::memcpy(token.data(), &idx, sizeof(idx));
            if (!run(backend, embed[id / shard], {token}, result) || result.size() != 1)
                return false;
            hidden.swap(result[0]);
        }
        for (int i = 0; i < 6; ++i) {
            auto& in = slots[i];
            in[0].swap(hidden);
            for (int j = 0; j < 32; ++j) {
                int offset = j % 3 == 1 ? row : j % 3 == 2 ? col : 0;
                double angle = (base + offset) / std::pow(1e7, j / 32.0);
                in[5][j] = std::cos(angle);
                in[6][j] = std::sin(angle);
            }
            std::fill(in[7].begin(), in[7].end(), 0.f);
            std::fill(in[7].begin() + pos, in[7].end() - 1, -10000.f);
            if (!run(backend, decoders[i], in, result) || result.size() != 5)
                return false;
            hidden.swap(result[0]);
            in[1].swap(result[1]);
            in[2].swap(result[2]);
            for (int kv = 3; kv <= 4 && pos < 511; ++kv) {
                if (result[kv].size() != 512)
                    return false;
                for (int h = 0; h < 2; ++h)
                    std::copy_n(result[kv].data() + h * 256, 256, in[kv].data() + (h * 511 + pos) * 256);
            }
        }
        if (pos + 1 < int(tokens.size()))
            continue;
        float maximum = -INFINITY;
        int best = -1;
        for (int i = 0; i < 4; ++i) {
            if (!run(backend, heads[i], {hidden}, result) || result.size() != 1 || result[0].size() != shard)
                return false;
            auto top = std::max_element(result[0].begin(), result[0].end());
            if (*top > maximum) {
                maximum = *top;
                best = i * shard + int(top - result[0].begin());
            }
        }
        std::cout << best << std::endl;
        if (++generated == limit || best == 248044 || best == 248046)
            return true;
        if (best == imageId)
            return false;
        tokens.push_back(best);
    }
    return false;
}

#include "X90W4A8.hpp"

#ifndef X90_HOST_REPLAY
#include <dlfcn.h>
#include <neural_network_runtime/neural_network_core.h>

static int devices(bool embedded) {
    const size_t* ids = nullptr;
    uint32_t count = 0;
    auto rc = OH_NNDevice_GetAllDevicesID(&ids, &count);
    bool found = false;
    std::cout << "NNRT enumeration rc=" << int(rc) << " count=" << count << std::endl;
    if (rc == OH_NN_SUCCESS && ids) {
        for (uint32_t i = 0; i < count; ++i) {
            const char* name = nullptr;
            if (OH_NNDevice_GetName(ids[i], &name) != OH_NN_SUCCESS || !name)
                continue;
            std::cout << "device=" << ids[i] << " name=" << name << std::endl;
            found |= std::string(name) == "HIAI_F";
        }
    }
    if (embedded)
        return found ? 0 : 1;
    void* library = dlopen("libhiai_foundation.so", RTLD_LAZY | RTLD_LOCAL);
    const char* symbol = "HMS_HiAIExecutor_InitWeights";
    bool weights = (library && dlsym(library, symbol)) || dlsym(RTLD_DEFAULT, symbol);
    std::cout << symbol << "=" << (weights ? "available" : "missing") << std::endl;
    if (library)
        dlclose(library);
    return found && weights ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--devices")
        return devices(false);
    if (argc == 2 && std::string(argv[1]) == "--devices-w4")
        return devices(true);
    if (argc == 4 && std::string(argv[2]) == "--decode")
        return X90W4::decode(argv[1], argv[3]) ? 0 : 1;
    if (argc < 3) {
        std::cerr << "Usage: x90_check --devices | --devices-w4 | ROOT --decode IDS | ROOT [--linear] GRAPH [GRAPH ...]"
                  << " | ROOT --bench-linear REPEATS GRAPH [GRAPH ...] | ROOT --generate IDS TOKENS MiB"
                  << " | ROOT --w4a8/--w4a16 IDS TOKENS MiB MODE | ROOT --check-w4 GRAPH [GRAPH ...]" << std::endl;
        return 2;
    }
    const bool w4 = std::string(argv[2]) == "--w4a8" || std::string(argv[2]) == "--w4a16";
    const bool embedded = std::string(argv[2]) == "--check-w4";
    const bool generateMode = w4 || std::string(argv[2]) == "--generate";
    const bool bench = std::string(argv[2]) == "--bench-linear";
    int repeats = 0;
    if (bench) {
        if (argc < 5)
            return 2;
        char* end = nullptr;
        long value = std::strtol(argv[3], &end, 10);
        if (*end || value < 1 || value > 10000)
            return 2;
        repeats = static_cast<int>(value);
    }
    auto backend =
        createNnrtBackend([](const std::string& line) { std::cerr << line << std::endl; },
                          [generateMode, bench] { return !bench && (!generateMode || std::getenv("X90_TRACE")); });
    if (generateMode) {
        if (argc != (w4 ? 7 : 6))
            return 2;
        int mib = std::atoi(argv[5]);
        if (mib < 768 || mib > 8192)
            return 2;
        const auto* keep = std::getenv("X90_KEEP_RESIDENT");
        backend->configure({w4 ? 40 : 14, size_t(mib) << 20, 0, false, w4 && keep && std::strcmp(keep, "1") == 0});
        if (w4) {
            const std::string root(argv[1]);
            if (X90W4::Runner(*backend, root).generate(argv[3], std::atoi(argv[4]), argv[6]))
                return 0;
        } else if (generate(*backend, argv[1], argv[3], std::atoi(argv[4])))
            return 0;
        std::cerr << "Generation failed. Check input IDs, context length and graph files." << std::endl;
        return 1;
    }
    backend->configure({1, size_t(1024) << 20, 0, false});
    const bool linear = bench || std::string(argv[2]) == "--linear";
    const int first = bench ? 4 : (linear || embedded ? 3 : 2);
    if (argc <= first)
        return 2;
    for (int i = first; i < argc; ++i) {
        Graph g;
        const auto directory = std::string(argv[1]) + "/" + argv[i];
        if (!loadGraph(argv[1], argv[i], g, linear || embedded) || !check(*backend, g, directory, linear, repeats)) {
            std::cerr << "Check failed for " << argv[i] << std::endl;
            return 1;
        }
        backend->release();
    }
    return 0;
}
#else
#include "X90HostReplay.hpp"

extern "C" int replay_w4a8(const char* root, const char* prompt, int limit, Forward fn, const char* mode) {
    HostReplay backend(fn);
    const std::string path(root);
    return X90W4::Runner(backend, path).generate(prompt, limit, mode) ? 0 : 1;
}

extern "C" int replay(const char* root, const char* prompt, int limit, Forward fn) {
    HostReplay backend(fn);
    return generate(backend, root, prompt, limit) ? 0 : 1;
}
#endif
