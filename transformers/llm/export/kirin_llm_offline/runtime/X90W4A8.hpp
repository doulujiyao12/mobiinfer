// Included by x90_check.cpp after the shared port reader and backend invocation.
// Both the NNRT runner and the host replay execute this exact scheduler.
#pragma once
#include <unordered_map>
#include <new>
#include <functional>

namespace X90W4 {
constexpr int kWidth = 2048;
constexpr int kShard = 62080;
constexpr int kImage = 248056;
constexpr int kPatches = 152;
constexpr int kCapacity = 512;
constexpr int kConv = 3 * 6144;
constexpr int kState = 16 * 128 * 128;

static bool stop(int token) {
    return token == 248044 || token == 248046;
}

// Offsets point into a byte-level BPE table. Write token bytes verbatim, since a
// single UTF-8 character can span several tokens.
static bool decode(const std::string& root, const std::string& path) {
    std::ifstream file(root + "/vocab.bin", std::ios::binary);
    std::ifstream tokens(path);
    std::vector<uint32_t> offsets(4 * kShard + 1);
    const size_t header = offsets.size() * sizeof(uint32_t);
    if (!file.read(reinterpret_cast<char*>(offsets.data()), header) || offsets.front() != 0)
        return false;
    file.seekg(0, std::ios::end);
    if (file.tellg() != std::streamoff(header + offsets.back()))
        return false;
    int count = 0;
    for (int id; tokens >> id;) {
        if (id < 0 || id >= 4 * kShard)
            return false;
        ++count;
        if (stop(id))
            break;
        uint32_t bytes = offsets[id + 1] - offsets[id];
        char data[4096];
        if (!bytes || bytes > sizeof(data) || !file.seekg(header + offsets[id]) || !file.read(data, bytes))
            return false;
        std::cout.write(data, bytes);
    }
    std::cout << std::endl;
    return count && (tokens.good() || tokens.eof()) && std::cout.good();
}

struct Expected {
    const char* name;
    int size;
    DType dtype = DType::F32;
};

static bool matches(const std::vector<Port>& ports, std::initializer_list<Expected> expected) {
    if (ports.size() != expected.size())
        return false;
    size_t i = 0;
    for (const auto& spec : expected) {
        const auto& port = ports[i++];
        if (port.name != spec.name || port.elements() != size_t(spec.size) || port.dtype != spec.dtype)
            return false;
    }
    return true;
}

static Buffer row(const Buffer& x, int i) {
    return Buffer(x.begin() + i * kWidth, x.begin() + (i + 1) * kWidth);
}

static void appendKV(Buffer& dest, const Buffer& src, int start, int m, int keep) {
    for (int head = 0; head < 2; ++head)
        std::copy_n(src.data() + head * m * 256, keep * 256, dest.data() + (head * kCapacity + start) * 256);
}

// Only the accepted prefix enters persistent state. The layer-major snapshots
// include the three most recent *unfiltered* projections for the convolution.
static void commitRecurrent(Buffers& slots, const Buffers& pending, int m, int keep) {
    for (int layer = 0; layer < 3; ++layer) {
        const int index = layer * m + keep - 1;
        std::copy_n(pending[1].data() + index * kConv, kConv, slots[1].data() + layer * kConv);
        std::copy_n(pending[2].data() + index * kState, kState, slots[2].data() + layer * kState);
    }
}

static void commit(Buffers& slots, const Buffers& pending, int start, int m, int keep) {
    commitRecurrent(slots, pending, m, keep);
    for (int i = 3; i <= 4; ++i)
        appendKV(slots[i], pending[i], start, m, keep);
}

static void rope(Buffer& cosine, Buffer& sine, int64_t pos, int m, int64_t imageStart) {
    cosine.resize(m * 32);
    sine.resize(m * 32);
    for (int i = 0; i < m; ++i) {
        int64_t base = pos + i;
        int h = 0, w = 0;
        if (imageStart >= 0 && base >= imageStart) {
            int64_t index = base - imageStart;
            if (index < kPatches) {
                base = imageStart;
                h = index / 8;
                w = index % 8;
            } else {
                base -= kPatches - 19;
            }
        }
        for (int j = 0; j < 32; ++j) {
            const int offset = j % 3 == 1 ? h : j % 3 == 2 ? w : 0;
            double angle = (base + offset) / std::pow(1e7, j / 32.);
            cosine[i * 32 + j] = std::cos(angle);
            sine[i * 32 + j] = std::sin(angle);
        }
    }
}

#include "X90Paged.hpp"

// Legacy fixed-cache package.
static void positions(Buffer& cosine, Buffer& sine, Buffer& mask, int cached, int pos, int m, int imageStart) {
    rope(cosine, sine, pos, m, imageStart);
    mask.assign(m * 4 * (kCapacity + m), -10000.f);
    for (int i = 0; i < m; ++i) {
        for (int head = 0; head < 4; ++head) {
            float* p = mask.data() + (4 * i + head) * (kCapacity + m);
            std::fill_n(p, cached, 0.f);
            std::fill_n(p + kCapacity, i + 1, 0.f);
        }
    }
}

// Longest matching suffix, most recent match first. Never propose an image slot.
static std::vector<int> lookup(const std::vector<int>& history, int count) {
    const int64_t end = history.size();
    for (int length = std::min<int64_t>(8, end - 1); length >= 1; --length) {
        for (int64_t at = end - length - 1; at >= 0; --at) {
            if (!std::equal(history.end() - length, history.end(), history.begin() + at))
                continue;
            std::vector<int> result;
            for (int64_t j = at + length; j < end && int(result.size()) < count && history[j] != kImage; ++j) {
                result.push_back(history[j]);
                if (stop(history[j]))
                    break;
            }
            if (!result.empty())
                return result;
        }
    }
    return {};
}

class Runner {
public:
    int rounds = 0, proposed = 0, matched = 0;
    Runner(Backend& backend, const std::string& root, int prefillTile = kTile)
        : mBackend(backend), mRoot(root), mPrefillTile(prefillTile) {}

    bool generate(const std::string& file, int limit, const std::string& mode) {
        std::vector<int> ids;
        std::ifstream input(file);
        for (int id; input >> id;)
            ids.push_back(id);
        if (!input.eof())
            return false;
        return generateTokens(
            std::move(ids), nullptr, limit, mode, [](int id) { std::cout << id << std::endl; }, file);
    }

    bool generateTokens(std::vector<int> history, const Buffer* patches, int limit, const std::string& mode,
                        const std::function<void(int)>& emit, const std::string& file = {}) {
        const bool mtp = mode == "mtp" || mode == "mtp1";
        const bool lookupMode = mode == "lookup";
        if (!mtp && !lookupMode && mode != "greedy" && mode != "block")
            return false;
        mPaged = std::ifstream(mRoot + "/att1/ports.txt").good();
        int images = 0;
        if (!mPaged && history.size() > kCapacity)
            return false;
        for (size_t index = 0; index < history.size(); ++index) {
            int id = history[index];
            if (id < 0 || id >= 4 * kShard)
                return false;
            if (id == kImage) {
                if (!images)
                    mImageStart = int64_t(index);
                if (int64_t(index) != mImageStart + images++)
                    return false;
            }
        }
        const int64_t prompt = history.size();
        if (mPaged && prompt + limit - 1 > 262144)
            std::cerr << "Past the checkpoint's native 262144 positions. Long-context quality is unverified."
                      << std::endl;
        if (!prompt || limit < 1 || (!mPaged && limit > kCapacity - prompt + 1) || (images && images != kPatches) ||
            !load(mtp, mode))
            return false;

        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        if (images && !vision(file, patches))
            return false;
        Buffer previous;
        int64_t chunks = 0;
        for (int64_t pos = 0; pos < prompt;) {
            const int m = mode == "greedy" ? 1 : mPaged ? kPage : 4;
            const int take = std::min<int64_t>(m, prompt - pos);
            ++chunks;
            Buffer x(m * kWidth);
            for (int i = 0; i < take; ++i) {
                Buffer embedding;
                if (!embed(history[pos + i], pos + i, embedding))
                    return false;
                std::copy(embedding.begin(), embedding.end(), x.begin() + i * kWidth);
            }
            Buffer hidden;
            if (mPaged && m == kPage) {
                if (!mNetwork.target(mBackend, x, pos, take, mPrefillTile, hidden, true) ||
                    (mtp && !mNetwork.prefillDraft(mBackend, pos, take, x, hidden, previous)))
                    return false;
            } else {
                if (!target(x, pos, m, hidden))
                    return false;
                accept(pos, m, take);
            }
            if (mtp && !mPaged) {
                // Shift teacher-forced embeddings by one token, including vision features.
                for (int i = 0; i < take; ++i) {
                    if (pos + i == 0)
                        continue;
                    Buffer unused;
                    if (!predict(pos + i, row(x, i), i ? row(hidden, i - 1) : previous, unused))
                        return false;
                }
            }
            previous = row(hidden, take - 1);
            pos += take;
        }
        if (mPaged && mode != "greedy")
            mBackend.releaseGraphs();
        std::vector<int> best;
        if (!head(previous, 1, best))
            return false;
        int token = best[0];
        history.push_back(token);
        emit(token);
        int produced = 1;
        rounds = proposed = matched = 0;
        auto first = Clock::now();
        while (produced < limit && !stop(token)) {
            const int64_t pos = prompt + produced - 1;
            const int count = std::min(mode == "mtp1" ? 1 : 3, limit - produced);
            std::vector<int> draft;
            Buffer current;
            if (!embed(token, pos, current))
                return false;
            if (mtp) {
                Buffer h = previous, next, embedding = current;
                for (int i = 0; i < count; ++i) {
                    if (!predict(pos + i, embedding, h, next) || !head(next, 1, best))
                        return false;
                    if (best[0] == kImage)
                        break;
                    draft.push_back(best[0]);
                    if (stop(best[0]) || i + 1 == count)
                        break;
                    h.swap(next);
                    if (!embed(best[0], pos + i + 1, embedding))
                        return false;
                }
            } else if (lookupMode) {
                draft = lookup(history, count);
            }
            const int m = (mtp || !draft.empty()) ? 4 : 1;
            Buffer x(m * kWidth);
            std::copy(current.begin(), current.end(), x.begin());
            for (int i = 0; i < int(draft.size()); ++i) {
                Buffer embedding;
                if (!embed(draft[i], pos + i + 1, embedding))
                    return false;
                std::copy(embedding.begin(), embedding.end(), x.begin() + (i + 1) * kWidth);
            }
            Buffer verified;
            if (!target(x, pos, m, verified, 1 + int(draft.size())) || !head(verified, m, best))
                return false;
            ++rounds;
            proposed += int(draft.size());
            int kept = 0;
            for (int i = 0; i <= int(draft.size()) && produced < limit; ++i) {
                token = best[i];
                const bool match = i < int(draft.size()) && token == draft[i];
                matched += match;
                ++produced;
                ++kept;
                emit(token);
                history.push_back(token);
                if (!match || stop(token))
                    break;
            }
            accept(pos, m, kept);
            if (mtp && produced < limit && !stop(token)) {
                // The first MTP entry was computed from a verified hidden state.
                // Overwrite later entries using target h, mask everything past the prefix.
                if (mPaged && kept > 1) {
                    Buffer suffix(x.begin() + kWidth, x.begin() + kept * kWidth);
                    Buffer next(verified.begin() + kWidth, verified.begin() + kept * kWidth);
                    if (!mNetwork.prefillDraft(mBackend, pos + 1, kept - 1, suffix, next, row(verified, 0)))
                        return false;
                }
                for (int i = 1; !mPaged && i < kept; ++i) {
                    Buffer unused;
                    if (!predict(pos + i, row(x, i), row(verified, i - 1), unused))
                        return false;
                }
                previous = row(verified, kept - 1);
            }
        }
        double seconds = std::chrono::duration<double>(Clock::now() - first).count();
        std::cerr << "mode=" << mode << " prompt=" << prompt << " generated=" << produced << " rounds=" << rounds
                  << " chunks=" << chunks << " attention_pages=" << mNetwork.visits() << " draft=" << proposed
                  << " matched=" << matched
                  << " first_ms=" << std::chrono::duration<double, std::milli>(first - start).count()
                  << " decode_tokens_s=" << (seconds > 0 ? (produced - 1) / seconds : 0) << std::endl;
        return true;
    }

private:
    Backend& mBackend;
    const std::string& mRoot;
    const int mPrefillTile;
    int64_t mImageStart = -1;
    bool mPaged = false;
    PagedNetwork mNetwork;
    Graph mTarget[2][6], mHeads[2][4], mEmbeddings[4], mPredictor;
    Buffers mSlots[6], mPending[6], mDraft, mImage;

    std::unordered_map<int, Buffer> mEmbeddingCache;

    bool load(bool mtp, const std::string& mode) {
        if (mPaged && !mNetwork.load(mRoot, mtp, mImageStart))
            return false;
        for (int j = 0; j < 2; ++j) {
            const int m = j ? 4 : 1;
            for (int i = 0; !mPaged && i < 6; ++i) {
                auto& g = mTarget[j][i];
                if (!loadGraph(mRoot, (j ? "v" : "d") + std::to_string(i), g, true) ||
                    !matches(g.inputs, {{"hidden", m * kWidth},
                                        {"conv", 3 * kConv},
                                        {"recurrent", 3 * kState},
                                        {"keys", kState},
                                        {"values", kState},
                                        {"cosine", 32 * m},
                                        {"sine", 32 * m},
                                        {"mask", 4 * m * (kCapacity + m)}}) ||
                    !matches(g.outputs, {{"result", m * kWidth},
                                         {"conv_next", 3 * m * kConv},
                                         {"recurrent_next", 3 * m * kState},
                                         {"key_next", 512 * m},
                                         {"value_next", 512 * m}}))
                    return false;
                g.start = 4 * i;
                // NNRT gives priority to this family under memory pressure. Never
                // pin the four-row prefill graphs during single-row generation.
                if ((j && mtp) || (!j && !mtp && mode != "lookup"))
                    g.name = "llm_decode_" + g.name;
                if (!j) {
                    for (const auto& p : g.inputs)
                        mSlots[i].emplace_back(p.elements());
                }
            }
            for (int i = 0; i < 4; ++i) {
                auto& g = mHeads[j][i];
                if (!loadGraph(mRoot, (j ? "f" : "h") + std::to_string(i), g, true) ||
                    !matches(g.inputs, {{"hidden", m * kWidth}}) || !matches(g.outputs, {{"logits", m * kShard}}))
                    return false;
            }
        }
        for (int i = 0; i < 4; ++i) {
            auto& g = mEmbeddings[i];
            if (!loadGraph(mRoot, "e" + std::to_string(i), g, true) || !matches(g.inputs, {{"token", 1, DType::I32}}) ||
                !matches(g.outputs, {{"embedding", kWidth}}))
                return false;
        }
        if (mtp && !mPaged) {
            if (!loadGraph(mRoot, "mtp", mPredictor, true) ||
                !matches(mPredictor.inputs, {{"embedding", kWidth},
                                             {"hidden", kWidth},
                                             {"keys", kState},
                                             {"values", kState},
                                             {"cosine", 32},
                                             {"sine", 32},
                                             {"mask", 4 * (kCapacity + 1)}}) ||
                !matches(mPredictor.outputs, {{"result", kWidth}, {"key_next", 512}, {"value_next", 512}}))
                return false;
            for (const auto& p : mPredictor.inputs)
                mDraft.emplace_back(p.elements());
        }
        return true;
    }

    bool vision(const std::string& prompt, const Buffer* patches) {
        Graph g;
        if (!loadGraph(mRoot, "vision", g, true) ||
            !matches(g.inputs,
                     {{"patches", 608 * 1536}, {"cosine", 608 * 64}, {"sine", 608 * 64}, {"mask", 608 * 608}}) ||
            !matches(g.outputs, {{"image", kPatches * kWidth}}))
            return false;
        Buffers inputs;
        for (const auto& p : g.inputs) {
            inputs.emplace_back(p.elements());
            if (p.name == "patches" && patches) {
                if (patches->size() != p.elements())
                    return false;
                inputs.back() = *patches;
                continue;
            }
            const auto path = p.name == "patches" ? prompt + ".patches" : mRoot + "/vision/" + p.name + ".bin";
            if (!readFile(path, inputs.back()))
                return false;
        }
        if (!run(mBackend, g, inputs, mImage))
            return false;
        mBackend.releaseGraphs();
        return true;
    }

    bool embed(int token, int64_t pos, Buffer& out) {
        if (token == kImage) {
            if (mImageStart < 0 || pos < mImageStart || pos >= mImageStart + kPatches)
                return false;
            out = row(mImage[0], pos - mImageStart);
            return true;
        }
        const auto it = mEmbeddingCache.find(token);
        if (it != mEmbeddingCache.end()) {
            out = it->second;
            return true;
        }
        int32_t index = token % kShard;
        Buffer input(1);
        std::memcpy(input.data(), &index, sizeof(index));
        Buffers result;
        if (!run(mBackend, mEmbeddings[token / kShard], {input}, result))
            return false;
        out.swap(result[0]);
        mEmbeddingCache.emplace(token, out);
        return true;
    }

    bool target(const Buffer& x, int64_t pos, int m, Buffer& hidden, int count = 1) {
        if (mPaged) {
            if (!mNetwork.target(mBackend, x, pos, count, m, hidden))
                return false;
            hidden.resize(m * kWidth);
            return true;
        }
        hidden = x;
        for (int i = 0; i < 6; ++i) {
            auto& in = mSlots[i];
            in[0].swap(hidden);
            positions(in[5], in[6], in[7], pos, pos, m, mImageStart);
            if (!run(mBackend, mTarget[m == 4][i], in, mPending[i]))
                return false;
            hidden.swap(mPending[i][0]);
        }
        return true;
    }

    void accept(int64_t pos, int m, int kept) {
        if (mPaged)
            return mNetwork.accept(pos, m, kept);
        for (int i = 0; i < 6; ++i)
            commit(mSlots[i], mPending[i], pos, m, kept);
    }

    bool predict(int64_t pos, const Buffer& embedding, const Buffer& hidden, Buffer& out) {
        if (mPaged)
            return mNetwork.predict(mBackend, pos, embedding, hidden, out);
        mDraft[0] = embedding;
        mDraft[1] = hidden;
        positions(mDraft[4], mDraft[5], mDraft[6], pos - 1, pos, 1, mImageStart);
        Buffers values;
        if (!run(mBackend, mPredictor, mDraft, values))
            return false;
        for (int i = 1; i < 3; ++i)
            appendKV(mDraft[i + 1], values[i], pos - 1, 1, 1);
        out.swap(values[0]);
        return true;
    }

    bool head(const Buffer& hidden, int m, std::vector<int>& result) {
        result.assign(m, -1);
        Buffer maximum(m, -INFINITY);
        for (int i = 0; i < 4; ++i) {
            Buffers values;
            if (!run(mBackend, mHeads[m == 4][i], {hidden}, values))
                return false;
            for (int r = 0; r < m; ++r) {
                auto begin = values[0].begin() + r * kShard;
                auto top = std::max_element(begin, begin + kShard);
                if (*top > maximum[r]) {
                    maximum[r] = *top;
                    result[r] = i * kShard + int(top - begin);
                }
            }
        }
        return true;
    }
};
} // namespace X90W4
