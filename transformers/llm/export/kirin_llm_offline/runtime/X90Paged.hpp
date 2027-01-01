// Included inside X90W4. Only a page and the current queries cross NNRT.
constexpr int kPage = 512;
constexpr int kTile = 16;
constexpr int kWidths[] = {1, 4, 16, 64, 128, kPage};
constexpr int kHeadRows = kWidth / 2;
constexpr int kKVStride = 256;
constexpr int kPlane = 2 * kPage * kKVStride;

struct KVPage {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    using Element = __fp16;
#else
    using Element = uint16_t;
#endif
    Element values[2][kPlane];

    void write(int plane, int to, const float* src, int n) {
        for (int i = 0; i < n; ++i) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
            values[plane][to + i] = src[i];
#else
            values[plane][to + i] = toHalf(src[i]);
#endif
        }
    }

    void read(int plane, float* out, int count) const {
        for (int h = 0; h < 2; ++h) {
            int offset = h * kPage * kKVStride;
            for (int i = 0; i < count * kKVStride; ++i) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                out[offset + i] = values[plane][offset + i];
#else
                out[offset + i] = fromHalf(values[plane][offset + i]);
#endif
            }
            std::fill(out + offset + count * kKVStride, out + offset + kPage * kKVStride, 0.f);
        }
    }
};

// Page-local output is normalized. Merge its weight exp(max)*mass into
// the running normalization in FP32, without exponentiating a positive delta.
static bool mergePage(Buffers& total, const Buffers& part, int rows, int skip) {
    for (int h = 0; h < 2; ++h) {
        for (int i = 4 * skip; i < 4 * rows; ++i) {
            const int j = h * rows * 4 + i;
            const float a = total[1][j], b = part[1][j], high = std::max(a, b);
            const float left = total[2][j] * std::exp(a - high);
            const float right = part[2][j] * std::exp(b - high);
            if (!(left + right > 0.f))
                return false;
            const float ratio = right / (left + right);
            float* dest = total[0].data() + j * kKVStride;
            const float* src = part[0].data() + j * kKVStride;
            for (int d = 0; d < kKVStride; ++d)
                dest[d] += (src[d] - dest[d]) * ratio;
            total[1][j] = high;
            total[2][j] = left + right;
        }
    }
    return true;
}

class PageCache {
public:
    bool put(int64_t start, int count, int stride, int skip, const Buffer& keys, const Buffer& values) {
        if (start < 0 || start > mEnd || count < 0 || skip < 0 || skip + count > stride)
            return false;
        for (int i = 0; i < count;) {
            const size_t page = (start + i) / kPage;
            if (page == mPages.size()) {
                std::unique_ptr<KVPage> space(new (std::nothrow) KVPage);
                if (!space) {
                    std::cerr << "KV page allocation failed at token " << start + i << std::endl;
                    return false;
                }
                mPages.push_back(std::move(space));
            }
            const int offset = int((start + i) % kPage), valid = std::min(kPage - offset, count - i);
            for (int h = 0; h < 2; ++h) {
                const int to = (h * kPage + offset) * kKVStride, from = (h * stride + skip + i) * kKVStride;
                mPages[page]->write(0, to, keys.data() + from, valid * kKVStride);
                mPages[page]->write(1, to, values.data() + from, valid * kKVStride);
            }
            i += valid;
        }
        mEnd = start + count;
        return true;
    }

    void trim(int64_t end) {
        if (end < mEnd)
            mEnd = end;
    }

    bool attend(Backend& backend, const Graph& graph, Buffer& query, int64_t start, int count, int rows,
                Buffer& mixed) {
        if (count < 1 || count > rows || start + count != mEnd || start < 0)
            return false;
        Buffers input(4), total, part;
        input[0].swap(query);
        input[1].resize(kPlane);
        input[2].resize(kPlane);
        input[3].resize(4 * rows * kPage);
        for (int64_t base = 0; base < mEnd; base += kPage) {
            const int used = int(std::min<int64_t>(kPage, mEnd - base));
            const KVPage& page = *mPages[base / kPage];
            page.read(0, input[1].data(), used);
            page.read(1, input[2].data(), used);
            // A verification group may straddle a page boundary. Queries
            // preceding this page get a dummy finite row, ignored by merge.
            const int skip = int(std::max<int64_t>(0, base - start));
            if (base + kPage <= start) {
                std::fill(input[3].begin(), input[3].end(), 0.f);
            } else {
                for (int r = 0; r < rows; ++r) {
                    const int end = int(std::max<int64_t>(1, std::min<int64_t>(used, start + r + 1 - base)));
                    for (int lane = 0; lane < 4; ++lane) {
                        float* p = input[3].data() + (4 * r + lane) * kPage;
                        std::fill_n(p, end, 0.f);
                        std::fill(p + end, p + kPage, -10000.f);
                    }
                }
            }
            if (!run(backend, graph, input, part))
                return false;
            ++visits;
            if (base == 0)
                total.swap(part);
            else if (!mergePage(total, part, rows, skip))
                return false;
        }
        mixed.swap(total[0]);
        return true;
    }

    size_t visits = 0;

private:
    int64_t mEnd = 0;
    std::vector<std::unique_ptr<KVPage>> mPages;
};

struct SplitLayer {
    Graph front, back;
    bool load(const std::string& root, const std::string& name, int m, bool draft, bool pin) {
        if (!loadGraph(root, name + "a", front, true) || !loadGraph(root, name + "b", back, true))
            return false;
        const int width = m * kWidth;
        if (!matches(back.inputs, {{"residual", width}, {"gate", width}, {"mixed", width}}) ||
            !matches(back.outputs, {{"result", width}}))
            return false;
        if (pin) {
            front.name = "llm_decode_" + front.name;
            back.name = "llm_decode_" + back.name;
        }
        if (draft)
            return matches(front.inputs,
                           {{"embedding", width}, {"hidden", width}, {"cosine", 32 * m}, {"sine", 32 * m}}) &&
                   matches(front.outputs, {{"residual", width},
                                           {"gate", width},
                                           {"query", width},
                                           {"key_next", 512 * m},
                                           {"value_next", 512 * m}});
        auto ports = front.inputs;
        if (m == kTile) {
            if (ports.empty() || ports.back().name != "active" || ports.back().elements() != size_t(m * 16) ||
                ports.back().dtype != DType::F32)
                return false;
            ports.pop_back();
        }
        return matches(ports, {{"hidden", width},
                               {"conv", 3 * kConv},
                               {"recurrent", 3 * kState},
                               {"cosine", 32 * m},
                               {"sine", 32 * m}}) &&
               matches(front.outputs, {{"residual", width},
                                       {"gate", width},
                                       {"query", width},
                                       {"key_next", 512 * m},
                                       {"value_next", 512 * m},
                                       {"conv_next", m == kTile ? 3 * (m + 3) * 6144 : 3 * m * kConv},
                                       {"recurrent_next", m == kTile ? 3 * kState : 3 * m * kState}});
    }
};

static void moveHeads(Buffer& dest, int stride, int offset, const Buffer& src, int sourceStride, int from, int n) {
    for (int h = 0; h < 2; ++h) {
        std::copy_n(src.data() + (h * sourceStride + from) * kHeadRows, n * kHeadRows,
                    dest.data() + (h * stride + offset) * kHeadRows);
    }
}

class PagedNetwork {
public:
    bool load(const std::string& root, bool mtp, int imageStart) {
        mImageStart = imageStart;
        for (int rows : kWidths) {
            auto& a = mAttention[rows];
            if (!loadGraph(root, "att" + std::to_string(rows), a, true) ||
                !matches(
                    a.inputs,
                    {{"query", rows * kWidth}, {"keys", kPlane}, {"values", kPlane}, {"mask", rows * 4 * kPage}}) ||
                !matches(a.outputs, {{"mixed", rows * kWidth}, {"peak", 8 * rows}, {"mass", 8 * rows}}))
                return false;
        }
        for (int i = 0; i < 6; ++i) {
            const auto suffix = std::to_string(i);
            if (!mPrefill[i].load(root, "p" + suffix, kTile, false, false) ||
                !mDecode[i].load(root, "d" + suffix, 1, false, !mtp) ||
                !mVerify[i].load(root, "v" + suffix, 4, false, mtp))
                return false;
            mState[i].resize(3);
            mState[i][1].resize(3 * kConv);
            mState[i][2].resize(3 * kState);
        }
        return !mtp || (mDraft.load(root, "m", 1, true, false) && loadGraph(root, "mp", mDraftKV, true) &&
                        matches(mDraftKV.inputs, {{"embedding", kTile * kWidth},
                                                  {"hidden", kTile * kWidth},
                                                  {"cosine", kTile * 32},
                                                  {"sine", kTile * 32}}) &&
                        matches(mDraftKV.outputs, {{"key_next", kTile * 512}, {"value_next", kTile * 512}}));
    }

    // The 18 recurrent layers run in 16-token tiles. Gather their queries
    // before visiting history, so each full KV page is read once per 512 queries.
    bool target(Backend& backend, const Buffer& x, int64_t start, int count, int tile, Buffer& hidden,
                bool prefill = false) {
        if ((tile != kTile && tile != 4 && tile != 1) || count > kPage || count < 1 ||
            (!prefill && tile != kTile && count > tile))
            return false;
        const bool fill = tile == kTile;
        auto* blocks = fill ? mPrefill : tile == 1 ? mDecode : mVerify;
        const int padded = (count + tile - 1) / tile * tile;
        int rows = tile;
        for (int width : kWidths)
            if (width >= padded) {
                rows = width;
                break;
            }
        if (rows < padded || count <= 0 || x.size() < size_t(count * kWidth))
            return false;
        hidden.assign(x.begin(), x.begin() + count * kWidth);
        hidden.resize(padded * kWidth, 0.f);
        for (int group = 0; group < 6; ++group) {
            auto& state = mState[group];
            auto& cache = mCache[group];
            Buffer query(rows * kWidth);
            std::vector<Buffers> tails(padded / tile);
            for (int offset = 0; offset < count; offset += tile) {
                const int take = std::min(tile, count - offset);
                Buffers input(fill ? 6 : 5), result;
                input[0].assign(hidden.begin() + offset * kWidth, hidden.begin() + (offset + tile) * kWidth);
                input[1].swap(state[1]);
                input[2].swap(state[2]);
                rope(input[3], input[4], start + offset, tile, mImageStart);
                if (fill) {
                    input[5].resize(tile * 16);
                    std::fill_n(input[5].begin(), take * 16, 1.f);
                }
                if (!run(backend, blocks[group].front, input, result) ||
                    !cache.put(start + offset, take, tile, 0, result[3], result[4]))
                    return false;
                moveHeads(query, rows, offset, result[2], tile, 0, take);
                auto& tail = tails[offset / tile];
                tail.resize(3);
                tail[0].swap(result[0]);
                tail[1].swap(result[1]);
                state[1].swap(input[1]);
                if (fill) {
                    for (int layer = 0; layer < 3; ++layer)
                        std::copy_n(result[5].data() + (layer * (tile + 3) + take) * 6144, kConv,
                                    state[1].data() + layer * kConv);
                    state[2].swap(result[6]);
                } else {
                    state[2].swap(input[2]);
                    mPending[group].resize(3);
                    mPending[group][1].swap(result[5]);
                    mPending[group][2].swap(result[6]);
                    // Verification graphs return one snapshot per row. In prefill every
                    // real row is accepted, but never the padded suffix of the last tile.
                    if (prefill)
                        commitRecurrent(state, mPending[group], tile, take);
                }
            }
            Buffer mixed;
            if (!cache.attend(backend, mAttention.at(rows), query, start, count, rows, mixed))
                return false;
            for (int offset = 0; offset < count; offset += tile) {
                auto& tail = tails[offset / tile];
                tail[2].resize(tile * kWidth);
                moveHeads(tail[2], tile, 0, mixed, rows, offset, tile);
                Buffers next;
                if (!run(backend, blocks[group].back, tail, next))
                    return false;
                std::copy_n(next[0].begin(), tile * kWidth, hidden.begin() + offset * kWidth);
            }
        }
        hidden.resize(count * kWidth);
        return true;
    }

    void accept(int64_t start, int m, int keep) {
        for (int i = 0; i < 6; ++i) {
            commitRecurrent(mState[i], mPending[i], m, keep);
            mCache[i].trim(start + keep);
        }
    }

    bool prefillDraft(Backend& backend, int64_t start, int count, const Buffer& x, const Buffer& hidden,
                      const Buffer& previous) {
        for (int offset = 0; offset < count; offset += kTile) {
            const int skip = start + offset == 0;
            const int take = std::min(count - offset, kTile);
            if (take == skip)
                continue;
            Buffers in(4), out;
            in[0].resize(kTile * kWidth);
            in[1].resize(kTile * kWidth);
            std::copy_n(x.data() + offset * kWidth, take * kWidth, in[0].data());
            if (offset == 0 && start > 0)
                std::copy_n(previous.data(), kWidth, in[1].data());
            const int first = offset == 0;
            std::copy_n(hidden.data() + (offset + first - 1) * kWidth, (take - first) * kWidth,
                        in[1].data() + first * kWidth);
            rope(in[2], in[3], start + offset, kTile, mImageStart);
            if (!run(backend, mDraftKV, in, out) ||
                !mCache[6].put(start + offset + skip - 1, take - skip, kTile, skip, out[0], out[1]))
                return false;
        }
        return true;
    }

    bool predict(Backend& backend, int64_t pos, const Buffer& x, const Buffer& hidden, Buffer& out) {
        Buffers in{x, hidden, {}, {}}, result;
        rope(in[2], in[3], pos, 1, mImageStart);
        if (!run(backend, mDraft.front, in, result) || !mCache[6].put(pos - 1, 1, 1, 0, result[3], result[4]))
            return false;
        Buffers tail(3);
        tail[0].swap(result[0]);
        tail[1].swap(result[1]);
        if (!mCache[6].attend(backend, mAttention.at(1), result[2], pos - 1, 1, 1, tail[2]) ||
            !run(backend, mDraft.back, tail, result))
            return false;
        out.swap(result[0]);
        return true;
    }

    size_t visits() const {
        size_t count = 0;
        for (const auto& cache : mCache)
            count += cache.visits;
        return count;
    }

private:
    int64_t mImageStart = -1;
    std::map<int, Graph> mAttention;
    SplitLayer mPrefill[6], mDecode[6], mVerify[6], mDraft;
    Graph mDraftKV;
    PageCache mCache[7];
    Buffers mState[6], mPending[6];
};
