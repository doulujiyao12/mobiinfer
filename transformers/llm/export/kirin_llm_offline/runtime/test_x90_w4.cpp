// Unit tests for the exact scheduler compiled into the X90 command line tool.
#define X90_HOST_REPLAY
#include "x90_check.cpp"
#include <cassert>

using namespace X90W4;

static void testAcceptance() {
    // Every layer, row and head has a distinct sentinel, including the
    // unverified tail. Verify every possible acceptance length at context end.
    constexpr int m = 4;
    Buffers pending(3);
    for (const int size : {kConv, kState}) {
        auto& data = pending[size == kConv ? 1 : 2];
        for (int index = 0; index < 3 * m; ++index)
            data.insert(data.end(), size, float(index + 1));
    }
    for (int kv = 0; kv < 2; ++kv) {
        pending.emplace_back();
        for (int i = 0; i < 2 * m; ++i)
            pending.back().insert(pending.back().end(), 256, float(10 * kv + i + 1));
    }
    for (int keep = 1; keep <= m; ++keep) {
        Buffers slots = {{}, Buffer(3 * kConv), Buffer(3 * kState), Buffer(kState), Buffer(kState)};
        int start = kCapacity - keep;
        commit(slots, pending, start, m, keep);
        for (int layer = 0; layer < 3; ++layer) {
            for (int which : {1, 2}) {
                const int size = which == 1 ? kConv : kState;
                const auto begin = slots[which].begin() + layer * size;
                assert(std::all_of(begin, begin + size, [=](float v) { return v == layer * m + keep; }));
            }
        }
        for (int kv = 0; kv < 2; ++kv) {
            for (int head = 0; head < 2; ++head) {
                const float* base = slots[3 + kv].data() + head * kCapacity * 256;
                assert(base[start * 256 - 1] == 0);
                for (int i = 0; i < keep; ++i) {
                    assert(base[(start + i) * 256] == 10 * kv + head * m + i + 1);
                    assert(base[(start + i + 1) * 256 - 1] == 10 * kv + head * m + i + 1);
                }
            }
        }
    }
}

static void testPositions() {
    Buffer c, s, mask;
    positions(c, s, mask, 510, 510, 4, -1);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 516; ++j)
            assert(mask[i * 516 + j] == (j < 510 || (j >= 512 && j <= 512 + i / 4) ? 0.f : -10000.f));
    positions(c, s, mask, 12, 13, 1, 4);
    assert(std::abs(s[0] - std::sin(4.)) < 1.e-6);
    for (int j : {1, 2})
        assert(std::abs(s[j] - std::sin(5. / std::pow(1.e7, j / 32.))) < 1.e-6);
    assert(mask[11] == 0 && mask[12] < -1000 && mask[kCapacity] == 0);
    positions(c, s, mask, 156, 156, 1, 4);
    assert(std::abs(s[0] - std::sin(23.)) < 1.e-6);
}

// The fake page graph computes a scalar dot product for each 256-wide head.
// Dense FP64 evaluation below does not reuse its paging or merge logic.
static int pageForward(const char*, const void** raw, float** out) {
    const auto* q = static_cast<const float*>(raw[0]);
    const auto* k = static_cast<const float*>(raw[1]);
    const auto* v = static_cast<const float*>(raw[2]);
    const auto* mask = static_cast<const float*>(raw[3]);
    for (int i = 0; i < 32; ++i) {
        int h = i / 16;
        double peak = -INFINITY, mass = 0, mixed = 0;
        auto score = [&](int t) { return double(q[i * 256]) * k[(h * kPage + t) * 256] + mask[(i % 16) * kPage + t]; };
        for (int t = 0; t < kPage; ++t)
            peak = std::max(peak, score(t));
        for (int t = 0; t < kPage; ++t) {
            double w = std::exp(score(t) - peak);
            mass += w;
            mixed += w * v[(h * kPage + t) * 256];
        }
        out[0][i * 256] = mixed / mass;
        out[1][i] = peak;
        out[2][i] = mass;
    }
    return 0;
}

static void testPagedAttention() {
    HostReplay backend(pageForward);
    Graph graph;
    for (int size : {4 * kWidth, kPlane, kPlane, 16 * kPage})
        graph.inputs.push_back({"input", DType::F32, {size}});
    for (int size : {4 * kWidth, 32, 32})
        graph.outputs.push_back({"output", DType::F32, {size}});
    for (int start : {0, 509, 510, 511, 512, 1023, 4095}) {
        PageCache cache;
        std::vector<double> values[2], keys[2];
        auto add = [&](int pos, int count, int salt) {
            Buffer k(count * 512), v(count * 512);
            for (int h = 0; h < 2; ++h) {
                keys[h].resize(pos);
                values[h].resize(pos);
                for (int i = 0; i < count; ++i) {
                    float key = ((pos + i) * 11 % 23 - 7 + salt + h) * .25f;
                    float value = ((pos + i) * 7 % 41 - 18 + salt - h) * .5f;
                    k[(h * count + i) * 256] = key;
                    v[(h * count + i) * 256] = value;
                    keys[h].push_back(key);
                    values[h].push_back(value);
                }
            }
            assert(cache.put(pos, count, count, 0, k, v));
        };
        for (int i = 0; i < start; i += kPage)
            add(i, std::min(kPage, start - i), 0);
        for (int retry = 0; retry < 2; ++retry) {
            int pos = start + retry;
            cache.trim(pos);
            add(pos, 4, retry ? -9 : 12);
            Buffer query(4 * kWidth), mixed;
            for (int i = 0; i < 32; ++i)
                query[i * 256] = (i % 7 - 3) * .5f;
            assert(cache.attend(backend, graph, query, pos, 4, 4, mixed));
            for (int i = 0; i < 32; ++i) {
                double sum = 0, mass = 0;
                for (int t = 0; t <= pos + i % 16 / 4; ++t) {
                    double weight = std::exp((i % 7 - 3) * .5 * keys[i / 16][t]);
                    sum += weight * values[i / 16][t];
                    mass += weight;
                }
                assert(std::abs(mixed[i * 256] - sum / mass) < 3e-6);
            }
        }
    }
    // Exercise the merger past a million positions without allocating a giant tensor.
    Buffers total = {Buffer(kWidth, 1.f), Buffer(8, 1000.f), Buffer(8, 512.f)};
    Buffers part = total;
    for (int i = 1; i <= 2048; ++i) {
        std::fill(part[0].begin(), part[0].end(), i % 2 ? -1.f : 1.f);
        assert(mergePage(total, part, 1, 0));
    }
    assert(std::abs(total[0][0] - 1.f / 2049) < 1e-6);
    Buffer c, s;
    rope(c, s, (int64_t(1) << 32) + 1, 1, -1);
    assert(std::abs(s[0] - std::sin(4294967297.)) < 1e-6);
}

int main(int argc, char** argv) {
    if (argc == 3)
        return decode(argv[1], argv[2]) ? 0 : 1;
    testAcceptance();
    testPositions();
    testPagedAttention();
    assert(lookup({1, 2, 3, 4, 1, 2}, 2) == std::vector<int>({3, 4}));
    assert(lookup({1, kImage, 2, 1}, 3).empty());
    assert(lookup({1, 248046, 3, 1}, 3) == std::vector<int>({248046}));
    return 0;
}
