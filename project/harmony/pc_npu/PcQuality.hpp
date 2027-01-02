#pragma once
#include "X90Graph.hpp"

#ifdef KIRIN_X90_PREFIX
extern "C" const uint16_t x90_prefix[];
#endif

namespace PcQuality {
// The standard user prefix has the same three causal rows regardless of
// following text or image. Row 13 is only checked in the fixed self-test.
struct Check {
    static constexpr int kWidth = 2048;
    static constexpr int kRows = 3;
    static constexpr int kShard = 62080;
    // FP16 element offsets in the blob produced by build_x90_prefix.py.
    static constexpr int kVisionOffset = 16 * kRows * kWidth;
    static constexpr int kLastOffset = kVisionOffset + 4864;
    static constexpr int kHeadOffset = kLastOffset + 12 * kWidth;
    bool enabled = false, prefix = false, fixture = false;
    int seen[12] = {};
    int embeddings = 0;
    int index[4] = {-1, -1, -1, -1};
    Buffer lookup[4];
    bool headChecked[8] = {};
    bool failed = false;
    double worst = 0;

    void begin(bool w4a16, const std::vector<int>& ids, bool test = false) {
        *this = Check{};
        enabled = w4a16;
#ifdef KIRIN_X90_PREFIX
        prefix = enabled && ids.size() >= kRows && ids[0] == 248045 && ids[1] == 846 && ids[2] == 198;
        fixture = prefix && test;
#endif
    }

    static double distance(const float* data, const uint16_t* expected, int count) {
        double sum = 0., diff = 0.;
        for (int i = 0; i < count; ++i) {
            const float e = KirinFullNpu::fromHalf(expected[i]);
            const double delta = data[i] - e;
            diff += delta * delta;
            sum += e * e;
        }
        return std::sqrt(diff / std::max(1e-16, sum));
    }

    bool metric(std::string& record, const char* field, double error, double tolerance) {
        record += " " + std::string(field) + "=" + std::to_string(error);
        worst = std::max(worst, error);
        const bool ok = std::isfinite(error) && error <= tolerance;
        failed |= !ok;
        return ok;
    }

    bool inspect(const Graph& graph, const std::vector<View>& input, const Buffers& output, std::string& record) {
        if (!enabled || output.empty() || input.empty())
            return true;
        const auto& key = graph.name;
        const char* name = key.c_str() + (key.compare(0, 11, "llm_decode_") == 0 ? 11 : 0);
        const size_t len = std::strlen(name);
        if (len == 2 && name[1] >= '0' && name[1] <= '3') {
            const int shard = name[1] - '0';
            if (name[0] == 'e' && output[0].size() == kWidth) {
                int32_t id;
                std::memcpy(&id, input[0].data, sizeof(id));
                if (id >= 0 && id < kShard && index[shard] == -1) {
                    index[shard] = id;
                    lookup[shard] = output[0];
                }
#ifdef KIRIN_X90_PREFIX
                if (prefix && embeddings < kRows) {
                    const auto* expected = x90_prefix + embeddings++ * kWidth;
                    return metric(record, "embedding_l2", distance(output[0].data(), expected, kWidth), 0.02);
                }
#endif
            }
            // Qwen3.5-2B ties each vocabulary row to the corresponding token
            // embedding. Compare one dot product per shard, without a second graph.
            if ((name[0] == 'h' || name[0] == 'f') && index[shard] >= 0) {
                const int slot = shard + (name[0] == 'f' ? 4 : 0);
                const int rows = name[0] == 'f' ? 4 : 1;
                if (headChecked[slot] || input[0].elements != size_t(rows * kWidth) ||
                    output[0].size() != size_t(rows * kShard))
                    return true;
                headChecked[slot] = true;
                double peak = 0.;
                for (int r = 0; r < rows; ++r) {
                    const float* hidden = static_cast<const float*>(input[0].data) + r * kWidth;
                    double dot = 0.;
                    for (int i = 0; i < kWidth; ++i)
                        dot += double(KirinFullNpu::fromHalf(KirinFullNpu::toHalf(hidden[i]))) * lookup[shard][i];
                    const double actual = output[0][r * kShard + index[shard]];
                    const double err = std::abs(dot - actual) / std::max(1., std::abs(dot));
                    if (!std::isfinite(err))
                        return metric(record, "tied_error", err, 0.08);
                    peak = std::max(peak, err);
                }
                return metric(record, "tied_error", peak, 0.08);
            }
        }
#ifdef KIRIN_X90_PREFIX
        if (prefix && len == 3 && (name[0] == 'p' || name[0] == 'd' || name[0] == 'v') && name[1] >= '0' &&
            name[1] <= '5' && (name[2] == 'a' || name[2] == 'b')) {
            const int slot = (name[1] - '0') * 2 + (name[2] == 'b');
            int& first = seen[slot];
            const int limit = fixture ? 14 : kRows;
            if (first >= limit)
                return true;
            const int width = name[0] == 'p' ? 16 : name[0] == 'v' ? 4 : 1;
            const int rows = std::min(width, std::max(0, kRows - first));
            if (output[0].size() != size_t(width * kWidth))
                return false;
            const int start = first;
            first = std::min(limit, start + width);
            bool valid = true;
            if (fixture && first == limit) {
                const auto* expected = x90_prefix + kLastOffset + slot * kWidth;
                valid = metric(record, "last_l2", distance(output[0].data() + (13 - start) * kWidth, expected, kWidth),
                               0.3);
            }
            if (!rows)
                return valid;
            double projection = 0., residual = 0.;
            for (int i = 0; i < rows; ++i) {
                const auto* ref = x90_prefix + ((4 + slot) * kRows + start + i) * kWidth;
                const double err = distance(output[0].data() + i * kWidth, ref, kWidth);
                if (!std::isfinite(err))
                    return metric(record, "prefix_l2", err, 0.3);
                residual = std::max(residual, err);
                if (slot == 0) {
                    const int offset = width == 16 ? 3 + i : 3 * i + 2;
                    if (output.size() < 6 || output[5].size() < size_t((offset + 1) * 6144))
                        return false;
                    const auto* qkv = x90_prefix + kRows * kWidth + (start + i) * 6144;
                    const float* actual = output[5].data() + offset * 6144;
                    const double e = distance(actual, qkv, 6144);
                    if (fixture && i == 0) {
                        // Distinguish uniform amplification from a missing dot product.
                        double xx = 0., yy = 0., xy = 0.;
                        for (int j = 0; j < 6144; ++j) {
                            const double x = actual[j], y = KirinFullNpu::fromHalf(qkv[j]);
                            xx += x * x;
                            yy += y * y;
                            xy += x * y;
                        }
                        record += " qkv_norm_ratio=" + std::to_string(std::sqrt(xx / std::max(1e-16, yy))) +
                                  " qkv_cos=" + std::to_string(xy / std::sqrt(std::max(1e-32, xx * yy)));
                    }
                    if (!std::isfinite(e))
                        return metric(record, "qkv_l2", e, 0.1);
                    projection = std::max(projection, e);
                }
            }
            record += " prefix_start=" + std::to_string(start) + " rows=" + std::to_string(rows);
            if (slot == 0)
                valid &= metric(record, "qkv_l2", projection, 0.1);
            return metric(record, "prefix_l2", residual, 0.3) && valid;
        }
#endif
        return true;
    }
};
} // namespace PcQuality
