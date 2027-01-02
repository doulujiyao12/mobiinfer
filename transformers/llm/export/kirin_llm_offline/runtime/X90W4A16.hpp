#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <zlib.h>

namespace KirinFullNpu {
namespace X90W4A16 {
// The plugin supplies little-endian records, including all offsets. The file
// on disk supplies only the original constants. CRCs detect version mismatches.
struct Record {
    char name[8];
    uint32_t originalSize, originalCrc, originalPrefix, weights, size, crc, prefix, count, compressed;
};
struct Span {
    uint32_t offset, tiles, groups, stride;
};
static_assert(sizeof(Record) == 44 && sizeof(Span) == 16, "Unexpected X90 record padding");

inline const uint8_t* find(const uint8_t* package, size_t length, const std::string& graph, Record& r) {
    if (length < 5 || std::memcmp(package, "X90A1", 5))
        return nullptr;
    const char* name = graph.c_str();
    if (graph.compare(0, 11, "llm_decode_") == 0)
        name += 11;
    for (size_t pos = 5; length - pos >= sizeof(r);) {
        std::memcpy(&r, package + pos, sizeof(r));
        pos += sizeof(r);
        if (r.name[7] || !r.count || r.count > (length - pos) / sizeof(Span) || !r.compressed ||
            r.compressed > length - pos - r.count * sizeof(Span))
            return nullptr;
        if (!std::strcmp(name, r.name))
            return package + pos;
        pos += r.count * sizeof(Span) + r.compressed;
    }
    return nullptr;
}

// Split each 256-row group into four 64-row tiles. For weights each
// four-byte word holds eight INT4 codes. No rounding or FP16 expansion.
inline void reorder(const uint8_t* src, uint8_t* dst, const Span& span) {
    for (size_t t = 0; t < span.tiles; ++t) {
        for (size_t g = 0; g < span.groups; ++g) {
            const size_t group = t * span.groups + g;
            for (size_t i = 0; i < 4; ++i) {
                const size_t tile = (4 * t + i) * span.groups + g;
                if (span.stride == 4) {
                    const auto* in = src + group * 1024 + i * 128;
                    std::memcpy(dst + tile * 256, in, 128);
                    std::memcpy(dst + tile * 256 + 128, in + 512, 128);
                } else {
                    const auto* in = src + (group * 4 + i) * 2048;
                    auto* out = dst + tile * 2048;
                    for (size_t row = 0; row < 64; ++row)
                        for (size_t word = 0; word < 8; ++word)
                            std::memcpy(out + word * 256 + row * 4, in + row * 32 + word * 4, 4);
                }
            }
        }
    }
}

// The caller owns two disjoint mappings. Inflate directly into the new OMC,
// then fill the hole between the model and task sections in a single pass.
inline const char* restore(const Record& r, const uint8_t* payload, const uint8_t* original, size_t bytes,
                           uint8_t* output, size_t capacity) {
    if (bytes != r.originalSize || capacity != r.size || !r.weights || r.weights >= bytes || r.weights >= r.size ||
        r.originalPrefix > bytes - r.weights || r.prefix > r.size - r.weights ||
        crc32(0, original, bytes) != r.originalCrc)
        return "source_mismatch";
    uLongf length = r.size - r.weights;
    if (uncompress(output, &length, payload + sizeof(Span) * r.count, r.compressed) != Z_OK ||
        length != r.size - r.weights)
        return "invalid_metadata";
    std::memmove(output + r.prefix + r.weights, output + r.prefix, length - r.prefix);
    const auto* src = original + r.originalPrefix;
    auto* dst = output + r.prefix;
    size_t pos = 0;
    for (size_t i = 0; i < r.count; ++i) {
        Span s{};
        std::memcpy(&s, payload + i * sizeof(s), sizeof(s));
        if (s.offset < pos || s.offset > r.weights || !s.groups || s.groups > 32 || !s.tiles ||
            (s.stride != 32 && s.stride != 4) || s.tiles > (r.weights - s.offset) / (s.groups * 256 * s.stride))
            return "invalid_weight_span";
        std::memcpy(dst + pos, src + pos, s.offset - pos);
        reorder(src + s.offset, dst + s.offset, s);
        pos = s.offset + s.tiles * s.groups * 256 * s.stride;
    }
    std::memcpy(dst + pos, src + pos, r.weights - pos);
    return crc32(0, output, r.size) == r.crc ? nullptr : "output_mismatch";
}
} // namespace X90W4A16
} // namespace KirinFullNpu
