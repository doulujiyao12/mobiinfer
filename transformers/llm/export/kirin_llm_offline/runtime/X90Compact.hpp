#pragma once
// Host and X90 are little-endian. Only the application binary supplies records.
// The downloaded OMC contributes the weight partition, never offsets or sizes.
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <zlib.h>

namespace KirinFullNpu {
namespace X90Compact {
struct Record {
    char name[8];
    uint32_t originalSize, originalCrc, prefix, weights, size, crc, compressed;
    uint32_t originalPrefix;
};
static_assert(sizeof(Record) == 40, "Unexpected record padding");

inline bool nativeIo(const uint8_t* package, size_t length) {
    return length >= 5 && !std::memcmp(package, "X90C2", 5);
}

inline const uint8_t* find(const uint8_t* package, size_t length, const std::string& graph, Record& r) {
    const bool native = nativeIo(package, length);
    if (!native && (length < 5 || std::memcmp(package, "X90C1", 5)))
        return nullptr;
    const size_t header = native ? sizeof(r) : sizeof(r) - sizeof(r.originalPrefix);
    const char* name = graph.c_str();
    if (graph.compare(0, 11, "llm_decode_") == 0)
        name += 11;
    for (size_t pos = 5; length - pos >= header; pos += r.compressed) {
        std::memcpy(&r, package + pos, header);
        if (!native) r.originalPrefix = r.prefix;
        pos += header;
        if (!r.compressed || r.compressed > length - pos || r.name[7])
            return nullptr;
        if (!std::strcmp(r.name, name))
            return package + pos;
    }
    return nullptr;
}

// Use a writable MAP_PRIVATE view. Never change bytes in the on-disk model.
// CRCs catch stale downloads and packaging mistakes, not malicious inputs.
inline bool restore(const Record& r, const uint8_t* payload, uint8_t* data, size_t bytes, std::string& reason) {
    if (bytes != r.originalSize || r.size > bytes || r.weights >= r.size || r.prefix > r.size - r.weights ||
        r.originalPrefix > bytes - r.weights ||
        r.size - r.weights > 16u * 1024 * 1024 || crc32(0, data, r.originalSize) != r.originalCrc) {
        reason = "source_mismatch";
        return false;
    }
    uLongf length = r.size - r.weights;
    std::vector<uint8_t> metadata(length);
    if (uncompress(metadata.data(), &length, payload, r.compressed) != Z_OK || length != metadata.size()) {
        reason = "invalid_metadata";
        return false;
    }
    // Removing boundary CastT operators changes the metadata length. Both
    // offsets come from the plugin and both are checked before moving bytes.
    if (r.prefix != r.originalPrefix)
        std::memmove(data + r.prefix, data + r.originalPrefix, r.weights);
    std::memcpy(data, metadata.data(), r.prefix);
    std::memcpy(data + r.prefix + r.weights, metadata.data() + r.prefix, length - r.prefix);
    if (crc32(0, data, r.size) != r.crc) {
        reason = "output_mismatch";
        return false;
    }
    return true;
}
} // namespace X90Compact
} // namespace KirinFullNpu
