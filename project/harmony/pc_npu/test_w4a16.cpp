// Offline integration test. Compare every reconstructed byte to a fresh OMG export.
#include "X90W4A16.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace KirinFullNpu::X90W4A16;
static std::vector<uint8_t> readBytes(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    assert(file && file.tellg() > 0);
    std::vector<uint8_t> data(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    assert(file.read(reinterpret_cast<char*>(data.data()), data.size()));
    return data;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: %s upgrade.bin graphs.txt old-model new-model\n", argv[0]);
        return 2;
    }
    const auto pack = readBytes(argv[1]);
    std::ifstream names(argv[2]);
    std::string name;
    int same = 0, changed = 0;
    while (names >> name) {
        auto path = "/" + name + "/model.omc";
        const auto original = readBytes(argv[3] + path);
        const auto target = readBytes(argv[4] + path);
        Record r{};
        const auto* payload = find(pack.data(), pack.size(), name, r);
        if (name.compare(0, 3, "att") == 0 || name[0] == 'e') {
            assert(!payload && original == target);
            ++same;
            continue;
        }
        assert(payload && find(pack.data(), pack.size(), "llm_decode_" + name, r) == payload);
        assert(!find(pack.data(), payload - pack.data() + sizeof(Span) * r.count + r.compressed - 1, name, r));
        assert(find(pack.data(), pack.size(), name, r) == payload);
        std::vector<uint8_t> data(target.size());
        auto decode = [&]() { return restore(r, payload, original.data(), original.size(), data.data(), data.size()); };
        assert(!decode() && data == target);
        if (!changed) {
            ++r.originalCrc;
            assert(std::strcmp(decode(), "source_mismatch") == 0);
            --r.originalCrc;
            ++r.crc;
            assert(std::strcmp(decode(), "output_mismatch") == 0);
            --r.crc;
            auto stale = pack;
            stale[4] = '1';
            Record unused{};
            assert(!find(stale.data(), stale.size(), name, unused));
            std::vector<uint8_t> bad(payload, payload + sizeof(Span) * r.count + r.compressed);
            auto invalid = [&](Span span) {
                std::memcpy(bad.data(), &span, sizeof(span));
                const auto* err = restore(r, bad.data(), original.data(), original.size(), data.data(), data.size());
                assert(err && std::strcmp(err, "invalid_weight_span") == 0);
            };
            invalid({r.targetWeights, 0, 1, 0, 0});
            invalid({0, r.weights, 1, 0, 0});
            invalid({0, 0, 1, 1, 8});
            invalid({0, 0, 1, 1, 0});
            invalid({0, 0, 1, 33, 32});
        }
        ++changed;
    }
    assert(changed == 48 && same == 10);
    std::printf("%d reconstructed, %d shared, all OMC bytes match\n", changed, same);
}
