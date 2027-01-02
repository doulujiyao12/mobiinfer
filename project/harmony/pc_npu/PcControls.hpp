#pragma once

#include "NnrtBackend.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace PcControls {
using namespace KirinFullNpu;

inline std::string field(const std::string& text, const std::string& key) {
    const auto pos = text.find(key + "=");
    if (pos == std::string::npos)
        return {};
    const auto begin = pos + key.size() + 1;
    return text.substr(begin, text.find_first_of(" }\n", begin) - begin);
}

inline std::string stage(const std::string& error) {
    if (executorConstructionFailed(error))
        return "construct_null";
    const auto step = field(error, "step");
    const auto code = field(error, "ret");
    if (step.empty())
        return "ports_or_load";
    return step + (code.empty() ? "" : "/" + code);
}

#ifdef KIRIN_X90_PROBES
#define X90_CONTROL(name)                                          \
    extern "C" const uint8_t x90_##name##_model[];                 \
    extern "C" const uint32_t x90_##name##_model_size;             \
    extern "C" const uint8_t x90_##name##_x[], x90_##name##_y[]
X90_CONTROL(w4a8);
X90_CONTROL(w4a16);
X90_CONTROL(mixed);
#undef X90_CONTROL

struct Control {
    const char* name;
    const uint8_t* data;
    size_t bytes;
    const uint8_t* input;
    const uint8_t* expected;
    int width;
    const char* alias;
};

inline std::string check(Backend& device, const Control& c, std::string& details) {
    Graph g;
    g.name = std::string("check_") + c.name;
    g.inputs.push_back({"x", DType::F32, {3, 256}});
    g.outputs.push_back({"y", DType::F32, {3, c.width}});
    g.aliases["y"] = c.alias;
    g.probeData = c.data;
    g.probeBytes = c.bytes;
    if (!device.probe(g, details))
        return stage(details);
    std::vector<float> input(3 * 256);
    std::memcpy(input.data(), c.input, input.size() * sizeof(float));
    std::vector<std::vector<float>> output;
    if (!device.run(g, {{DType::F32, input.data(), input.size()}}, output, details))
        return "run_failed";
    if (output.size() != 1 || output[0].size() != size_t(3 * c.width))
        return "bad_shape";
    double worst = 0;
    for (int row = 0; row < 3; ++row) {
        double sum = 0, norm = 0;
        for (int col = 0; col < c.width; ++col) {
            const int index = row * c.width + col;
            float ref;
            std::memcpy(&ref, c.expected + index * sizeof(float), sizeof(float));
            const double delta = double(output[0][index]) - ref;
            if (!std::isfinite(delta))
                return "nonfinite";
            sum += delta * delta;
            norm += double(ref) * ref;
        }
        worst = std::max(worst, std::sqrt(sum / std::max(norm, 1e-30)));
    }
    details = "max_row_relative_l2=" + std::to_string(worst);
    return worst <= 1e-4 ? "run_ok" : "mismatch";
}
#endif
} // namespace PcControls
