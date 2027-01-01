#pragma once
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace {
// Pillow BICUBIC uses a=-0.5, widens the filter when downsampling and clips
// after each 8-bit separable pass. Decode/resize remains CPU preprocessing.
double cubic(double x) {
    x = std::abs(x);
    if (x < 1)
        return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2)
        return ((-.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}
std::vector<uint8_t> resizeAxis(const std::vector<uint8_t>& src, int w, int h, int target, bool horizontal) {
    int old = horizontal ? w : h, nw = horizontal ? target : w, nh = horizontal ? h : target;
    if (old == target)
        return src;
    std::vector<uint8_t> out(size_t(nw) * nh * 3);
    double scale = double(old) / target, filter = std::max(1.0, scale);
    for (int i = 0; i < target; ++i) {
        double center = (i + .5) * scale;
        int first = std::max(0, int(center - 2 * filter + .5));
        int last = std::min(old, int(center + 2 * filter + .5));
        std::vector<double> weights;
        double total = 0;
        for (int j = first; j < last; ++j) {
            weights.push_back(cubic((j - center + .5) / filter));
            total += weights.back();
        }
        for (auto& x : weights)
            x /= total;
        for (int outer = 0; outer < (horizontal ? h : w); ++outer)
            for (int c = 0; c < 3; ++c) {
                double value = 0;
                for (int j = first; j < last; ++j) {
                    size_t offset = horizontal ? (size_t(outer) * w + j) * 3 + c : (size_t(j) * w + outer) * 3 + c;
                    value += src[offset] * weights[j - first];
                }
                size_t offset = horizontal ? (size_t(outer) * nw + i) * 3 + c : (size_t(i) * nw + outer) * 3 + c;
                out[offset] = uint8_t(std::max(0.0, std::min(255.0, std::floor(value + .5))));
            }
    }
    return out;
}

bool imagePatches(const std::string& path, Buffer& patches) {
    int w, h, channels;
    if (!stbi_info(path.c_str(), &w, &h, &channels) || w < 1 || h < 1 || int64_t(w) * h > 64000000)
        return false;
    auto* raw = stbi_load(path.c_str(), &w, &h, &channels, 3);
    if (!raw)
        return false;
    std::vector<uint8_t> rgb(raw, raw + size_t(w) * h * 3);
    stbi_image_free(raw);
    auto pixels = resizeAxis(resizeAxis(rgb, w, h, 256, true), 256, h, 608, false);
    patches.resize(608 * 1536);
    size_t at = 0;
    for (int cell = 0; cell < 152; ++cell)
        for (int sub = 0; sub < 4; ++sub) {
            const int top = (cell / 8 * 2 + sub / 2) * 16, left = (cell % 8 * 2 + sub % 2) * 16;
            for (int c = 0; c < 3; ++c)
                for (int t = 0; t < 2; ++t)
                    for (int y = top; y < top + 16; ++y)
                        for (int x = left; x < left + 16; ++x)
                            patches[at++] = pixels[(y * 256 + x) * 3 + c] / 127.5f - 1.f;
        }
    return true;
}

// ArkTS chat puts <hw> first. The agent appends it after the path.
bool splitImage(std::string& text, std::string& path) {
    auto start = text.find("<img>");
    if (start == std::string::npos)
        return true;
    auto end = text.find("</img>", start + 5);
    if (end == std::string::npos || text.find("<img>", start + 5) != std::string::npos)
        return false;
    path = text.substr(start + 5, end - start - 5);
    auto hw = path.find("<hw>");
    if (hw != std::string::npos) {
        auto close = path.find("</hw>", hw + 4);
        if (close == std::string::npos)
            return false;
        path.erase(hw, close + 5 - hw);
    }
    if (path.empty() || path[0] != '/' || path.find("/../") != std::string::npos ||
        path.find(char(0)) != std::string::npos)
        return false;
    size_t next = end + 6;
    if (next < text.size() && text[next] == '\n')
        ++next;
    text.replace(start, next - start, "<|vision_start|><|image_pad|><|vision_end|>");
    return true;
}
} // namespace
