#pragma once
#include "X90Graph.hpp"

// The host harness drives this same scheduler through ONNX Runtime.
using Forward = int (*)(const char*, const void**, float**);
class HostReplay final : public Backend {
public:
    explicit HostReplay(Forward fn) : forward(fn) {}
    void release() override {}
    bool probe(const Graph&, std::string&) override { return forward != nullptr; }
    bool run(const Graph& g, const std::vector<View>& in, Buffers& out, std::string& error) override {
        if (in.size() != g.inputs.size())
            return false;
        std::vector<const void*> src;
        for (size_t i = 0; i < in.size(); ++i) {
            if (in[i].elements != g.inputs[i].elements())
                return false;
            src.push_back(in[i].data);
        }
        out.clear();
        std::vector<float*> dst;
        for (const auto& port : g.outputs) {
            out.emplace_back(port.elements());
            dst.push_back(out.back().data());
        }
        return forward(g.name.c_str(), src.data(), dst.data()) == 0;
    }

private:
    Forward forward;
};
