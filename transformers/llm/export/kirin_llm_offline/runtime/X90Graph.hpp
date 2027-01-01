#pragma once

#include "NnrtBackend.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace KirinFullNpu;
using Buffer = std::vector<float>;
using Buffers = std::vector<Buffer>;

static bool readFile(const std::string& path, Buffer& data) {
    std::ifstream in(path, std::ios::binary);
    return in.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float)) && in.peek() == EOF;
}

static bool loadGraph(const std::string& root, const std::string& name, Graph& g, bool embedded = false) {
    g.name = name;
    const auto directory = root + "/" + name;
    g.path = directory + (embedded ? "/model.omc" : "/external.omc");
    if (!embedded) {
        g.weightDir = directory;
        g.weightFiles = {"SubGraph_0.weight"};
    }
    std::ifstream ports(directory + "/ports.txt");
    std::string side, type;
    Port p;
    int rank;
    while (ports >> side >> p.name >> type >> rank) {
        if ((side != "in" && side != "out") || rank <= 0 || rank > 5 || (type != "int32" && type != "float32"))
            return false;
        p.dtype = type == "int32" ? DType::I32 : DType::F32;
        p.shape.resize(rank);
        for (int& dim : p.shape)
            if (!(ports >> dim))
                return false;
        std::string alias;
        if (!(ports >> alias))
            return false;
        if (alias != p.name)
            g.aliases[p.name] = alias;
        if (!p.elements() || p.elements() > 10000000)
            return false;
        (side == "in" ? g.inputs : g.outputs).push_back(p);
    }
    return ports.eof() && !g.inputs.empty() && !g.outputs.empty();
}

static bool run(Backend& backend, const Graph& g, const Buffers& in, Buffers& out, double* milliseconds = nullptr) {
    if (in.size() != g.inputs.size())
        return false;
    std::vector<View> views;
    for (size_t i = 0; i < in.size(); ++i)
        views.push_back({g.inputs[i].dtype, in[i].data(), in[i].size()});
    std::string error;
    using Clock = std::chrono::steady_clock;
    const auto start = milliseconds ? Clock::now() : Clock::time_point{};
    if (!backend.run(g, views, out, error)) {
        std::cerr << g.name << " " << error << std::endl;
        return false;
    }
    if (milliseconds)
        *milliseconds = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (out.size() != g.outputs.size())
        return false;
    for (size_t i = 0; i < out.size(); ++i) {
        if (g.outputs[i].elements() != out[i].size())
            return false;
        for (float value : out[i])
            if (!std::isfinite(value))
                return false;
    }
    return true;
}
