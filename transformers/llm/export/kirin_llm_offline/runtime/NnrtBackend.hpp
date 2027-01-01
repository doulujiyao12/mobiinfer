#pragma once
#include "FullNpuRuntime.hpp"
namespace KirinFullNpu {
inline bool executorConstructionFailed(const std::string& error) {
    return error.find("step=OH_NNExecutor_Construct result=nullptr") == 0;
}
std::unique_ptr<Backend> createNnrtBackend(Log log, std::function<bool()> debug = {});
}
