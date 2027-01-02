#pragma once

#include <dlfcn.h>
#include <string>

namespace KirinFullNpu {
// The OpenHarmony NDK supplies NNRT. Resolve optional CANN Kit C APIs from
// the device without introducing a load-time dependency on Huawei libraries.
// Enum values follow CANNKit/hiai_options.h and CANNKit/hiai_helper.h.
struct X90HiAi {
    using Version = const char* (*)();
    using Check = int (*)(const void*, size_t);
    using SetOrder = OH_NN_ReturnCode (*)(OH_NNCompilation*, int*, size_t);
    using SetFallback = OH_NN_ReturnCode (*)(OH_NNCompilation*, int);
    Check check = nullptr;
    SetOrder order = nullptr;
    SetFallback fallback = nullptr;
    bool initialized = false;

    std::string resolve(void*& handle) {
        initialized = true;
        if (!handle)
            handle = dlopen("libhiai_foundation.so", RTLD_LAZY | RTLD_LOCAL);
        auto lookup = [&](const char* name) {
            void* fn = handle ? dlsym(handle, name) : nullptr;
            return fn ? fn : dlsym(RTLD_DEFAULT, name);
        };
        auto version = reinterpret_cast<Version>(lookup("HMS_HiAI_GetVersion"));
        check = reinterpret_cast<Check>(lookup("HMS_HiAICompatibility_CheckFromBuffer"));
        order = reinterpret_cast<SetOrder>(lookup("HMS_HiAIOptions_SetModelDeviceOrder"));
        fallback = reinterpret_cast<SetFallback>(lookup("HMS_HiAIOptions_SetFallbackMode"));
        const char* id = version ? version() : nullptr;
        return "hiai_version=" + std::string(id ? id : "unavailable") + " check=" + (check ? "yes" : "no") +
               " options=" + (order && fallback ? "yes" : "no");
    }

    std::string configure(OH_NNCompilation* compilation) const {
        if (!order || !fallback)
            return "options=nnrt";
        int npu = 0; // HIAI_EXECUTE_DEVICE_NPU
        const auto first = order(compilation, &npu, 1);
        if (first != OH_NN_SUCCESS)
            return "order_ret=" + std::to_string(int(first));
        const auto second = fallback(compilation, 1); // HIAI_FALLBACK_DISABLED
        return second == OH_NN_SUCCESS ? "options=npu_only" : "fallback_ret=" + std::to_string(int(second));
    }
};
} // namespace KirinFullNpu
