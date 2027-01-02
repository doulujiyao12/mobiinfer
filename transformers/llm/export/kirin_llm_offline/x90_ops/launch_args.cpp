// Host ABI used by CANN Kit npu_kernel_launch. All arguments are GM pointers.
#ifndef X90_ARG_COUNT
#define X90_ARG_COUNT 4
#endif
#include <cstdint>
#include <cstring>

extern "C" int32_t get_launch_args(void** argv, uint8_t* buffer) {
    constexpr int32_t bytes = X90_ARG_COUNT * sizeof(void*);
    std::memcpy(buffer, argv, bytes);
    return bytes;
}
