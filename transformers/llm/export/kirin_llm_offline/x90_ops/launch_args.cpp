// Host ABI used by CANN Kit npu_kernel_launch. All four arguments are GM pointers.
#include <cstdint>
#include <cstring>

extern "C" int32_t get_launch_args(void** argv, uint8_t* buffer) {
    constexpr int32_t bytes = 4 * sizeof(void*);
    std::memcpy(buffer, argv, bytes);
    return bytes;
}
