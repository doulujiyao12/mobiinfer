// Row normalization for the Qwen X90 OMC export. Keep the entire reduction,
// epsilon and reciprocal in FP32, including very small embedding rows.
#if !defined(__DAV_L300__)
#error "Requires the Kirin X90 dav-l300 target"
#endif
namespace {
using namespace __cce_simd;
static_assert(X90_WIDTH >= 64 && X90_WIDTH <= 2048 && X90_WIDTH % 64 == 0, "Invalid normalization width");
static_assert(X90_ROWS > 0 && X90_ROWS % X90_BATCH == 0, "Incomplete normalization tile");
static_assert(X90_BATCH * X90_WIDTH <= 16384, "Normalization transfer exceeds 32 KiB");

__aicore__ inline void normalizeRows(__ubuf__ half* x, __ubuf__ half* y) {
    __VEC_SCOPE__ {
        auto m = pset_b32(PAT_ALL);
        auto mh = pset_b16(PAT_ALL);
        constexpr uint16_t blocks = X90_WIDTH / 64, batch = X90_BATCH;
        for (uint16_t r = 0; r < batch; ++r) {
            auto row = x + r * X90_WIDTH;
            vector_f32 total, reduced, value, denom;
            vector_f16 halfValue;
#if X90_CENTER
            vector_f32 mean;
            vdup(total, 0.f, m, MODE_ZEROING);
            for (uint16_t i = 0; i < blocks; ++i) {
                vld(halfValue, row + 64 * i, UNPK_B16);
                vcvt(value, halfValue, mh, PART_EVEN);
                vadd(total, total, value, m);
            }
            vcadd(reduced, total, m);
            vdup(mean, reduced, m, POS_LOWEST, MODE_ZEROING);
            vmuls(mean, mean, 1.f / X90_WIDTH, m);
#endif
            vdup(total, 0.f, m, MODE_ZEROING);
            for (uint16_t i = 0; i < blocks; ++i) {
                vld(halfValue, row + 64 * i, UNPK_B16);
                vcvt(value, halfValue, mh, PART_EVEN);
#if X90_CENTER
                vsub(value, value, mean, m);
#endif
                vmula(total, value, value, m);
            }
            vcadd(reduced, total, m);
            vdup(denom, reduced, m, POS_LOWEST, MODE_ZEROING);
#if !X90_UNIT
            vmuls(denom, denom, 1.f / X90_WIDTH, m);
#endif
            vadds(denom, denom, 1.e-6f, m);
            vsqrt(denom, denom, m);
            for (uint16_t i = 0; i < blocks; ++i) {
                vld(halfValue, row + 64 * i, UNPK_B16);
                vcvt(value, halfValue, mh, PART_EVEN);
#if X90_CENTER
                vsub(value, value, mean, m);
#endif
                vdiv(value, value, denom, m);
                vcvt(halfValue, value, m, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(halfValue, y + r * X90_WIDTH + 64 * i, 0, PK_B32, m);
            }
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void X90_OMC_ENTRY(GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    constexpr int tile = X90_BATCH * X90_WIDTH;
    auto x = (__ubuf__ half*)0;
    auto y = (__ubuf__ half*)32768;
    for (int offset = 0; offset < X90_ROWS * X90_WIDTH; offset += tile) {
        copy_gm_to_ubuf(x, (__gm__ half*)input + offset, 0, 1, tile / 16, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        normalizeRows(x, y);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm((__gm__ half*)output + offset, y, 0, 1, tile / 16, 0, 0);
        pipe_barrier(PIPE_ALL);
    }
}
