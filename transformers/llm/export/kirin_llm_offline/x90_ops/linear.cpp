// One to eight tokens, one X90 AiCore. Compile one specialization per shape and weight layout.
// The standalone launcher takes the output buffer first. No GM workspace is required.
#if !defined(__DAV_L300__)
#error "Requires the Kirin X90 dav-l300 target"
#endif
#if X90_BITS != 8 && X90_BITS != 16
#error "Set X90_BITS to 8 or 16"
#endif

namespace {
using namespace __cce_simd;
constexpr int kGroup = 64;
constexpr int kTile = X90_BITS == 8 ? 256 : 64;
constexpr uint16_t kGroups = X90_K / kGroup;
constexpr int kWeights = kGroups * kTile * (kGroup / 2);
constexpr int kParams = kGroups * kTile * 2;
static_assert(X90_K > 0 && X90_K <= 2048 && X90_K % kGroup == 0, "Invalid input width");
static_assert(X90_N > 0 && X90_N % kTile == 0, "Invalid output width");
static_assert(X90_M >= 1 && X90_M <= 8, "Invalid verification width");

// Byte offsets. UB starts with activation scales, sums, FP16 output and FP32 carry.
// The temporary input is dead before the first UB scratch write.
constexpr int kCarry = 3072;
constexpr int kWideInput = 4096;
constexpr int kResident = X90_M <= 4 ? X90_M : 4;
#if X90_BITS == 8
constexpr int kScratch = 8192;
constexpr int kInput = kScratch;
constexpr int kMetadata = 57344;
constexpr int kL1Weights = 32768 + X90_M * kGroups * kTile * 4;
static_assert(kInput + X90_M * X90_K * 3 <= kMetadata, "Input staging overflow");
#else
// At one or two rows, stream packed weights straight to UB. At higher reuse
// prefetch a whole tile through L1 to avoid stopping the FP32 reduction.
constexpr int kScratch = kWideInput + kResident * X90_K * 4;
constexpr int kInput = kWideInput + X90_M * X90_K * 4;
constexpr int kL1Weights = 65536;
constexpr uint16_t kSpan = kGroups <= 16 || X90_M > 2 ? kGroups : 16;
constexpr uint16_t kLast = kGroups == kSpan ? kGroups : kGroups - kSpan;
constexpr int kParts = kGroups == kSpan ? 1 : 2;
constexpr int kChunk = kSpan * kTile * (kGroup / 2);
constexpr int kMetaChunk = kSpan * kTile * 2;
constexpr int kMetadata = kScratch + (X90_M <= 2 ? 2 * kChunk : kWeights);
static_assert(kInput + X90_M * X90_K * 2 <= 122880, "Input staging overflow");
#endif
static_assert(kMetadata + 2 * kParams * sizeof(half) <= 122880, "X90 UB overflow");
static_assert(kL1Weights + 2 * kWeights <= 1048576, "X90 L1 overflow");

__aicore__ inline void prepare(__ubuf__ half* x, __ubuf__ uint8_t* q, __ubuf__ float* sx, __ubuf__ float* sum) {
    __VEC_SCOPE__ {
        auto m = pset_b32(PAT_ALL);
        auto mh = pset_b16(PAT_ALL);
#if X90_BITS == 8
        auto m64 = pset_b16(PAT_VL64);
        vector_f32 lower;
        vdup(lower, 1.e-10f, m, MODE_ZEROING);
#endif
        constexpr uint16_t total = X90_M * kGroups;
        for (uint16_t g = 0; g < total; ++g) {
            vector_f16 h;
            vector_f32 f, reduced;
            vld(h, x + g * kGroup, UNPK_B16);
            vcvt(f, h, mh, PART_EVEN);
#if X90_BITS == 8
            vector_f32 maximum, t;
            vector_s32 rounded;
            vector_u16 packed;
            vabs(t, f, m);
            vcmax(reduced, t, m);
            vdup(maximum, reduced, m, POS_LOWEST, MODE_ZEROING);
            vmax(maximum, lower, maximum, m);
            vmuls(t, maximum, 1.f / 127.f, m);
            vsts(t, sx + g, 0, ONEPT_B32, m);
            // Multiply before division to preserve ties when the maximum is twice a lane.
            vmuls(t, f, 127.f, m);
            vdiv(t, t, maximum, m);
            vcvt(rounded, t, m, ROUND_R, RS_ENABLE);
            vcvt(f, rounded, m, ROUND_R);
            vpack(packed, rounded, LOWER);
            vsts((vector_u8&)packed, q + g * kGroup, 0, PK_B16, m64);
#else
            // Widen once for all output tiles.
            vsts(f, (__ubuf__ float*)kWideInput + g * kGroup, 0, NORM_B32, m);
#endif
            vcadd(reduced, f, m);
            vsts(reduced, sum + g, 0, ONEPT_B32, m);
        }
    }
}

#if X90_BITS == 8
__aicore__ inline void cube(__cbuf__ uint8_t* b, __cbuf__ int32_t* acc) {
    auto a2 = (__ca__ int8_t*)0;
    auto b2 = (__cb__ uint8_t*)0;
    auto c = (__cc__ int32_t*)0;
    set_loop3_para(1); // One NZ -> ND matrix per Fixpipe transfer.
    // Ping-pong two sets of four groups in L0B (64 KiB) and L0C (128 KiB).
    constexpr int batch = kGroups % 4 == 0 ? 4 : 1;
    constexpr uint64_t config = X90_M | (64ULL << 12) | (uint64_t(kTile) << 24) | (1ULL << 63);
    for (int g = 0; g < kGroups; g += batch) {
        const int slot = (g / batch) & 1;
        auto event = slot ? EVENT_ID1 : EVENT_ID0;
        auto weight = b2 + slot * batch * kTile * 32;
        auto partial = c + slot * batch * kTile * 16;
        if (g >= 2 * batch) {
            wait_flag(PIPE_FIX, PIPE_MTE1, event);
        }
        load_cbuf_to_cb(weight, b + g * kTile * 32, 0, batch * kTile / 16, 1, 0, 0, inc);
        set_flag(PIPE_MTE1, PIPE_M, event);
        wait_flag(PIPE_MTE1, PIPE_M, event);
#pragma unroll
        for (int j = 0; j < batch; ++j) {
            mad_s8s4(partial + j * kTile * 16, a2 + (g + j) * (X90_M == 1 ? 512 : 1024),
                     weight + j * kTile * 32, 0, config);
        }
        set_flag(PIPE_M, PIPE_FIX, event);
        wait_flag(PIPE_M, PIPE_FIX, event);
#pragma unroll
        for (int j = 0; j < batch; ++j) {
            copy_matrix_cc_to_cbuf(acc + (g + j) * kTile * X90_M, partial + j * kTile * 16, 0,
                                   kTile, X90_M, kTile, 16,
                                   0, 0, 0, 0, false, true, 0, 0, false, false, 0, false, false, false, false);
        }
        if (g + 2 * batch < kGroups) {
            set_flag(PIPE_FIX, PIPE_MTE1, event);
        }
    }
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
}

__aicore__ inline void reduce(__ubuf__ uint8_t* scratch, __ubuf__ half* params,
                              __ubuf__ float* sx, __ubuf__ float* sum, __ubuf__ half* y) {
    __VEC_SCOPE__ {
        auto m = pset_b32(PAT_ALL);
        auto mh = pset_b16(PAT_ALL);
        constexpr uint16_t blocks = kTile / 64;
        for (uint16_t j = 0; j < blocks; ++j) {
            vector_f32 result;
            vdup(result, 0.f, m, MODE_ZEROING);
            for (uint16_t g = 0; g < kGroups; ++g) {
                vector_f32 dot, scale, offset, groupSum;
                vector_f16 h;
                vector_s32 raw;
                vld(raw, (__ubuf__ int32_t*)scratch + g * kTile + j * 64, NORM);
                vcvt(dot, raw, m, ROUND_R);
                // q = code - 8, so W = (q + (8 - zero)) * scale, independently per group.
                auto p = params + g * (2 * kTile) + j * 64;
                vld(h, p, UNPK_B16);
                vcvt(scale, h, mh, PART_EVEN);
                vld(h, p + kTile, UNPK_B16);
                vcvt(offset, h, mh, PART_EVEN);
                vld(groupSum, sum + g, BRC_B32);
                vmula(dot, offset, groupSum, m);
                vector_f32 actScale;
                vld(actScale, sx + g, BRC_B32);
                vmul(scale, scale, actScale, m);
                vmula(result, dot, scale, m);
            }
            vector_f16 out;
            vcvt(out, result, m, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(out, y + j * 64, 0, PK_B32, m);
        }
    }
}
#else
// Decode eight K positions across 64 channels. Reuse both widened weights of
// each byte for several independent token rows while they are in registers.
template <uint16_t Rows, typename Part>
__aicore__ inline void dotPair(vector_f32 (&dot)[Rows], vector_s4x2 packed, __ubuf__ float* x, Part part,
                               vector_bool bytes, vector_bool halves, vector_bool words) {
    vector_f16 pair;
    vector_f32 even, odd;
    vcvt(pair, packed, bytes, part);
    vcvt(even, pair, halves, PART_EVEN);
    vcvt(odd, pair, halves, PART_ODD);
#pragma unroll
    for (uint16_t r = 0; r < Rows; ++r) {
        vector_f32 a;
        vld(a, x + r * X90_K, BRC_B32);
        vmula(dot[r], even, a, words);
        vld(a, x + r * X90_K + 1, BRC_B32);
        vmula(dot[r], odd, a, words);
    }
}

template <uint16_t Rows, bool First, bool Last>
__aicore__ inline void reduce(__ubuf__ float* input, __ubuf__ uint8_t* scratch, __ubuf__ half* params,
                             __ubuf__ float* sum, __ubuf__ half* y) {
    __VEC_SCOPE__ {
        auto m = pset_b32(PAT_ALL);
        auto mh = pset_b16(PAT_ALL);
        auto mb = pset_b8(PAT_ALL);
        vector_f32 result[Rows];
#pragma unroll
        for (uint16_t r = 0; r < Rows; ++r) {
            if constexpr (First) {
                vdup(result[r], 0.f, m, MODE_ZEROING);
            } else {
                vld(result[r], (__ubuf__ float*)kCarry + r * kTile, NORM);
            }
        }
        constexpr uint16_t groups = Last ? kLast : kSpan;
        for (uint16_t g = 0; g < groups; ++g) {
            vector_f32 dot[Rows], dot1[Rows], dot2[Rows], dot3[Rows];
#pragma unroll
            for (uint16_t r = 0; r < Rows; ++r) {
                vdup(dot[r], 0.f, m, MODE_ZEROING);
                vdup(dot1[r], 0.f, m, MODE_ZEROING);
                vdup(dot2[r], 0.f, m, MODE_ZEROING);
                vdup(dot3[r], 0.f, m, MODE_ZEROING);
            }
            constexpr uint16_t vectorsPerGroup = kGroup / 8;
            for (uint16_t i = 0; i < vectorsPerGroup; ++i) {
                vector_s4x2 packed;
                vld(packed, (__ubuf__ int4x2_t*)(scratch + g * (kTile * kGroup / 2) + i * 256), NORM);
                auto a = input + g * kGroup + i * 8;
                dotPair(dot, packed, a, PART_P0, mb, mh, m);
                dotPair(dot1, packed, a + 2, PART_P1, mb, mh, m);
                dotPair(dot2, packed, a + 4, PART_P2, mb, mh, m);
                dotPair(dot3, packed, a + 6, PART_P3, mb, mh, m);
            }
            vector_f32 scale, offset;
            vector_f16 h;
            auto p = params + g * (2 * kTile);
            vld(h, p, UNPK_B16);
            vcvt(scale, h, mh, PART_EVEN);
            vld(h, p + kTile, UNPK_B16);
            vcvt(offset, h, mh, PART_EVEN);
#pragma unroll
            for (uint16_t r = 0; r < Rows; ++r) {
                vector_f32 groupSum;
                vadd(dot[r], dot[r], dot1[r], m);
                vadd(dot2[r], dot2[r], dot3[r], m);
                vadd(dot[r], dot[r], dot2[r], m);
                vld(groupSum, sum + r * kGroups + g, BRC_B32);
                vmula(dot[r], offset, groupSum, m);
                vmula(result[r], dot[r], scale, m);
            }
        }
#pragma unroll
        for (uint16_t r = 0; r < Rows; ++r) {
            if constexpr (Last) {
                vector_f16 out;
                vcvt(out, result[r], m, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(out, y + r * kTile, 0, PK_B32, m);
            } else {
                vsts(result[r], (__ubuf__ float*)kCarry + r * kTile, 0, NORM_B32, m);
            }
        }
    }
}

#endif
} // namespace

#if X90_BITS == 8
#define X90_ENTRY x90_w4a8
#else
#define X90_ENTRY x90_w4a16
#endif
__aicore__ inline void projectRows(__gm__ half* output, __gm__ half* input, __gm__ uint8_t* weights,
                                    __gm__ half* metadata) {
    auto x = (__ubuf__ half*)kInput;
    auto q = (__ubuf__ uint8_t*)(kInput + X90_M * X90_K * 2);
    auto sx = (__ubuf__ float*)0;
    auto sum = (__ubuf__ float*)1024;
    auto y = (__ubuf__ half*)2048;
#if X90_BITS == 16
    auto wide = (__ubuf__ float*)kWideInput;
#endif
    auto scratch = (__ubuf__ uint8_t*)kScratch;
    auto params = (__ubuf__ half*)kMetadata;
    copy_gm_to_ubuf(x, input, 0, 1, X90_M * X90_K / 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#if X90_BITS == 8 || X90_M > 2
    auto b = (__cbuf__ uint8_t*)kL1Weights;
    copy_gm_to_cbuf_align(b, weights, 0, 1, kWeights, 0, 0, 0, 0);
#endif
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    prepare(x, q, sx, sum);
#if X90_BITS == 8 || X90_M > 4
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#if X90_BITS == 8
    auto a = (__cbuf__ uint8_t*)0;
    auto acc = (__cbuf__ int32_t*)32768;
#if X90_M == 1
    // GEMV uses the first 64 bytes of each 512-byte L0A block.
    copy_ubuf_to_cbuf(a, q, 0, kGroups, 2, 0, 14);
#else
    // Small GEMM uses two [16,32] blocks per group. Only M rows participate.
    for (int r = 0; r < X90_M; ++r) {
        copy_ubuf_to_cbuf(a + r * 32, q + r * X90_K, 0, 2 * kGroups, 1, 0, 15);
    }
#endif
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca((__ca__ uint8_t*)0, a, 0, (X90_M == 1 ? 1 : 2) * kGroups, 1, 0, 0, inc);
#else
    // Spill only when all widened rows and the packed tile cannot coexist in UB.
    auto cache = (__cbuf__ float*)0;
    copy_ubuf_to_cbuf(cache, wide, 0, 1, X90_M * X90_K / 8, 0, 0);
#endif
#endif
#if X90_BITS == 8 || X90_M > 2
    // Fetch the next tile into the other L1 / UB slots while this tile computes.
    copy_gm_to_ubuf(params, metadata, 0, 1, kParams / 16, 0, 0);
    pipe_barrier(PIPE_ALL);
    constexpr int tiles = X90_N / kTile;
    for (int tile = 0; tile < tiles; ++tile) {
        const int slot = tile & 1;
        if (tile + 1 < tiles) {
            copy_gm_to_ubuf(params + (1 - slot) * kParams, metadata + (tile + 1) * kParams,
                            0, 1, kParams / 16, 0, 0);
            copy_gm_to_cbuf_align(b + (1 - slot) * kWeights, weights + (tile + 1) * kWeights,
                                  0, 1, kWeights, 0, 0, 0, 0);
        }
#if X90_BITS == 8
        cube(b + slot * kWeights, acc);
        for (int r = 0; r < X90_M; ++r) {
            // Gather one token from [group, token, channel] into a reusable UB slice.
            copy_cbuf_to_ubuf((__ubuf__ int32_t*)scratch, acc + r * kTile, 0, kGroups, kTile / 8,
                              (X90_M - 1) * kTile / 8, 0);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            reduce(scratch, params + slot * kParams,
                   sx + r * kGroups, sum + r * kGroups, y + r * kTile);
            if (r + 1 < X90_M) {
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
            }
        }
#else
        copy_cbuf_to_ubuf(scratch, b + slot * kWeights, 0, 1, kWeights / 32, 0, 0);
#if X90_M > 4
        copy_cbuf_to_ubuf(wide, cache, 0, 1, 4 * X90_K / 8, 0, 0);
#endif
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        reduce<kResident, true, true>(wide, scratch, params + slot * kParams, sum, y);
#if X90_M > 4
        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
        copy_cbuf_to_ubuf(wide, cache + 4 * X90_K, 0, 1, (X90_M - 4) * X90_K / 8, 0, 0);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        reduce<X90_M - 4, true, true>(wide, scratch, params + slot * kParams, sum + 4 * kGroups, y + 4 * kTile);
#endif
#endif
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(output + tile * kTile, y, 0, X90_M, kTile / 16, 0, (X90_N - kTile) / 16);
        pipe_barrier(PIPE_ALL);
    }
#else
    pipe_barrier(PIPE_ALL);
    constexpr int chunks = X90_N / kTile * kParts;
    copy_gm_to_ubuf(params, metadata, 0, 1, kMetaChunk / 16, 0, 0);
    copy_gm_to_ubuf(scratch, weights, 0, 1, kChunk / 32, 0, 0);
    pipe_barrier(PIPE_ALL);
    for (int i = 0; i < chunks; ++i) {
        const int slot = i & 1;
        const int part = i % kParts;
        if (i + 1 < chunks) {
            const int next = (part + 1) % kParts;
            const int group = ((i + 1) / kParts) * kGroups + next * kSpan;
            const int count = next == kParts - 1 ? kLast : kSpan;
            copy_gm_to_ubuf(params + (1 - slot) * kMetaChunk, metadata + group * 2 * kTile,
                            0, 1, count * 2 * kTile / 16, 0, 0);
            copy_gm_to_ubuf(scratch + (1 - slot) * kChunk, weights + group * kTile * 32,
                            0, 1, count * kTile, 0, 0);
        }
        auto w = scratch + slot * kChunk;
        auto p = params + slot * kMetaChunk;
        // Keep the carry in FP32 across the K split. Only the last part rounds.
        auto activations = wide + part * kSpan * kGroup;
        auto sums = sum + part * kSpan;
        if (part == 0) {
            reduce<X90_M, true, kParts == 1>(activations, w, p, sums, y);
        } else {
            reduce<X90_M, false, true>(activations, w, p, sums, y);
        }
        if (part == kParts - 1) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(output + (i / kParts) * kTile, y, 0, X90_M, kTile / 16, 0, (X90_N - kTile) / 16);
        }
        pipe_barrier(PIPE_ALL);
    }
#endif
}

#ifdef X90_OMC_ENTRY
extern "C" __global__ __aicore__ void X90_OMC_ENTRY(GM_ADDR xIn, GM_ADDR weights, GM_ADDR metaIn, GM_ADDR yOut,
                                                   GM_ADDR workspace, GM_ADDR tiling) {
    auto input = (__gm__ half*)xIn;
    auto output = (__gm__ half*)yOut;
    auto metadata = (__gm__ half*)metaIn;
#else
extern "C" __global__ __aicore__ void X90_ENTRY(__gm__ half* output, __gm__ half* input, __gm__ uint8_t* weights,
                                               __gm__ half* metadata) {
#endif
#if defined(X90_ROWS) && X90_ROWS > X90_M
    // ViT runs consecutive blocks of eight rows with the same packed weights.
    static_assert(X90_ROWS % X90_M == 0, "Incomplete row tile");
    for (int row = 0; row < X90_ROWS; row += X90_M) {
        projectRows(output + row * X90_N, input + row * X90_K, weights, metadata);
    }
#else
    projectRows(output, input, weights, metadata);
#endif
}
