// X90 row lookup in a packed 62,080 x 2,048 W4 embedding shard.
namespace {
using namespace __cce_simd;

template <typename Part>
__aicore__ inline void decodePair(vector_s4x2 packed, Part part, __ubuf__ half* p, __ubuf__ half* out,
                                 vector_bool bytes, vector_bool halves, vector_bool words) {
    vector_f16 pair, tmp;
    vector_f32 value, offset, scale;
    vcvt(pair, packed, bytes, part);
    vcvt(value, pair, halves, PART_EVEN);
    vld(tmp, p, BRC_B16);
    vcvt(scale, tmp, halves, PART_EVEN);
    vld(tmp, p + 32, BRC_B16);
    vcvt(offset, tmp, halves, PART_EVEN);
    vadd(value, value, offset, words);
    vmul(value, value, scale, words);
    vcvt(tmp, value, words, ROUND_R, RS_DISABLE, PART_EVEN);
    vsts(tmp, out, 0, PK_B32, words);
    vcvt(value, pair, halves, PART_ODD);
    vld(tmp, p + 1, BRC_B16);
    vcvt(scale, tmp, halves, PART_EVEN);
    vld(tmp, p + 33, BRC_B16);
    vcvt(offset, tmp, halves, PART_EVEN);
    vadd(value, value, offset, words);
    vmul(value, value, scale, words);
    vcvt(tmp, value, words, ROUND_R, RS_DISABLE, PART_EVEN);
    vsts(tmp, out + 64, 0, PK_B32, words);
}
}

extern "C" __global__ __aicore__ void X90_OMC_ENTRY(GM_ADDR xIn, GM_ADDR weights, GM_ADDR metaIn, GM_ADDR yOut,
                                                   GM_ADDR workspace, GM_ADDR tiling) {
    auto id = *(__gm__ int32_t*)xIn;
    if (id < 0 || id >= 62080) {
        return;
    }
    auto w = (__ubuf__ uint8_t*)0;
    auto meta = (__ubuf__ half*)1024;
    auto y = (__ubuf__ half*)1280;
    copy_gm_to_ubuf(w, weights + id * 1024, 0, 1, 32, 0, 0);
    copy_gm_to_ubuf(meta, (__gm__ half*)metaIn + id * 64, 0, 1, 4, 0, 0);
    pipe_barrier(PIPE_ALL);
    __VEC_SCOPE__ {
        auto mb = pset_b8(PAT_ALL);
        auto mh = pset_b16(PAT_ALL);
        auto m = pset_b32(PAT_ALL);
        constexpr uint16_t blocks = 4;
        for (uint16_t i = 0; i < blocks; ++i) {
            vector_s4x2 packed;
            vld(packed, (__ubuf__ int4x2_t*)(w + i * 256), NORM);
            auto p = meta + i * 8;
            auto out = y + i * 512;
            decodePair(packed, PART_P0, p, out, mb, mh, m);
            decodePair(packed, PART_P1, p + 2, out + 128, mb, mh, m);
            decodePair(packed, PART_P2, p + 4, out + 256, mb, mh, m);
            decodePair(packed, PART_P3, p + 6, out + 384, mb, mh, m);
        }
    }
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm((__gm__ half*)yOut, y, 0, 1, 128, 0, 0);
    pipe_barrier(PIPE_ALL);
}
