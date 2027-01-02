#pragma once

#include "common-reduce.cuh"

#include <cstdint>
#include <cstring>

static_assert(QK_GEOREFINE_E8 == QK_K, "QK_GEOREFINE_E8 must match QK_K (256) for CUDA kq kernels");

// Precomputed packed unsigned base magnitudes u_j = 4 * a_j - 1 in {1, 5, 9}
// (corresponding to 4 * a_j in {2, 6, 10}, i.e., a_j in {0.5, 1.5, 2.5}).
// Indexed by mag_id = code >> 8; x holds lanes 0..3, y holds lanes 4..7.
// Total footprint across all 3 codebooks is 896 bytes (1 + 2 + 4 L1 cache lines).
static const __device__ uint2 georefine_e8_12b_u_cuda[16] = {
    {0x01010101u, 0x01010101u}, {0x01010105u, 0x01010101u},
    {0x01010501u, 0x01010101u}, {0x01050101u, 0x01010101u},
    {0x05010101u, 0x01010101u}, {0x01010101u, 0x01010105u},
    {0x01010101u, 0x01010501u}, {0x01010101u, 0x01050101u},
    {0x01010101u, 0x05010101u}, {0x01010505u, 0x01010101u},
    {0x05050101u, 0x01010101u}, {0x01010101u, 0x01010505u},
    {0x01010101u, 0x05050101u}, {0x01050105u, 0x01010101u},
    {0x01010501u, 0x01010105u}, {0x05010101u, 0x01050101u},
};

static const __device__ uint2 georefine_e8_13b_u_cuda[32] = {
    {0x01010101u, 0x01010101u}, {0x01010105u, 0x01010101u},
    {0x01010501u, 0x01010101u}, {0x01050101u, 0x01010101u},
    {0x05010101u, 0x01010101u}, {0x01010101u, 0x01010105u},
    {0x01010101u, 0x01010501u}, {0x01010101u, 0x01050101u},
    {0x01010101u, 0x05010101u}, {0x01050105u, 0x01010101u},
    {0x05010105u, 0x01010101u}, {0x01010105u, 0x01010501u},
    {0x01010105u, 0x01050101u}, {0x01010105u, 0x05010101u},
    {0x01050501u, 0x01010101u}, {0x05010501u, 0x01010101u},
    {0x01010501u, 0x01010105u}, {0x01010501u, 0x01050101u},
    {0x01010501u, 0x05010101u}, {0x05050101u, 0x01010101u},
    {0x01050101u, 0x01010105u}, {0x01050101u, 0x01010501u},
    {0x01050101u, 0x05010101u}, {0x05010101u, 0x01010105u},
    {0x05010101u, 0x01010501u}, {0x05010101u, 0x01050101u},
    {0x01010101u, 0x01010505u}, {0x01010101u, 0x01050105u},
    {0x01010101u, 0x05010105u}, {0x01010101u, 0x01050501u},
    {0x01010101u, 0x05010501u}, {0x01010101u, 0x05050101u},
};

static const __device__ uint2 georefine_e8_14b_u_cuda[64] = {
    {0x01010101u, 0x01010101u}, {0x01010105u, 0x01010101u},
    {0x01010501u, 0x01010101u}, {0x01050101u, 0x01010101u},
    {0x05010101u, 0x01010101u}, {0x01010101u, 0x01010105u},
    {0x01010101u, 0x01010501u}, {0x01010101u, 0x01050101u},
    {0x01010101u, 0x05010101u}, {0x01010505u, 0x01010101u},
    {0x01050105u, 0x01010101u}, {0x05010105u, 0x01010101u},
    {0x01010105u, 0x01010105u}, {0x01010105u, 0x01010501u},
    {0x01010105u, 0x01050101u}, {0x01010105u, 0x05010101u},
    {0x01050501u, 0x01010101u}, {0x05010501u, 0x01010101u},
    {0x01010501u, 0x01010105u}, {0x01010501u, 0x01010501u},
    {0x01010501u, 0x01050101u}, {0x01010501u, 0x05010101u},
    {0x05050101u, 0x01010101u}, {0x01050101u, 0x01010105u},
    {0x01050101u, 0x01010501u}, {0x01050101u, 0x01050101u},
    {0x01050101u, 0x05010101u}, {0x05010101u, 0x01010105u},
    {0x05010101u, 0x01010501u}, {0x05010101u, 0x01050101u},
    {0x05010101u, 0x05010101u}, {0x01010101u, 0x01010505u},
    {0x01010101u, 0x01050105u}, {0x01010101u, 0x05010105u},
    {0x01010101u, 0x01050501u}, {0x01010101u, 0x05010501u},
    {0x01010101u, 0x05050101u}, {0x01010109u, 0x01010101u},
    {0x01010901u, 0x01010101u}, {0x01090101u, 0x01010101u},
    {0x09010101u, 0x01010101u}, {0x01010101u, 0x01010109u},
    {0x01010101u, 0x01010901u}, {0x01010101u, 0x01090101u},
    {0x01010101u, 0x09010101u}, {0x01050505u, 0x01010101u},
    {0x01010505u, 0x01010105u}, {0x01010505u, 0x05010101u},
    {0x01050105u, 0x01010501u}, {0x05010105u, 0x01010105u},
    {0x05010105u, 0x05010101u}, {0x01010105u, 0x05010105u},
    {0x01010105u, 0x05050101u}, {0x01050501u, 0x01010501u},
    {0x05010501u, 0x01010105u}, {0x05010501u, 0x05010101u},
    {0x01010501u, 0x05010105u}, {0x01010501u, 0x05050101u},
    {0x05050101u, 0x01050101u}, {0x01050101u, 0x01050105u},
    {0x01050101u, 0x05010501u}, {0x05010101u, 0x01050105u},
    {0x05010101u, 0x05010501u}, {0x01010101u, 0x05010505u},
};

static __device__ __forceinline__ uint2 georefine_ldg_u2(const uint2 * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ uint32_t georefine_funnelshift_r(const uint32_t lo, const uint32_t hi, const uint32_t shift) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __funnelshift_r(lo, hi, shift);
#else
    const uint32_t s = shift & 31u;
    return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

static __device__ __forceinline__ uint32_t georefine_shfl_active(const uint32_t val, const int src_lane, const int width) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __shfl_sync(__activemask(), val, src_lane, width);
#else
    return ggml_cuda_shfl(val, src_lane, width);
#endif
}

static __device__ __forceinline__ float georefine_u16_to_half_f32(const uint16_t raw_bits) {
    half h;
    memcpy(&h, &raw_bits, sizeof(half));
    return __half2float(h);
}

// Fallback single-codeword extractor for scalar callers.
static __device__ __forceinline__ uint32_t georefine_read_u32_le(const uint8_t * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

template <int bits>
static __device__ __forceinline__ uint32_t georefine_extract_code(const uint8_t * qs, const int idx) {
    const int bit_off = idx * bits;
    const int w = bit_off >> 5;
    const int b = bit_off & 31;
    constexpr uint32_t mask = (1u << bits) - 1u;
    const uint32_t lo = georefine_read_u32_le(qs + 4 * w);
    if (b + bits <= 32) {
        return (lo >> b) & mask;
    }
    const uint32_t hi = georefine_read_u32_le(qs + 4 * (w + 1));
    return georefine_funnelshift_r(lo, hi, (uint32_t) b) & mask;
}

// Extracts 4 consecutive E8 codewords from a 64-bit register slice (bits_lo = bits 0..31, bits_hi = bits 32..).
template <int bits>
static __device__ __forceinline__ void georefine_extract_4codes(
        const uint32_t bits_lo, const uint32_t bits_hi, uint32_t codes[4]) {
    if constexpr (bits == 12) {
        codes[0] = bits_lo & 0xFFFu;
        codes[1] = (bits_lo >> 12) & 0xFFFu;
        codes[2] = georefine_funnelshift_r(bits_lo, bits_hi, 24u) & 0xFFFu;
        codes[3] = (bits_hi >> 4) & 0xFFFu;
    } else if constexpr (bits == 13) {
        codes[0] = bits_lo & 0x1FFFu;
        codes[1] = (bits_lo >> 13) & 0x1FFFu;
        codes[2] = georefine_funnelshift_r(bits_lo, bits_hi, 26u) & 0x1FFFu;
        codes[3] = (bits_hi >> 7) & 0x1FFFu;
    } else {
        codes[0] = bits_lo & 0x3FFFu;
        codes[1] = (bits_lo >> 14) & 0x3FFFu;
        codes[2] = georefine_funnelshift_r(bits_lo, bits_hi, 28u) & 0x3FFFu;
        codes[3] = (bits_hi >> 10) & 0x3FFFu;
    }
}

// Warp-8 cooperative aligned 32-bit block loader for 1-stage E8 blocks (13b = 54 B, 14b = 58 B).
// Requires 8 consecutive lanes with iqs = 0..7 processing the same block bq (convergent per 8-lane group).
// Handles both 4-byte-aligned (even) and 2-byte-aligned (odd) block addresses branchlessly with zero OOB reads.
template <int bits, typename block_t>
static __device__ __forceinline__ void georefine_load_4codes_1s_warp8(
        const block_t * __restrict__ bq,
        const int iqs,
        uint32_t & bits_lo,
        uint32_t & bits_hi,
        float & d_quarter) {
    static_assert(bits == 13 || bits == 14, "1-stage E8 warp8 loader supports 13b and 14b");
    constexpr int NW = (bits == 13) ? 13 : 14;

    const uint8_t * raw = (const uint8_t *) bq;
    const uint32_t qs_aligned4 = ((uint32_t) (uintptr_t) raw) & 2u; // 2 if bq->qs is 4B-aligned, 0 if bq is 4B-aligned
    const uint32_t * base32    = (const uint32_t *) (raw + qs_aligned4);
    const uint32_t shift16     = qs_aligned4 ? 0u : 16u;

    const uint32_t p0 = base32[iqs];
    uint32_t p1 = 0u;
    if (iqs < NW - 8) {
        p1 = base32[iqs + 8];
    } else if (iqs == NW - 8 && !qs_aligned4) {
        p1 = (uint32_t) ((const uint16_t *) raw)[2 * NW];
    }

    uint32_t d16 = 0u;
    if (iqs == 0) {
        d16 = qs_aligned4 ? (uint32_t) ((const uint16_t *) raw)[0] : (p0 & 0xFFFFu);
    }
    d16 = georefine_shfl_active(d16, 0, 8);
    d_quarter = 0.25f * georefine_u16_to_half_f32((uint16_t) d16);

    const uint32_t p0_next = georefine_shfl_active(p0, (iqs + 1) & 7, 8);
    const uint32_t p1_0    = georefine_shfl_active(p1, 0, 8);
    const uint32_t p1_next = georefine_shfl_active(p1, (iqs + 1) & 7, 8);

    const uint32_t reg0 = georefine_funnelshift_r(p0, (iqs == 7) ? p1_0 : p0_next, shift16);
    const uint32_t reg1 = georefine_funnelshift_r(p1, p1_next, shift16);

    const int bit_start = (4 * bits) * iqs;
    const int w0_idx    = bit_start >> 5;
    const uint32_t bit0 = (uint32_t) (bit_start & 31);

    auto fetch_w = [&](const int idx) -> uint32_t {
        const uint32_t r0 = georefine_shfl_active(reg0, idx & 7, 8);
        const uint32_t r1 = georefine_shfl_active(reg1, idx & 7, 8);
        return (idx < 8) ? r0 : r1;
    };

    const uint32_t w_a = fetch_w(w0_idx);
    const uint32_t w_b = fetch_w(w0_idx + 1);
    const uint32_t w_c = fetch_w(w0_idx + 2);

    bits_lo = georefine_funnelshift_r(w_a, w_b, bit0);
    bits_hi = georefine_funnelshift_r(w_b, w_c, bit0);
}

// Aligned 32-bit loader for 4 consecutive 12-bit codewords (48 bits = 6 B) inside 4B-aligned qs[48].
static __device__ __forceinline__ void georefine_load_4codes_12b(
        const uint8_t * __restrict__ qs,
        const int iqs,
        uint32_t & bits_lo,
        uint32_t & bits_hi) {
    const uint32_t * q32 = (const uint32_t *) qs;
    const int w          = (6 * iqs) >> 2;
    const uint32_t lo    = q32[w];
    const uint32_t hi    = q32[w + 1];
    const uint32_t shift = (iqs & 1) ? 16u : 0u;
    bits_lo = georefine_funnelshift_r(lo, hi, shift);
    bits_hi = hi >> shift;
}

// Warp-32 cooperative aligned 32-bit loader for dequantize / get_rows (1 warp = 1 block, 1 thread = 1 E8 vec).
template <int bits, typename block_t>
static __device__ __forceinline__ void georefine_load_code_1s_warp32(
        const block_t * __restrict__ bq,
        const int tid,
        uint32_t & code,
        float & d_quarter) {
    static_assert(bits == 13 || bits == 14, "1-stage E8 warp32 loader supports 13b and 14b");
    constexpr int NW = (bits == 13) ? 13 : 14;
    constexpr uint32_t mask = (1u << bits) - 1u;

    const uint8_t * raw        = (const uint8_t *) bq;
    const uint32_t qs_aligned4 = ((uint32_t) (uintptr_t) raw) & 2u;
    const uint32_t * base32    = (const uint32_t *) (raw + qs_aligned4);
    const uint32_t shift16     = qs_aligned4 ? 0u : 16u;

    uint32_t p = 0u;
    if (tid < NW) {
        p = base32[tid];
    } else if (tid == NW && !qs_aligned4) {
        p = (uint32_t) ((const uint16_t *) raw)[2 * NW];
    }

    uint32_t d16 = 0u;
    if (tid == 0) {
        d16 = qs_aligned4 ? (uint32_t) ((const uint16_t *) raw)[0] : (p & 0xFFFFu);
    }
    d16 = georefine_shfl_active(d16, 0, 32);
    d_quarter = 0.25f * georefine_u16_to_half_f32((uint16_t) d16);

    const uint32_t p_next = georefine_shfl_active(p, (tid + 1) & 31, 32);
    const uint32_t w_lane = georefine_funnelshift_r(p, p_next, shift16);

    const int bit_off    = tid * bits;
    const int w_idx      = bit_off >> 5;
    const uint32_t b_off = (uint32_t) (bit_off & 31);

    const uint32_t lo = georefine_shfl_active(w_lane, w_idx, 32);
    const uint32_t hi = georefine_shfl_active(w_lane, (w_idx + 1) & 31, 32);
    code = georefine_funnelshift_r(lo, hi, b_off) & mask;
}

static __device__ __forceinline__ void georefine_load_codes_12b_2s_warp32(
        const block_georefine_e8_12b_2s * __restrict__ bq,
        const int tid,
        uint32_t & c1,
        uint32_t & c2,
        float & d1_quarter,
        float & d2_quarter) {
    // block_georefine_e8_12b_2s is 100 B (25 aligned uint32_t): [d1|d2, qs1[0..11], qs2[0..11]].
    const uint32_t * b32 = (const uint32_t *) bq;
    const uint32_t word  = (tid < 25) ? b32[tid] : 0u;

    const uint32_t d12_raw = georefine_shfl_active(word, 0, 32);
    half2 d12;
    memcpy(&d12, &d12_raw, sizeof(half2));
    const float2 d12f = __half22float2(d12);
    d1_quarter = 0.25f * d12f.x;
    d2_quarter = 0.25f * d12f.y;

    const int bit_off    = tid * 12;
    const int w_idx      = bit_off >> 5; // 0..11
    const uint32_t b_off = (uint32_t) (bit_off & 31);

    // qs1 lives in lanes 1..12, qs2 lives in lanes 13..24.
    const uint32_t lo1 = georefine_shfl_active(word, 1 + w_idx, 32);
    const uint32_t hi1 = georefine_shfl_active(word, 2 + w_idx, 32);
    c1 = georefine_funnelshift_r(lo1, hi1, b_off) & 0xFFFu;

    const uint32_t lo2 = georefine_shfl_active(word, 13 + w_idx, 32);
    const uint32_t hi2 = georefine_shfl_active(word, 14 + w_idx, 32);
    c2 = georefine_funnelshift_r(lo2, hi2, b_off) & 0xFFFu;
}

// Decodes one 8D shifted-E8 codeword into two packed int8x4 words (q.x = lanes 0..3, q.y = lanes 4..7)
// representing exact integer values 4 * (s_j * a_j + delta) in {-11, -9, ..., +9, +11}.
// True unscaled E8 coordinate is 0.25f * (float) q_j (bit-exact since 0.25f = 2^-2).
//
// Proof of zero-carry / zero-borrow packed 32-bit identity:
//   Let u_j = 4*a_j - 1 in {1, 5, 9}, one_j = s_j in {0, 1}, m_j = one_j * 0xFF in {0x00, 0xFF},
//   and d2_j = delta_bit ? 2 : 0.
//   Step 1: (u_j ^ m_j) - one_j in {1, 5, 9} (s_j=0) or {253, 249, 245} (s_j=1) -> strictly in [1..253], no borrow.
//   Step 2: adding d2_j in {0, 2} yields [1..11] or [245..255] = [-11..-1] -> strictly <= 255, no carry.
template <int bits>
static __device__ __forceinline__ int2 georefine_decode_vec8_int8x4(const uint32_t code) {
    const uint32_t mag_id = code >> 8;
    const uint32_t sbits  = code & 0x7Fu;

    uint2 u;
    uint32_t p_base;
    if constexpr (bits == 12) {
        const uint32_t mid = mag_id & 15u;
        u      = georefine_ldg_u2(&georefine_e8_12b_u_cuda[mid]);
        p_base = (mid - 1u < 8u) ? 1u : 0u;
    } else if constexpr (bits == 13) {
        const uint32_t mid = mag_id & 31u;
        u      = georefine_ldg_u2(&georefine_e8_13b_u_cuda[mid]);
        p_base = (mid - 1u < 8u) ? 1u : 0u;
    } else {
        const uint32_t mid = mag_id & 63u;
        u      = georefine_ldg_u2(&georefine_e8_14b_u_cuda[mid]);
        p_base = ((mid - 1u < 8u) || (mid >= 45u)) ? 1u : 0u;
    }

    const uint32_t b7   = (p_base ^ (uint32_t) __popc(sbits)) & 1u;
    const uint32_t s_lo = sbits & 0x0Fu;
    const uint32_t s_hi = (sbits >> 4) | (b7 << 3);

    const uint32_t one0 = (s_lo * 0x00204081u) & 0x01010101u;
    const uint32_t one1 = (s_hi * 0x00204081u) & 0x01010101u;
    const uint32_t m0   = one0 * 0xFFu;
    const uint32_t m1   = one1 * 0xFFu;
    const uint32_t d2   = (code & 0x80u) ? 0x02020202u : 0u;

    const int q0 = (int) (((u.x ^ m0) - one0) + d2);
    const int q1 = (int) (((u.y ^ m1) - one1) + d2);
    return make_int2(q0, q1);
}
