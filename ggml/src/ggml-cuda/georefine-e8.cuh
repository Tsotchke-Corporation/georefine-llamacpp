#pragma once

#include "common.cuh"

static_assert(QK_GEOREFINE_E8 == QK_K, "QK_GEOREFINE_E8 must match QK_K (256) for CUDA kq kernels");

// Exact 112-byte shifted-E8 magnitude bitmask tables matching ggml-quants.c and ggml-metal/kernels/dequantize.h.
static const __device__ uint8_t georefine_e8_12b_iso_mask_cuda[16] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x03, 0x0c, 0x30, 0xc0, 0x05, 0x12, 0x48
};

static const __device__ uint8_t georefine_e8_13b_mask_cuda[32] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x05, 0x09, 0x21, 0x41, 0x81, 0x06, 0x0a,
    0x12, 0x42, 0x82, 0x0c, 0x14, 0x24, 0x84, 0x18,
    0x28, 0x48, 0x30, 0x50, 0x90, 0x60, 0xa0, 0xc0
};

static const __device__ uint8_t georefine_e8_14b_mask_cuda[64] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x03, 0x05, 0x09, 0x11, 0x21, 0x41, 0x81,
    0x06, 0x0a, 0x12, 0x22, 0x42, 0x82, 0x0c, 0x14,
    0x24, 0x44, 0x84, 0x18, 0x28, 0x48, 0x88, 0x30,
    0x50, 0x90, 0x60, 0xa0, 0xc0, 0x01, 0x02, 0x04,
    0x08, 0x10, 0x20, 0x40, 0x80, 0x07, 0x13, 0x83,
    0x25, 0x19, 0x89, 0x91, 0xc1, 0x26, 0x1a, 0x8a,
    0x92, 0xc2, 0x4c, 0x54, 0xa4, 0x58, 0xa8, 0xb0
};

// All block_georefine_e8_* structs have even sizes (54, 58, 100) and qs at even offsets (2, 2, 4/52),
// so qs + 4 * w is always at least 2-byte aligned.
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
    return ((lo >> b) | (hi << (32 - b))) & mask;
}

// Decodes one 8D shifted-E8 codeword into two packed int8x4 words (q0 = lanes 0..3, q1 = lanes 4..7)
// representing exact integer values 4 * (s_j * a_j + delta) in {-11, -9, ..., +9, +11}.
// True unscaled E8 coordinate is 0.25f * (float) q_j (bit-exact since 0.25f = 2^-2).
template <int bits>
static __device__ __forceinline__ int2 georefine_decode_vec8_int8x4(const uint32_t code) {
    const uint32_t row    = code >> 7;
    const uint32_t mag_id = row >> 1;
    const uint32_t sbits  = code & 0x7Fu;

    uint8_t mask = 0;
    bool is_outer = false;
    if constexpr (bits == 12) {
        mask = georefine_e8_12b_iso_mask_cuda[mag_id & 15u];
    } else if constexpr (bits == 13) {
        mask = georefine_e8_13b_mask_cuda[mag_id & 31u];
    } else {
        mask = georefine_e8_14b_mask_cuda[mag_id & 63u];
        is_outer = (mag_id >= 37u && mag_id <= 44u);
    }

    const uint32_t p_base = is_outer ? 0u : (__popc((unsigned int) mask) & 1u);
    const uint32_t b7     = (p_base + __popc(sbits)) & 1u;
    const uint32_t s8     = sbits | (b7 << 7);

    const uint32_t mb     = (uint32_t) mask * 0x01010101u;
    const uint32_t sb     = s8 * 0x01010101u;
    // 4 * a_j = 2 | 4 = 6 (inner boost=1.0) or 2 | 8 = 10 (outer boost=2.0), else 2 (base 0.5).
    const int boost4      = is_outer ? 0x08080808 : 0x04040404;
    // 4 * delta in {+1, -1}; subtract neg_delta4 = -4*delta using __vsub4 (portable across CUDA & HIP).
    const int neg_delta4  = (row & 1u) ? (int) 0xFFFFFFFFu : 0x01010101;

    const int m0   = __vcmpne4(mb & 0x08040201u, 0u);
    const int mag0 = (m0 & boost4) | 0x02020202;
    const int s0   = __vcmpne4(sb & 0x08040201u, 0u);
    const int q0   = __vsub4(__vsub4(mag0 ^ s0, s0), neg_delta4);

    const int m1   = __vcmpne4(mb & 0x80402010u, 0u);
    const int mag1 = (m1 & boost4) | 0x02020202;
    const int s1   = __vcmpne4(sb & 0x80402010u, 0u);
    const int q1   = __vsub4(__vsub4(mag1 ^ s1, s1), neg_delta4);

    return make_int2(q0, q1);
}
