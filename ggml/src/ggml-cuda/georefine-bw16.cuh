#pragma once

#include "common.cuh"

static const __device__ uint16_t georefine_bw16_rm14_cuda[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u,
};

// block_georefine_bw16 has size 54 B and qs at offset 6 B, so qs + 12 * sb + 4 * w is always 2-byte aligned.
static __device__ __forceinline__ uint32_t georefine_bw16_read_u32_le(const uint8_t * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

// Pack 4 signed int8 values in [-64, 63] into one int32 word for DP4A.
static __device__ __forceinline__ int georefine_bw16_pack_i8x4(int v0, int v1, int v2, int v3) {
    return (v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) | ((v3 & 0xFF) << 24);
}

// Decode one 16D Barnes-Wall Lambda_16 sub-block (3 x uint32_t = 16 x 6-bit biased z + RM14 parity)
// into 4 packed int8x4 words (int4: x=0..3, y=4..7, z=8..11, w=12..15), each lane exact in [-64, 63].
static __device__ __forceinline__ int4 georefine_bw16_decode_subblock_int8x4(
        const uint8_t * qs_sb, const uint8_t cid) {
    const uint32_t w0 = georefine_bw16_read_u32_le(qs_sb + 0);
    const uint32_t w1 = georefine_bw16_read_u32_le(qs_sb + 4);
    const uint32_t w2 = georefine_bw16_read_u32_le(qs_sb + 8);
    const uint16_t mask = georefine_bw16_rm14_cuda[cid & 31u];

    const int q0  = 2 * (int)( w0        & 0x3Fu) - 64 + (int)((mask >>  0) & 1u);
    const int q1  = 2 * (int)((w0 >>  6) & 0x3Fu) - 64 + (int)((mask >>  1) & 1u);
    const int q2  = 2 * (int)((w0 >> 12) & 0x3Fu) - 64 + (int)((mask >>  2) & 1u);
    const int q3  = 2 * (int)((w0 >> 18) & 0x3Fu) - 64 + (int)((mask >>  3) & 1u);

    const int q4  = 2 * (int)((w0 >> 24) & 0x3Fu) - 64 + (int)((mask >>  4) & 1u);
    const int q5  = 2 * (int)(((w0 >> 30) & 0x03u) | ((w1 & 0x0Fu) << 2)) - 64 + (int)((mask >>  5) & 1u);
    const int q6  = 2 * (int)((w1 >>  4) & 0x3Fu) - 64 + (int)((mask >>  6) & 1u);
    const int q7  = 2 * (int)((w1 >> 10) & 0x3Fu) - 64 + (int)((mask >>  7) & 1u);

    const int q8  = 2 * (int)((w1 >> 16) & 0x3Fu) - 64 + (int)((mask >>  8) & 1u);
    const int q9  = 2 * (int)((w1 >> 22) & 0x3Fu) - 64 + (int)((mask >>  9) & 1u);
    const int q10 = 2 * (int)(((w1 >> 28) & 0x0Fu) | ((w2 & 0x03u) << 4)) - 64 + (int)((mask >> 10) & 1u);
    const int q11 = 2 * (int)((w2 >>  2) & 0x3Fu) - 64 + (int)((mask >> 11) & 1u);

    const int q12 = 2 * (int)((w2 >>  8) & 0x3Fu) - 64 + (int)((mask >> 12) & 1u);
    const int q13 = 2 * (int)((w2 >> 14) & 0x3Fu) - 64 + (int)((mask >> 13) & 1u);
    const int q14 = 2 * (int)((w2 >> 20) & 0x3Fu) - 64 + (int)((mask >> 14) & 1u);
    const int q15 = 2 * (int)((w2 >> 26) & 0x3Fu) - 64 + (int)((mask >> 15) & 1u);

    return make_int4(
        georefine_bw16_pack_i8x4(q0,  q1,  q2,  q3),
        georefine_bw16_pack_i8x4(q4,  q5,  q6,  q7),
        georefine_bw16_pack_i8x4(q8,  q9,  q10, q11),
        georefine_bw16_pack_i8x4(q12, q13, q14, q15)
    );
}

// Extract a single 6-bit code at lane j in [0..15] from a 12-byte BW16 sub-block.
static __device__ __forceinline__ int georefine_bw16_extract_q(const uint8_t * qs_sb, const int j) {
    const int bit_off = j * 6;
    const int w = bit_off >> 5;
    const int b = bit_off & 31;
    const uint32_t lo = georefine_bw16_read_u32_le(qs_sb + 4 * w);
    if (b + 6 <= 32) {
        return (int)((lo >> b) & 0x3Fu);
    }
    const uint32_t hi = georefine_bw16_read_u32_le(qs_sb + 4 * (w + 1));
    return (int)(((lo >> b) | (hi << (32 - b))) & 0x3Fu);
}
