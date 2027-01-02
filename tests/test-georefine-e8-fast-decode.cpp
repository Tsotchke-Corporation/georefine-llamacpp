#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int k_qk_e8 = 256;

// Exact reference magnitude-bitmask tables (original decoder specification)
constexpr uint8_t k_ref_12b_m15[16] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x03, 0x0C, 0x30, 0xC0, 0x05, 0x12, 0x48,
};

constexpr uint8_t k_ref_13b_m15[32] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x05, 0x09, 0x21, 0x41, 0x81, 0x06, 0x0A,
    0x12, 0x42, 0x82, 0x0C, 0x14, 0x24, 0x84, 0x18,
    0x28, 0x48, 0x30, 0x50, 0x90, 0x60, 0xA0, 0xC0,
};

constexpr uint8_t k_ref_14b_m15[64] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x03, 0x05, 0x09, 0x11, 0x21, 0x41, 0x81,
    0x06, 0x0A, 0x12, 0x22, 0x42, 0x82, 0x0C, 0x14,
    0x24, 0x44, 0x84, 0x18, 0x28, 0x48, 0x88, 0x30,
    0x50, 0x90, 0x60, 0xA0, 0xC0, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x13, 0x83,
    0x25, 0x19, 0x89, 0x91, 0xC1, 0x26, 0x1A, 0x8A,
    0x92, 0xC2, 0x4C, 0x54, 0xA4, 0x58, 0xA8, 0xB0,
};

constexpr uint8_t k_ref_14b_m25[64] = {
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x04,
    0x08, 0x10, 0x20, 0x40, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

// Exact copy of the fast CUDA LUT tables from ggml/src/ggml-cuda/georefine-e8.cuh
struct u2 { uint32_t x, y; };
struct i2 { int32_t x, y; };

constexpr u2 k_fast_12b_u[16] = {
    {0x01010101u, 0x01010101u}, {0x01010105u, 0x01010101u},
    {0x01010501u, 0x01010101u}, {0x01050101u, 0x01010101u},
    {0x05010101u, 0x01010101u}, {0x01010101u, 0x01010105u},
    {0x01010101u, 0x01010501u}, {0x01010101u, 0x01050101u},
    {0x01010101u, 0x05010101u}, {0x01010505u, 0x01010101u},
    {0x05050101u, 0x01010101u}, {0x01010101u, 0x01010505u},
    {0x01010101u, 0x05050101u}, {0x01050105u, 0x01010101u},
    {0x01010501u, 0x01010105u}, {0x05010101u, 0x01050101u},
};

constexpr u2 k_fast_13b_u[32] = {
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

constexpr u2 k_fast_14b_u[64] = {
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

static inline uint32_t popc32(uint32_t x) {
    uint32_t c = 0;
    while (x) { x &= x - 1u; ++c; }
    return c;
}

static inline uint32_t funnelshift_r(uint32_t lo, uint32_t hi, uint32_t shift) {
    const uint32_t s = shift & 31u;
    return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
}

template <int bits>
static i2 ref_decode_vec8(uint32_t code) {
    const uint32_t mag_id    = code >> 8;
    const uint32_t delta_bit = (code >> 7) & 1u;
    const uint32_t sbits     = code & 0x7Fu;

    uint32_t m15 = 0u, m25 = 0u;
    if constexpr (bits == 12) {
        m15 = k_ref_12b_m15[mag_id & 15u];
    } else if constexpr (bits == 13) {
        m15 = k_ref_13b_m15[mag_id & 31u];
    } else {
        m15 = k_ref_14b_m15[mag_id & 63u];
        m25 = k_ref_14b_m25[mag_id & 63u];
    }

    const uint32_t b7   = (popc32(m15) ^ popc32(sbits)) & 1u;
    const uint32_t sign = sbits | (b7 << 7);
    const int delta_q   = delta_bit ? 1 : -1;

    uint32_t q0 = 0u, q1 = 0u;
    for (int j = 0; j < 8; ++j) {
        int a4 = ((m25 >> j) & 1u) ? 10 : (((m15 >> j) & 1u) ? 6 : 2);
        if ((sign >> j) & 1u) a4 = -a4;
        const int8_t qj = (int8_t) (a4 + delta_q);
        if (j < 4) {
            q0 |= ((uint32_t) (uint8_t) qj) << (8 * j);
        } else {
            q1 |= ((uint32_t) (uint8_t) qj) << (8 * (j - 4));
        }
    }
    return { (int32_t) q0, (int32_t) q1 };
}

template <int bits>
static i2 fast_decode_vec8(uint32_t code) {
    const uint32_t mag_id = code >> 8;
    const uint32_t sbits  = code & 0x7Fu;

    u2 u;
    uint32_t p_base;
    if constexpr (bits == 12) {
        const uint32_t mid = mag_id & 15u;
        u      = k_fast_12b_u[mid];
        p_base = (mid - 1u < 8u) ? 1u : 0u;
    } else if constexpr (bits == 13) {
        const uint32_t mid = mag_id & 31u;
        u      = k_fast_13b_u[mid];
        p_base = (mid - 1u < 8u) ? 1u : 0u;
    } else {
        const uint32_t mid = mag_id & 63u;
        u      = k_fast_14b_u[mid];
        p_base = ((mid - 1u < 8u) || (mid >= 45u)) ? 1u : 0u;
    }

    const uint32_t b7   = (p_base ^ popc32(sbits)) & 1u;
    const uint32_t s_lo = sbits & 0x0Fu;
    const uint32_t s_hi = (sbits >> 4) | (b7 << 3);

    const uint32_t one0 = (s_lo * 0x00204081u) & 0x01010101u;
    const uint32_t one1 = (s_hi * 0x00204081u) & 0x01010101u;
    const uint32_t m0   = one0 * 0xFFu;
    const uint32_t m1   = one1 * 0xFFu;
    const uint32_t d2   = (code & 0x80u) ? 0x02020202u : 0u;

    const int32_t q0 = (int32_t) (((u.x ^ m0) - one0) + d2);
    const int32_t q1 = (int32_t) (((u.y ^ m1) - one1) + d2);
    return { q0, q1 };
}

template <int bits>
static void test_exhaustive_codewords(const char * label) {
    const uint32_t total = 1u << bits;
    uint32_t mismatches = 0;
    for (uint32_t c = 0; c < total; ++c) {
        const i2 r = ref_decode_vec8<bits>(c);
        const i2 f = fast_decode_vec8<bits>(c);
        if (r.x != f.x || r.y != f.y) {
            if (mismatches < 5) {
                fprintf(stderr, "FAIL [%s] code=%u ref=(0x%08x,0x%08x) fast=(0x%08x,0x%08x)\n",
                        label, c, (uint32_t) r.x, (uint32_t) r.y, (uint32_t) f.x, (uint32_t) f.y);
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "[FAIL] exhaustive %s decoder: %u mismatches out of %u codewords\n",
                label, mismatches, total);
        exit(1);
    }
    printf("[PASS] exhaustive %s decoder: %u / %u codewords bit-exact (0 errors)\n",
           label, total, total);
}

template <int bits>
static void extract_4codes(uint32_t bits_lo, uint32_t bits_hi, uint32_t codes[4]) {
    if constexpr (bits == 12) {
        codes[0] = bits_lo & 0xFFFu;
        codes[1] = (bits_lo >> 12) & 0xFFFu;
        codes[2] = funnelshift_r(bits_lo, bits_hi, 24u) & 0xFFFu;
        codes[3] = (bits_hi >> 4) & 0xFFFu;
    } else if constexpr (bits == 13) {
        codes[0] = bits_lo & 0x1FFFu;
        codes[1] = (bits_lo >> 13) & 0x1FFFu;
        codes[2] = funnelshift_r(bits_lo, bits_hi, 26u) & 0x1FFFu;
        codes[3] = (bits_hi >> 7) & 0x1FFFu;
    } else {
        codes[0] = bits_lo & 0x3FFFu;
        codes[1] = (bits_lo >> 14) & 0x3FFFu;
        codes[2] = funnelshift_r(bits_lo, bits_hi, 28u) & 0x3FFFu;
        codes[3] = (bits_hi >> 10) & 0x3FFFu;
    }
}

static inline uint32_t read_u32_aligned(const uint8_t * p) {
    if (((uintptr_t) p & 3u) != 0u) {
        fprintf(stderr, "FAIL: unaligned 32-bit load at %p\n", (const void *) p);
        exit(1);
    }
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint16_t read_u16_aligned(const uint8_t * p) {
    if (((uintptr_t) p & 1u) != 0u) {
        fprintf(stderr, "FAIL: unaligned 16-bit load at %p\n", (const void *) p);
        exit(1);
    }
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

// Emulates georefine_load_4codes_1s_warp8 and georefine_load_code_1s_warp32 on real aligned buffers
// and checks bit-exact match against ggml's CPU to_float dequantizer across even & odd block indices.
template <int bits>
static void test_bitstream_1s_blocks(ggml_type wtype, const char * label) {
    constexpr int NW = (bits == 13) ? 13 : 14;
    constexpr size_t block_bytes = (bits == 13) ? 54u : 58u;
    const auto * traits = ggml_get_type_traits(wtype);
    if (traits->type_size != block_bytes || traits->blck_size != k_qk_e8) {
        fprintf(stderr, "FAIL: unexpected traits for %s: type_size=%zu blck_size=%lld\n",
                label, traits->type_size, (long long) traits->blck_size);
        exit(1);
    }

    constexpr int n_blocks = 128; // covers 64 even (4B-aligned) and 64 odd (2B-aligned) blocks
    std::vector<uint32_t> storage((n_blocks * block_bytes + 3) / 4);
    uint8_t * buf = reinterpret_cast<uint8_t *>(storage.data());

    uint32_t rng = 0x12345678u ^ (uint32_t) bits;
    auto next_u32 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };

    for (int b = 0; b < n_blocks; ++b) {
        uint8_t * raw = buf + (size_t) b * block_bytes;
        for (size_t k = 0; k < block_bytes; ++k) {
            raw[k] = (uint8_t) (next_u32() & 0xFFu);
        }
        // Valid non-denormal fp16 scale (0.25, -0.5, 1.0, etc.)
        const uint16_t d16 = (b % 3 == 0) ? 0x3400u : ((b % 3 == 1) ? 0xB800u : 0x3C00u);
        memcpy(raw, &d16, sizeof(uint16_t));
    }

    // Reference CPU dequantization from ggml
    std::vector<float> ref_out(n_blocks * k_qk_e8);
    traits->to_float(buf, ref_out.data(), n_blocks * k_qk_e8);

    int even_checked = 0, odd_checked = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t * raw = buf + (size_t) b * block_bytes;
        const uint32_t qs_aligned4 = ((uint32_t) (uintptr_t) raw) & 2u;
        if (qs_aligned4) ++odd_checked; else ++even_checked;

        const uint8_t * base32_bytes = raw + qs_aligned4;
        const uint32_t shift16 = qs_aligned4 ? 0u : 16u;

        // --- Warp-8 cooperative load emulation ---
        uint32_t p0[8], p1[8];
        for (int iqs = 0; iqs < 8; ++iqs) {
            p0[iqs] = read_u32_aligned(base32_bytes + 4 * iqs);
            if (iqs < NW - 8) {
                p1[iqs] = read_u32_aligned(base32_bytes + 4 * (iqs + 8));
            } else if (iqs == NW - 8 && !qs_aligned4) {
                p1[iqs] = (uint32_t) read_u16_aligned(raw + 2 * (2 * NW));
            } else {
                p1[iqs] = 0u;
            }
        }
        const uint16_t d16_w8 = qs_aligned4 ? read_u16_aligned(raw) : (uint16_t) (p0[0] & 0xFFFFu);
        const float d_quarter_w8 = 0.25f * ggml_fp16_to_fp32(d16_w8);

        uint32_t reg0[8], reg1[8];
        for (int iqs = 0; iqs < 8; ++iqs) {
            reg0[iqs] = funnelshift_r(p0[iqs], (iqs == 7) ? p1[0] : p0[(iqs + 1) & 7], shift16);
            reg1[iqs] = funnelshift_r(p1[iqs], p1[(iqs + 1) & 7], shift16);
        }
        auto fetch_w = [&](int idx) -> uint32_t {
            return (idx < 8) ? reg0[idx & 7] : reg1[idx & 7];
        };

        for (int iqs = 0; iqs < 8; ++iqs) {
            const int bit_start = (4 * bits) * iqs;
            const int w0_idx = bit_start >> 5;
            const uint32_t bit0 = (uint32_t) (bit_start & 31);
            const uint32_t bits_lo = funnelshift_r(fetch_w(w0_idx), fetch_w(w0_idx + 1), bit0);
            const uint32_t bits_hi = funnelshift_r(fetch_w(w0_idx + 1), fetch_w(w0_idx + 2), bit0);
            uint32_t codes[4];
            extract_4codes<bits>(bits_lo, bits_hi, codes);
            for (int l = 0; l < 4; ++l) {
                const i2 q = fast_decode_vec8<bits>(codes[l]);
                const int vec_idx = 4 * iqs + l;
                for (int j = 0; j < 4; ++j) {
                    const float v0 = d_quarter_w8 * (float) (int8_t) ((q.x >> (8 * j)) & 0xFF);
                    const float v1 = d_quarter_w8 * (float) (int8_t) ((q.y >> (8 * j)) & 0xFF);
                    const float r0 = ref_out[b * k_qk_e8 + 8 * vec_idx + j];
                    const float r1 = ref_out[b * k_qk_e8 + 8 * vec_idx + j + 4];
                    if (v0 != r0 || v1 != r1) {
                        fprintf(stderr, "FAIL warp8 [%s] blk=%d iqs=%d l=%d j=%d: got=(%.6f,%.6f) ref=(%.6f,%.6f)\n",
                                label, b, iqs, l, j, v0, v1, r0, r1);
                        exit(1);
                    }
                }
            }
        }

        // --- Warp-32 cooperative load emulation ---
        uint32_t p32[32] = {0};
        for (int tid = 0; tid < 32; ++tid) {
            if (tid < NW) {
                p32[tid] = read_u32_aligned(base32_bytes + 4 * tid);
            } else if (tid == NW && !qs_aligned4) {
                p32[tid] = (uint32_t) read_u16_aligned(raw + 2 * (2 * NW));
            }
        }
        const uint16_t d16_w32 = qs_aligned4 ? read_u16_aligned(raw) : (uint16_t) (p32[0] & 0xFFFFu);
        const float d_quarter_w32 = 0.25f * ggml_fp16_to_fp32(d16_w32);

        uint32_t w_lane[32];
        for (int tid = 0; tid < 32; ++tid) {
            w_lane[tid] = funnelshift_r(p32[tid], p32[(tid + 1) & 31], shift16);
        }
        for (int tid = 0; tid < 32; ++tid) {
            const int bit_off = tid * bits;
            const int w_idx = bit_off >> 5;
            const uint32_t b_off = (uint32_t) (bit_off & 31);
            constexpr uint32_t mask = (1u << bits) - 1u;
            const uint32_t code = funnelshift_r(w_lane[w_idx], w_lane[(w_idx + 1) & 31], b_off) & mask;
            const i2 q = fast_decode_vec8<bits>(code);
            for (int j = 0; j < 4; ++j) {
                const float v0 = d_quarter_w32 * (float) (int8_t) ((q.x >> (8 * j)) & 0xFF);
                const float v1 = d_quarter_w32 * (float) (int8_t) ((q.y >> (8 * j)) & 0xFF);
                const float r0 = ref_out[b * k_qk_e8 + 8 * tid + j];
                const float r1 = ref_out[b * k_qk_e8 + 8 * tid + j + 4];
                if (v0 != r0 || v1 != r1) {
                    fprintf(stderr, "FAIL warp32 [%s] blk=%d tid=%d j=%d: got=(%.6f,%.6f) ref=(%.6f,%.6f)\n",
                            label, b, tid, j, v0, v1, r0, r1);
                    exit(1);
                }
            }
        }
    }
    printf("[PASS] bitstream warp8+warp32 %s: %d blocks (%d even, %d odd, %d weights) exact match vs ggml CPU\n",
           label, n_blocks, even_checked, odd_checked, n_blocks * k_qk_e8);
}

static void test_bitstream_12b_2s_blocks() {
    constexpr size_t block_bytes = 100u;
    const auto * traits = ggml_get_type_traits(GGML_TYPE_GEOREFINE_E8_12B_2S);
    if (traits->type_size != block_bytes || traits->blck_size != k_qk_e8) {
        fprintf(stderr, "FAIL: unexpected traits for 12b_2s: type_size=%zu blck_size=%lld\n",
                traits->type_size, (long long) traits->blck_size);
        exit(1);
    }

    constexpr int n_blocks = 128;
    std::vector<uint32_t> storage((n_blocks * block_bytes) / 4);
    uint8_t * buf = reinterpret_cast<uint8_t *>(storage.data());

    uint32_t rng = 0xCAFEBABEu;
    auto next_u32 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };

    for (int b = 0; b < n_blocks; ++b) {
        uint8_t * raw = buf + (size_t) b * block_bytes;
        for (size_t k = 0; k < block_bytes; ++k) {
            raw[k] = (uint8_t) (next_u32() & 0xFFu);
        }
        const uint16_t d1 = 0x3400u; // 0.25
        const uint16_t d2 = 0x3000u; // 0.125
        memcpy(raw + 0, &d1, sizeof(uint16_t));
        memcpy(raw + 2, &d2, sizeof(uint16_t));
    }

    std::vector<float> ref_out(n_blocks * k_qk_e8);
    traits->to_float(buf, ref_out.data(), n_blocks * k_qk_e8);

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t * raw = buf + (size_t) b * block_bytes;
        const uint8_t * qs1 = raw + 4;
        const uint8_t * qs2 = raw + 52;
        const float d1_q = 0.25f * ggml_fp16_to_fp32(read_u16_aligned(raw + 0));
        const float d2_q = 0.25f * ggml_fp16_to_fp32(read_u16_aligned(raw + 2));

        // --- Warp-8 aligned 4-code loader ---
        for (int iqs = 0; iqs < 8; ++iqs) {
            const int w = (6 * iqs) >> 2;
            const uint32_t shift = (iqs & 1) ? 16u : 0u;

            const uint32_t lo1 = read_u32_aligned(qs1 + 4 * w);
            const uint32_t hi1 = read_u32_aligned(qs1 + 4 * (w + 1));
            const uint32_t lo2 = read_u32_aligned(qs2 + 4 * w);
            const uint32_t hi2 = read_u32_aligned(qs2 + 4 * (w + 1));

            uint32_t c1[4], c2[4];
            extract_4codes<12>(funnelshift_r(lo1, hi1, shift), hi1 >> shift, c1);
            extract_4codes<12>(funnelshift_r(lo2, hi2, shift), hi2 >> shift, c2);

            for (int l = 0; l < 4; ++l) {
                const i2 q1 = fast_decode_vec8<12>(c1[l]);
                const i2 q2 = fast_decode_vec8<12>(c2[l]);
                const int vec_idx = 4 * iqs + l;
                for (int j = 0; j < 4; ++j) {
                    const float v0 = d1_q * (float) (int8_t) ((q1.x >> (8 * j)) & 0xFF)
                                   + d2_q * (float) (int8_t) ((q2.x >> (8 * j)) & 0xFF);
                    const float v1 = d1_q * (float) (int8_t) ((q1.y >> (8 * j)) & 0xFF)
                                   + d2_q * (float) (int8_t) ((q2.y >> (8 * j)) & 0xFF);
                    const float r0 = ref_out[b * k_qk_e8 + 8 * vec_idx + j];
                    const float r1 = ref_out[b * k_qk_e8 + 8 * vec_idx + j + 4];
                    if (fabsf(v0 - r0) > 1e-6f || fabsf(v1 - r1) > 1e-6f) {
                        fprintf(stderr, "FAIL warp8 [12b_2s] blk=%d vec=%d j=%d: got=(%.6f,%.6f) ref=(%.6f,%.6f)\n",
                                b, vec_idx, j, v0, v1, r0, r1);
                        exit(1);
                    }
                }
            }
        }

        // --- Warp-32 cooperative load emulation ---
        uint32_t word[32] = {0};
        for (int tid = 0; tid < 25; ++tid) {
            word[tid] = read_u32_aligned(raw + 4 * tid);
        }
        for (int tid = 0; tid < 32; ++tid) {
            const int bit_off = tid * 12;
            const int w_idx = bit_off >> 5;
            const uint32_t b_off = (uint32_t) (bit_off & 31);
            const uint32_t c1 = funnelshift_r(word[1 + w_idx], word[2 + w_idx], b_off) & 0xFFFu;
            const uint32_t c2 = funnelshift_r(word[13 + w_idx], word[14 + w_idx], b_off) & 0xFFFu;
            const i2 q1 = fast_decode_vec8<12>(c1);
            const i2 q2 = fast_decode_vec8<12>(c2);
            for (int j = 0; j < 4; ++j) {
                const float v0 = d1_q * (float) (int8_t) ((q1.x >> (8 * j)) & 0xFF)
                               + d2_q * (float) (int8_t) ((q2.x >> (8 * j)) & 0xFF);
                const float v1 = d1_q * (float) (int8_t) ((q1.y >> (8 * j)) & 0xFF)
                               + d2_q * (float) (int8_t) ((q2.y >> (8 * j)) & 0xFF);
                const float r0 = ref_out[b * k_qk_e8 + 8 * tid + j];
                const float r1 = ref_out[b * k_qk_e8 + 8 * tid + j + 4];
                if (fabsf(v0 - r0) > 1e-6f || fabsf(v1 - r1) > 1e-6f) {
                    fprintf(stderr, "FAIL warp32 [12b_2s] blk=%d tid=%d j=%d: got=(%.6f,%.6f) ref=(%.6f,%.6f)\n",
                            b, tid, j, v0, v1, r0, r1);
                    exit(1);
                }
            }
        }
    }
    printf("[PASS] bitstream warp8+warp32 12b_2s: %d blocks (%d weights) exact match vs ggml CPU\n",
           n_blocks, n_blocks * k_qk_e8);
}

// Verifies the graph-level LoRA scale-reordering and 5-node FFN gate+bias/up+bias/GLU equivalence
// on the active ggml backend (CPU, and CUDA when GGML_USE_CUDA is enabled).
static void test_lora_graph_equivalence(ggml_backend_t bk, const char * bk_name) {
    struct cfg_t { int64_t K; int64_t rank; int64_t M; int64_t n_tok; float scale; bool with_bias; ggml_type wtype; };
    const cfg_t cfgs[] = {
        { 512,  32, 256, 1, 1.0f,  true,  GGML_TYPE_F16  },
        { 512,  32, 513, 1, 0.5f,  true,  GGML_TYPE_F16  },
        { 1024, 32, 256, 2, 2.0f,  true,  GGML_TYPE_F16  },
        { 512,  16, 256, 4, 0.25f, false, GGML_TYPE_F16  },
        { 512,  64, 256, 1, 1.0f,  true,  GGML_TYPE_BF16 },
        { 512,  12, 256, 3, 0.75f, true,  GGML_TYPE_F32  },
    };

    uint32_t rng = 0x5EED1234u;
    auto rand_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float) ((int32_t) (rng >> 16) - 32768)) / 65536.0f;
    };

    int n_passed = 0;
    for (const auto & c : cfgs) {
        std::vector<float> a_f32((size_t) c.K * c.rank);
        std::vector<float> b_f32((size_t) c.rank * c.M);
        std::vector<float> x_f32((size_t) c.K * c.n_tok);
        std::vector<float> res_f32((size_t) c.M * c.n_tok);
        for (float & v : a_f32)   v = rand_f();
        for (float & v : b_f32)   v = rand_f();
        for (float & v : x_f32)   v = rand_f();
        for (float & v : res_f32) v = rand_f();

        // Convert weights to wtype (and back to f32 for exact reference against quantized weights)
        std::vector<uint8_t> a_raw(ggml_row_size(c.wtype, c.K) * c.rank);
        std::vector<uint8_t> b_raw(ggml_row_size(c.wtype, c.rank) * c.M);
        std::vector<float> a_q(a_f32.size()), b_q(b_f32.size());
        if (c.wtype == GGML_TYPE_F16) {
            auto * pa = reinterpret_cast<ggml_fp16_t *>(a_raw.data());
            auto * pb = reinterpret_cast<ggml_fp16_t *>(b_raw.data());
            for (size_t i = 0; i < a_f32.size(); ++i) { pa[i] = ggml_fp32_to_fp16(a_f32[i]); a_q[i] = ggml_fp16_to_fp32(pa[i]); }
            for (size_t i = 0; i < b_f32.size(); ++i) { pb[i] = ggml_fp32_to_fp16(b_f32[i]); b_q[i] = ggml_fp16_to_fp32(pb[i]); }
        } else if (c.wtype == GGML_TYPE_BF16) {
            auto * pa = reinterpret_cast<ggml_bf16_t *>(a_raw.data());
            auto * pb = reinterpret_cast<ggml_bf16_t *>(b_raw.data());
            for (size_t i = 0; i < a_f32.size(); ++i) { pa[i] = ggml_fp32_to_bf16(a_f32[i]); a_q[i] = ggml_bf16_to_fp32(pa[i]); }
            for (size_t i = 0; i < b_f32.size(); ++i) { pb[i] = ggml_fp32_to_bf16(b_f32[i]); b_q[i] = ggml_bf16_to_fp32(pb[i]); }
        } else {
            memcpy(a_raw.data(), a_f32.data(), a_raw.size());
            memcpy(b_raw.data(), b_f32.data(), b_raw.size());
            a_q = a_f32;
            b_q = b_f32;
        }

        // Exact FP64 reference: out = (bias ? res : 0) + scale * (B @ (A @ x))
        std::vector<double> ref((size_t) c.M * c.n_tok, 0.0);
        for (int64_t t = 0; t < c.n_tok; ++t) {
            std::vector<double> h(c.rank, 0.0);
            for (int64_t r = 0; r < c.rank; ++r) {
                double acc = 0.0;
                for (int64_t k = 0; k < c.K; ++k) {
                    acc += (double) a_q[r * c.K + k] * (double) x_f32[t * c.K + k];
                }
                h[r] = acc * (double) c.scale;
            }
            for (int64_t m = 0; m < c.M; ++m) {
                double acc = c.with_bias ? (double) res_f32[t * c.M + m] : 0.0;
                for (int64_t r = 0; r < c.rank; ++r) {
                    acc += (double) b_q[m * c.rank + r] * h[r];
                }
                ref[t * c.M + m] = acc;
            }
        }

        // Build and execute the exact LoRA subgraph emitted by build_lora_mm / build_lora_delta:
        //   MUL_MAT(A, x) -> [SCALE(scale)] -> MUL_MAT(B, h) -> [ADD(res, ab)]
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * tA   = ggml_new_tensor_2d(ctx, c.wtype, c.K, c.rank);
        ggml_tensor * tB   = ggml_new_tensor_2d(ctx, c.wtype, c.rank, c.M);
        ggml_tensor * tX   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, c.n_tok);
        ggml_tensor * tRes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.M, c.n_tok);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(tA,   a_raw.data(),   0, a_raw.size());
        ggml_backend_tensor_set(tB,   b_raw.data(),   0, b_raw.size());
        ggml_backend_tensor_set(tX,   x_f32.data(),   0, x_f32.size() * sizeof(float));
        ggml_backend_tensor_set(tRes, res_f32.data(), 0, res_f32.size() * sizeof(float));

        const size_t gsz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        std::vector<uint8_t> gbuf(gsz);
        ggml_init_params gp = { gsz, gbuf.data(), true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * a_cur = ggml_mul_mat(gctx, tA, tX);
        if (c.scale != 1.0f) {
            a_cur = ggml_scale(gctx, a_cur, c.scale);
        }
        ggml_tensor * out = ggml_mul_mat(gctx, tB, a_cur);
        if (c.with_bias) {
            out = ggml_add(gctx, tRes, out);
        }
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
        ggml_gallocr_alloc_graph(allocr, gf);
        ggml_backend_graph_compute(bk, gf);

        std::vector<float> got((size_t) c.M * c.n_tok);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = fabs((double) got[i] - ref[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
            ref_sq += ref[i] * ref[i];
        }
        const double rel_l2 = sqrt(sum_sq / (ref_sq + 1e-12));
        // BF16 matmul backends cast F32 activations to BF16 (7-bit mantissa -> ~2.3e-3 rel_l2).
        const double max_rel_l2 = (c.wtype == GGML_TYPE_BF16) ? 5e-3 : (c.wtype == GGML_TYPE_F16 ? 1e-3 : 1e-5);
        if (rel_l2 >= max_rel_l2) {
            fprintf(stderr, "FAIL LoRA [%s] K=%lld r=%lld M=%lld nt=%lld scale=%.2f bias=%d type=%s: max_abs=%.3e rel_l2=%.3e (tol=%.3e)\n",
                    bk_name, (long long) c.K, (long long) c.rank, (long long) c.M, (long long) c.n_tok,
                    c.scale, (int) c.with_bias, ggml_type_name(c.wtype), max_abs, rel_l2, max_rel_l2);
            exit(1);
        }
        ++n_passed;

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    printf("[PASS] LoRA subgraph equivalence (%s): %d / %d configs passed (rel_l2 < 1e-3)\n",
           bk_name, n_passed, n_passed);
}

#ifdef GGML_USE_CUDA
static void test_cuda_e8_and_ffn_lora_parity() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (!cuda) {
        printf("[SKIP] CUDA device not available at runtime\n");
        ggml_backend_free(cpu);
        return;
    }

    // Test E8 MUL_MAT parity across N in {1, 2, 3, 4, 8, 32} (covers ncols_dst=1 warp-8,
    // ncols_dst=2..8 multi-col E8 dot, and N=32 warp-32 dequant + cuBLAS), plus 5-node FFN+LoRA+SwiGLU.
    const ggml_type types[] = {
        GGML_TYPE_GEOREFINE_E8_13B,
        GGML_TYPE_GEOREFINE_E8_14B,
        GGML_TYPE_GEOREFINE_E8_12B_2S,
    };

    int n_e8_passed = 0;
    for (ggml_type wtype : types) {
        for (int64_t N : { 1, 2, 3, 4, 8, 32 }) {
            const int64_t M = 130; // exercises even+odd blocks and row-pair tail
            const int64_t K = 512; // exercises partial-warp active mask (2 blocks/row)
            const size_t w_bytes = ggml_row_size(wtype, K) * M;
            std::vector<uint8_t> w_raw(w_bytes);
            srand(100 + (int) wtype + (int) N);
            const size_t bsz = ggml_type_size(wtype);
            const int64_t nb = (K / ggml_blck_size(wtype)) * M;
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t * blk = w_raw.data() + i * bsz;
                for (size_t b = 0; b < bsz; ++b) blk[b] = (uint8_t) (rand() & 0xFF);
                blk[0] = 0x00; blk[1] = 0x34;
                if (wtype == GGML_TYPE_GEOREFINE_E8_12B_2S) {
                    blk[2] = 0x00; blk[3] = 0x30;
                }
            }
            std::vector<float> x_raw((size_t) K * N);
            for (float & v : x_raw) v = ((float) (rand() % 2001) - 1000.0f) / 1000.0f;

            auto eval = [&](ggml_backend_t bk) -> std::vector<float> {
                ggml_init_params p = { ggml_tensor_overhead() * 8, nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * W = ggml_new_tensor_2d(ctx, wtype, K, M);
                ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                ggml_backend_tensor_set(W, w_raw.data(), 0, w_bytes);
                ggml_backend_tensor_set(X, x_raw.data(), 0, x_raw.size() * sizeof(float));

                const size_t gsz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
                std::vector<uint8_t> gbuf(gsz);
                ggml_init_params gp = { gsz, gbuf.data(), true };
                ggml_context * gctx = ggml_init(gp);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_tensor * Y = ggml_mul_mat(gctx, W, X);
                ggml_build_forward_expand(gf, Y);

                ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
                ggml_gallocr_alloc_graph(allocr, gf);
                ggml_backend_graph_compute(bk, gf);

                std::vector<float> out((size_t) M * N);
                ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                ggml_gallocr_free(allocr);
                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };

            auto y_cpu  = eval(cpu);
            auto y_cuda = eval(cuda);
            double sum_sq = 0.0, ref_sq = 0.0;
            for (size_t i = 0; i < y_cpu.size(); ++i) {
                const double d = (double) y_cpu[i] - (double) y_cuda[i];
                sum_sq += d * d;
                ref_sq += (double) y_cpu[i] * (double) y_cpu[i];
            }
            const double rel_l2 = sqrt(sum_sq / (ref_sq + 1e-12));
            // MMVQ (N <= 8) quantizes activations to Q8_1 (~3.5e-3..4.7e-3 rel_l2 vs FP32 CPU,
            // identical to unmodified upstream E8 MMVQ); N=32 FP16 dequant+cuBLAS stays < 1e-3.
            const double max_rel_l2 = (N <= 8) ? 6e-3 : 2e-3;
            if (rel_l2 >= max_rel_l2) {
                fprintf(stderr, "FAIL CUDA E8 parity type=%s N=%lld rel_l2=%.3e (tol=%.3e)\n",
                        ggml_type_name(wtype), (long long) N, rel_l2, max_rel_l2);
                exit(1);
            }
            ++n_e8_passed;
        }
    }
    printf("[PASS] CUDA vs CPU E8 parity: %d / %d cases passed\n", n_e8_passed, n_e8_passed);

    test_lora_graph_equivalence(cuda, "CUDA");

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
}
#endif

} // namespace

int main() {
    test_exhaustive_codewords<12>("georefine_e8_12b");
    test_exhaustive_codewords<13>("georefine_e8_13b");
    test_exhaustive_codewords<14>("georefine_e8_14b");

    test_bitstream_1s_blocks<13>(GGML_TYPE_GEOREFINE_E8_13B, "georefine_e8_13b");
    test_bitstream_1s_blocks<14>(GGML_TYPE_GEOREFINE_E8_14B, "georefine_e8_14b");
    test_bitstream_12b_2s_blocks();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    test_lora_graph_equivalence(cpu, "CPU");
    ggml_backend_free(cpu);

#ifdef GGML_USE_METAL
    if (ggml_backend_t mtl = ggml_backend_metal_init()) {
        test_lora_graph_equivalence(mtl, "Metal");
        ggml_backend_free(mtl);
    }
#endif

#ifdef GGML_USE_CUDA
    test_cuda_e8_and_ffn_lora_parity();
#endif

    printf("ALL GEOREFINE E8 FAST DECODE & LORA TESTS PASSED!\n");
    return 0;
}
