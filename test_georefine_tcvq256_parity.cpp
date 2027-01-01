#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static constexpr int QK_TCVQ = 128;

static ggml_type tcvq_type_for_k(int k) {
    switch (k) {
        case 3: return GGML_TYPE_GEOREFINE_TCVQ256_K3;
        case 4: return GGML_TYPE_GEOREFINE_TCVQ256_K4;
        case 5: return GGML_TYPE_GEOREFINE_TCVQ256_K5;
        case 6: return GGML_TYPE_GEOREFINE_TCVQ256_K6;
        case 7: return GGML_TYPE_GEOREFINE_TCVQ256_K7;
        default: abort();
    }
}

static size_t tcvq_cb_off(int k) {
    switch (k) {
        case 3: return 256;
        case 4: return 4352;
        case 5: return 12544;
        case 6: return 28928;
        case 7: return 61696;
        default: abort();
    }
}

static uint64_t splitmix64_next(uint64_t & state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void pack_64_syms(const uint8_t syms[64], int k_in, uint8_t * qs) {
    if (k_in == 3) {
        for (int g = 0; g < 8; ++g) {
            uint32_t w = 0;
            for (int j = 0; j < 8; ++j) w |= ((uint32_t)(syms[g * 8 + j] & 0x07u)) << (3 * j);
            qs[g * 3 + 0] = (uint8_t)(w & 0xFFu);
            qs[g * 3 + 1] = (uint8_t)((w >> 8) & 0xFFu);
            qs[g * 3 + 2] = (uint8_t)((w >> 16) & 0xFFu);
        }
    } else if (k_in == 4) {
        for (int j = 0; j < 32; ++j) {
            qs[j] = (uint8_t)((syms[2 * j] & 0x0Fu) | ((syms[2 * j + 1] & 0x0Fu) << 4));
        }
    } else if (k_in == 5) {
        for (int g = 0; g < 8; ++g) {
            uint64_t w = 0;
            for (int j = 0; j < 8; ++j) w |= ((uint64_t)(syms[g * 8 + j] & 0x1Fu)) << (5 * j);
            for (int b = 0; b < 5; ++b) qs[g * 5 + b] = (uint8_t)((w >> (8 * b)) & 0xFFu);
        }
    } else if (k_in == 6) {
        for (int g = 0; g < 16; ++g) {
            uint32_t w = (uint32_t)(syms[g * 4 + 0] & 0x3Fu)
                       | ((uint32_t)(syms[g * 4 + 1] & 0x3Fu) << 6)
                       | ((uint32_t)(syms[g * 4 + 2] & 0x3Fu) << 12)
                       | ((uint32_t)(syms[g * 4 + 3] & 0x3Fu) << 18);
            qs[g * 3 + 0] = (uint8_t)(w & 0xFFu);
            qs[g * 3 + 1] = (uint8_t)((w >> 8) & 0xFFu);
            qs[g * 3 + 2] = (uint8_t)((w >> 16) & 0xFFu);
        }
    } else if (k_in == 7) {
        for (int g = 0; g < 8; ++g) {
            uint64_t w = 0;
            for (int j = 0; j < 8; ++j) w |= ((uint64_t)(syms[g * 8 + j] & 0x7Fu)) << (7 * j);
            for (int b = 0; b < 7; ++b) qs[g * 7 + b] = (uint8_t)((w >> (8 * b)) & 0xFFu);
        }
    }
}

static void fwht_128_cpu(float * v, int64_t n) {
    const float inv = 1.0f / sqrtf(128.0f);
    for (int64_t off = 0; off < n; off += 128) {
        float * b = v + off;
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const float x = b[j];
                    const float y = b[j + h];
                    b[j]     = x + y;
                    b[j + h] = x - y;
                }
            }
        }
        for (int i = 0; i < 128; ++i) b[i] *= inv;
    }
}

static std::vector<float> make_sylvester_128() {
    std::vector<float> h(128 * 128);
    const float sc = 1.0f / sqrtf(128.0f);
    for (uint32_t r = 0; r < 128; ++r) {
        for (uint32_t c = 0; c < 128; ++c) {
            uint32_t p = r & c;
            p ^= p >> 16; p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
            h[r * 128 + c] = (p & 1u) ? -sc : sc;
        }
    }
    return h;
}

static void build_synthetic_tcvq_matrix(
    int k_in, int64_t M, int64_t K, bool row_zero, uint64_t seed,
    std::vector<uint8_t> & out_blocks,
    std::vector<float> & out_ref_rot_f32
) {
    const int64_t n_grp = K / QK_TCVQ;
    const size_t blk_bytes = (size_t)(2 + 8 * k_in);
    out_blocks.resize((size_t)M * (size_t)n_grp * blk_bytes);
    out_ref_rot_f32.resize((size_t)M * (size_t)K);

    const float * lut = ggml_georefine_tcvq256_get_lut_table();
    const float * rel_lut = lut;
    const float * cb = lut + tcvq_cb_off(k_in);
    const uint32_t mask = (1u << k_in) - 1u;

    uint64_t rng = seed;
    uint8_t syms[64];
    for (int64_t r = 0; r < M; ++r) {
        uint8_t cur_st = 0;
        for (int64_t g = 0; g < n_grp; ++g) {
            uint8_t * blk = out_blocks.data() + ((size_t)r * (size_t)n_grp + (size_t)g) * blk_bytes;
            const uint8_t rel_u8 = (uint8_t)(splitmix64_next(rng) & 0xFFu);
            const uint8_t init_st = row_zero ? cur_st : 0u;
            for (int t = 0; t < 64; ++t) {
                syms[t] = (uint8_t)(splitmix64_next(rng) & mask);
            }
            blk[0] = rel_u8;
            blk[1] = init_st;
            pack_64_syms(syms, k_in, blk + 2);

            const float gain = rel_lut[rel_u8];
            uint32_t st = init_st;
            float * dst = out_ref_rot_f32.data() + (size_t)r * (size_t)K + (size_t)g * QK_TCVQ;
            for (int t = 0; t < 64; ++t) {
                const uint32_t idx = (st << k_in) | (uint32_t)syms[t];
                dst[2 * t + 0] = cb[2 * idx + 0] * gain;
                dst[2 * t + 1] = cb[2 * idx + 1] * gain;
                st = idx & 0xFFu;
            }
            cur_st = (uint8_t)st;
        }
    }
}

struct ErrStats {
    double max_abs;
    double rel_l2;
};

static ErrStats compare_vecs(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        fprintf(stderr, "FAIL: size mismatch %zu vs %zu\n", a.size(), b.size());
        exit(1);
    }
    double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            fprintf(stderr, "FAIL: non-finite value at %zu (%g vs %g)\n", i, (double)a[i], (double)b[i]);
            exit(1);
        }
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > max_abs) max_abs = d;
        sum_sq += d * d;
        ref_sq += (double)a[i] * (double)a[i];
    }
    return { max_abs, sqrt(sum_sq / (ref_sq + 1e-18)) };
}

static ggml_backend_t init_gpu_backend(std::string & name_out) {
#ifdef GGML_USE_METAL
    ggml_backend_t bk = ggml_backend_metal_init();
    if (bk) {
        name_out = "Metal";
        return bk;
    }
#endif
#ifdef GGML_USE_CUDA
    ggml_backend_t bk = ggml_backend_cuda_init(0);
    if (bk) {
        name_out = "CUDA";
        return bk;
    }
#endif
    name_out = "NONE";
    return nullptr;
}

static std::vector<float> eval_selenite_linear_on_backend(
    ggml_backend_t bk,
    ggml_type wtype,
    int64_t M, int64_t K, int64_t N,
    const std::vector<uint8_t> & w_raw,
    const std::vector<float> & x_raw,
    const std::vector<float> & sr_raw,
    const std::vector<float> & rms_raw,
    const std::vector<float> & h128_raw
) {
    ggml_init_params p = { ggml_tensor_overhead() * 16, NULL, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * W   = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * X   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * SR  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_tensor * RMS = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, M);
    ggml_tensor * H   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 128);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
    ggml_backend_tensor_set(W,   w_raw.data(),    0, w_raw.size());
    ggml_backend_tensor_set(X,   x_raw.data(),    0, x_raw.size() * sizeof(float));
    ggml_backend_tensor_set(SR,  sr_raw.data(),   0, sr_raw.size() * sizeof(float));
    ggml_backend_tensor_set(RMS, rms_raw.data(),  0, rms_raw.size() * sizeof(float));
    ggml_backend_tensor_set(H,   h128_raw.data(), 0, h128_raw.size() * sizeof(float));

    const size_t gsz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    std::vector<uint8_t> gbuf(gsz);
    ggml_init_params gp = { gsz, gbuf.data(), true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * x_signed = ggml_mul(gctx, X, SR);
    ggml_tensor * x_blk    = ggml_reshape_2d(gctx, x_signed, 128, (K / 128) * N);
    ggml_tensor * x_rot_b  = ggml_mul_mat(gctx, H, x_blk);
    ggml_mul_mat_set_hint(x_rot_b, GGML_HINT_SRC0_IS_HADAMARD);
    ggml_tensor * x_rot    = ggml_reshape_2d(gctx, x_rot_b, K, N);
    ggml_tensor * y_unit   = ggml_mul_mat(gctx, W, x_rot);
    ggml_tensor * Y        = ggml_mul(gctx, y_unit, RMS);
    ggml_build_forward_expand(gf, Y);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(bk, gf);

    std::vector<float> out((size_t)M * (size_t)N);
    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static std::vector<float> eval_mul_mat_id_on_backend(
    ggml_backend_t bk,
    ggml_type wtype,
    int64_t M, int64_t K, int64_t n_exp, int64_t top_k, int64_t n_tok,
    const std::vector<uint8_t> & w_raw,
    const std::vector<float> & x_raw,
    const std::vector<int32_t> & ids_raw
) {
    ggml_init_params p = { ggml_tensor_overhead() * 12, NULL, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * W   = ggml_new_tensor_3d(ctx, wtype, K, M, n_exp);
    ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
    ggml_backend_tensor_set(W,   w_raw.data(),   0, w_raw.size());
    ggml_backend_tensor_set(X,   x_raw.data(),   0, x_raw.size() * sizeof(float));
    ggml_backend_tensor_set(IDS, ids_raw.data(), 0, ids_raw.size() * sizeof(int32_t));

    const size_t gsz = ggml_tensor_overhead() * 24 + ggml_graph_overhead();
    std::vector<uint8_t> gbuf(gsz);
    ggml_init_params gp = { gsz, gbuf.data(), true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * Y = ggml_mul_mat_id(gctx, W, X, IDS);
    ggml_build_forward_expand(gf, Y);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(bk, gf);

    std::vector<float> out((size_t)M * (size_t)top_k * (size_t)n_tok);
    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static std::vector<float> eval_mul_mat_id_add_on_backend(
    ggml_backend_t bk,
    ggml_type wtype0,
    ggml_type wtype1,
    int64_t M, int64_t K, int64_t n_exp, int64_t top_k, int64_t n_tok,
    const std::vector<uint8_t> & w0_raw,
    const std::vector<uint8_t> & w1_raw,
    const std::vector<float> & x_raw,
    const std::vector<int32_t> & ids0_raw,
    const std::vector<int32_t> & ids1_raw
) {
    ggml_init_params p = { ggml_tensor_overhead() * 16, NULL, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * W0   = ggml_new_tensor_3d(ctx, wtype0, K, M, n_exp);
    ggml_tensor * W1   = ggml_new_tensor_3d(ctx, wtype1, K, M, n_exp);
    ggml_tensor * X    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * IDS0 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
    ggml_tensor * IDS1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
    ggml_backend_tensor_set(W0,   w0_raw.data(),   0, w0_raw.size());
    ggml_backend_tensor_set(W1,   w1_raw.data(),   0, w1_raw.size());
    ggml_backend_tensor_set(X,    x_raw.data(),    0, x_raw.size() * sizeof(float));
    ggml_backend_tensor_set(IDS0, ids0_raw.data(), 0, ids0_raw.size() * sizeof(int32_t));
    ggml_backend_tensor_set(IDS1, ids1_raw.data(), 0, ids1_raw.size() * sizeof(int32_t));

    const size_t gsz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    std::vector<uint8_t> gbuf(gsz);
    ggml_init_params gp = { gsz, gbuf.data(), true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * Y0 = ggml_mul_mat_id(gctx, W0, X, IDS0);
    ggml_tensor * Y1 = ggml_mul_mat_id(gctx, W1, X, IDS1);
    ggml_tensor * Y  = ggml_add(gctx, Y0, Y1);
    ggml_build_forward_expand(gf, Y);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(bk, gf);

    std::vector<float> out((size_t)M * (size_t)top_k * (size_t)n_tok);
    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static std::vector<float> eval_get_rows_and_cpy_on_backend(
    ggml_backend_t bk,
    ggml_type wtype,
    int64_t M, int64_t K,
    const std::vector<uint8_t> & w_raw,
    const std::vector<int32_t> & row_ids,
    bool do_cpy
) {
    ggml_init_params p = { ggml_tensor_overhead() * 12, NULL, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * W   = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * IDS = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)row_ids.size());
    ggml_tensor * DST = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
    ggml_backend_tensor_set(W,   w_raw.data(),   0, w_raw.size());
    ggml_backend_tensor_set(IDS, row_ids.data(), 0, row_ids.size() * sizeof(int32_t));

    const size_t gsz = ggml_tensor_overhead() * 24 + ggml_graph_overhead();
    std::vector<uint8_t> gbuf(gsz);
    ggml_init_params gp = { gsz, gbuf.data(), true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * out_t = do_cpy ? ggml_cpy(gctx, W, DST) : ggml_get_rows(gctx, W, IDS);
    ggml_build_forward_expand(gf, out_t);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(bk, gf);

    const size_t n_elem = do_cpy ? (size_t)M * (size_t)K : row_ids.size() * (size_t)K;
    std::vector<float> out(n_elem);
    ggml_backend_tensor_get(out_t, out.data(), 0, n_elem * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static int run_python_fixture_check(const std::string & path, ggml_backend_t cpu, ggml_backend_t gpu, const std::string & gpu_name) {
    std::ifstream fh(path, std::ios::binary);
    if (!fh) {
        fprintf(stderr, "FAIL: cannot open Python parity fixture: %s\n", path.c_str());
        return 1;
    }
    char magic[8];
    fh.read(magic, 8);
    if (memcmp(magic, "TCVQPY01", 8) != 0) {
        fprintf(stderr, "FAIL: bad fixture magic\n");
        return 1;
    }
    std::vector<float> rel_lut(256);
    fh.read((char *)rel_lut.data(), 256 * sizeof(float));
    ggml_georefine_tcvq256_set_rel_u8_lut(rel_lut.data(), 256);
    for (int k = 3; k <= 7; ++k) {
        const size_t nf = (size_t)256 * ((size_t)1 << k) * 2;
        std::vector<float> cb(nf);
        fh.read((char *)cb.data(), nf * sizeof(float));
        ggml_georefine_tcvq256_set_codebook(k, cb.data(), nf);
    }

    int32_t n_cases = 0;
    fh.read((char *)&n_cases, sizeof(int32_t));
    const std::vector<float> h128 = make_sylvester_128();

    int passed = 0;
    for (int c = 0; c < n_cases; ++c) {
        int32_t k_in, M, K, N;
        fh.read((char *)&k_in, 4);
        fh.read((char *)&M, 4);
        fh.read((char *)&K, 4);
        fh.read((char *)&N, 4);
        const size_t blk_bytes = (size_t)(2 + 8 * k_in);
        const size_t w_nbytes = (size_t)M * (size_t)(K / QK_TCVQ) * blk_bytes;
        std::vector<uint8_t> w_raw(w_nbytes);
        std::vector<float> rms(M), sr(K), x((size_t)K * (size_t)N), y_py((size_t)M * (size_t)N);
        fh.read((char *)w_raw.data(), w_nbytes);
        fh.read((char *)rms.data(), rms.size() * sizeof(float));
        fh.read((char *)sr.data(), sr.size() * sizeof(float));
        fh.read((char *)x.data(), x.size() * sizeof(float));
        fh.read((char *)y_py.data(), y_py.size() * sizeof(float));

        const ggml_type wt = tcvq_type_for_k(k_in);
        auto y_cpu = eval_selenite_linear_on_backend(cpu, wt, M, K, N, w_raw, x, sr, rms, h128);
        auto st_cpu = compare_vecs(y_py, y_cpu);
        printf("[PY vs CPU]   k=%d M=%-4d K=%-4d N=%-2d | max_abs=%.3e rel_l2=%.3e | %s\n",
               k_in, M, K, N, st_cpu.max_abs, st_cpu.rel_l2,
               (st_cpu.max_abs < 1e-5 && st_cpu.rel_l2 < 1e-5) ? "PASS" : "FAIL");
        if (st_cpu.max_abs >= 1e-5 || st_cpu.rel_l2 >= 1e-5) return 1;
        passed++;

        if (gpu) {
            auto y_gpu = eval_selenite_linear_on_backend(gpu, wt, M, K, N, w_raw, x, sr, rms, h128);
            auto st_gpu = compare_vecs(y_py, y_gpu);
            auto st_cg  = compare_vecs(y_cpu, y_gpu);
            printf("[PY vs %-5s] k=%d M=%-4d K=%-4d N=%-2d | max_abs=%.3e rel_l2=%.3e (vs CPU %.3e) | %s\n",
                   gpu_name.c_str(), k_in, M, K, N, st_gpu.max_abs, st_gpu.rel_l2, st_cg.max_abs,
                   (st_gpu.max_abs < 1e-5 && st_gpu.rel_l2 < 1e-5) ? "PASS" : "FAIL");
            if (st_gpu.max_abs >= 1e-5 || st_gpu.rel_l2 >= 1e-5) return 1;
            passed++;
        }
    }
    printf("ALL %d PYTHON glcu_tcvq256_codec.py CROSS-CHECK CASES PASSED (< 1e-5)!\n", passed);
    return 0;
}

int main(int argc, char ** argv) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        fprintf(stderr, "FAIL: CPU backend init failed\n");
        return 1;
    }
    std::string gpu_name;
    ggml_backend_t gpu = init_gpu_backend(gpu_name);
    printf("test_georefine_tcvq256_parity: CPU + GPU=%s\n", gpu_name.c_str());

    if (argc == 3 && std::string(argv[1]) == "--compare-py") {
        const int rc = run_python_fixture_check(argv[2], cpu, gpu, gpu_name);
        if (gpu) ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        return rc;
    }

    const std::vector<float> h128 = make_sylvester_128();
    int total_checks = 0;

    // Run full sweep twice: pass 0 = default SplitMix64 codebooks, pass 1 = custom GLA-perturbed codebooks (live GPU sync!)
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 0) {
            ggml_georefine_tcvq256_reset_default_luts();
        } else {
            // Override rel_u8_lut and all 5 codebooks with perturbed GLA tables -> tests runtime LUT versioning!
            std::vector<float> rel_custom(256);
            const float * cur = ggml_georefine_tcvq256_get_lut_table();
            for (int i = 0; i < 256; ++i) rel_custom[i] = cur[i] * (0.97f + 0.06f * (float)(i & 15) / 15.0f);
            ggml_georefine_tcvq256_set_rel_u8_lut(rel_custom.data(), 256);

            uint64_t rng = 0xCAFEBABE12345678ull;
            for (int k = 3; k <= 7; ++k) {
                const size_t nf = (size_t)256 * ((size_t)1 << k) * 2;
                const float * orig_cb = ggml_georefine_tcvq256_get_lut_table() + tcvq_cb_off(k);
                std::vector<float> cb_new(nf);
                for (size_t j = 0; j < nf; ++j) {
                    const float delta = ((float)(int32_t)(splitmix64_next(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.08f;
                    cb_new[j] = orig_cb[j] + delta;
                }
                ggml_georefine_tcvq256_set_codebook(k, cb_new.data(), nf);
            }
        }
        const char * pass_tag = pass == 0 ? "default_cb" : "custom_gla_cb";

        struct Shape { int64_t M, K; };
        const Shape shapes[] = {
            { 128, 256  },
            { 131, 384  },
            { 256, 1152 },
        };

        for (int k = 3; k <= 7; ++k) {
            const ggml_type wt = tcvq_type_for_k(k);
            for (int rz = 0; rz < 2; ++rz) {
                const bool row_zero = (rz == 1);
                for (const auto & s : shapes) {
                    if (pass == 1 && s.K == 384) continue; // keep pass 1 crisp
                    std::vector<uint8_t> w_raw;
                    std::vector<float> w_rot_ref;
                    const uint64_t seed = 10000ull + (uint64_t)pass * 5000ull + (uint64_t)k * 313ull + (uint64_t)rz * 71ull + (uint64_t)s.M;
                    build_synthetic_tcvq_matrix(k, s.M, s.K, row_zero, seed, w_raw, w_rot_ref);

                    uint64_t rng = seed ^ 0xA5A5A5A5ull;
                    std::vector<float> sr(s.K), rms(s.M);
                    for (int64_t j = 0; j < s.K; ++j) sr[j] = (splitmix64_next(rng) & 1u) ? 1.0f : -1.0f;
                    for (int64_t i = 0; i < s.M; ++i) rms[i] = 0.03f + 0.07f * (float)(splitmix64_next(rng) & 0xFFFFu) / 65535.0f;

                    // Explicit primal dense reference: W_primal[i] = rms[i] * (FWHT_128(w_rot_ref[i]) * sR)
                    std::vector<float> w_primal = w_rot_ref;
                    for (int64_t i = 0; i < s.M; ++i) {
                        float * row = w_primal.data() + (size_t)i * (size_t)s.K;
                        fwht_128_cpu(row, s.K);
                        for (int64_t j = 0; j < s.K; ++j) row[j] *= sr[j] * rms[i];
                    }

                    // Test CPY (dequant) and GET_ROWS
                    if (s.K == 256) {
                        const std::vector<int32_t> rids = { 0, 7, (int32_t)(s.M - 1), 3 };
                        std::vector<float> ref_rows(rids.size() * (size_t)s.K);
                        for (size_t ri = 0; ri < rids.size(); ++ri) {
                            memcpy(ref_rows.data() + ri * (size_t)s.K, w_rot_ref.data() + (size_t)rids[ri] * (size_t)s.K, (size_t)s.K * sizeof(float));
                        }
                        auto gr_cpu = eval_get_rows_and_cpy_on_backend(cpu, wt, s.M, s.K, w_raw, rids, false);
                        auto st_gr_cpu = compare_vecs(ref_rows, gr_cpu);
                        if (st_gr_cpu.max_abs >= 1e-6) {
                            fprintf(stderr, "FAIL GET_ROWS CPU k=%d max_abs=%.3e\n", k, st_gr_cpu.max_abs);
                            return 1;
                        }
                        total_checks++;

                        auto cp_cpu = eval_get_rows_and_cpy_on_backend(cpu, wt, s.M, s.K, w_raw, rids, true);
                        auto st_cp_cpu = compare_vecs(w_rot_ref, cp_cpu);
                        if (st_cp_cpu.max_abs >= 1e-6) {
                            fprintf(stderr, "FAIL CPY CPU k=%d max_abs=%.3e\n", k, st_cp_cpu.max_abs);
                            return 1;
                        }
                        total_checks++;

                        if (gpu) {
                            auto gr_gpu = eval_get_rows_and_cpy_on_backend(gpu, wt, s.M, s.K, w_raw, rids, false);
                            auto st_gr_gpu = compare_vecs(ref_rows, gr_gpu);
                            if (st_gr_gpu.max_abs >= 1e-6) {
                                fprintf(stderr, "FAIL GET_ROWS %s k=%d max_abs=%.3e\n", gpu_name.c_str(), k, st_gr_gpu.max_abs);
                                return 1;
                            }
                            total_checks++;

                            auto cp_gpu = eval_get_rows_and_cpy_on_backend(gpu, wt, s.M, s.K, w_raw, rids, true);
                            auto st_cp_gpu = compare_vecs(w_rot_ref, cp_gpu);
                            if (st_cp_gpu.max_abs >= 1e-6) {
                                fprintf(stderr, "FAIL CPY %s k=%d max_abs=%.3e\n", gpu_name.c_str(), k, st_cp_gpu.max_abs);
                                return 1;
                            }
                            total_checks++;
                        }
                    }

                    // Test MUL_MAT with full Selenite v6 activation transform (sR -> FWHT-128 -> TCVQ -> rms)
                    const int64_t Ns[] = { 1, 4, 8, 32 };
                    for (int64_t N : Ns) {
                        if (pass == 1 && (N == 4 || N == 8)) continue;
                        std::vector<float> x((size_t)s.K * (size_t)N);
                        for (size_t i = 0; i < x.size(); ++i) {
                            x[i] = ((float)(int32_t)(splitmix64_next(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
                        }
                        std::vector<float> y_ref((size_t)s.M * (size_t)N, 0.0f);
                        for (int64_t n = 0; n < N; ++n) {
                            for (int64_t m = 0; m < s.M; ++m) {
                                double acc = 0.0;
                                const float * wp = w_primal.data() + (size_t)m * (size_t)s.K;
                                const float * xp = x.data() + (size_t)n * (size_t)s.K;
                                for (int64_t j = 0; j < s.K; ++j) acc += (double)wp[j] * (double)xp[j];
                                y_ref[(size_t)n * (size_t)s.M + (size_t)m] = (float)acc;
                            }
                        }

                        auto y_cpu = eval_selenite_linear_on_backend(cpu, wt, s.M, s.K, N, w_raw, x, sr, rms, h128);
                        auto st_cpu = compare_vecs(y_ref, y_cpu);
                        if (st_cpu.max_abs >= 1e-5 || st_cpu.rel_l2 >= 1e-5) {
                            fprintf(stderr, "FAIL MUL_MAT CPU (%s k=%d rz=%d M=%lld K=%lld N=%lld) max_abs=%.3e rel_l2=%.3e\n",
                                    pass_tag, k, rz, (long long)s.M, (long long)s.K, (long long)N, st_cpu.max_abs, st_cpu.rel_l2);
                            return 1;
                        }
                        total_checks++;

                        if (gpu) {
                            auto y_gpu = eval_selenite_linear_on_backend(gpu, wt, s.M, s.K, N, w_raw, x, sr, rms, h128);
                            auto st_gpu = compare_vecs(y_ref, y_gpu);
                            if (st_gpu.max_abs >= 1e-5 || st_gpu.rel_l2 >= 1e-5) {
                                fprintf(stderr, "FAIL MUL_MAT %s (%s k=%d rz=%d M=%lld K=%lld N=%lld) max_abs=%.3e rel_l2=%.3e\n",
                                        gpu_name.c_str(), pass_tag, k, rz, (long long)s.M, (long long)s.K, (long long)N, st_gpu.max_abs, st_gpu.rel_l2);
                                return 1;
                            }
                            total_checks++;
                        }
                    }
                }
            }

            // Test MUL_MAT_ID with -1 skipped expert slots!
            const int64_t M_e = 128, K_e = 256, n_exp = 4, top_k = 3;
            const size_t exp_bytes = (size_t)M_e * (size_t)(K_e / QK_TCVQ) * (size_t)(2 + 8 * k);
            std::vector<uint8_t> w_all((size_t)n_exp * exp_bytes);
            std::vector<std::vector<float>> w_ref_e(n_exp);
            for (int64_t e = 0; e < n_exp; ++e) {
                std::vector<uint8_t> we;
                build_synthetic_tcvq_matrix(k, M_e, K_e, true, 90000ull + (uint64_t)pass * 1000 + (uint64_t)k * 37 + (uint64_t)e, we, w_ref_e[e]);
                memcpy(w_all.data() + (size_t)e * exp_bytes, we.data(), exp_bytes);
            }
            for (int64_t n_tok : { (int64_t)1, (int64_t)8, (int64_t)16 }) {
                uint64_t rng = 424242ull + (uint64_t)k * 19 + (uint64_t)n_tok;
                std::vector<float> x((size_t)K_e * (size_t)n_tok);
                for (size_t i = 0; i < x.size(); ++i) {
                    x[i] = ((float)(int32_t)(splitmix64_next(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
                }
                std::vector<int32_t> ids((size_t)top_k * (size_t)n_tok);
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t s = 0; s < top_k; ++s) {
                        const int32_t v = (int32_t)((t + s) % (n_exp + 2)) - 1; // includes -1 and valid 0..n_exp-1
                        ids[(size_t)t * (size_t)top_k + (size_t)s] = (v >= n_exp) ? -1 : v;
                    }
                }
                std::vector<float> y_ref((size_t)M_e * (size_t)top_k * (size_t)n_tok, 0.0f);
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t s = 0; s < top_k; ++s) {
                        const int32_t e = ids[(size_t)t * (size_t)top_k + (size_t)s];
                        if (e < 0) continue; // skipped slot MUST be exact 0.0
                        for (int64_t m = 0; m < M_e; ++m) {
                            double acc = 0.0;
                            const float * wp = w_ref_e[e].data() + (size_t)m * (size_t)K_e;
                            const float * xp = x.data() + (size_t)t * (size_t)K_e;
                            for (int64_t j = 0; j < K_e; ++j) acc += (double)wp[j] * (double)xp[j];
                            y_ref[((size_t)t * (size_t)top_k + (size_t)s) * (size_t)M_e + (size_t)m] = (float)acc;
                        }
                    }
                }
                auto y_cpu = eval_mul_mat_id_on_backend(cpu, wt, M_e, K_e, n_exp, top_k, n_tok, w_all, x, ids);
                auto st_cpu = compare_vecs(y_ref, y_cpu);
                if (st_cpu.max_abs >= 1e-5 || st_cpu.rel_l2 >= 1e-5) {
                    fprintf(stderr, "FAIL MUL_MAT_ID CPU (%s k=%d n_tok=%lld) max_abs=%.3e rel_l2=%.3e\n",
                            pass_tag, k, (long long)n_tok, st_cpu.max_abs, st_cpu.rel_l2);
                    return 1;
                }
                total_checks++;

                if (gpu) {
                    auto y_gpu = eval_mul_mat_id_on_backend(gpu, wt, M_e, K_e, n_exp, top_k, n_tok, w_all, x, ids);
                    auto st_gpu = compare_vecs(y_ref, y_gpu);
                    if (st_gpu.max_abs >= 1e-5 || st_gpu.rel_l2 >= 1e-5) {
                        fprintf(stderr, "FAIL MUL_MAT_ID %s (%s k=%d n_tok=%lld) max_abs=%.3e rel_l2=%.3e\n",
                                gpu_name.c_str(), pass_tag, k, (long long)n_tok, st_gpu.max_abs, st_gpu.rel_l2);
                        return 1;
                    }
                    total_checks++;
                }
            }
            // Test two-bucket MUL_MAT_ID + ADD accumulation (exercises CUDA fusion.cu guard & mixed-rate MoE sum)
            if (pass == 0 && k == 5) {
                std::vector<int32_t> ids0((size_t)top_k * 2), ids1((size_t)top_k * 2);
                for (int64_t t = 0; t < 2; ++t) {
                    for (int64_t s = 0; s < top_k; ++s) {
                        const int32_t e = (int32_t)((t + s) % n_exp);
                        ids0[(size_t)t * (size_t)top_k + (size_t)s] = (e < 2) ? e : -1;
                        ids1[(size_t)t * (size_t)top_k + (size_t)s] = (e >= 2) ? e : -1;
                    }
                }
                uint64_t rng = 777777ull;
                std::vector<float> x2((size_t)K_e * 2);
                for (size_t i = 0; i < x2.size(); ++i) {
                    x2[i] = ((float)(int32_t)(splitmix64_next(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
                }
                std::vector<float> y_sum_ref((size_t)M_e * (size_t)top_k * 2, 0.0f);
                for (int64_t t = 0; t < 2; ++t) {
                    for (int64_t s = 0; s < top_k; ++s) {
                        const int32_t e = (int32_t)((t + s) % n_exp);
                        for (int64_t m = 0; m < M_e; ++m) {
                            double acc = 0.0;
                            const float * wp = w_ref_e[e].data() + (size_t)m * (size_t)K_e;
                            const float * xp = x2.data() + (size_t)t * (size_t)K_e;
                            for (int64_t j = 0; j < K_e; ++j) acc += (double)wp[j] * (double)xp[j];
                            y_sum_ref[((size_t)t * (size_t)top_k + (size_t)s) * (size_t)M_e + (size_t)m] = (float)acc;
                        }
                    }
                }
                auto y_add_cpu = eval_mul_mat_id_add_on_backend(cpu, wt, wt, M_e, K_e, n_exp, top_k, 2, w_all, w_all, x2, ids0, ids1);
                auto st_add_cpu = compare_vecs(y_sum_ref, y_add_cpu);
                if (st_add_cpu.max_abs >= 1e-5 || st_add_cpu.rel_l2 >= 1e-5) {
                    fprintf(stderr, "FAIL MUL_MAT_ID+ADD CPU k=%d max_abs=%.3e rel_l2=%.3e\n", k, st_add_cpu.max_abs, st_add_cpu.rel_l2);
                    return 1;
                }
                total_checks++;
                if (gpu) {
                    auto y_add_gpu = eval_mul_mat_id_add_on_backend(gpu, wt, wt, M_e, K_e, n_exp, top_k, 2, w_all, w_all, x2, ids0, ids1);
                    auto st_add_gpu = compare_vecs(y_sum_ref, y_add_gpu);
                    if (st_add_gpu.max_abs >= 1e-5 || st_add_gpu.rel_l2 >= 1e-5) {
                        fprintf(stderr, "FAIL MUL_MAT_ID+ADD %s k=%d max_abs=%.3e rel_l2=%.3e\n", gpu_name.c_str(), k, st_add_gpu.max_abs, st_add_gpu.rel_l2);
                        return 1;
                    }
                    total_checks++;
                }
            }
            printf("[%s] k=%d (zero_prefix + row_zero + FWHT-128 + sR + rms + MUL_MAT + MUL_MAT_ID[-1] + GET_ROWS + CPY): PASS\n",
                   pass_tag, k);
        }
    }

    ggml_georefine_tcvq256_reset_default_luts();
    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);

    printf("ALL %d GEOREFINE_TCVQ256 PARITY CHECKS PASSED (CPU + %s, max_abs < 1e-5)!\n",
           total_checks, gpu_name.c_str());
    return 0;
}
