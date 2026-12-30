#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"
#include "ggml-alloc.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void run_test(int64_t M, int64_t K, int64_t N, unsigned seed) {
    const ggml_type wtype = GGML_TYPE_GEOREFINE_BW16;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t mtl = ggml_backend_metal_init();
    if (!mtl) { printf("FAIL: metal init failed\n"); exit(1); }

    const size_t w_bytes = ggml_row_size(wtype, K) * M;
    std::vector<uint8_t> w_raw(w_bytes);
    srand(seed);
    const size_t bsz = ggml_type_size(wtype);
    const int64_t nb = (K / ggml_blck_size(wtype)) * M;
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t * blk = w_raw.data() + i * bsz;
        for (size_t b = 0; b < bsz; ++b) blk[b] = (uint8_t)(rand() & 0xFF);
        // Set valid fp16 scales: alternate 0x3400 (0.25), 0x3000 (0.125), 0x2C00 (0.0625), 0xB000 (-0.125)
        static const uint16_t scales[4] = { 0x3400u, 0x3000u, 0x2C00u, 0xB000u };
        uint16_t d = scales[i & 3];
        blk[0] = (uint8_t)(d & 0xFFu);
        blk[1] = (uint8_t)(d >> 8);
        // Valid RM(1,4) cid in 0..31
        for (int sb = 0; sb < 4; ++sb) {
            blk[2 + sb] = (uint8_t)(rand() & 31);
        }
    }
    std::vector<float> x_raw(K * N);
    for (size_t i = 0; i < x_raw.size(); ++i) {
        x_raw[i] = ((float)(rand() % 2001) - 1000.0f) / 1000.0f;
    }

    auto eval_backend = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params p = { ggml_tensor_overhead() * 8, NULL, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, wtype, K, M);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(W, w_raw.data(), 0, w_bytes);
        ggml_backend_tensor_set(X, x_raw.data(), 0, x_raw.size() * sizeof(float));

        size_t gsz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> gbuf(gsz);
        ggml_init_params gp = { gsz, gbuf.data(), true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * Y = ggml_mul_mat(gctx, W, X);
        ggml_build_forward_expand(gf, Y);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
        ggml_gallocr_alloc_graph(allocr, gf);
        ggml_backend_graph_compute(bk, gf);

        std::vector<float> out(M * N);
        ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    auto y_cpu = eval_backend(cpu);
    auto y_mtl = eval_backend(mtl);

    double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < y_cpu.size(); ++i) {
        double d = fabs((double)y_cpu[i] - (double)y_mtl[i]);
        if (d > max_abs) max_abs = d;
        sum_sq += d * d;
        ref_sq += (double)y_cpu[i] * (double)y_cpu[i];
    }
    double rel_l2 = sqrt(sum_sq / (ref_sq + 1e-12));
    printf("georefine_bw16       M=%-4lld K=%-4lld N=%-3lld | max_abs=%.6e rel_l2=%.6e | %s\n",
           (long long)M, (long long)K, (long long)N, max_abs, rel_l2,
           rel_l2 < 1e-3 ? "PASS" : "FAIL");
    if (rel_l2 >= 1e-3) exit(1);

    ggml_backend_free(mtl);
    ggml_backend_free(cpu);
}

int main() {
    // Test multiple shapes:
    //  - (128, 512): Qwen4-35B-A3B MoE down_proj K=512
    //  - (256, 2048): Qwen4-35B-A3B MoE gate_up_proj K=2048
    //  - (131, 192): non-multiple-of-4 M and non-multiple-of-512 K (3 blocks)
    //  - (128, 5120): Qwen3.8-27B hidden_size K=5120
    struct Shape { int64_t M, K; };
    const Shape shapes[] = {
        { 128, 512  },
        { 256, 2048 },
        { 131, 192  },
        { 128, 5120 },
    };
    int total = 0;
    for (const auto & s : shapes) {
        for (int64_t N : {1, 4, 8, 32}) {
            run_test(s.M, s.K, N, 147u + (unsigned)total * 17u);
            total++;
        }
    }
    printf("ALL %d GEOREFINE_BW16 METAL vs CPU PARITY TESTS PASSED!\n", total);
    return 0;
}
