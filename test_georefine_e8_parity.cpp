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

static void run_test(ggml_type wtype, const char * name, int64_t M, int64_t K, int64_t N) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t mtl = ggml_backend_metal_init();
    if (!mtl) { printf("FAIL: metal init failed\n"); exit(1); }

    const size_t w_bytes = ggml_row_size(wtype, K) * M;
    std::vector<uint8_t> w_raw(w_bytes);
    srand(42 + (int)wtype);
    const size_t bsz = ggml_type_size(wtype);
    const int64_t nb = (K / ggml_blck_size(wtype)) * M;
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t * blk = w_raw.data() + i * bsz;
        for (size_t b = 0; b < bsz; ++b) blk[b] = (uint8_t)(rand() & 0xFF);
        // Set valid fp16 scales (0x3400 = 0.25, 0x3000 = 0.125)
        blk[0] = 0x00; blk[1] = 0x34;
        if (wtype == GGML_TYPE_GEOREFINE_E8_12B_2S) {
            blk[2] = 0x00; blk[3] = 0x30;
        }
    }
    std::vector<float> x_raw(K * N);
    for (size_t i = 0; i < x_raw.size(); ++i) x_raw[i] = ((float)(rand() % 2001) - 1000.0f) / 1000.0f;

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
    printf("%-20s M=%-4lld K=%-4lld N=%-3lld | max_abs=%.6e rel_l2=%.6e | %s\n",
           name, (long long)M, (long long)K, (long long)N, max_abs, rel_l2,
           rel_l2 < 1e-3 ? "PASS" : "FAIL");
    if (rel_l2 >= 1e-3) exit(1);

    ggml_backend_free(mtl);
    ggml_backend_free(cpu);
}

int main() {
    for (int64_t N : {1, 4, 8, 32}) {
        run_test(GGML_TYPE_GEOREFINE_E8_13B,    "georefine_e8_13b",    128, 512, N);
        run_test(GGML_TYPE_GEOREFINE_E8_14B,    "georefine_e8_14b",    128, 512, N);
        run_test(GGML_TYPE_GEOREFINE_E8_12B_2S, "georefine_e8_12b_2s", 128, 512, N);
    }
    printf("ALL 12 METAL vs CPU PARITY TESTS PASSED!\n");
    return 0;
}
