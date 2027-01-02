#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "lora.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

static constexpr int GGML_CUDA_LORA_MAX_RANK   = 128;
static constexpr int GGML_CUDA_LORA_MAX_TOKENS = 8;

bool ggml_cuda_lora_fusion_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_NO_LORA_FUSION");
        return env == nullptr || atoi(env) == 0;
    }();
    return enabled;
}

bool ggml_cuda_can_fuse_lora_tensors(
        const ggml_tensor * A,
        const ggml_tensor * B,
        const ggml_tensor * x,
        const ggml_tensor * bias,
        const ggml_tensor * dst) {
    if (!ggml_cuda_lora_fusion_enabled()) {
        return false;
    }
    if (!A || !B || !x || !dst) {
        return false;
    }
    if (A->type != B->type || (A->type != GGML_TYPE_F16 && A->type != GGML_TYPE_BF16 && A->type != GGML_TYPE_F32)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(A) || !ggml_is_contiguous(B) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (A->ne[2] != 1 || A->ne[3] != 1 || B->ne[2] != 1 || B->ne[3] != 1 ||
        x->ne[2] != 1 || x->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t K        = A->ne[0];
    const int64_t rank     = A->ne[1];
    const int64_t M        = B->ne[1];
    const int64_t n_tokens = x->ne[1];

    if (B->ne[0] != rank || x->ne[0] != K || dst->ne[0] != M || dst->ne[1] != n_tokens) {
        return false;
    }
    if (rank < 4 || rank > GGML_CUDA_LORA_MAX_RANK || (rank % 4) != 0) {
        return false;
    }
    if (K < 256 || (K % 8) != 0 || M <= 0) {
        return false;
    }
    if (n_tokens < 1 || n_tokens > GGML_CUDA_LORA_MAX_TOKENS) {
        return false;
    }

    if (bias != nullptr) {
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || !ggml_are_same_shape(bias, dst)) {
            return false;
        }
    }

    return true;
}

template <typename T>
static __device__ __forceinline__ void lora_load_8_as_f32(const T * __restrict__ ptr, float out[8]) {
    if constexpr (std::is_same_v<T, half>) {
        const uint4 raw = *(const uint4 *) ptr;
        half2 h[4];
        memcpy(h, &raw, sizeof(uint4));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            out[2 * i + 0] = f.x;
            out[2 * i + 1] = f.y;
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const uint4 raw = *(const uint4 *) ptr;
        nv_bfloat162 b[4];
        memcpy(b, &raw, sizeof(uint4));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = ggml_cuda_cast<float2>(b[i]);
            out[2 * i + 0] = f.x;
            out[2 * i + 1] = f.y;
        }
    } else {
        const float4 f0 = *(const float4 *) (ptr + 0);
        const float4 f1 = *(const float4 *) (ptr + 4);
        out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
        out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
    }
}

// Kernel 1: Split-K matrix-vector / small-batch product A[rank, K] @ x[n_tokens, K]^T
// Writes deterministic FP32 partial sums to partials[split_k, n_tokens, rank].
// Grid: (rank, split_k, 1), Block: (128, 1, 1).
template <typename T, int n_tokens, bool aligned16>
__launch_bounds__(128, 2)
static __global__ void k_lora_a_splitk(
        const T     * __restrict__ A,
        const float * __restrict__ x,
        float       * __restrict__ partials,
        const int64_t K,
        const int     rank,
        const int     split_k) {
    constexpr int NT        = 128;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = NT / warp_size;

    const int r   = (int) blockIdx.x;
    const int sk  = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;

    const int64_t K8           = K >> 3;
    const int64_t k8_per_split = (K8 + split_k - 1) / split_k;
    const int64_t k8_beg       = (int64_t) sk * k8_per_split;
    const int64_t k8_end       = (k8_beg + k8_per_split < K8) ? (k8_beg + k8_per_split) : K8;

    const T * a_row = A + (int64_t) r * K;

    float sum[n_tokens];
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        sum[t] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    if constexpr (aligned16) {
        for (int64_t k8 = k8_beg + tid; k8 < k8_end; k8 += NT) {
            const int64_t k = k8 << 3;
            float av[8];
            lora_load_8_as_f32<T>(a_row + k, av);

#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float * xt = x + (int64_t) t * K + k;
                const float4 x0  = *(const float4 *) (xt + 0);
                const float4 x1  = *(const float4 *) (xt + 4);
                sum[t] = fmaf(av[0], x0.x, sum[t]);
                sum[t] = fmaf(av[1], x0.y, sum[t]);
                sum[t] = fmaf(av[2], x0.z, sum[t]);
                sum[t] = fmaf(av[3], x0.w, sum[t]);
                sum[t] = fmaf(av[4], x1.x, sum[t]);
                sum[t] = fmaf(av[5], x1.y, sum[t]);
                sum[t] = fmaf(av[6], x1.z, sum[t]);
                sum[t] = fmaf(av[7], x1.w, sum[t]);
            }
        }
    } else {
        for (int64_t k8 = k8_beg + tid; k8 < k8_end; k8 += NT) {
            const int64_t k = k8 << 3;
            float av[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                av[j] = ggml_cuda_cast<float>(a_row[k + j]);
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float * xt = x + (int64_t) t * K + k;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum[t] = fmaf(av[j], xt[j], sum[t]);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    __shared__ float s_red[nwarps][n_tokens];
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        sum[t] = warp_reduce_sum<warp_size, true>(sum[t]);
        if (lane == 0) {
            s_red[warp][t] = sum[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            float v = (lane < nwarps) ? s_red[lane][t] : 0.0f;
            v = warp_reduce_sum<warp_size, true>(v);
            if (lane == 0) {
                partials[(sk * n_tokens + t) * rank + r] = v;
            }
        }
    }
}

// Kernel 2 (fast vectorized path for rank % 8 == 0 and 16B-aligned B):
// Reduces partials along split_k, multiplies by scale into shared memory s_h[n_tokens][rank],
// then computes dst[t, row] = (has_bias ? bias[t, row] : 0) + dot(B[row, :], s_h[t, :])
// using LPR lanes per output row with 16-byte coalesced LDG.128 loads.
template <typename T, int n_tokens, bool has_bias, int LPR>
__launch_bounds__(256, 2)
static __global__ void k_lora_b_add_vec(
        const T     * __restrict__ B,
        const float * __restrict__ partials,
        const float * __restrict__ bias,
        float       * __restrict__ dst,
        const int64_t M,
        const int     rank,
        const int     split_k,
        const float   scale) {
    static_assert(LPR == 1 || LPR == 2 || LPR == 4, "LPR must be 1, 2, or 4");

    __shared__ float s_h[n_tokens][GGML_CUDA_LORA_MAX_RANK];

    const int tid = (int) threadIdx.x;

    ggml_cuda_pdl_sync();

    for (int idx = tid; idx < n_tokens * rank; idx += blockDim.x) {
        const int t = idx / rank;
        const int r = idx % rank;
        float acc = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            acc += partials[(sk * n_tokens + t) * rank + r];
        }
        s_h[t][r] = acc * scale;
    }
    __syncthreads();

    const int64_t row    = ((int64_t) blockIdx.x * blockDim.x + tid) / LPR;
    const int     lane_r = tid & (LPR - 1);

    float sum[n_tokens];
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        sum[t] = 0.0f;
    }

    if (row < M) {
        const T * b_row = B + row * rank;
        for (int r0 = lane_r * 8; r0 < rank; r0 += LPR * 8) {
            float bv[8];
            lora_load_8_as_f32<T>(b_row + r0, bv);

#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float4 h0 = *(const float4 *) (&s_h[t][r0 + 0]);
                const float4 h1 = *(const float4 *) (&s_h[t][r0 + 4]);
                sum[t] = fmaf(bv[0], h0.x, sum[t]);
                sum[t] = fmaf(bv[1], h0.y, sum[t]);
                sum[t] = fmaf(bv[2], h0.z, sum[t]);
                sum[t] = fmaf(bv[3], h0.w, sum[t]);
                sum[t] = fmaf(bv[4], h1.x, sum[t]);
                sum[t] = fmaf(bv[5], h1.y, sum[t]);
                sum[t] = fmaf(bv[6], h1.z, sum[t]);
                sum[t] = fmaf(bv[7], h1.w, sum[t]);
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Convergent sub-warp reduction across LPR lanes (all warp lanes execute shfl_xor).
    if constexpr (LPR >= 4) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            sum[t] += ggml_cuda_shfl_xor(sum[t], 2, LPR);
        }
    }
    if constexpr (LPR >= 2) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            sum[t] += ggml_cuda_shfl_xor(sum[t], 1, LPR);
        }
    }

    if (row < M && lane_r == 0) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            float out = sum[t];
            if constexpr (has_bias) {
                out += bias[(int64_t) t * M + row];
            }
            dst[(int64_t) t * M + row] = out;
        }
    }
}

// Kernel 2 fallback for rank % 8 != 0 or non-16B-aligned B (still rank % 4 == 0).
template <typename T, int n_tokens, bool has_bias>
__launch_bounds__(256, 2)
static __global__ void k_lora_b_add_generic(
        const T     * __restrict__ B,
        const float * __restrict__ partials,
        const float * __restrict__ bias,
        float       * __restrict__ dst,
        const int64_t M,
        const int     rank,
        const int     split_k,
        const float   scale) {
    __shared__ float s_h[n_tokens][GGML_CUDA_LORA_MAX_RANK];

    const int tid = (int) threadIdx.x;

    ggml_cuda_pdl_sync();

    for (int idx = tid; idx < n_tokens * rank; idx += blockDim.x) {
        const int t = idx / rank;
        const int r = idx % rank;
        float acc = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            acc += partials[(sk * n_tokens + t) * rank + r];
        }
        s_h[t][r] = acc * scale;
    }
    __syncthreads();

    const int64_t row = (int64_t) blockIdx.x * blockDim.x + tid;

    float sum[n_tokens];
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        sum[t] = 0.0f;
    }

    if (row < M) {
        const T * b_row = B + row * rank;
        for (int r = 0; r < rank; ++r) {
            const float bv = ggml_cuda_cast<float>(b_row[r]);
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                sum[t] = fmaf(bv, s_h[t][r], sum[t]);
            }
        }
    }

    ggml_cuda_pdl_lc();
    if (row < M) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            float out = sum[t];
            if constexpr (has_bias) {
                out += bias[(int64_t) t * M + row];
            }
            dst[(int64_t) t * M + row] = out;
        }
    }
}

template <typename T, int n_tokens>
static void launch_lora_fused_nt(
        ggml_backend_cuda_context & ctx,
        const T     * A_d,
        const T     * B_d,
        const float * x_d,
        const float * bias_d,
        float       * dst_d,
        const int64_t K,
        const int     rank,
        const int64_t M,
        const float   scale) {
    cudaStream_t stream = ctx.stream();
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;

    // Choose split_k so (rank * split_k) fills the GPU's SMs while keeping >= 512 elems per split.
    int split_k = std::max(1, (nsm + rank - 1) / rank);
    split_k     = std::min(split_k, 16);
    split_k     = std::min(split_k, std::max(1, (int) (K / 512)));

    ggml_cuda_pool_alloc<float> partials(ctx.pool(), (size_t) split_k * n_tokens * rank);

    const bool a_aligned16 =
        (((uintptr_t) A_d & 15u) == 0u) &&
        (((uintptr_t) x_d & 15u) == 0u) &&
        (((size_t) K * sizeof(T) & 15u) == 0u) &&
        (((size_t) K * sizeof(float) & 15u) == 0u);

    const ggml_cuda_kernel_launch_params lp_a(dim3((unsigned int) rank, (unsigned int) split_k, 1), dim3(128, 1, 1), 0, stream);
    if (a_aligned16) {
        ggml_cuda_kernel_launch(k_lora_a_splitk<T, n_tokens, true>, lp_a, A_d, x_d, partials.get(), K, rank, split_k);
    } else {
        ggml_cuda_kernel_launch(k_lora_a_splitk<T, n_tokens, false>, lp_a, A_d, x_d, partials.get(), K, rank, split_k);
    }

    const bool b_vec_ok =
        ((rank % 8) == 0) &&
        (((uintptr_t) B_d & 15u) == 0u) &&
        (((size_t) rank * sizeof(T) & 15u) == 0u);

    auto launch_b = [&](auto has_bias_tag) {
        constexpr bool has_bias = decltype(has_bias_tag)::value;
        if (b_vec_ok) {
            if (rank >= 32) {
                constexpr int LPR = 4;
                const int64_t rows_per_block = 256 / LPR;
                const ggml_cuda_kernel_launch_params lp_b(
                    dim3((unsigned int) ((M + rows_per_block - 1) / rows_per_block), 1, 1), dim3(256, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(
                    k_lora_b_add_vec<T, n_tokens, has_bias, LPR>, lp_b,
                    B_d, partials.get(), bias_d, dst_d, M, rank, split_k, scale);
            } else if (rank >= 16) {
                constexpr int LPR = 2;
                const int64_t rows_per_block = 256 / LPR;
                const ggml_cuda_kernel_launch_params lp_b(
                    dim3((unsigned int) ((M + rows_per_block - 1) / rows_per_block), 1, 1), dim3(256, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(
                    k_lora_b_add_vec<T, n_tokens, has_bias, LPR>, lp_b,
                    B_d, partials.get(), bias_d, dst_d, M, rank, split_k, scale);
            } else {
                constexpr int LPR = 1;
                const int64_t rows_per_block = 256 / LPR;
                const ggml_cuda_kernel_launch_params lp_b(
                    dim3((unsigned int) ((M + rows_per_block - 1) / rows_per_block), 1, 1), dim3(256, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(
                    k_lora_b_add_vec<T, n_tokens, has_bias, LPR>, lp_b,
                    B_d, partials.get(), bias_d, dst_d, M, rank, split_k, scale);
            }
        } else {
            const ggml_cuda_kernel_launch_params lp_b(
                dim3((unsigned int) ((M + 255) / 256), 1, 1), dim3(256, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(
                k_lora_b_add_generic<T, n_tokens, has_bias>, lp_b,
                B_d, partials.get(), bias_d, dst_d, M, rank, split_k, scale);
        }
    };

    if (bias_d != nullptr) {
        launch_b(std::true_type{});
    } else {
        launch_b(std::false_type{});
    }
}

template <typename T>
static void launch_lora_fused_type(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * A,
        const ggml_tensor * B,
        const ggml_tensor * x,
        const ggml_tensor * bias,
        ggml_tensor * dst,
        const float scale) {
    const T     * A_d    = (const T     *) A->data;
    const T     * B_d    = (const T     *) B->data;
    const float * x_d    = (const float *) x->data;
    const float * bias_d = bias ? (const float *) bias->data : nullptr;
    float       * dst_d  = (float       *) dst->data;

    const int64_t K        = A->ne[0];
    const int     rank     = (int) A->ne[1];
    const int64_t M        = B->ne[1];
    const int     n_tokens = (int) x->ne[1];

    switch (n_tokens) {
        case 1: launch_lora_fused_nt<T, 1>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        case 2: launch_lora_fused_nt<T, 2>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        case 3: launch_lora_fused_nt<T, 3>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        case 4: launch_lora_fused_nt<T, 4>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        case 5: launch_lora_fused_nt<T, 5>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        case 6: launch_lora_fused_nt<T, 6>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        case 7: launch_lora_fused_nt<T, 7>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        case 8: launch_lora_fused_nt<T, 8>(ctx, A_d, B_d, x_d, bias_d, dst_d, K, rank, M, scale); break;
        default:
            GGML_ABORT("unsupported n_tokens=%d in ggml_cuda_op_lora_fused", n_tokens);
    }
}

void ggml_cuda_op_lora_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * A,
        const ggml_tensor * B,
        const ggml_tensor * x,
        const ggml_tensor * bias,
        ggml_tensor * dst,
        const float scale) {
    GGML_ASSERT(ggml_cuda_can_fuse_lora_tensors(A, B, x, bias, dst));

    switch (A->type) {
        case GGML_TYPE_F16:
            launch_lora_fused_type<half>(ctx, A, B, x, bias, dst, scale);
            break;
        case GGML_TYPE_BF16:
            launch_lora_fused_type<nv_bfloat16>(ctx, A, B, x, bias, dst, scale);
            break;
        case GGML_TYPE_F32:
            launch_lora_fused_type<float>(ctx, A, B, x, bias, dst, scale);
            break;
        default:
            GGML_ABORT("unsupported LoRA weight type: %s", ggml_type_name(A->type));
    }
}
