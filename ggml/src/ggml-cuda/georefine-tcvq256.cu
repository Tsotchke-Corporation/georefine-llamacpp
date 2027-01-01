#include "georefine-tcvq256.cuh"
#include "common.cuh"
#include "common-arch.cuh"
#include "common-float.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cstdint>
#include <mutex>

static std::mutex g_tcvq256_cuda_lut_mutex;
static float    * g_tcvq256_cuda_lut_ptrs[GGML_CUDA_MAX_DEVICES] = { nullptr };
static uint64_t   g_tcvq256_cuda_lut_vers[GGML_CUDA_MAX_DEVICES] = { 0 };

const float * ggml_cuda_georefine_tcvq256_get_lut(int device, cudaStream_t stream) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    std::lock_guard<std::mutex> lock(g_tcvq256_cuda_lut_mutex);
    const uint64_t ver    = ggml_georefine_tcvq256_get_lut_version();
    const size_t   nbytes = (size_t) GEOREFINE_TCVQ256_LUT_TOTAL_FLOATS * sizeof(float);
    if (g_tcvq256_cuda_lut_ptrs[device] == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &g_tcvq256_cuda_lut_ptrs[device], nbytes));
        g_tcvq256_cuda_lut_vers[device] = 0;
    }
    if (g_tcvq256_cuda_lut_vers[device] != ver) {
        const float * host_lut = ggml_georefine_tcvq256_get_lut_table();
        CUDA_CHECK(cudaMemcpyAsync(g_tcvq256_cuda_lut_ptrs[device], host_lut, nbytes, cudaMemcpyHostToDevice, stream));
        g_tcvq256_cuda_lut_vers[device] = ver;
    }
    return g_tcvq256_cuda_lut_ptrs[device];
}

template <int k_in>
static __device__ __forceinline__ uint32_t georefine_tcvq256_extract_sym_cuda(const uint8_t * qs, int t) {
    const int bit = k_in * t;
    const int bo  = bit >> 3;
    const int sh  = bit & 7;
    uint32_t v = (uint32_t) qs[bo];
    if (sh + k_in > 8) {
        v |= ((uint32_t) qs[bo + 1]) << 8;
    }
    return (v >> sh) & ((1u << k_in) - 1u);
}

template <int k_in, int cb_off, typename block_q>
static __device__ __forceinline__ float4 georefine_tcvq256_decode_lane4_cuda(
        const block_q & xb,
        int lane,
        const float * __restrict__ rel_lut,
        const float2 * __restrict__ cb2) {
    const int t0 = lane * 2;
    const uint32_t s0 = georefine_tcvq256_extract_sym_cuda<k_in>(xb.qs, t0);
    const uint32_t s1 = georefine_tcvq256_extract_sym_cuda<k_in>(xb.qs, t0 + 1);
    uint32_t st0;
    if constexpr (k_in == 3) {
        if (lane == 0) {
            st0 = (uint32_t) xb.init_st;
        } else if (lane == 1) {
            const uint32_t sm2 = georefine_tcvq256_extract_sym_cuda<3>(xb.qs, 0);
            const uint32_t sm1 = georefine_tcvq256_extract_sym_cuda<3>(xb.qs, 1);
            st0 = (((uint32_t) xb.init_st << 6) | (sm2 << 3) | sm1) & 0xFFu;
        } else {
            const uint32_t sm3 = georefine_tcvq256_extract_sym_cuda<3>(xb.qs, t0 - 3);
            const uint32_t sm2 = georefine_tcvq256_extract_sym_cuda<3>(xb.qs, t0 - 2);
            const uint32_t sm1 = georefine_tcvq256_extract_sym_cuda<3>(xb.qs, t0 - 1);
            st0 = ((sm3 << 6) | (sm2 << 3) | sm1) & 0xFFu;
        }
    } else {
        if (lane == 0) {
            st0 = (uint32_t) xb.init_st;
        } else {
            const uint32_t sm2 = georefine_tcvq256_extract_sym_cuda<k_in>(xb.qs, t0 - 2);
            const uint32_t sm1 = georefine_tcvq256_extract_sym_cuda<k_in>(xb.qs, t0 - 1);
            st0 = ((sm2 << k_in) | sm1) & 0xFFu;
        }
    }
    const uint32_t idx0 = (st0 << k_in) | s0;
    const uint32_t st1  = idx0 & 0xFFu;
    const uint32_t idx1 = (st1 << k_in) | s1;
    const float2 c0 = cb2[idx0];
    const float2 c1 = cb2[idx1];
    const float gain = rel_lut[xb.rel_u8];
    return make_float4(c0.x * gain, c0.y * gain, c1.x * gain, c1.y * gain);
}

template <int k_in, int cb_off, typename block_q, typename dst_t>
static __global__ void k_dequantize_georefine_tcvq256(
        const void  * __restrict__ vx,
        dst_t       * __restrict__ y,
        const float * __restrict__ lut,
        const int64_t nb) {
    const block_q * x       = (const block_q *) vx;
    const float   * rel_lut = lut + GEOREFINE_TCVQ256_LUT_REL_OFF;
    const float2  * cb2     = (const float2 *) (lut + cb_off);
    const int lane = threadIdx.x;

    for (int64_t ib = blockIdx.x; ib < nb; ib += gridDim.x) {
        const float4 w = georefine_tcvq256_decode_lane4_cuda<k_in, cb_off, block_q>(x[ib], lane, rel_lut, cb2);
        dst_t * out = y + ib * QK_GEOREFINE_TCVQ256 + lane * 4;
        out[0] = ggml_cuda_cast<dst_t>(w.x);
        out[1] = ggml_cuda_cast<dst_t>(w.y);
        out[2] = ggml_cuda_cast<dst_t>(w.z);
        out[3] = ggml_cuda_cast<dst_t>(w.w);
    }
}

template <int k_in, int cb_off, typename block_q, typename dst_t>
static void dequantize_row_georefine_tcvq256_impl(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % QK_GEOREFINE_TCVQ256 == 0);
    const int64_t nb = k / QK_GEOREFINE_TCVQ256;
    if (nb == 0) return;
    const float * lut = ggml_cuda_georefine_tcvq256_get_lut(ggml_cuda_get_device(), stream);
    const int grid = (int) std::min<int64_t>(nb, 65535);
    k_dequantize_georefine_tcvq256<k_in, cb_off, block_q, dst_t><<<grid, 32, 0, stream>>>(vx, y, lut, nb);
}

#define DEFINE_DEQUANT_CUDA_WRAPPERS(KSYM, K_IN, CB_OFF, BLK_T) \
void dequantize_row_georefine_tcvq256_##KSYM##_f32_cuda(const void * vx, float * y, const int64_t k, cudaStream_t stream) { \
    dequantize_row_georefine_tcvq256_impl<K_IN, CB_OFF, BLK_T, float>(vx, y, k, stream); \
} \
void dequantize_row_georefine_tcvq256_##KSYM##_f16_cuda(const void * vx, half * y, const int64_t k, cudaStream_t stream) { \
    dequantize_row_georefine_tcvq256_impl<K_IN, CB_OFF, BLK_T, half>(vx, y, k, stream); \
} \
void dequantize_row_georefine_tcvq256_##KSYM##_bf16_cuda(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream) { \
    dequantize_row_georefine_tcvq256_impl<K_IN, CB_OFF, BLK_T, nv_bfloat16>(vx, y, k, stream); \
}

DEFINE_DEQUANT_CUDA_WRAPPERS(k3, 3, GEOREFINE_TCVQ256_LUT_CB_K3_OFF, block_georefine_tcvq256_k3)
DEFINE_DEQUANT_CUDA_WRAPPERS(k4, 4, GEOREFINE_TCVQ256_LUT_CB_K4_OFF, block_georefine_tcvq256_k4)
DEFINE_DEQUANT_CUDA_WRAPPERS(k5, 5, GEOREFINE_TCVQ256_LUT_CB_K5_OFF, block_georefine_tcvq256_k5)
DEFINE_DEQUANT_CUDA_WRAPPERS(k6, 6, GEOREFINE_TCVQ256_LUT_CB_K6_OFF, block_georefine_tcvq256_k6)
DEFINE_DEQUANT_CUDA_WRAPPERS(k7, 7, GEOREFINE_TCVQ256_LUT_CB_K7_OFF, block_georefine_tcvq256_k7)
#undef DEFINE_DEQUANT_CUDA_WRAPPERS

template <int k_in, int cb_off, typename block_q, typename dst_t>
static __global__ void k_dequantize_nc_georefine_tcvq256(
        const void  * __restrict__ vx,
        dst_t       * __restrict__ y,
        const float * __restrict__ lut,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne0203,
        int64_t s01, int64_t s02, int64_t s03) {
    const block_q * x       = (const block_q *) vx;
    const float   * rel_lut = lut + GEOREFINE_TCVQ256_LUT_REL_OFF;
    const float2  * cb2     = (const float2 *) (lut + cb_off);
    const int64_t   nb      = ne00 / QK_GEOREFINE_TCVQ256;
    const int       lane    = threadIdx.x;

    for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
        const int64_t i02 = i0203 % ne02;
        const int64_t i03 = i0203 / ne02;
        for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
            const int64_t ibx0 = i03 * s03 + i02 * s02 + i01 * s01;
            dst_t * y_row = y + (i0203 * ne01 + i01) * ne00;
            for (int64_t ib = blockIdx.x; ib < nb; ib += gridDim.x) {
                const float4 w = georefine_tcvq256_decode_lane4_cuda<k_in, cb_off, block_q>(x[ibx0 + ib], lane, rel_lut, cb2);
                dst_t * out = y_row + ib * QK_GEOREFINE_TCVQ256 + lane * 4;
                out[0] = ggml_cuda_cast<dst_t>(w.x);
                out[1] = ggml_cuda_cast<dst_t>(w.y);
                out[2] = ggml_cuda_cast<dst_t>(w.z);
                out[3] = ggml_cuda_cast<dst_t>(w.w);
            }
        }
    }
}

template <int k_in, int cb_off, typename block_q, typename dst_t>
static void dequantize_nc_georefine_tcvq256_impl(
        const void * vx, dst_t * y,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_GEOREFINE_TCVQ256 == 0);
    const int64_t nb = ne00 / QK_GEOREFINE_TCVQ256;
    const int64_t ne0203 = ne02 * ne03;
    if (nb == 0 || ne01 == 0 || ne0203 == 0) return;
    const float * lut = ggml_cuda_georefine_tcvq256_get_lut(ggml_cuda_get_device(), stream);
    const dim3 grid(
        (unsigned int) std::min<int64_t>(nb, 65535),
        (unsigned int) std::min<int64_t>(ne01, 65535),
        (unsigned int) std::min<int64_t>(ne0203, 65535));
    k_dequantize_nc_georefine_tcvq256<k_in, cb_off, block_q, dst_t><<<grid, 32, 0, stream>>>(
        vx, y, lut, ne00, ne01, ne02, ne0203, s01, s02, s03);
}

#define DEFINE_DEQUANT_NC_CUDA_WRAPPERS(KSYM, K_IN, CB_OFF, BLK_T) \
void dequantize_nc_georefine_tcvq256_##KSYM##_f32_cuda(const void * vx, float * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream) { \
    dequantize_nc_georefine_tcvq256_impl<K_IN, CB_OFF, BLK_T, float>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, stream); \
} \
void dequantize_nc_georefine_tcvq256_##KSYM##_f16_cuda(const void * vx, half * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream) { \
    dequantize_nc_georefine_tcvq256_impl<K_IN, CB_OFF, BLK_T, half>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, stream); \
} \
void dequantize_nc_georefine_tcvq256_##KSYM##_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream) { \
    dequantize_nc_georefine_tcvq256_impl<K_IN, CB_OFF, BLK_T, nv_bfloat16>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, stream); \
}

DEFINE_DEQUANT_NC_CUDA_WRAPPERS(k3, 3, GEOREFINE_TCVQ256_LUT_CB_K3_OFF, block_georefine_tcvq256_k3)
DEFINE_DEQUANT_NC_CUDA_WRAPPERS(k4, 4, GEOREFINE_TCVQ256_LUT_CB_K4_OFF, block_georefine_tcvq256_k4)
DEFINE_DEQUANT_NC_CUDA_WRAPPERS(k5, 5, GEOREFINE_TCVQ256_LUT_CB_K5_OFF, block_georefine_tcvq256_k5)
DEFINE_DEQUANT_NC_CUDA_WRAPPERS(k6, 6, GEOREFINE_TCVQ256_LUT_CB_K6_OFF, block_georefine_tcvq256_k6)
DEFINE_DEQUANT_NC_CUDA_WRAPPERS(k7, 7, GEOREFINE_TCVQ256_LUT_CB_K7_OFF, block_georefine_tcvq256_k7)
#undef DEFINE_DEQUANT_NC_CUDA_WRAPPERS

template <int k_in, int cb_off, typename block_q, typename dst_t>
static __global__ void k_get_rows_georefine_tcvq256(
        const void    * __restrict__ src0,
        const int32_t * __restrict__ src1,
        dst_t         * __restrict__ dst,
        const float   * __restrict__ lut,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12,
        size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3) {
    const int64_t nb = ne00 / QK_GEOREFINE_TCVQ256;
    const float  * rel_lut = lut + GEOREFINE_TCVQ256_LUT_REL_OFF;
    const float2 * cb2     = (const float2 *) (lut + cb_off);
    const int lane = threadIdx.x;
    const int64_t i10 = blockIdx.x;

    for (int64_t z = blockIdx.z; z < ne11 * ne12; z += gridDim.z) {
        const int64_t i11 = z % ne11;
        const int64_t i12 = z / ne11;
        const int32_t i01 = *(const int32_t *) ((const char *) src1 + i10 * nb10 + i11 * nb11 + i12 * nb12);

        const block_q * src_row = (const block_q *) ((const char *) src0 + (size_t) i01 * nb01 + (size_t) i11 * nb02 + (size_t) i12 * nb03);
        dst_t         * dst_row = (dst_t *)         ((char *)       dst  + (size_t) i10 * nb1  + (size_t) i11 * nb2  + (size_t) i12 * nb3);

        for (int64_t ib = blockIdx.y; ib < nb; ib += gridDim.y) {
            const float4 w = georefine_tcvq256_decode_lane4_cuda<k_in, cb_off, block_q>(src_row[ib], lane, rel_lut, cb2);
            dst_t * out = dst_row + ib * QK_GEOREFINE_TCVQ256 + lane * 4;
            out[0] = ggml_cuda_cast<dst_t>(w.x);
            out[1] = ggml_cuda_cast<dst_t>(w.y);
            out[2] = ggml_cuda_cast<dst_t>(w.z);
            out[3] = ggml_cuda_cast<dst_t>(w.w);
        }
    }
}

template <typename dst_t>
static void get_rows_georefine_tcvq256_impl(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, dst_t * dst_d,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_GEOREFINE_TCVQ256 == 0);
    const int64_t nb = ne00 / QK_GEOREFINE_TCVQ256;
    if (nb == 0 || ne10 == 0 || ne11 == 0 || ne12 == 0) return;
    const float * lut = ggml_cuda_georefine_tcvq256_get_lut(ggml_cuda_get_device(), stream);
    const dim3 grid((unsigned int) ne10, (unsigned int) std::min<int64_t>(nb, 65535), (unsigned int) std::min<int64_t>(ne11 * ne12, 65535));
    const dim3 block(32, 1, 1);

    switch (src0_type) {
        case GGML_TYPE_GEOREFINE_TCVQ256_K3:
            k_get_rows_georefine_tcvq256<3, GEOREFINE_TCVQ256_LUT_CB_K3_OFF, block_georefine_tcvq256_k3, dst_t><<<grid, block, 0, stream>>>(
                src0_d, src1_d, dst_d, lut, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K4:
            k_get_rows_georefine_tcvq256<4, GEOREFINE_TCVQ256_LUT_CB_K4_OFF, block_georefine_tcvq256_k4, dst_t><<<grid, block, 0, stream>>>(
                src0_d, src1_d, dst_d, lut, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K5:
            k_get_rows_georefine_tcvq256<5, GEOREFINE_TCVQ256_LUT_CB_K5_OFF, block_georefine_tcvq256_k5, dst_t><<<grid, block, 0, stream>>>(
                src0_d, src1_d, dst_d, lut, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K6:
            k_get_rows_georefine_tcvq256<6, GEOREFINE_TCVQ256_LUT_CB_K6_OFF, block_georefine_tcvq256_k6, dst_t><<<grid, block, 0, stream>>>(
                src0_d, src1_d, dst_d, lut, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K7:
            k_get_rows_georefine_tcvq256<7, GEOREFINE_TCVQ256_LUT_CB_K7_OFF, block_georefine_tcvq256_k7, dst_t><<<grid, block, 0, stream>>>(
                src0_d, src1_d, dst_d, lut, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3);
            break;
        default:
            GGML_ABORT("unsupported tcvq256 type in get_rows");
    }
}

void get_rows_georefine_tcvq256_f32_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, float * dst_d,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream) {
    get_rows_georefine_tcvq256_impl<float>(src0_d, src0_type, src1_d, dst_d, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
}

void get_rows_georefine_tcvq256_f16_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, half * dst_d,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream) {
    get_rows_georefine_tcvq256_impl<half>(src0_d, src0_type, src1_d, dst_d, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
}

void get_rows_georefine_tcvq256_bf16_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, nv_bfloat16 * dst_d,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream) {
    get_rows_georefine_tcvq256_impl<nv_bfloat16>(src0_d, src0_type, src1_d, dst_d, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
}

// Direct FP32-math GEMV / MoE GEMV-ID for GeoRefine Selenite TCVQ256 (zero Q8_1 quantization error!)
static constexpr int TCVQ256_CUDA_NWARPS = 4;
static constexpr int TCVQ256_CUDA_NR0    = 4;

template <int k_in, int cb_off, typename block_q, typename src1_t, typename dst_t, bool has_ids>
static __global__ void k_mul_mat_vec_georefine_tcvq256(
        const char  * __restrict__ src0,
        const char  * __restrict__ src1,
        const char  * __restrict__ ids,
        char        * __restrict__ dst,
        const float * __restrict__ lut,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t ne12,
        int64_t r2, int64_t r3,
        size_t nb01, size_t nb02, size_t nb03,
        size_t nb11, size_t nb12, size_t nb13,
        size_t nb20, size_t nb21,
        size_t nb1, size_t nb2, size_t nb3) {
    const int lane = threadIdx.x; // 0..31 (32 lanes * 4 weights = 128 weights = 1 block)
    const int warp = threadIdx.y; // 0..TCVQ256_CUDA_NWARPS-1
    const int first_row = (blockIdx.x * TCVQ256_CUDA_NWARPS + warp) * TCVQ256_CUDA_NR0;

    const char * src0_plane = nullptr;
    const src1_t * y_vec    = nullptr;
    dst_t        * d_vec    = nullptr;

    if constexpr (has_ids) {
        const int64_t idx  = blockIdx.y; // 0 .. ne20-1
        const int64_t iid1 = blockIdx.z; // 0 .. ne21-1
        const int32_t i02  = *(const int32_t *) (ids + (size_t) iid1 * nb21 + (size_t) idx * nb20);
        d_vec = (dst_t *) (dst + (size_t) idx * nb1 + (size_t) iid1 * nb2);
        if (i02 < 0) {
            if (lane == 0) {
#pragma unroll
                for (int row = 0; row < TCVQ256_CUDA_NR0; ++row) {
                    if (first_row + row < ne01) {
                        d_vec[first_row + row] = ggml_cuda_cast<dst_t>(0.0f);
                    }
                }
            }
            return;
        }
        const int64_t i11 = idx % ne11;
        const int64_t i12 = iid1;
        src0_plane = src0 + (size_t) i02 * nb02;
        y_vec      = (const src1_t *) (src1 + (size_t) i11 * nb11 + (size_t) i12 * nb12);
    } else {
        const int64_t r1  = blockIdx.y;
        const int64_t im  = blockIdx.z;
        const int64_t i12 = im % ne12;
        const int64_t i13 = im / ne12;
        const int64_t i02 = i12 / r2;
        const int64_t i03 = i13 / r3;
        src0_plane = src0 + (size_t) i02 * nb02 + (size_t) i03 * nb03;
        y_vec      = (const src1_t *) (src1 + (size_t) r1 * nb11 + (size_t) i12 * nb12 + (size_t) i13 * nb13);
        d_vec      = (dst_t *)        (dst  + (size_t) r1 * nb1  + (size_t) i12 * nb2  + (size_t) i13 * nb3);
    }

    const int64_t nb = ne00 / QK_GEOREFINE_TCVQ256;
    const float  * rel_lut = lut + GEOREFINE_TCVQ256_LUT_REL_OFF;
    const float2 * cb2     = (const float2 *) (lut + cb_off);

    float sumf[TCVQ256_CUDA_NR0] = { 0.0f };

    for (int64_t ib = 0; ib < nb; ++ib) {
        const int64_t base_k = ib * QK_GEOREFINE_TCVQ256 + lane * 4;
        const float y0 = ggml_cuda_cast<float>(y_vec[base_k + 0]);
        const float y1 = ggml_cuda_cast<float>(y_vec[base_k + 1]);
        const float y2 = ggml_cuda_cast<float>(y_vec[base_k + 2]);
        const float y3 = ggml_cuda_cast<float>(y_vec[base_k + 3]);

#pragma unroll
        for (int row = 0; row < TCVQ256_CUDA_NR0; ++row) {
            const int64_t r = (first_row + row < ne01) ? (first_row + row) : (ne01 - 1);
            const block_q & xb = ((const block_q *) (src0_plane + (size_t) r * nb01))[ib];
            const float4 w = georefine_tcvq256_decode_lane4_cuda<k_in, cb_off, block_q>(xb, lane, rel_lut, cb2);
            sumf[row] = fmaf(w.x, y0, fmaf(w.y, y1, fmaf(w.z, y2, fmaf(w.w, y3, sumf[row]))));
        }
    }

#pragma unroll
    for (int row = 0; row < TCVQ256_CUDA_NR0; ++row) {
        const float tot = warp_reduce_sum<32>(sumf[row]);
        if (lane == 0 && first_row + row < ne01) {
            d_vec[first_row + row] = ggml_cuda_cast<dst_t>(tot);
        }
    }
}

template <int k_in, int cb_off, typename block_q, typename src1_t, typename dst_t>
static void launch_mul_mat_vec_georefine_tcvq256(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const float * lut,
        cudaStream_t stream) {
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;
    const int64_t rows_per_block = TCVQ256_CUDA_NWARPS * TCVQ256_CUDA_NR0;
    const unsigned int gx = (unsigned int) ((ne01 + rows_per_block - 1) / rows_per_block);
    const dim3 block(32, TCVQ256_CUDA_NWARPS, 1);

    if (ids != nullptr) {
        const dim3 grid(gx, (unsigned int) ids->ne[0], (unsigned int) ids->ne[1]);
        k_mul_mat_vec_georefine_tcvq256<k_in, cb_off, block_q, src1_t, dst_t, true><<<grid, block, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (const char *) ids->data, (char *) dst->data, lut,
            ne00, ne01, ne11, ne12, r2, r3,
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[1], src1->nb[2], src1->nb[3],
            ids->nb[0], ids->nb[1],
            dst->nb[1], dst->nb[2], dst->nb[3]);
    } else {
        const dim3 grid(gx, (unsigned int) ne11, (unsigned int) (ne12 * ne13));
        k_mul_mat_vec_georefine_tcvq256<k_in, cb_off, block_q, src1_t, dst_t, false><<<grid, block, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, nullptr, (char *) dst->data, lut,
            ne00, ne01, ne11, ne12, r2, r3,
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[1], src1->nb[2], src1->nb[3],
            0, 0,
            dst->nb[1], dst->nb[2], dst->nb[3]);
    }
}

template <typename src1_t, typename dst_t>
static void dispatch_mul_mat_vec_georefine_tcvq256(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const float * lut,
        cudaStream_t stream) {
    switch (src0->type) {
        case GGML_TYPE_GEOREFINE_TCVQ256_K3:
            launch_mul_mat_vec_georefine_tcvq256<3, GEOREFINE_TCVQ256_LUT_CB_K3_OFF, block_georefine_tcvq256_k3, src1_t, dst_t>(src0, src1, ids, dst, lut, stream);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K4:
            launch_mul_mat_vec_georefine_tcvq256<4, GEOREFINE_TCVQ256_LUT_CB_K4_OFF, block_georefine_tcvq256_k4, src1_t, dst_t>(src0, src1, ids, dst, lut, stream);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K5:
            launch_mul_mat_vec_georefine_tcvq256<5, GEOREFINE_TCVQ256_LUT_CB_K5_OFF, block_georefine_tcvq256_k5, src1_t, dst_t>(src0, src1, ids, dst, lut, stream);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K6:
            launch_mul_mat_vec_georefine_tcvq256<6, GEOREFINE_TCVQ256_LUT_CB_K6_OFF, block_georefine_tcvq256_k6, src1_t, dst_t>(src0, src1, ids, dst, lut, stream);
            break;
        case GGML_TYPE_GEOREFINE_TCVQ256_K7:
            launch_mul_mat_vec_georefine_tcvq256<7, GEOREFINE_TCVQ256_LUT_CB_K7_OFF, block_georefine_tcvq256_k7, src1_t, dst_t>(src0, src1, ids, dst, lut, stream);
            break;
        default:
            GGML_ABORT("unsupported tcvq256 type in mul_mat_vec");
    }
}

void ggml_cuda_mul_mat_vec_georefine_tcvq256(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    GGML_ASSERT(src0->ne[0] % QK_GEOREFINE_TCVQ256 == 0);
    cudaStream_t stream = ctx.stream();
    const float * lut = ggml_cuda_georefine_tcvq256_get_lut(ctx.device, stream);

    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        dispatch_mul_mat_vec_georefine_tcvq256<float, float>(src0, src1, ids, dst, lut, stream);
    } else if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
        dispatch_mul_mat_vec_georefine_tcvq256<float, nv_bfloat16>(src0, src1, ids, dst, lut, stream);
    } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        dispatch_mul_mat_vec_georefine_tcvq256<nv_bfloat16, float>(src0, src1, ids, dst, lut, stream);
    } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
        dispatch_mul_mat_vec_georefine_tcvq256<nv_bfloat16, nv_bfloat16>(src0, src1, ids, dst, lut, stream);
    } else {
        GGML_ABORT("ggml_cuda_mul_mat_vec_georefine_tcvq256: unsupported src1/dst types (%s, %s)",
                   ggml_type_name(src1->type), ggml_type_name(dst->type));
    }
}
