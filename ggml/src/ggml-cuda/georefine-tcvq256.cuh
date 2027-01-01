#pragma once

#include "common-context.cuh"

static inline bool ggml_type_is_georefine_tcvq256(ggml_type type) {
    return type >= GGML_TYPE_GEOREFINE_TCVQ256_K3 && type <= GGML_TYPE_GEOREFINE_TCVQ256_K7;
}

const float * ggml_cuda_georefine_tcvq256_get_lut(int device, cudaStream_t stream);

void dequantize_row_georefine_tcvq256_k3_f32_cuda(const void * vx, float       * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k4_f32_cuda(const void * vx, float       * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k5_f32_cuda(const void * vx, float       * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k6_f32_cuda(const void * vx, float       * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k7_f32_cuda(const void * vx, float       * y, const int64_t k, cudaStream_t stream);

void dequantize_row_georefine_tcvq256_k3_f16_cuda(const void * vx, half        * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k4_f16_cuda(const void * vx, half        * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k5_f16_cuda(const void * vx, half        * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k6_f16_cuda(const void * vx, half        * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k7_f16_cuda(const void * vx, half        * y, const int64_t k, cudaStream_t stream);

void dequantize_row_georefine_tcvq256_k3_bf16_cuda(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k4_bf16_cuda(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k5_bf16_cuda(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k6_bf16_cuda(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream);
void dequantize_row_georefine_tcvq256_k7_bf16_cuda(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream);

void dequantize_nc_georefine_tcvq256_k3_f32_cuda(const void * vx, float * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k4_f32_cuda(const void * vx, float * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k5_f32_cuda(const void * vx, float * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k6_f32_cuda(const void * vx, float * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k7_f32_cuda(const void * vx, float * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

void dequantize_nc_georefine_tcvq256_k3_f16_cuda(const void * vx, half * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k4_f16_cuda(const void * vx, half * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k5_f16_cuda(const void * vx, half * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k6_f16_cuda(const void * vx, half * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k7_f16_cuda(const void * vx, half * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

void dequantize_nc_georefine_tcvq256_k3_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k4_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k5_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k6_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);
void dequantize_nc_georefine_tcvq256_k7_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

void get_rows_georefine_tcvq256_f32_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, float * dst_d,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream);

void get_rows_georefine_tcvq256_f16_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, half * dst_d,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream);

void get_rows_georefine_tcvq256_bf16_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, nv_bfloat16 * dst_d,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream);

void ggml_cuda_mul_mat_vec_georefine_tcvq256(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);
