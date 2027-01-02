#pragma once

#include "common-context.cuh"

// Returns true if the fused LoRA path supports these tensors and shapes.
bool ggml_cuda_lora_fusion_enabled();

bool ggml_cuda_can_fuse_lora_tensors(
        const ggml_tensor * A,
        const ggml_tensor * B,
        const ggml_tensor * x,
        const ggml_tensor * bias,
        const ggml_tensor * dst);

// Computes dst = (bias ? bias : 0) + scale * (B @ (A @ x)) in FP32 accumulation
// using Split-K vectorized A @ x + coalesced vectorized B @ h (+ bias) kernels.
void ggml_cuda_op_lora_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * A,
        const ggml_tensor * B,
        const ggml_tensor * x,
        const ggml_tensor * bias,
        ggml_tensor * dst,
        float scale);
