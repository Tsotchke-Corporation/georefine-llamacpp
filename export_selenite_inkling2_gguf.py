#!/usr/bin/env python3
"""Direct bit-exact GGUF + multimodal mmproj exporter for Selenite v6 Inkling-2-Mini checkpoints.

Converts ANY certified Selenite v6 Inkling-2-Mini checkpoint directory — either:
  1. Single-file Unified `.glcu` (`GLC-UNI1`) archive (`*.glcu` + `glc_uni_index.json`, read via mmap), OR
  2. Sharded Selenite v6 directory (`non_experts.glcu6.{zst,safetensors}`, `experts_layer_XX.glcu_tcvq256.safetensors`,
     `experts_scales.glcu.zst`, `experts_nvfp4_lossless.glcu.zst`/`.bin`, `embed_lm_head.glcu_{v5,tcvq256}.safetensors`,
     `glcu_codebooks.safetensors`, `glcu_qrng_signs.safetensors`)

directly into:
  - `<out-dir>/Selenite-Inkling-2-Mini-Lattice.gguf`
      Native `inkling2` / `inkling2_loop` GGUF with `selenite.tcvq256 = true`:
        * ZERO re-quantization for all TCVQ256 experts (`k_in in {3, 4, 5, 6, 7}` -> GGML types 148..152)
        * ZERO re-quantization for all lossless NVFP4 experts (`k_in = 10` -> native GGML NVFP4 type 40 + `.scale`)
        * Exact `[0::2, 1::2]` `w13` row reorder (commutes bit-exactly with `row_zero`, `FWHT-128`, and `sR`)
        * Exact GLA/PV-tuned `cb_k3..cb_k7`, `rel_u8_lut`, per-layer `row_rms` (F16), and QRNG `sR` signs (F32)
        * Exact Inkling2 / Inkling2Loop non-expert transforms, F32 sensitivity protection, and tokenizer metadata
  - `<out-dir>/mmproj-Selenite-Inkling-2-Mini-q6.gguf`
      Full multimodal `inkling2v` vision encoder + projector GGUF matching `tools/mtmd/models/inkling2v.cpp`.

Usage:
  python export_selenite_inkling2_gguf.py --self-test
  python export_selenite_inkling2_gguf.py --model-dir /path/to/selenite_v6 --out-dir /path/to/gguf_out
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Mapping

import numpy as np
import torch
import zstandard as zstd
from safetensors import safe_open
from safetensors.torch import save_file

# Prefer the local georefine-llamacpp gguf-py with GEOREFINE_TCVQ256_K3..K7 (148..152)
_SCRIPT_DIR = Path(__file__).resolve().parent
_GGUF_PY_DIR = _SCRIPT_DIR / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter  # noqa: E402


# =====================================================================================
# Constants & Exact Reference Tables (Bit-Identical to glcu_tcvq256_codec.py / C++)
# =====================================================================================
INV_SQRT_128: float = 1.0 / math.sqrt(128.0)

REL_U8_LUT_NP: np.ndarray = np.exp(
    math.log(0.25) + np.arange(256, dtype=np.float64) * (math.log(16.0) / 255.0)
).astype(np.float32)

NVFP4_E2M1_LUT_NP: np.ndarray = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

TCVQ_GGML_TYPE_BY_K: dict[int, GGMLQuantizationType] = {
    3: GGMLQuantizationType.GEOREFINE_TCVQ256_K3,
    4: GGMLQuantizationType.GEOREFINE_TCVQ256_K4,
    5: GGMLQuantizationType.GEOREFINE_TCVQ256_K5,
    6: GGMLQuantizationType.GEOREFINE_TCVQ256_K6,
    7: GGMLQuantizationType.GEOREFINE_TCVQ256_K7,
}

BUCKET_IDX_BY_K: dict[int, int] = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    10: 5,  # native NVFP4
    9: 6,   # int5 -> Q6_K / Q8_0
}

GLCU_MAGIC: bytes = b"GLC-UNI1"
GLCU_FORMAT_VERSION: int = 1
ALIGN_BYTES: int = 16384
GLCU_HEADER_FMT: str = "<8sIIQQQQ16s"
GLCU_HEADER_SIZE: int = struct.calcsize(GLCU_HEADER_FMT)

_STR_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bool": torch.bool,
}

_SAFETENSORS_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}

_QTYPE_BY_NAME: dict[str, GGMLQuantizationType] = {
    "f32": GGMLQuantizationType.F32,
    "f16": GGMLQuantizationType.F16,
    "bf16": GGMLQuantizationType.BF16,
    "q8_0": GGMLQuantizationType.Q8_0,
    "q6_k": GGMLQuantizationType.Q6_K,
    "q5_k": GGMLQuantizationType.Q5_K,
    "q4_k": GGMLQuantizationType.Q4_K,
    "q4_0": GGMLQuantizationType.Q4_0,
}

_QUERY_KINDS: dict[str, str] = {
    "model.middle_cycle_cross_pass_queries": "q",
    "model.middle_cycle_cross_pass_kv_queries": "kv",
    "model.cross_pass_messages.queries": "q",
    "model.cross_pass_messages.kv_queries": "kv",
}

_VISION_PROJECTOR_LAYERS: dict[str, int] = {
    "model.visual.proj_in": 1,
    "model.visual.proj_out": 2,
    "model.vision_tower.merger.linear_1": 1,
    "model.vision_tower.merger.linear_2": 2,
}


# =====================================================================================
# Core Math / Codec Primitives (Self-Contained, Bit-Exact with glcu_tcvq256_codec.py)
# =====================================================================================
def splitmix64_signs_np(n: int, seed: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.uint64)
    x = (idx + np.uint64(seed & 0xFFFFFFFFFFFFFFFF)) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.where((x & np.uint64(1)) == np.uint64(1), 1.0, -1.0).astype(np.float32)


def build_tcvq256_codebook_np(k_in: int) -> np.ndarray:
    if k_in not in (3, 4, 5, 6, 7):
        raise ValueError(f"Unsupported k_in={k_in}")
    total = 256 * (1 << k_in)
    u = np.minimum((np.arange(total, dtype=np.float64) + 0.5) / total, 0.99999)
    phi = np.arange(total, dtype=np.float64) * (2.0 * math.pi / ((1.0 + math.sqrt(5.0)) / 2.0) ** 2)
    r = np.sqrt(-2.0 * np.log(1.0 - u))
    pts = np.stack([r * np.cos(phi), r * np.sin(phi)], axis=-1).astype(np.float32)
    rms = float(np.sqrt(np.mean(pts.astype(np.float64) ** 2)))
    pts = (pts * (1.0 / rms)).astype(np.float32)
    idx = np.arange(total, dtype=np.uint64)
    x = (idx + np.uint64(777 + k_in)) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    perm = np.argsort(x, kind="stable")
    return np.ascontiguousarray(pts[perm], dtype=np.float32)


def fwht_128_torch(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    y = x.reshape(*orig_shape[:-1], orig_shape[-1] // 128, 128).clone()
    h = 1
    while h < 128:
        y = y.view(*orig_shape[:-1], orig_shape[-1] // 128, -1, 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*orig_shape[:-1], orig_shape[-1] // 128, 128)
        h <<= 1
    return (y * INV_SQRT_128).reshape(orig_shape)


def unpack_qrng_signs_np(packed_u8: torch.Tensor) -> np.ndarray:
    p = packed_u8.detach().cpu().numpy().astype(np.uint8)
    bits = np.stack([(p >> b) & 1 for b in range(8)], axis=-1).reshape(*p.shape[:-1], p.shape[-1] * 8)
    return np.where(bits == 1, 1.0, -1.0).astype(np.float32)


def unpack_symbols_bitstream_np(packed: np.ndarray, k_in: int) -> np.ndarray:
    """Unpack [..., 8*k_in] uint8 bitstream back to [..., 64] uint16 symbols."""
    lead = packed.shape[:-1]
    p = packed.astype(np.uint64)
    if k_in == 3:
        p3 = p.reshape(*lead, 8, 3)
        b24 = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
        syms = np.stack([(b24 >> (3 * j)) & 0x07 for j in range(8)], axis=-1)
        return syms.reshape(*lead, 64).astype(np.uint16)
    if k_in == 4:
        lo = p & 0x0F
        hi = (p >> 4) & 0x0F
        return np.stack([lo, hi], axis=-1).reshape(*lead, 64).astype(np.uint16)
    if k_in == 5:
        p5 = p.reshape(*lead, 8, 5)
        b40 = p5[..., 0] | (p5[..., 1] << 8) | (p5[..., 2] << 16) | (p5[..., 3] << 24) | (p5[..., 4] << 32)
        syms = np.stack([(b40 >> (5 * j)) & 0x1F for j in range(8)], axis=-1)
        return syms.reshape(*lead, 64).astype(np.uint16)
    if k_in == 6:
        p3 = p.reshape(*lead, 16, 3)
        b24 = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
        syms = np.stack([(b24 >> (6 * j)) & 0x3F for j in range(4)], axis=-1)
        return syms.reshape(*lead, 64).astype(np.uint16)
    if k_in == 7:
        p7 = p.reshape(*lead, 8, 7)
        b56 = (
            p7[..., 0]
            | (p7[..., 1] << 8)
            | (p7[..., 2] << 16)
            | (p7[..., 3] << 24)
            | (p7[..., 4] << 32)
            | (p7[..., 5] << 40)
            | (p7[..., 6] << 48)
        )
        syms = np.stack([(b56 >> (7 * j)) & 0x7F for j in range(8)], axis=-1)
        return syms.reshape(*lead, 64).astype(np.uint16)
    raise ValueError(f"Unsupported k_in={k_in}")


def pack_symbols_bitstream_np(syms: np.ndarray, k_in: int) -> np.ndarray:
    """Pack [..., 64] integer symbols into [..., 8*k_in] uint8 bytes."""
    lead = syms.shape[:-1]
    assert syms.shape[-1] == 64
    s = syms.astype(np.uint64)
    if k_in == 3:
        s8 = s.reshape(*lead, 8, 8)
        b24 = np.zeros((*lead, 8), dtype=np.uint64)
        for j in range(8):
            b24 |= (s8[..., j] & 0x07) << (3 * j)
        out = np.stack([(b24 >> (8 * b)) & 0xFF for b in range(3)], axis=-1)
        return out.reshape(*lead, 24).astype(np.uint8)
    if k_in == 4:
        s2 = s.reshape(*lead, 32, 2)
        return ((s2[..., 0] & 0x0F) | ((s2[..., 1] & 0x0F) << 4)).astype(np.uint8)
    if k_in == 5:
        s8 = s.reshape(*lead, 8, 8)
        b40 = np.zeros((*lead, 8), dtype=np.uint64)
        for j in range(8):
            b40 |= (s8[..., j] & 0x1F) << (5 * j)
        out = np.stack([(b40 >> (8 * b)) & 0xFF for b in range(5)], axis=-1)
        return out.reshape(*lead, 40).astype(np.uint8)
    if k_in == 6:
        s4 = s.reshape(*lead, 16, 4)
        b24 = (
            (s4[..., 0] & 0x3F)
            | ((s4[..., 1] & 0x3F) << 6)
            | ((s4[..., 2] & 0x3F) << 12)
            | ((s4[..., 3] & 0x3F) << 18)
        )
        out = np.stack([(b24 >> (8 * b)) & 0xFF for b in range(3)], axis=-1)
        return out.reshape(*lead, 48).astype(np.uint8)
    if k_in == 7:
        s8 = s.reshape(*lead, 8, 8)
        b56 = np.zeros((*lead, 8), dtype=np.uint64)
        for j in range(8):
            b56 |= (s8[..., j] & 0x7F) << (7 * j)
        out = np.stack([(b56 >> (8 * b)) & 0xFF for b in range(7)], axis=-1)
        return out.reshape(*lead, 56).astype(np.uint8)
    raise ValueError(f"Unsupported k_in={k_in}")


def compute_tcvq256_init_st(packed_u8: np.ndarray, k_in: int, trellis_mode: str) -> np.ndarray:
    """Compute exact per-block 8-bit trellis initial state [M, n_grp] uint8.

    Supports all three Selenite prefix modes cleanly without runtime branching:
      - "zero_prefix": init_st = 0 for every block
      - "row_zero":    init_st[:, 0] = 0; init_st[:, g] = tail state of block g - 1
      - "tail_biting": init_st[:, g] = tail state of block g
    """
    M, n_grp, _ = packed_u8.shape
    if trellis_mode == "zero_prefix":
        return np.zeros((M, n_grp), dtype=np.uint8)

    # Extract only the final 2 (or 3 for k_in=3) symbols of each 64-symbol block
    syms = unpack_symbols_bitstream_np(packed_u8, k_in)  # [M, n_grp, 64]
    if k_in == 3:
        tail_st = (((syms[..., 61] << 6) | (syms[..., 62] << 3) | syms[..., 63]) & 0xFF).astype(np.uint8)
    else:
        tail_st = (((syms[..., 62] << k_in) | syms[..., 63]) & 0xFF).astype(np.uint8)

    if trellis_mode == "row_zero":
        init_st = np.zeros((M, n_grp), dtype=np.uint8)
        if n_grp > 1:
            init_st[:, 1:] = tail_st[:, :-1]
        return init_st
    if trellis_mode == "tail_biting":
        return tail_st
    raise ValueError(f"Unsupported trellis_prefix_mode={trellis_mode!r}")


def pack_tcvq256_ggml_blocks(
    packed_u8: np.ndarray,  # [M, n_grp, 8*k_in] uint8
    rel_u8: np.ndarray,     # [M, n_grp] uint8
    k_in: int,
    trellis_mode: str,
) -> np.ndarray:
    """Pack TCVQ256 tensors directly into GGML block_georefine_tcvq256_k{3..7} layout (ZERO re-quantization!).

    Each block (B=128 weights) is: [rel_u8 (1 B), init_st (1 B), qs (8*k_in B)].
    Returns contiguous uint8 array of shape [M, n_grp * (2 + 8*k_in)].
    """
    M, n_grp, qs_bytes = packed_u8.shape
    expected_qs = 8 * k_in
    if qs_bytes != expected_qs:
        raise ValueError(f"Expected qs_bytes={expected_qs} for k_in={k_in}, got {qs_bytes}")
    if rel_u8.shape != (M, n_grp):
        raise ValueError(f"rel_u8 shape {rel_u8.shape} != {(M, n_grp)}")

    init_st = compute_tcvq256_init_st(packed_u8, k_in, trellis_mode)
    blk_bytes = 2 + expected_qs
    out = np.empty((M, n_grp, blk_bytes), dtype=np.uint8)
    out[:, :, 0] = rel_u8
    out[:, :, 1] = init_st
    out[:, :, 2:] = packed_u8
    return np.ascontiguousarray(out.reshape(M, n_grp * blk_bytes))


def decode_tcvq256_ggml_blocks_np(
    blocks_u8: np.ndarray,  # [M, n_grp * (2 + 8*k_in)] uint8
    k_in: int,
    cb_flat: np.ndarray,    # [256 * 2^k_in, 2] float32
    rel_lut: np.ndarray,    # [256] float32
) -> np.ndarray:
    """Reference Python decoder for GGML block_georefine_tcvq256_k{k} (returns rotated unit-rms [M, K] F32)."""
    blk_bytes = 2 + 8 * k_in
    M = blocks_u8.shape[0]
    n_grp = blocks_u8.shape[1] // blk_bytes
    b = blocks_u8.reshape(M, n_grp, blk_bytes)
    rel_u8 = b[:, :, 0]
    init_st = b[:, :, 1].astype(np.int64)
    qs = b[:, :, 2:]
    syms = unpack_symbols_bitstream_np(qs, k_in).astype(np.int64)  # [M, n_grp, 64]

    out = np.empty((M, n_grp, 64, 2), dtype=np.float32)
    gains = rel_lut[rel_u8].astype(np.float32)  # [M, n_grp]
    st = init_st.copy()
    for t in range(64):
        s = syms[:, :, t]
        lut_idx = (st << k_in) | s
        out[:, :, t, :] = cb_flat[lut_idx] * gains[:, :, None]
        st = lut_idx & 0xFF
    return out.reshape(M, n_grp * 128)


def repack_nvfp4_rows_to_ggml(packed_u8: np.ndarray, scales_u8: np.ndarray, name: str) -> np.ndarray:
    """Repack HF/SLN NVFP4 (packed_u8 [M, K//2], scales_e4m3_u8 [M, K//16]) into native GGML block_nvfp4.

    Exact match to `conversion/inkling2.py:_repack_nvfp4_rows` (ZERO re-quantization!):
      block_nvfp4 = 64 weights = 4 E4M3 scale bytes + 32 nibble bytes = 36 bytes,
      where each 16-element sub-block packs nibbles as `(nibs[:8] | (nibs[8:] << 4))`.
    """
    if np.any(scales_u8 & 0x80) or np.any(scales_u8 == 0x7F):
        raise ValueError(f"{name}: NVFP4 block scales must be finite and nonnegative")
    n_rows = packed_u8.shape[0]
    n_blocks = scales_u8.shape[1]
    if n_blocks % 4 != 0:
        raise ValueError(f"{name}: NVFP4 K={n_blocks * 16} must be divisible by 64")
    nibbles = np.stack([packed_u8 & 0x0F, packed_u8 >> 4], axis=-1).reshape(n_rows, n_blocks, 16)
    qs = (nibbles[:, :, :8] | (nibbles[:, :, 8:] << 4)).astype(np.uint8)
    n_super = n_blocks // 4
    blocks = np.concatenate([scales_u8.reshape(n_rows, n_super, 4), qs.reshape(n_rows, n_super, 32)], axis=-1)
    return np.ascontiguousarray(blocks.reshape(n_rows, n_super * 36))


def decode_ggml_nvfp4_rows_np(blocks_u8: np.ndarray, outer_scale: float) -> np.ndarray:
    """Reference Python decoder for GGML block_nvfp4 [M, (K//64)*36] -> [M, K] F32."""
    M = blocks_u8.shape[0]
    n_super = blocks_u8.shape[1] // 36
    b = blocks_u8.reshape(M, n_super, 36)
    sc_u8 = b[:, :, :4].reshape(M, n_super * 4)
    qs = b[:, :, 4:].reshape(M, n_super * 4, 8)

    # E4M3FN LUT
    codes = np.arange(256, dtype=np.uint8)
    exp = ((codes & 0x7F) >> 3).astype(np.int32)
    man = (codes & 7).astype(np.float32)
    e4m3 = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
    e4m3 = np.where(codes & 0x80, -e4m3, e4m3).astype(np.float32)
    e4m3[(codes & 0x7F) == 0x7F] = np.nan

    lo = NVFP4_E2M1_LUT_NP[qs & 0x0F]
    hi = NVFP4_E2M1_LUT_NP[qs >> 4]
    vals = np.concatenate([lo, hi], axis=-1)  # [M, n_blocks, 16]
    sc = e4m3[sc_u8][:, :, None]
    return (vals * sc * np.float32(outer_scale)).reshape(M, n_super * 64)


def unpack_6bit_group64_torch(packed: torch.Tensor, scales_fp16: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    p = packed.to(torch.int32).view(-1, 3)
    b24 = p[:, 0] | (p[:, 1] << 8) | (p[:, 2] << 16)
    u = torch.stack([b24 & 0x3F, (b24 >> 6) & 0x3F, (b24 >> 12) & 0x3F, (b24 >> 18) & 0x3F], dim=-1).reshape(-1, 64)
    q = (u - 31).float()
    out = (q * scales_fp16.float().unsqueeze(1)).reshape(-1)
    n = math.prod(orig_shape)
    return out[:n].view(*orig_shape).float()


def decode_q6_had_matrix_torch(
    packed: torch.Tensor,
    scales_fp16: torch.Tensor,
    *,
    seed: int,
    use_left_had: bool = True,
) -> torch.Tensor:
    M, n_grp, _ = packed.shape
    K = n_grp * 128
    p3 = packed.to(torch.int32).view(M, n_grp, 32, 3)
    b24 = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
    u = torch.stack([b24 & 0x3F, (b24 >> 6) & 0x3F, (b24 >> 12) & 0x3F, (b24 >> 18) & 0x3F], dim=-1).reshape(M, n_grp, 128)
    w_rot = ((u - 31).float() * scales_fp16.float().unsqueeze(-1)).reshape(M, K)
    sR = torch.from_numpy(splitmix64_signs_np(K, seed))
    if use_left_had and (M % 128 == 0):
        sL = torch.from_numpy(splitmix64_signs_np(M, seed + 1337))
        rec = fwht_128_torch(w_rot.T).T * sL.unsqueeze(1)
        rec = fwht_128_torch(rec) * sR.unsqueeze(0)
    else:
        rec = fwht_128_torch(w_rot) * sR.unsqueeze(0)
    return rec.float()


def decode_int5_had_matrix_torch(
    packed: torch.Tensor,
    scales_fp16: torch.Tensor,
    *,
    sR: np.ndarray,
    sL: np.ndarray | None = None,
) -> torch.Tensor:
    M, n_grp, _ = packed.shape
    K = n_grp * 128
    p5 = packed.to(torch.int64).view(M, n_grp, 16, 5)
    b40 = p5[..., 0] | (p5[..., 1] << 8) | (p5[..., 2] << 16) | (p5[..., 3] << 24) | (p5[..., 4] << 32)
    u = torch.stack([(b40 >> (5 * j)) & 0x1F for j in range(8)], dim=-1).reshape(M, n_grp, 128)
    w_rot = ((u - 15).float() * scales_fp16.float().unsqueeze(-1)).reshape(M, K)
    sR_t = torch.from_numpy(sR)
    if sL is not None:
        sL_t = torch.from_numpy(sL)
        rec = fwht_128_torch(w_rot.T).T * sL_t.unsqueeze(1)
        rec = fwht_128_torch(rec) * sR_t.unsqueeze(0)
    else:
        rec = fwht_128_torch(w_rot) * sR_t.unsqueeze(0)
    return rec.float()


# =====================================================================================
# 4-Way rANS Decoder (Pure Python + Optional Cached C99 Acceleration) for SLN3 / SLR1
# =====================================================================================
_RANS4_C_LIB = None
_RANS4_C_TRIED = False

_RANS4_C_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#define RANS_L (1u << 23)

size_t rans4_encode(
    const uint8_t *syms, size_t n,
    const uint16_t *freq, const uint16_t *cum, int prob_bits,
    uint8_t *out_rev, size_t out_cap, uint32_t states_out[4]
) {
    uint32_t st[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
    size_t pos = 0;
    for (size_t i = n; i > 0; --i) {
        size_t idx = i - 1;
        int lane = (int)(idx & 3);
        uint8_t s = syms[idx];
        uint32_t f = freq[s], c = cum[s];
        uint32_t x = st[lane];
        uint32_t x_max = ((RANS_L >> prob_bits) << 8) * f;
        while (x >= x_max) {
            if (pos >= out_cap) return (size_t)-1;
            out_rev[pos++] = (uint8_t)(x & 0xFFu);
            x >>= 8;
        }
        st[lane] = ((x / f) << prob_bits) + (x % f) + c;
    }
    for (int l = 0; l < 4; ++l) states_out[l] = st[l];
    return pos;
}

int rans4_decode(
    const uint8_t *in_fwd, size_t in_len, size_t n,
    const uint16_t *freq, const uint16_t *cum, const uint8_t *slot2sym, int prob_bits,
    const uint32_t states_in[4], uint8_t *out_syms
) {
    uint32_t st[4] = {states_in[0], states_in[1], states_in[2], states_in[3]};
    uint32_t mask = (1u << prob_bits) - 1u;
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        int lane = (int)(i & 3);
        uint32_t x = st[lane];
        uint32_t slot = x & mask;
        uint8_t s = slot2sym[slot];
        out_syms[i] = s;
        x = (uint32_t)freq[s] * (x >> prob_bits) + (slot - (uint32_t)cum[s]);
        while (x < RANS_L) {
            if (pos >= in_len) return -1;
            x = (x << 8) | (uint32_t)in_fwd[pos++];
        }
        st[lane] = x;
    }
    return 0;
}
"""


def _get_rans4_c_lib():
    global _RANS4_C_LIB, _RANS4_C_TRIED
    if _RANS4_C_TRIED:
        return _RANS4_C_LIB
    _RANS4_C_TRIED = True
    cache_dir = Path.home() / ".cache" / "selenite_codec"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / "librans4_v1.so"
    if not so_path.is_file():
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if cc is None:
            return None
        c_path = cache_dir / "rans4_v1.c"
        tmp_so = cache_dir / f"librans4_v1.{os.getpid()}.so"
        try:
            c_path.write_text(_RANS4_C_SRC, encoding="utf-8")
            subprocess.run(
                [cc, "-O3", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            tmp_so.replace(so_path)
        except Exception:
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.rans4_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.rans4_encode.restype = ctypes.c_size_t
        lib.rans4_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.rans4_decode.restype = ctypes.c_int
        _RANS4_C_LIB = lib
    except Exception:
        _RANS4_C_LIB = None
    return _RANS4_C_LIB


def _fit_rans_freqs(syms: np.ndarray, alphabet: int, prob_bits: int = 12) -> tuple[np.ndarray, np.ndarray]:
    M_tot = 1 << prob_bits
    raw = np.bincount(syms.ravel(), minlength=alphabet).astype(np.int64)
    present = raw > 0
    n_pres = int(present.sum())
    assert 0 < n_pres <= M_tot
    scaled = np.floor(raw.astype(np.float64) * (M_tot - n_pres) / max(float(raw.sum()), 1.0)).astype(np.int64)
    freqs = np.where(present, scaled + 1, 0)
    diff = M_tot - int(freqs.sum())
    order = np.argsort(-raw)
    if diff > 0:
        for i in range(diff):
            freqs[order[i % n_pres]] += 1
    elif diff < 0:
        for _ in range(-diff):
            for idx in order:
                if freqs[idx] > 1:
                    freqs[idx] -= 1
                    break
    assert int(freqs.sum()) == M_tot
    cum = np.zeros(alphabet + 1, dtype=np.int64)
    cum[1:] = np.cumsum(freqs)
    return freqs.astype(np.uint16), cum.astype(np.uint16)


def rans4_encode_bytes(syms: np.ndarray, freqs: np.ndarray, cum: np.ndarray, prob_bits: int = 12) -> bytes:
    syms_c = np.ascontiguousarray(syms.ravel(), dtype=np.uint8)
    n = int(syms_c.size)
    lib = _get_rans4_c_lib()
    if lib is not None:
        out_rev = np.empty(n + 1024, dtype=np.uint8)
        states = np.zeros(4, dtype=np.uint32)
        nbytes = int(
            lib.rans4_encode(
                syms_c.ctypes.data, n, freqs.ctypes.data, cum.ctypes.data,
                prob_bits, out_rev.ctypes.data, out_rev.size, states.ctypes.data,
            )
        )
        assert nbytes != (1 << 64) - 1
        stream_fwd = np.ascontiguousarray(out_rev[:nbytes][::-1])
        return states.tobytes() + stream_fwd.tobytes()
    RANS_L = 1 << 23
    st = [RANS_L, RANS_L, RANS_L, RANS_L]
    out_rev_b = bytearray()
    f_l, c_l = freqs.tolist(), cum.tolist()
    base = (RANS_L >> prob_bits) << 8
    for idx in range(n - 1, -1, -1):
        lane = idx & 3
        s = int(syms_c[idx])
        f, c = f_l[s], c_l[s]
        x = st[lane]
        x_max = base * f
        while x >= x_max:
            out_rev_b.append(x & 0xFF)
            x >>= 8
        st[lane] = ((x // f) << prob_bits) + (x % f) + c
    out_rev_b.reverse()
    return np.array(st, dtype=np.uint32).tobytes() + bytes(out_rev_b)


def rans4_decode_bytes(payload: bytes, n: int, freqs: np.ndarray, cum: np.ndarray, prob_bits: int = 12) -> np.ndarray:
    M_tot = 1 << prob_bits
    slot2sym = np.empty(M_tot, dtype=np.uint8)
    for s in range(len(freqs)):
        if freqs[s] > 0:
            slot2sym[cum[s] : cum[s] + freqs[s]] = s
    states = np.frombuffer(payload[:16], dtype=np.uint32).copy()
    stream_fwd = np.frombuffer(payload[16:], dtype=np.uint8).copy()
    lib = _get_rans4_c_lib()
    if lib is not None:
        out = np.empty(n, dtype=np.uint8)
        rc = int(
            lib.rans4_decode(
                stream_fwd.ctypes.data, stream_fwd.size, n, freqs.ctypes.data, cum.ctypes.data,
                slot2sym.ctypes.data, prob_bits, states.ctypes.data, out.ctypes.data,
            )
        )
        assert rc == 0, f"rans4_decode failed with rc={rc}"
        return out
    RANS_L = 1 << 23
    mask = M_tot - 1
    st = states.tolist()
    f_l, c_l, s2s = freqs.tolist(), cum.tolist(), slot2sym.tolist()
    inp = stream_fwd.tolist()
    pos = 0
    out_b = bytearray(n)
    for i in range(n):
        lane = i & 3
        x = st[lane]
        slot = x & mask
        s = s2s[slot]
        out_b[i] = s
        x = f_l[s] * (x >> prob_bits) + (slot - c_l[s])
        while x < RANS_L:
            x = (x << 8) | inp[pos]
            pos += 1
        st[lane] = x
    return np.frombuffer(out_b, dtype=np.uint8).copy()


# =====================================================================================
# Archive Readers: Unified GLC-UNI1 (mmap) + Sharded Selenite v6 Directory
# =====================================================================================
class _MMapSafetensorsView:
    def __init__(self, view: memoryview) -> None:
        self._mv: memoryview | None = view
        hdr_len = struct.unpack_from("<Q", view, 0)[0]
        raw_hdr = json.loads(bytes(view[8 : 8 + hdr_len]).decode("utf-8"))
        self._data_base = 8 + hdr_len
        self._meta = {k: v for k, v in raw_hdr.items() if k != "__metadata__"}

    def keys(self) -> list[str]:
        return list(self._meta.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        assert self._mv is not None
        info = self._meta[key]
        torch_dtype = _SAFETENSORS_DTYPE_TO_TORCH[info["dtype"]]
        shape = tuple(int(s) for s in info["shape"])
        begin, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if begin == end:
            return torch.empty(shape, dtype=torch_dtype)
        slice_mv = self._mv[self._data_base + begin : self._data_base + end]
        try:
            raw_u8 = np.frombuffer(slice_mv, dtype=np.uint8).copy()
        finally:
            slice_mv.release()
        return torch.from_numpy(raw_u8).view(torch_dtype).reshape(shape)

    def close(self) -> None:
        if self._mv is not None:
            self._mv.release()
            self._mv = None

    def __enter__(self) -> "_MMapSafetensorsView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _MMapGLCUArchive:
    def __init__(self, glcu_path: Path) -> None:
        self.path = Path(glcu_path)
        self._fh = open(self.path, "rb")
        self.file_size = os.fstat(self._fh.fileno()).st_size
        self._mm: mmap.mmap | None = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._root_mv: memoryview | None = memoryview(self._mm)
        (
            magic,
            fmt_ver,
            _,
            index_offset,
            index_nbytes,
            align_bytes,
            entry_count,
            index_sha_prefix,
        ) = struct.unpack_from(GLCU_HEADER_FMT, self._root_mv, 0)
        if magic != GLCU_MAGIC:
            raise ValueError(f"Bad GLC-UNI1 magic: {magic!r}")
        if fmt_ver != GLCU_FORMAT_VERSION:
            raise ValueError(f"Unsupported GLC-UNI1 format_version={fmt_ver}")
        if align_bytes != ALIGN_BYTES:
            raise ValueError(f"Unexpected GLC-UNI1 align={align_bytes}")
        idx_slice = self._root_mv[index_offset : index_offset + index_nbytes]
        try:
            idx_bytes = bytes(idx_slice)
        finally:
            idx_slice.release()
        if bytes.fromhex(hashlib.sha256(idx_bytes).hexdigest()[:32]) != index_sha_prefix:
            raise RuntimeError("GLC-UNI1 embedded index SHA-256 prefix mismatch")
        self.index = json.loads(idx_bytes.decode("utf-8"))
        self.entries: dict[str, dict[str, Any]] = self.index["entries"]
        if len(self.entries) != int(entry_count):
            raise ValueError(f"GLC-UNI1 entry count mismatch: {len(self.entries)} vs {entry_count}")

    def has_entry(self, name: str) -> bool:
        return name in self.entries

    def entry_memoryview(self, name: str) -> memoryview:
        assert self._root_mv is not None
        meta = self.entries[name]
        off, nb = int(meta["offset"]), int(meta["nbytes"])
        return self._root_mv[off : off + nb]

    def read_json(self, name: str) -> dict[str, Any]:
        mv = self.entry_memoryview(name)
        try:
            return json.loads(bytes(mv).decode("utf-8"))
        finally:
            mv.release()

    def open_safetensors(self, name: str) -> _MMapSafetensorsView:
        return _MMapSafetensorsView(self.entry_memoryview(name))

    def close(self) -> None:
        if getattr(self, "_root_mv", None) is not None:
            self._root_mv.release()
            self._root_mv = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None


def _decode_slz1(buf: memoryview | bytes) -> dict[str, torch.Tensor]:
    mv = memoryview(buf)
    try:
        if bytes(mv[:4]) != b"SLZ1":
            raise RuntimeError(f"Bad SLZ1 magic: {bytes(mv[:4])!r}")
        hdr_len, n_st = struct.unpack_from("<II", mv, 4)
        pos = 12
        dctx = zstd.ZstdDecompressor()
        hdr = json.loads(dctx.decompress(mv[pos : pos + hdr_len]).decode("utf-8"))
        pos += hdr_len
        raw_streams: list[memoryview] = []
        for _ in range(n_st):
            slen = struct.unpack_from("<Q", mv, pos)[0]
            pos += 8
            raw_streams.append(memoryview(dctx.decompress(mv[pos : pos + slen])))
            pos += slen
    finally:
        if not isinstance(buf, memoryview):
            mv.release()

    s_q6, s_sc0, s_sc1, s_raw = raw_streams[0], raw_streams[1], raw_streams[2], raw_streams[3]
    s_q5 = raw_streams[4] if len(raw_streams) > 4 else None
    o_q6, o_q5, o_sc0, o_sc1, o_raw = 0, 0, 0, 0, 0
    out: dict[str, torch.Tensor] = {}
    for e in hdr["entries"]:
        k, kind = e["k"], e["kind"]
        shp = tuple(int(x) for x in e["shape"])
        if kind == "q6_pk":
            nb = int(e["nbytes"])
            s = np.frombuffer(s_q6[o_q6 : o_q6 + nb], dtype=np.uint8).reshape(-1, 4).astype(np.uint32)
            o_q6 += nb
            v = s[:, 0] | (s[:, 1] << 6) | (s[:, 2] << 12) | (s[:, 3] << 18)
            p = np.stack([(v >> 0) & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=-1).astype(np.uint8).reshape(shp)
            out[k] = torch.from_numpy(p.copy())
        elif kind == "q5_pk":
            nb = int(e["nbytes"])
            assert s_q5 is not None
            u = np.frombuffer(s_q5[o_q5 : o_q5 + nb], dtype=np.uint8).reshape(-1, 8).astype(np.uint64)
            o_q5 += nb
            b40 = np.zeros(u.shape[0], dtype=np.uint64)
            for j in range(8):
                b40 |= (u[:, j] & 0x1F) << (5 * j)
            p5 = np.stack([(b40 >> (8 * b)) & 0xFF for b in range(5)], axis=-1).astype(np.uint8).reshape(shp)
            out[k] = torch.from_numpy(p5.copy())
        elif kind == "q6_sc":
            n = int(e["n"])
            b0 = np.frombuffer(s_sc0[o_sc0 : o_sc0 + n], dtype=np.uint8)
            b1 = np.frombuffer(s_sc1[o_sc1 : o_sc1 + n], dtype=np.uint8)
            o_sc0 += n
            o_sc1 += n
            u8 = np.stack([b0, b1], axis=-1).reshape(-1)
            out[k] = torch.from_numpy(u8.copy()).view(_STR_TO_TORCH_DTYPE[e["dtype"]]).reshape(shp)
        else:
            es, n = int(e["es"]), int(e["n"])
            planes = []
            for _ in range(es):
                planes.append(np.frombuffer(s_raw[o_raw : o_raw + n], dtype=np.uint8))
                o_raw += n
            u8 = np.stack(planes, axis=-1).reshape(-1) if es > 0 else np.empty(0, dtype=np.uint8)
            out[k] = torch.from_numpy(u8.copy()).view(_STR_TO_TORCH_DTYPE[e["dtype"]]).reshape(shp)
    for st in raw_streams:
        st.release()
    return out


def _decode_sls1(buf: memoryview | bytes) -> dict[str, torch.Tensor]:
    mv = memoryview(buf)
    try:
        if bytes(mv[:4]) != b"SLS1":
            raise RuntimeError(f"Bad SLS1 magic: {bytes(mv[:4])!r}")
        hdr_len, n_st = struct.unpack_from("<II", mv, 4)
        pos = 12
        dctx = zstd.ZstdDecompressor()
        hdr = json.loads(dctx.decompress(mv[pos : pos + hdr_len]).decode("utf-8"))
        pos += hdr_len
        streams: list[memoryview] = []
        for _ in range(n_st):
            slen = struct.unpack_from("<Q", mv, pos)[0]
            pos += 8
            streams.append(memoryview(dctx.decompress(mv[pos : pos + slen])))
            pos += slen
    finally:
        if not isinstance(buf, memoryview):
            mv.release()

    s_rel, s_r0, s_r1 = streams[0], streams[1], streams[2]
    s_i5 = streams[3] if len(streams) > 3 else None
    o_rel, o_r0, o_r1, o_i5 = 0, 0, 0, 0
    out: dict[str, torch.Tensor] = {}
    for e in hdr["entries"]:
        k, kind, shp, n = e["k"], e["kind"], tuple(int(x) for x in e["shape"]), int(e["n"])
        if kind == "rel":
            arr = np.frombuffer(s_rel[o_rel : o_rel + n], dtype=np.uint8).reshape(shp)
            o_rel += n
            out[k] = torch.from_numpy(arr.copy())
        elif kind == "int5_pk":
            assert s_i5 is not None
            u = np.frombuffer(s_i5[o_i5 : o_i5 + n], dtype=np.uint8).reshape(-1, 8).astype(np.uint64)
            o_i5 += n
            b40 = np.zeros(u.shape[0], dtype=np.uint64)
            for j in range(8):
                b40 |= (u[:, j] & 0x1F) << (5 * j)
            p5 = np.stack([(b40 >> (8 * b)) & 0xFF for b in range(5)], axis=-1).astype(np.uint8).reshape(shp)
            out[k] = torch.from_numpy(p5.copy())
        else:
            b0 = np.frombuffer(s_r0[o_r0 : o_r0 + n], dtype=np.uint8)
            b1 = np.frombuffer(s_r1[o_r1 : o_r1 + n], dtype=np.uint8)
            o_r0 += n
            o_r1 += n
            u8 = np.stack([b0, b1], axis=-1).reshape(-1)
            out[k] = torch.from_numpy(u8.copy()).view(torch.float16).reshape(shp)
    for st in streams:
        st.release()
    return out


def _decode_sln(buf: memoryview | bytes) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Decode SLN1/SLN2/SLN3 archive -> {key: (packed_u8 [M,K//2], scales_e4m3_u8 [M,K//16], outer_scale)}."""
    mv = memoryview(buf)
    bw: memoryview | None = None
    bs: memoryview | None = None
    try:
        magic = bytes(mv[:4])
        if magic not in (b"SLN1", b"SLN2", b"SLN3"):
            raise RuntimeError(f"Bad SLN magic: {magic!r}")
        hdr_len, lw, ls = struct.unpack_from("<IQQ", mv, 4)
        pos = 24
        dctx = zstd.ZstdDecompressor()
        hdr = json.loads(dctx.decompress(mv[pos : pos + hdr_len]).decode("utf-8"))
        pos += hdr_len
        bw = mv[pos : pos + lw] if magic == b"SLN3" else memoryview(dctx.decompress(mv[pos : pos + lw]))
        pos += lw
        bs = memoryview(dctx.decompress(mv[pos : pos + ls]))

        if magic == b"SLN3":
            _get_rans4_c_lib()
            pbits = int(hdr.get("prob_bits", 12))
            entries = hdr["entries"]
            s_offs: list[int] = []
            os_ = 0
            for e in entries:
                s_offs.append(os_)
                os_ += int(e["ns"])

            def _dec_one(idx: int):
                e = entries[idx]
                M, K, nw = int(e["M"]), int(e["K"]), int(e["nw"])
                r_off, r_len = int(e["r_off"]), int(e["r_len"])
                blob = bytes(bw[r_off : r_off + r_len])
                fr = np.frombuffer(blob[:32], dtype=np.uint16).copy()
                cu = np.zeros(17, dtype=np.uint16)
                cu[1:] = np.cumsum(fr, dtype=np.uint16)
                nib = rans4_decode_bytes(blob[32:], nw, fr, cu, prob_bits=pbits)
                wp = np.ascontiguousarray((nib[0::2] | (nib[1::2] << 4)).reshape(M, K // 2), dtype=np.uint8)
                so, ns_b = s_offs[idx], int(e["ns"])
                sf = np.frombuffer(bs[so : so + ns_b], dtype=np.uint8).reshape(M, K // 16).copy()
                return e["k"], (wp, sf, float(e["amax"]) / float(e["denom"]))

            out: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
            with ThreadPoolExecutor(max_workers=min(16, max(1, len(entries)))) as ex:
                for k, v in ex.map(_dec_one, range(len(entries))):
                    out[k] = v
            return out

        ow, os_ = 0, 0
        out = {}
        for e in hdr["entries"]:
            M, K, nw, ns = int(e["M"]), int(e["K"]), int(e["nw"]), int(e["ns"])
            if magic == b"SLN2":
                nib = np.frombuffer(bw[ow : ow + nw], dtype=np.uint8)
                wp = np.ascontiguousarray((nib[0::2] | (nib[1::2] << 4)).reshape(M, K // 2), dtype=np.uint8)
            else:
                wp = np.frombuffer(bw[ow : ow + nw], dtype=np.uint8).reshape(M, K // 2).copy()
            sf = np.frombuffer(bs[os_ : os_ + ns], dtype=np.uint8).reshape(M, K // 16).copy()
            ow += nw
            os_ += ns
            out[e["k"]] = (wp, sf, float(e["amax"]) / float(e["denom"]))
        return out
    finally:
        if bs is not None:
            bs.release()
        if bw is not None:
            bw.release()
        if not isinstance(buf, memoryview):
            mv.release()


def _decode_slr1(buf: memoryview | bytes) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    raw = bytes(buf)
    if raw[:4] != b"SLR1":
        raise RuntimeError(f"Bad SLR1 magic: {raw[:4]!r}")
    hdr_len = struct.unpack_from("<I", raw, 4)[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    _get_rans4_c_lib()
    out: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for k, (off, ln) in hdr["index"].items():
        blob = raw[base + off : base + off + ln]
        magic, M, K, amax, denom, len_nib, len_sc = struct.unpack_from("<4sIIffII", blob, 0)
        assert magic == b"SRN1"
        p = 28
        fnib = np.frombuffer(blob[p : p + 32], dtype=np.uint16).copy()
        p += 32
        fsc = np.frombuffer(blob[p : p + 512], dtype=np.uint16).copy()
        p += 512
        cnib = np.zeros(17, dtype=np.uint16)
        cnib[1:] = np.cumsum(fnib, dtype=np.uint16)
        csc = np.zeros(257, dtype=np.uint16)
        csc[1:] = np.cumsum(fsc, dtype=np.uint16)
        nibs = rans4_decode_bytes(blob[p : p + len_nib], M * K, fnib, cnib, prob_bits=12).reshape(M, K)
        p += len_nib
        se = rans4_decode_bytes(blob[p : p + len_sc], M * (K // 16), fsc, csc, prob_bits=12).reshape(M, K // 16)
        wp = np.ascontiguousarray((nibs[:, 0::2] | (nibs[:, 1::2] << 4)).astype(np.uint8))
        out[k] = (wp, se.copy(), float(amax) / float(denom))
    return out


class SeleniteV6Source:
    """Unified read-only interface over EITHER a Unified `.glcu` (`GLC-UNI1`) archive OR a sharded v6 dir."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._arc: _MMapGLCUArchive | None = None
        glcu_path = self._discover_glcu()
        if glcu_path is not None:
            self._arc = _MMapGLCUArchive(glcu_path)
            self.format_desc = f"Unified GLC-UNI1 ({glcu_path.name})"
        else:
            self.format_desc = "Sharded Selenite v6 directory"

    def _discover_glcu(self) -> Path | None:
        idx_path = self.model_dir / "glc_uni_index.json"
        if idx_path.is_file():
            manifest = json.loads(idx_path.read_text(encoding="utf-8"))
            blob_name = manifest.get("blob_file")
            if blob_name and Path(blob_name).name == blob_name:
                cand = self.model_dir / blob_name
                if cand.is_file():
                    return cand
        for cand in sorted(self.model_dir.glob("*.glcu")):
            if cand.is_file():
                with open(cand, "rb") as fh:
                    if fh.read(len(GLCU_MAGIC)) == GLCU_MAGIC:
                        return cand
        return None

    def has_artifact(self, name: str) -> bool:
        if self._arc is not None:
            return self._arc.has_entry(name)
        return (self.model_dir / name).is_file()

    def read_json_artifact(self, name: str) -> dict[str, Any]:
        if self._arc is not None:
            return self._arc.read_json(name)
        return json.loads((self.model_dir / name).read_text(encoding="utf-8"))

    def read_bytes_artifact(self, name: str) -> bytes | memoryview:
        if self._arc is not None:
            return self._arc.entry_memoryview(name)
        return (self.model_dir / name).read_bytes()

    def open_safetensors(self, name: str):
        if self._arc is not None:
            return self._arc.open_safetensors(name)
        return safe_open(str(self.model_dir / name), framework="pt", device="cpu")

    def close(self) -> None:
        if self._arc is not None:
            self._arc.close()
            self._arc = None

    def __enter__(self) -> "SeleniteV6Source":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# =====================================================================================
# Quantization Helpers (Shape-Safe Fallback + Chunked 2D Quantization)
# =====================================================================================
def resolve_quant_type(requested: GGMLQuantizationType, shape: tuple[int, ...]) -> GGMLQuantizationType:
    """Resolve quantization type with safe block-divisibility fallback (matches llama.cpp quant rules)."""
    if len(shape) < 2:
        return GGMLQuantizationType.F32
    in_dim = int(shape[-1])
    bs, _ = gguf.GGML_QUANT_SIZES[requested]
    if in_dim % bs == 0:
        return requested
    # Fallback chain: Q8_0 (32) -> F16 (1) -> F32 (1)
    if requested not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
        if in_dim % 32 == 0:
            return GGMLQuantizationType.Q8_0
        return GGMLQuantizationType.F16
    return requested


def _quantize_q4_k_2d(w_f32: np.ndarray) -> np.ndarray:
    R, N = w_f32.shape
    nb = N // 256
    n_blocks = R * nb
    x = w_f32.reshape(n_blocks, 8, 32)
    xmin = np.minimum(x.min(axis=-1), 0.0)
    xmax = np.maximum(x.max(axis=-1), 0.0)
    scales = (xmax - xmin) / 15.0
    mins = -xmin
    d_f16 = (scales.max(axis=-1, keepdims=True) / 63.0).astype(np.float16)
    dmin_f16 = (mins.max(axis=-1, keepdims=True) / 63.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    inv_dm = np.where(dmin_f32 > 0.0, 1.0 / np.where(dmin_f32 > 0.0, dmin_f32, 1.0), 0.0)
    sc = np.clip(np.rint(scales * inv_d), 0, 63).astype(np.uint8)
    mn = np.clip(np.rint(mins * inv_dm), 0, 63).astype(np.uint8)
    eff_d = (d_f32 * sc.astype(np.float32))[..., None]
    eff_m = (dmin_f32 * mn.astype(np.float32))[..., None]
    inv_eff_d = np.where(eff_d > 0.0, 1.0 / np.where(eff_d > 0.0, eff_d, 1.0), 0.0)
    q = np.clip(np.rint((x + eff_m) * inv_eff_d), 0, 15).astype(np.uint8)

    packed_scales = np.empty((n_blocks, 12), dtype=np.uint8)
    packed_scales[:, 0:4] = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] & 0x30) << 2)
    packed_scales[:, 4:8] = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] & 0x30) << 2)
    packed_scales[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    q_pairs = q.reshape(n_blocks, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << 4)).reshape(n_blocks, 128)

    out = np.empty((n_blocks, 144), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d_f16, dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = np.ascontiguousarray(dmin_f16, dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:16] = packed_scales
    out[:, 16:144] = qs
    return out.reshape(R, nb * 144)


def _quantize_q5_k_2d(w_f32: np.ndarray) -> np.ndarray:
    R, N = w_f32.shape
    nb = N // 256
    n_blocks = R * nb
    x = w_f32.reshape(n_blocks, 8, 32)
    xmin = np.minimum(x.min(axis=-1), 0.0)
    xmax = np.maximum(x.max(axis=-1), 0.0)
    scales = (xmax - xmin) / 31.0
    mins = -xmin
    d_f16 = (scales.max(axis=-1, keepdims=True) / 63.0).astype(np.float16)
    dmin_f16 = (mins.max(axis=-1, keepdims=True) / 63.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    inv_dm = np.where(dmin_f32 > 0.0, 1.0 / np.where(dmin_f32 > 0.0, dmin_f32, 1.0), 0.0)
    sc = np.clip(np.rint(scales * inv_d), 0, 63).astype(np.uint8)
    mn = np.clip(np.rint(mins * inv_dm), 0, 63).astype(np.uint8)
    eff_d = (d_f32 * sc.astype(np.float32))[..., None]
    eff_m = (dmin_f32 * mn.astype(np.float32))[..., None]
    inv_eff_d = np.where(eff_d > 0.0, 1.0 / np.where(eff_d > 0.0, eff_d, 1.0), 0.0)
    q = np.clip(np.rint((x + eff_m) * inv_eff_d), 0, 31).astype(np.uint8)

    packed_scales = np.empty((n_blocks, 12), dtype=np.uint8)
    packed_scales[:, 0:4] = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] & 0x30) << 2)
    packed_scales[:, 4:8] = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] & 0x30) << 2)
    packed_scales[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    ql = (q & 0x0F).reshape(n_blocks, 4, 2, 32)
    qs = (ql[:, :, 0, :] | (ql[:, :, 1, :] << 4)).reshape(n_blocks, 128)
    qh_bits = (q >> 4) & 0x01  # (n_blocks, 8, 32)
    qh = np.zeros((n_blocks, 32), dtype=np.uint8)
    for i in range(8):
        qh |= (qh_bits[:, i, :] << i).astype(np.uint8)

    out = np.empty((n_blocks, 176), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d_f16, dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = np.ascontiguousarray(dmin_f16, dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:16] = packed_scales
    out[:, 16:48] = qh
    out[:, 48:176] = qs
    return out.reshape(R, nb * 176)


def _quantize_q6_k_2d(w_f32: np.ndarray) -> np.ndarray:
    R, N = w_f32.shape
    nb = N // 256
    n_blocks = R * nb
    x = w_f32.reshape(n_blocks, 16, 16)
    sub_amax = np.abs(x).max(axis=-1)  # (n_blocks, 16)
    sub_scale = sub_amax / 31.0
    d_f16 = (sub_scale.max(axis=-1, keepdims=True) / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    sc_i8 = np.clip(np.rint(sub_scale * inv_d), -128, 127).astype(np.int8)
    eff_d = (d_f32 * sc_i8.astype(np.float32))[..., None]
    inv_eff_d = np.where(eff_d != 0.0, 1.0 / np.where(eff_d != 0.0, eff_d, 1.0), 0.0)
    q_u = np.clip(np.rint(x * inv_eff_d) + 32.0, 0, 63).astype(np.uint8).reshape(n_blocks, 256)

    q_lo = (q_u.reshape(n_blocks, 2, 2, 64) & 0x0F)
    ql = (q_lo[:, :, 0, :] | (q_lo[:, :, 1, :] << 4)).reshape(n_blocks, 128)
    q_hi = ((q_u.reshape(n_blocks, 2, 4, 32) >> 4) & 0x03)
    qh = (q_hi[:, :, 0, :] | (q_hi[:, :, 1, :] << 2) | (q_hi[:, :, 2, :] << 4) | (q_hi[:, :, 3, :] << 6)).reshape(n_blocks, 64)

    out = np.empty((n_blocks, 210), dtype=np.uint8)
    out[:, 0:128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sc_i8.view(np.uint8)
    out[:, 208:210] = np.ascontiguousarray(d_f16, dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
    return out.reshape(R, nb * 210)


def quantize_tensor_np(arr_f32: np.ndarray, qtype: GGMLQuantizationType, chunk_rows: int = 4096) -> np.ndarray:
    """Quantize a float32 numpy array into target GGMLQuantizationType cleanly (streaming rows for large 2D)."""
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if qtype == GGMLQuantizationType.F32:
        return arr
    if qtype == GGMLQuantizationType.F16:
        return np.ascontiguousarray(arr.astype(np.float16))
    if qtype == GGMLQuantizationType.BF16:
        return np.ascontiguousarray(torch.from_numpy(arr).to(torch.bfloat16).view(torch.uint16).numpy())

    custom_2d = {
        GGMLQuantizationType.Q4_K: _quantize_q4_k_2d,
        GGMLQuantizationType.Q5_K: _quantize_q5_k_2d,
        GGMLQuantizationType.Q6_K: _quantize_q6_k_2d,
    }
    if qtype in custom_2d:
        fn = custom_2d[qtype]
        orig_lead = arr.shape[:-1]
        in_dim = arr.shape[-1]
        flat2d = arr.reshape(-1, in_dim)
        if flat2d.shape[0] > chunk_rows:
            parts = [fn(flat2d[r0 : r0 + chunk_rows]) for r0 in range(0, flat2d.shape[0], chunk_rows)]
            res = np.ascontiguousarray(np.concatenate(parts, axis=0))
        else:
            res = np.ascontiguousarray(fn(flat2d))
        return res.reshape(*orig_lead, res.shape[-1])

    if arr.ndim == 2 and arr.shape[0] > chunk_rows:
        parts = [gguf.quants.quantize(arr[r0 : r0 + chunk_rows], qtype) for r0 in range(0, arr.shape[0], chunk_rows)]
        return np.ascontiguousarray(np.concatenate(parts, axis=0))
    return np.ascontiguousarray(gguf.quants.quantize(arr, qtype))


# =====================================================================================
# Inkling2 / Inkling2Loop Name & Metadata Helpers (Exact `conversion/inkling2.py` Parity)
# =====================================================================================
def extract_loop_config(text_cfg: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract Inkling2Loop configuration from either legacy `loop_config` dict or transformers 5.28 flat keys."""
    if text_cfg.get("loop_config"):
        lc = text_cfg["loop_config"]
        return {
            "core_start": int(lc["core_start"]),
            "core_end": int(lc["core_end"]),
            "num_passes": int(lc["num_passes"]),
            "gate_rank": int(lc["gate_rank"]),
            "is_varloop": bool(lc.get("is_varloop", False)),
        }
    if "loop_layer_index_start" in text_cfg and "loop_layer_index_end" in text_cfg:
        return {
            "core_start": int(text_cfg["loop_layer_index_start"]),
            "core_end": int(text_cfg["loop_layer_index_end"]),
            "num_passes": int(text_cfg.get("loop_num_passes", 2)),
            "gate_rank": int(text_cfg["loop_gate_rank"]),
            "is_varloop": bool(text_cfg.get("loop_is_varloop", text_cfg.get("is_varloop", False))),
        }
    return None


def is_bit_exact_text_tensor(orig_k: str, gname: str, shape: tuple[int, ...]) -> bool:
    """Fail-closed F32 protection matching `conversion/inkling2.py` & `selenite_inkling2_hf_loader.py`."""
    if len(shape) < 2 or math.prod(shape) < 4096:
        return True
    if gname.endswith((
        "_conv.weight",
        "_clip.weight",
        "_res_query.weight",
        "attn_rel_bias.weight",
        "loop_msg_query.weight",
        "_ctrl_down.weight",
        "_ctrl_gain.weight",
        "_ctrl_forget.weight",
        "ffn_gate_inp.weight",
        "exp_probs_b.bias",
        "attn_sink_proj.weight",
        "attn_k_conv_proj.weight",
        "attn_v_conv_proj.weight",
    )):
        return True
    for needle in (
        "mlp.gate.",
        "e_score_correction_bias",
        "norm",
        "attn_res",
        "attention_input",
        "mlp_input",
        "final_input",
        "message_input",
        "message_gate",
        "sink_proj",
        "post_attention_convolution",
        "post_mlp_convolution",
        "controllers.",
        "middle_cycle_cross_pass",
        "cross_pass_messages",
        "rel_logits_proj",
        "sconv",
        "l2_clip",
    ):
        if needle in orig_k:
            return True
    return False


def normalize_text_hf_name(name: str) -> str | None:
    if any(p in name for p in ("visual.", "vision_tower.", "mtp.", "markov_head", "nextn_predict")):
        return None
    name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")
    name = re.sub(r"attn_res\.attn_queries\.(\d+)", lambda m: f"layers.{int(m[1]) + 1}.attention_input.query", name)
    name = name.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
    return name


_MSG_GATE_RE = re.compile(r"^model\.layers\.(\d+)\.(q|k|v|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj)\.weight$")
_KV_SCONV_RE = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(k|v)_proj\.sconv\.(conv1d\.weight|static_weight|weight_proj\.weight)$")


def map_and_transform_text_tensor(
    orig_name: str,
    tensor: torch.Tensor,
    tensor_map: gguf.TensorNameMap,
    loop_cfg: Mapping[str, Any] | None,
    cross_pass_buf: dict[str, torch.Tensor],
) -> list[tuple[str, torch.Tensor]]:
    """Map HF Inkling2/Inkling2Loop non-expert tensor (both raw & transformers 5.28) -> list[(gguf_name, tensor)]."""
    name = normalize_text_hf_name(orig_name)
    if name is None:
        return []

    # 1. Transformers 5.28 stacked cross-pass message queries: [n_core, 4, n_embd] (order: q, k, v, mlp)
    if name == "model.message_input.query":
        if loop_cfg is None:
            raise ValueError("Inkling2Loop: found model.message_input.query without loop config")
        start = int(loop_cfg["core_start"])
        end = int(loop_cfg["core_end"])
        n_core = end - start
        if tensor.ndim != 3 or tensor.shape[0] != n_core or tensor.shape[1] != 4:
            raise ValueError(f"Inkling2Loop: unexpected message_input.query shape {tuple(tensor.shape)} for core [{start}, {end})")
        return [(f"blk.{start + i}.loop_msg_query.weight", tensor[i].contiguous()) for i in range(n_core)]

    # 2. Legacy separate q / kv cross-pass message queries
    if loop_cfg is not None and name in _QUERY_KINDS:
        cross_pass_buf[_QUERY_KINDS[name]] = tensor
        if len(cross_pass_buf) < 2:
            return []
        q, kv = cross_pass_buf["q"], cross_pass_buf["kv"]
        start = int(loop_cfg["core_start"])
        end = int(loop_cfg["core_end"])
        if q.shape[0] != 2 * (end - start) or kv.shape != q.shape:
            raise ValueError(f"Inkling2Loop: cross-pass queries {tuple(q.shape)} / {tuple(kv.shape)} mismatch loop core [{start}, {end})")
        out: list[tuple[str, torch.Tensor]] = []
        for i in range(q.shape[0] // 2):
            query = torch.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])
            out.append((f"blk.{start + i}.loop_msg_query.weight", query))
        return out

    # 3. Transformers 5.28 message gates: {q,k,v,mlp}_message_gate.{down_proj,forget_gate_proj,message_gate_proj}.weight
    m_mg = _MSG_GATE_RE.match(name)
    if m_mg:
        bid = int(m_mg.group(1))
        ctrl = "ffn" if m_mg.group(2) == "mlp" else m_mg.group(2)
        proj = {"down_proj": "down", "forget_gate_proj": "forget", "message_gate_proj": "gain"}[m_mg.group(3)]
        return [(f"blk.{bid}.loop_{ctrl}_ctrl_{proj}.weight", tensor)]

    # 4. Transformers 5.28 K/V short convolutions:
    #    - SWA layers:  self_attn.{k,v}_proj.sconv.conv1d.weight [C, 1, K] -> squeeze(1) [C, K]
    #    - Full layers: self_attn.{k,v}_proj.sconv.static_weight [K, C] -> flip(0).T [C, K]
    #                   self_attn.{k,v}_proj.sconv.weight_proj.weight [H*K, D] -> identity
    m_sc = _KV_SCONV_RE.match(name)
    if m_sc:
        bid = int(m_sc.group(1))
        kv = m_sc.group(2)
        sub = m_sc.group(3)
        if sub == "conv1d.weight":
            t_out = tensor.squeeze(1).contiguous() if tensor.ndim == 3 else tensor.contiguous()
            return [(f"blk.{bid}.attn_{kv}_conv.weight", t_out)]
        if sub == "static_weight":
            return [(f"blk.{bid}.attn_{kv}_conv.weight", tensor.flip(0).T.contiguous())]
        return [(f"blk.{bid}.attn_{kv}_conv_proj.weight", tensor)]

    m_bid = re.search(r"layers\.(\d+)\.", name)
    bid = int(m_bid.group(1)) if m_bid else None

    # 5. Transformers 5.28 Q clip & relative position bias submodules
    if bid is not None:
        if name.endswith((".self_attn.q_proj.norm", ".self_attn.q_proj.norm.scale")):
            return [(f"blk.{bid}.attn_q_clip.weight", tensor)]
        if name.endswith(".self_attn.relative_position_bias.linear.weight"):
            return [(f"blk.{bid}.attn_rel.weight", tensor)]
        if name.endswith((".self_attn.relative_position_bias.norm", ".self_attn.relative_position_bias.norm.scale")):
            return [(f"blk.{bid}.attn_rel_clip.weight", tensor)]
        if name.endswith(".self_attn.relative_position_bias.proj"):
            return [(f"blk.{bid}.attn_rel_bias.weight", tensor.T.contiguous())]
        if name.endswith(".o_proj.gate_proj.weight"):
            return [(f"blk.{bid}.attn_gate.weight", tensor)]

    # 6. Strip PEFT / transformers 5.28 `.linear.` wrapper on {q,k,v,o}_proj.linear.weight
    name = name.replace(".linear.", ".")

    for static, conv in ((".static_weight", ".conv1d.weight"), (".static_w", ".weight")):
        if name.endswith(static):
            tensor = tensor.flip(0).T.contiguous()
            name = name.removesuffix(static) + conv

    if name.endswith((".conv1d.weight", "sconv.weight")):
        if tensor.ndim == 3:
            tensor = tensor.squeeze(1).contiguous()
    elif name.endswith(".rel_logits_proj.proj"):
        tensor = tensor.T.contiguous()

    # Exact lookup for bare parameters (without suffix)
    bare = tensor_map.get_name(name)
    if bare is not None:
        suffix = ".bias" if name.endswith(".e_score_correction_bias") else ".weight"
        return [(bare + suffix, tensor)]

    # Standard .weight / .bias lookup
    for suf in (".weight", ".bias"):
        if name.endswith(suf):
            mapped = tensor_map.get_name(name[: -len(suf)])
            if mapped is not None:
                return [(mapped + suf, tensor)]

    raise ValueError(f"Inkling2: unmapped text tensor {orig_name!r} (normalized: {name!r})")


def write_inkling2_vocab(writer: GGUFWriter, model_dir: Path, text_cfg: Mapping[str, Any], root_cfg: Mapping[str, Any] | None = None) -> None:
    """Write Inkling2 GPT-2 BPE tokenizer metadata matching `conversion/inkling2.py:set_vocab`."""
    unpadded_vocab = int(text_cfg.get("unpadded_vocab_size") or text_cfg["vocab_size"])
    tok_json_path = model_dir / "tokenizer.json"
    if not tok_json_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
    tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
    base_vocab: dict[str, int] = tj["model"]["vocab"]
    added_by_id: dict[int, dict[str, Any]] = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    rev_vocab: dict[int, str] = {int(idx): tok for tok, idx in base_vocab.items()}
    for idx, entry in added_by_id.items():
        rev_vocab[idx] = str(entry["content"])

    tokens: list[str] = []
    toktypes: list[int] = []
    for i in range(unpadded_vocab):
        if i in added_by_id:
            content = str(added_by_id[i]["content"])
            tokens.append(content)
            is_ctrl = bool(added_by_id[i].get("special", False)) or (content.startswith("<|") and content.endswith("|>"))
            toktypes.append(int(gguf.TokenType.CONTROL if is_ctrl else gguf.TokenType.USER_DEFINED))
        elif i in rev_vocab:
            tokens.append(rev_vocab[i])
            toktypes.append(int(gguf.TokenType.NORMAL))
        else:
            tokens.append(f"[PAD{i}]")
            toktypes.append(int(gguf.TokenType.UNUSED))

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("inkling2")
    writer.add_token_list(tokens)
    writer.add_token_types(toktypes)

    special = gguf.SpecialVocab(model_dir, load_merges=True)
    eos = text_cfg.get("eos_token_id")
    if eos is None and root_cfg is not None:
        eos = root_cfg.get("eos_token_id")
    if isinstance(eos, list):
        eos = eos[0]
    if eos is not None:
        special.special_token_ids["eos"] = int(eos)
        special.special_token_ids["eot"] = int(eos)
    special.add_special_token["bos"] = False
    special.add_to_gguf(writer)


def write_inkling2_metadata(
    writer: GGUFWriter,
    text_cfg: Mapping[str, Any],
    *,
    model_name: str,
    loop_cfg: Mapping[str, Any] | None,
) -> tuple[int, list[bool]]:
    n_layer = int(text_cfg["num_hidden_layers"])
    layer_types = text_cfg.get("layer_types")
    if layer_types is None:
        local = set(int(i) for i in text_cfg.get("local_layer_ids", []))
        layer_types = ["hybrid_sliding" if i in local else "hybrid" for i in range(n_layer)]
    is_swa = [t in ("hybrid_sliding", "sliding_attention") for t in layer_types]

    head_dim = int(text_cfg["head_dim"])
    swa_head_dim = int(text_cfg.get("swa_head_dim") or head_dim)
    n_head_full = int(text_cfg["num_attention_heads"])
    n_head_swa = int(text_cfg.get("swa_num_attention_heads") or n_head_full)
    n_kv_full = int(text_cfg["num_key_value_heads"])
    n_kv_swa = int(text_cfg.get("swa_num_key_value_heads") or n_kv_full)
    n_head_arr = [n_head_swa if s else n_head_full for s in is_swa]
    n_kv_arr = [n_kv_swa if s else n_kv_full for s in is_swa]

    n_ff_exp = int(text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size"))
    n_expert = int(text_cfg.get("n_routed_experts") or text_cfg.get("num_local_experts"))
    conv_k = int(text_cfg.get("conv_kernel_size") or text_cfg.get("sconv_kernel_size") or 4)
    route_scale_val = text_cfg.get("route_scale")
    if route_scale_val is None:
        route_scale_val = text_cfg.get("routed_scaling_factor")
    route_scale = float(1.0 if route_scale_val is None else route_scale_val)
    max_pos = int(text_cfg.get("max_position_embeddings") or 262144)
    unpadded_vocab = int(text_cfg.get("unpadded_vocab_size") or text_cfg["vocab_size"])

    writer.add_name(model_name)
    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_file_type(gguf.LlamaFileType.GUESSED)
    writer.add_block_count(n_layer)
    writer.add_context_length(max_pos)
    writer.add_embedding_length(int(text_cfg["hidden_size"]))
    writer.add_feed_forward_length(int(text_cfg.get("intermediate_size") or n_ff_exp))
    writer.add_head_count(n_head_arr)
    writer.add_head_count_kv(n_kv_arr)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_key_length_swa(swa_head_dim)
    writer.add_value_length_swa(swa_head_dim)
    writer.add_layer_norm_rms_eps(float(text_cfg["rms_norm_eps"]))
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(int(text_cfg["num_experts_per_tok"]))
    writer.add_expert_feed_forward_length(n_ff_exp)
    writer.add_vocab_size(int(text_cfg["vocab_size"]))
    writer.add_vocab_size_unpadded(unpadded_vocab)
    writer.add_rope_dimension_count(0)
    writer.add_sliding_window(int(text_cfg["sliding_window_size"]))
    writer.add_sliding_window_pattern(is_swa)
    writer.add_shortconv_l_cache(conv_k)
    writer.add_expert_weights_scale(route_scale)
    writer.add_activation_situ_beta(float(text_cfg["mlp_gate_softcap"]))
    writer.add_activation_situ_linear_beta(float(text_cfg["mlp_up_softcap"]))
    writer.add_attn_res_block_size(int(text_cfg["n_layers_per_attn_res_block"]))
    writer.add_final_logit_softcapping(float(text_cfg.get("final_logit_softcapping") or 0.0))
    writer.add_relative_length(int(text_cfg["d_rel"]))
    writer.add_relative_extent(int(text_cfg["rel_extent"]))
    writer.add_qk_clip(float(text_cfg["qk_l2_clip_threshold"]))
    writer.add_relative_clip(float(text_cfg["rel_l2_clip_threshold"]))
    writer.add_log_scale_floor(int(text_cfg["log_scaling_n_floor"]))
    writer.add_log_scale_alpha(float(text_cfg["log_scaling_alpha"]))

    if loop_cfg is not None:
        writer.add_loop_start(int(loop_cfg["core_start"]))
        writer.add_loop_end(int(loop_cfg["core_end"]))
        writer.add_loop_count(int(loop_cfg["num_passes"]))
        writer.add_loop_gate_rank(int(loop_cfg["gate_rank"]))
        writer.add_loop_varying(bool(loop_cfg["is_varloop"]))

    # Gate native Selenite v6 mixed-rate TCVQ256 + NVFP4 MoE path (default-OFF for stock GGUFs)
    writer.add_bool("selenite.tcvq256", True)
    return n_layer, is_swa


# =====================================================================================
# Multimodal Vision mmproj Exporter (`inkling2v`, exact `tools/mtmd/models/inkling2v.cpp`)
# =====================================================================================
def map_and_transform_vision_tensor(
    orig_name: str,
    tensor: torch.Tensor,
    vision_map: gguf.TensorNameMap,
    patch_size: int,
) -> tuple[str, torch.Tensor]:
    """Map HF `model.vision_tower.*` / `model.visual.*` -> exact `inkling2v` GGUF name & layout."""
    name = orig_name
    module, _, suffix = name.rpartition(".")
    if module in _VISION_PROJECTOR_LAYERS:
        return f"mm.{_VISION_PROJECTOR_LAYERS[module]}.{suffix}", tensor

    if name.endswith(".patch_embedding.weight"):
        tensor = tensor.reshape(tensor.shape[0], patch_size, patch_size, 3).permute(0, 3, 1, 2).contiguous()

    if name.endswith(("position_embedding", ".lambda_1", ".lambda_2", ".gamma")):
        name = name.removesuffix(".gamma") + ".weight"

    # Bare parameter (e.g. class_embedding -> v.class_embd without .weight)
    bare = vision_map.get_name(name)
    if bare is not None:
        return bare, tensor

    for suf in (".weight", ".bias"):
        if name.endswith(suf):
            mapped = vision_map.get_name(name[: -len(suf)])
            if mapped is not None:
                return mapped + suf, tensor

    raise ValueError(f"Inkling2Vision: unmapped vision tensor {orig_name!r}")


def export_inkling2_mmproj(
    vision_tensors: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    model_dir: Path,
    out_path: Path,
    *,
    model_name: str,
    mmproj_qtype: GGMLQuantizationType,
    dry_run: bool = False,
) -> dict[str, Any]:
    vis_cfg = cfg.get("vision_config")
    if not isinstance(vis_cfg, Mapping):
        raise ValueError("config.json is missing `vision_config`")
    text_cfg = cfg.get("text_config") or cfg
    n_embd_text = int(text_cfg["hidden_size"])

    patch_size = int(vis_cfg.get("native_patch_size", vis_cfg.get("patch_size", 20)))
    spatial_merge = int(vis_cfg.get("adapter_merge_size", vis_cfg.get("spatial_merge_size", 2)))
    hidden_size = int(vis_cfg["hidden_size"])
    intermediate_size = int(vis_cfg.get("intermediate_size") or int(hidden_size * float(vis_cfg.get("mlp_ratio", 4.0))))
    posemb_grid = int(vis_cfg["posemb_grid_size"])
    image_size = posemb_grid * patch_size
    n_vis_blocks = int(vis_cfg.get("num_hidden_layers", vis_cfg.get("depth")))
    n_vis_heads = int(vis_cfg.get("num_attention_heads", vis_cfg.get("num_heads")))
    ln_eps = float(vis_cfg.get("layer_norm_eps", 1e-6))

    preproc_path = model_dir / "preprocessor_config.json"
    preproc_cfg = json.loads(preproc_path.read_text(encoding="utf-8")) if preproc_path.is_file() else {}
    image_mean = [float(x) for x in preproc_cfg.get("image_mean", [0.5, 0.5, 0.5])]
    image_std = [float(x) for x in preproc_cfg.get("image_std", [0.5, 0.5, 0.5])]

    vision_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MMPROJ, n_vis_blocks)
    planned: list[tuple[str, torch.Tensor, GGMLQuantizationType]] = []
    counts_by_qt: dict[str, int] = {}
    bytes_by_qt: dict[str, int] = {}
    seen: set[str] = set()

    for orig_k in sorted(vision_tensors.keys()):
        gname, t = map_and_transform_vision_tensor(orig_k, vision_tensors[orig_k], vision_map, patch_size)
        if gname in seen:
            raise ValueError(f"Duplicate mmproj tensor name: {gname}")
        seen.add(gname)

        # Keep patch conv, embeddings, norms, biases, and layer scales in F32; quantize 2D linear weights cleanly
        keep_f32 = (
            t.ndim != 2
            or gname.endswith((
                ".patch_embd.weight",
                ".position_embd.weight",
                ".class_position_embd.weight",
                ".class_embd",
                ".bias",
                ".ln1.weight",
                ".ln2.weight",
                ".ls1.weight",
                ".ls2.weight",
                ".pre_ln.weight",
                ".post_ln.weight",
            ))
        )
        qt = GGMLQuantizationType.F32 if keep_f32 else resolve_quant_type(mmproj_qtype, tuple(int(d) for d in t.shape))
        bs, ts = gguf.GGML_QUANT_SIZES[qt]
        nbytes = (math.prod(t.shape) // bs) * ts
        counts_by_qt[qt.name] = counts_by_qt.get(qt.name, 0) + 1
        bytes_by_qt[qt.name] = bytes_by_qt.get(qt.name, 0) + nbytes
        planned.append((gname, t, qt))

    summary = {
        "out_path": str(out_path),
        "tensor_count": len(planned),
        "counts_by_qtype": counts_by_qt,
        "est_bytes": sum(bytes_by_qt.values()),
    }
    if dry_run:
        return summary

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(path=out_path, arch=gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.MMPROJ])
    writer.add_type(gguf.GGUFType.MMPROJ)
    writer.add_name(f"{model_name}-mmproj")
    ftype_map = {
        GGMLQuantizationType.Q6_K: gguf.LlamaFileType.MOSTLY_Q6_K,
        GGMLQuantizationType.Q8_0: gguf.LlamaFileType.MOSTLY_Q8_0,
        GGMLQuantizationType.BF16: gguf.LlamaFileType.MOSTLY_BF16,
        GGMLQuantizationType.F16: gguf.LlamaFileType.MOSTLY_F16,
        GGMLQuantizationType.F32: gguf.LlamaFileType.ALL_F32,
    }
    writer.add_file_type(ftype_map.get(mmproj_qtype, gguf.LlamaFileType.GUESSED))
    writer.add_clip_has_vision_encoder(True)
    writer.add_clip_vision_projector_type(gguf.VisionProjectorType.INKLING2V)
    writer.add_vision_use_gelu(True)
    writer.add_vision_projection_dim(n_embd_text)
    writer.add_vision_image_size(image_size)
    writer.add_vision_patch_size(patch_size)
    writer.add_vision_embedding_length(hidden_size)
    writer.add_vision_feed_forward_length(intermediate_size)
    writer.add_vision_block_count(n_vis_blocks)
    writer.add_vision_head_count(n_vis_heads)
    writer.add_vision_attention_layernorm_eps(ln_eps)
    writer.add_vision_spatial_merge_size(spatial_merge)
    writer.add_vision_image_mean(image_mean)
    writer.add_vision_image_std(image_std)

    for gname, t, qt in planned:
        arr = quantize_tensor_np(t.detach().cpu().float().numpy(), qt)
        writer.add_tensor(gname, arr, raw_dtype=qt)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()
    summary["actual_bytes"] = out_path.stat().st_size
    return summary


# =====================================================================================
# Full Selenite v6 Inkling-2-Mini -> Native GGUF + mmproj Exporter
# =====================================================================================
@torch.no_grad()
def export_selenite_inkling2(
    model_dir: Path,
    out_dir: Path,
    *,
    model_filename: str = "Selenite-Inkling-2-Mini-Lattice.gguf",
    mmproj_filename: str = "mmproj-Selenite-Inkling-2-Mini-q6.gguf",
    model_name: str = "Selenite-Inkling-2-Mini-Lattice",
    vocab_qtype_name: str = "q4_k",
    attn_q6_name: str = "q6_k",
    attn_q5_name: str = "q5_k",
    int5_qtype_name: str = "q6_k",
    mmproj_qtype_name: str = "q6_k",
    export_mmproj: bool = True,
    mmproj_only: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config") or cfg
    loop_cfg = extract_loop_config(text_cfg)
    is_loop = loop_cfg is not None
    arch_enum = gguf.MODEL_ARCH.INKLING2_LOOP if is_loop else gguf.MODEL_ARCH.INKLING2
    arch_str = gguf.MODEL_ARCH_NAMES[arch_enum]
    n_layer = int(text_cfg["num_hidden_layers"])
    n_expert = int(text_cfg.get("n_routed_experts") or text_cfg.get("num_local_experts"))
    n_embd = int(text_cfg["hidden_size"])
    n_ff_exp = int(text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size"))
    vocab_size = int(text_cfg["vocab_size"])
    unpadded_vocab = int(text_cfg.get("unpadded_vocab_size") or vocab_size)

    vocab_qt = _QTYPE_BY_NAME[vocab_qtype_name]
    attn_q6_qt = _QTYPE_BY_NAME[attn_q6_name]
    attn_q5_qt = _QTYPE_BY_NAME[attn_q5_name]
    int5_qt = _QTYPE_BY_NAME[int5_qtype_name]
    mmproj_qt = _QTYPE_BY_NAME[mmproj_qtype_name]

    with SeleniteV6Source(model_dir) as src:
        print(f"[export] Source    : {model_dir} ({src.format_desc})")
        ne_meta = src.read_json_artifact("non_experts.glcu6.meta.json")
        trellis_mode = str(ne_meta.get("trellis_prefix_mode", "zero_prefix"))
        expert_use_sL = bool(ne_meta.get("expert_use_sL", False))
        if expert_use_sL:
            raise ValueError(
                "export_selenite_inkling2_gguf.py requires expert_use_sL=False (Selenite v6). "
                "Legacy expert_use_sL=True checkpoints require left-Hadamard folding."
            )
        shapes = ne_meta.get("shapes", {})
        q6h_meta = ne_meta.get("q6h_meta", {})
        q5h_meta = ne_meta.get("q5h_meta", {})

        # 1. Decode non-experts (SLZ1 zst or safetensors)
        if src.has_artifact("non_experts.glcu6.zst"):
            buf = src.read_bytes_artifact("non_experts.glcu6.zst")
            try:
                ne_raw = _decode_slz1(buf)
            finally:
                if isinstance(buf, memoryview):
                    buf.release()
        elif src.has_artifact("non_experts.glcu6.safetensors"):
            with src.open_safetensors("non_experts.glcu6.safetensors") as sf:
                ne_raw = {k: sf.get_tensor(k) for k in sf.keys()}
        else:
            raise FileNotFoundError(f"Missing non_experts.glcu6.zst / .safetensors in {model_dir}")

        # Unpack non-experts into text_sd, vision_sd, zipf_aux, and track original codec tag (raw/q6/q6h/q5h)
        text_sd: dict[str, torch.Tensor] = {}
        text_src_kind: dict[str, str] = {}
        vision_sd: dict[str, torch.Tensor] = {}
        zipf_aux: dict[str, torch.Tensor] = {}

        for k in sorted(ne_raw.keys()):
            if k.startswith("raw::zipf."):
                zipf_aux[k[5:]] = ne_raw[k]
            elif k.startswith("raw::"):
                orig_k = k[5:]
                if "vision_tower" in orig_k or "visual" in orig_k:
                    vision_sd[orig_k] = ne_raw[k]
                else:
                    text_sd[orig_k] = ne_raw[k]
                    text_src_kind[orig_k] = "raw"
            elif k.startswith("q6::") and k.endswith(".packed"):
                orig_k = k[4:-7]
                w = unpack_6bit_group64_torch(ne_raw[k], ne_raw[f"q6::{orig_k}.scales"], tuple(int(x) for x in shapes[orig_k]))
                if "vision_tower" in orig_k or "visual" in orig_k:
                    vision_sd[orig_k] = w
                else:
                    text_sd[orig_k] = w
                    text_src_kind[orig_k] = "q6"
            elif k.startswith("q6h::") and k.endswith(".packed"):
                orig_k = k[5:-7]
                qm = q6h_meta[orig_k]
                w = decode_q6_had_matrix_torch(
                    ne_raw[k], ne_raw[f"q6h::{orig_k}.scales"],
                    seed=int(qm["seed"]), use_left_had=bool(qm.get("use_left_had", True)),
                )
                if orig_k.startswith("zipf."):
                    zipf_aux[orig_k] = w
                elif "vision_tower" in orig_k or "visual" in orig_k:
                    vision_sd[orig_k] = w
                else:
                    text_sd[orig_k] = w
                    text_src_kind[orig_k] = "q6h"
            elif k.startswith("q5h::") and k.endswith(".packed"):
                orig_k = k[5:-7]
                qm = q5h_meta[orig_k]
                pk = ne_raw[k]
                sc = ne_raw[f"q5h::{orig_k}.scales"]
                M_5, K_5 = int(pk.shape[0]), int(pk.shape[1]) * 128
                sd_5 = int(qm["seed"])
                sR_5 = splitmix64_signs_np(K_5, sd_5)
                sL_5 = splitmix64_signs_np(M_5, sd_5 + 1337) if (bool(qm.get("use_left_had", True)) and M_5 % 128 == 0) else None
                w = decode_int5_had_matrix_torch(pk, sc, sR=sR_5, sL=sL_5)
                text_sd[orig_k] = w
                text_src_kind[orig_k] = "q5h"
        del ne_raw

        result: dict[str, Any] = {
            "source_format": src.format_desc,
            "arch": arch_str,
            "trellis_prefix_mode": trellis_mode,
        }

        # 2. Export multimodal vision mmproj GGUF (if vision tensors exist and enabled)
        mmproj_path = out_dir / mmproj_filename
        if export_mmproj and vision_sd:
            mm_summary = export_inkling2_mmproj(
                vision_sd,
                cfg,
                model_dir,
                mmproj_path,
                model_name=model_name,
                mmproj_qtype=mmproj_qt,
                dry_run=dry_run,
            )
            result["mmproj"] = mm_summary
            print(
                f"[export] mmproj    : {mmproj_path} ({mm_summary['tensor_count']} tensors, "
                f"{mm_summary['est_bytes'] / 1e6:.2f} MB, dtypes={mm_summary['counts_by_qtype']})"
            )
        elif mmproj_only:
            raise ValueError("Requested --mmproj-only, but checkpoint contains no vision tensors")
        vision_sd.clear()

        if mmproj_only:
            result["elapsed_s"] = round(time.perf_counter() - t0, 2)
            return result

        # 3. Load shared codebooks + rel_u8_lut + QRNG signs + scales + NVFP4 archives
        cb_map: dict[int, np.ndarray] = {}
        with src.open_safetensors("glcu_codebooks.safetensors") as sf:
            fkeys = set(sf.keys())
            if "rel_u8_lut" not in fkeys:
                raise RuntimeError("Missing rel_u8_lut in glcu_codebooks.safetensors")
            rel_u8_lut = np.ascontiguousarray(sf.get_tensor("rel_u8_lut").float().numpy(), dtype=np.float32)
            for k_in in (3, 4, 5, 6, 7):
                ck = f"cb_k{k_in}"
                if ck in fkeys:
                    cb_map[k_in] = np.ascontiguousarray(sf.get_tensor(ck).float().numpy(), dtype=np.float32)
                elif k_in == 5 and "cb25" in fkeys:
                    cb_map[k_in] = np.ascontiguousarray(sf.get_tensor("cb25").float().numpy(), dtype=np.float32)
                elif k_in == 6 and "cb30" in fkeys:
                    cb_map[k_in] = np.ascontiguousarray(sf.get_tensor("cb30").float().numpy(), dtype=np.float32)
        for k_in in (3, 4, 5, 6, 7):
            if k_in not in cb_map:
                cb_map[k_in] = build_tcvq256_codebook_np(k_in)

        with src.open_safetensors("glcu_qrng_signs.safetensors") as sf:
            qrng_signs = {k: sf.get_tensor(k) for k in sf.keys()}

        scales_map: dict[str, torch.Tensor] | None = None
        if src.has_artifact("experts_scales.glcu.zst"):
            buf = src.read_bytes_artifact("experts_scales.glcu.zst")
            try:
                scales_map = _decode_sls1(buf)
            finally:
                if isinstance(buf, memoryview):
                    buf.release()

        nvfp4_map: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        if src.has_artifact("experts_nvfp4_lossless.glcu.zst"):
            buf = src.read_bytes_artifact("experts_nvfp4_lossless.glcu.zst")
            try:
                nvfp4_map = _decode_sln(buf)
            finally:
                if isinstance(buf, memoryview):
                    buf.release()
        elif src.has_artifact("experts_nvfp4_rans.glcu.bin"):
            buf = src.read_bytes_artifact("experts_nvfp4_rans.glcu.bin")
            try:
                nvfp4_map = _decode_slr1(buf)
            finally:
                if isinstance(buf, memoryview):
                    buf.release()

        # 4. Decode Zipf v5 or v4 embed_tokens / lm_head shard into text_sd if present
        if src.has_artifact("embed_lm_head.glcu_v5.safetensors"):
            with src.open_safetensors("embed_lm_head.glcu_v5.safetensors") as fe:
                for tag, state_key, qrng_lid in (
                    ("embed_tokens", "model.language_model.embed_tokens.weight", 0),
                    ("lm_head", "lm_head.weight", min(n_layer - 1, 23)),
                ):
                    if f"{tag}.tail.packed" not in set(fe.keys()):
                        continue
                    k_in = int(fe.get_tensor(f"{tag}.tail_k_in").item())
                    full_rows = int(fe.get_tensor(f"{tag}.full_rows").item())
                    pk_np = fe.get_tensor(f"{tag}.tail.packed").numpy()
                    rms_k, rel_k = f"{tag}.tail.row_rms", f"{tag}.tail.rel_u8"
                    rms_np = (scales_map[rms_k] if (scales_map and rms_k in scales_map) else fe.get_tensor(rms_k)).float().numpy()
                    rel_np = (scales_map[rel_k] if (scales_map and rel_k in scales_map) else fe.get_tensor(rel_k)).numpy()

                    top_idx = zipf_aux[f"zipf.{tag}.top_idx"].numpy().astype(np.int64)
                    sp_w = zipf_aux[f"zipf.{tag}.special_w"].float()
                    n_sp = int(sp_w.shape[0])
                    sp_start = 200000 if full_rows > 200000 else max(0, unpadded_vocab - n_sp)
                    sp_idx = np.arange(sp_start, min(sp_start + n_sp, full_rows), dtype=np.int64)

                    is_spec_or_top = np.zeros(full_rows, dtype=bool)
                    is_spec_or_top[sp_idx] = True
                    is_spec_or_top[top_idx] = True
                    if full_rows > unpadded_vocab:
                        is_spec_or_top[unpadded_vocab:] = True
                    tail_idx = np.where(~is_spec_or_top)[0]
                    if len(tail_idx) != pk_np.shape[0]:
                        raise RuntimeError(f"Zipf tail len mismatch on {tag}: {len(tail_idx)} vs {pk_np.shape[0]}")

                    K_dim = pk_np.shape[1] * 128
                    out_w = np.zeros((full_rows, K_dim), dtype=np.float32)
                    out_w[sp_idx] = sp_w.numpy()[: len(sp_idx)]
                    out_w[top_idx] = zipf_aux[f"zipf.{tag}.top_w"].float().numpy()
                    sR_np = unpack_qrng_signs_np(qrng_signs["sR_w13_bits"][qrng_lid])
                    for m0 in range(0, len(tail_idx), 16384):
                        m1 = min(len(tail_idx), m0 + 16384)
                        blk = pack_tcvq256_ggml_blocks(pk_np[m0:m1], rel_np[m0:m1], k_in, trellis_mode)
                        w_rot = decode_tcvq256_ggml_blocks_np(blk, k_in, cb_map[k_in], rel_u8_lut)
                        w_rot *= rms_np[m0:m1, None]
                        w_dec = fwht_128_torch(torch.from_numpy(w_rot)).numpy() * sR_np[None, :]
                        out_w[tail_idx[m0:m1]] = w_dec
                    text_sd[state_key] = torch.from_numpy(out_w)
                    text_src_kind[state_key] = "vocab"
            zipf_aux.clear()
        elif src.has_artifact("embed_lm_head.glcu_tcvq256.safetensors"):
            with src.open_safetensors("embed_lm_head.glcu_tcvq256.safetensors") as fe:
                ekeys = set(fe.keys())
                for tag, state_key, qrng_lid in (
                    ("embed_tokens", "model.language_model.embed_tokens.weight", 0),
                    ("lm_head", "lm_head.weight", min(n_layer - 1, 23)),
                ):
                    if f"{tag}.packed" not in ekeys:
                        continue
                    k_in = int(fe.get_tensor(f"{tag}.k_in").item())
                    pk_np = fe.get_tensor(f"{tag}.packed").numpy()
                    rms_k, rel_k = f"{tag}.row_rms", f"{tag}.rel_u8"
                    rms_np = (scales_map[rms_k] if (scales_map and rms_k in scales_map) else fe.get_tensor(rms_k)).float().numpy()
                    rel_np = (scales_map[rel_k] if (scales_map and rel_k in scales_map) else fe.get_tensor(rel_k)).numpy()
                    M_rows, n_grp, _ = pk_np.shape
                    sR_np = unpack_qrng_signs_np(qrng_signs["sR_w13_bits"][qrng_lid])
                    out_w = np.empty((M_rows, n_grp * 128), dtype=np.float32)
                    for m0 in range(0, M_rows, 16384):
                        m1 = min(M_rows, m0 + 16384)
                        blk = pack_tcvq256_ggml_blocks(pk_np[m0:m1], rel_np[m0:m1], k_in, trellis_mode)
                        w_rot = decode_tcvq256_ggml_blocks_np(blk, k_in, cb_map[k_in], rel_u8_lut)
                        w_rot *= rms_np[m0:m1, None]
                        out_w[m0:m1] = fwht_128_torch(torch.from_numpy(w_rot)).numpy() * sR_np[None, :]
                    text_sd[state_key] = torch.from_numpy(out_w)
                    text_src_kind[state_key] = "vocab"

        # Pad embed_tokens / lm_head rows to vocab_size if checkpoint stored unpadded_vocab_size
        for sk in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "lm_head.weight"):
            if sk in text_sd and text_sd[sk].shape[0] < vocab_size:
                pad_rows = vocab_size - text_sd[sk].shape[0]
                text_sd[sk] = torch.cat([text_sd[sk], torch.zeros((pad_rows, text_sd[sk].shape[1]), dtype=text_sd[sk].dtype)], dim=0)

        # 5. Map all text non-expert tensors
        tensor_map = gguf.get_tensor_name_map(arch_enum, n_layer)
        cross_pass_buf: dict[str, torch.Tensor] = {}
        mapped_text: list[tuple[str, torch.Tensor, GGMLQuantizationType]] = []
        seen_text: set[str] = set()
        counts_by_qt: dict[str, int] = {}
        bytes_by_qt: dict[str, int] = {}

        def _record_stats(qtype: GGMLQuantizationType, logical_shape: tuple[int, ...]) -> None:
            bs, ts = gguf.GGML_QUANT_SIZES[qtype]
            nb = (math.prod(logical_shape) // bs) * ts
            counts_by_qt[qtype.name] = counts_by_qt.get(qtype.name, 0) + 1
            bytes_by_qt[qtype.name] = bytes_by_qt.get(qtype.name, 0) + nb

        for orig_k in sorted(text_sd.keys()):
            t = text_sd[orig_k]
            src_kind = text_src_kind.get(orig_k, "raw")
            for gname, xformed in map_and_transform_text_tensor(orig_k, t, tensor_map, loop_cfg, cross_pass_buf):
                if gname in seen_text:
                    raise ValueError(f"Duplicate text GGUF tensor name: {gname}")
                seen_text.add(gname)
                shp = tuple(int(d) for d in xformed.shape)
                if gname in ("token_embd.weight", "output.weight"):
                    qt = resolve_quant_type(vocab_qt, shp)
                elif is_bit_exact_text_tensor(orig_k, gname, shp):
                    qt = GGMLQuantizationType.F32
                elif src_kind == "q5h":
                    qt = resolve_quant_type(attn_q5_qt, shp)
                elif src_kind in ("q6h", "q6"):
                    qt = resolve_quant_type(attn_q6_qt, shp)
                else:
                    qt = GGMLQuantizationType.F32
                _record_stats(qt, shp)
                mapped_text.append((gname, xformed, qt))
        text_sd.clear()

        # 6. Write main GGUF (streaming layer-by-layer for low host RAM!)
        model_path = out_dir / model_filename
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            writer = GGUFWriter(path=model_path, arch=arch_str)
            write_inkling2_metadata(writer, text_cfg, model_name=model_name, loop_cfg=loop_cfg)
            write_inkling2_vocab(writer, model_dir, text_cfg, root_cfg=cfg)
        else:
            writer = None

        # Global Selenite TCVQ256 LUT tensors (~497 KB total)
        _record_stats(GGMLQuantizationType.F32, (256,))
        if writer is not None:
            writer.add_tensor("selenite.tcvq256.rel_u8_lut", rel_u8_lut, raw_dtype=GGMLQuantizationType.F32)
        for k_in in (3, 4, 5, 6, 7):
            cb = cb_map[k_in]
            assert cb.shape == (256 * (1 << k_in), 2), f"Bad cb_k{k_in} shape {cb.shape}"
            _record_stats(GGMLQuantizationType.F32, cb.shape)
            if writer is not None:
                writer.add_tensor(f"selenite.tcvq256.cb_k{k_in}", cb, raw_dtype=GGMLQuantizationType.F32)

        # Add mapped text non-experts
        for gname, xformed, qt in mapped_text:
            if writer is not None:
                arr = quantize_tensor_np(xformed.detach().cpu().float().numpy(), qt)
                writer.add_tensor(gname, arr, raw_dtype=qt)
        mapped_text.clear()

        # 7. Stream all physical layers' MoE experts directly into native buckets (ZERO re-quantization!)
        tier_totals: dict[str, int] = {f"k{k}": 0 for k in (3, 4, 5, 6, 7)}
        tier_totals["nvfp4"] = 0
        tier_totals["int5"] = 0

        for lid in range(n_layer):
            shard_name = f"experts_layer_{lid:02d}.glcu_tcvq256.safetensors"
            if not src.has_artifact(shard_name):
                raise FileNotFoundError(f"Missing expert shard {shard_name} in {model_dir}")

            sR_w13 = unpack_qrng_signs_np(qrng_signs["sR_w13_bits"][lid])  # [n_embd]
            sR_w2 = unpack_qrng_signs_np(qrng_signs["sR_w2_bits"][lid])    # [n_expert, n_ff_exp]

            with src.open_safetensors(shard_name) as sf:
                fkeys = set(sf.keys())
                if f"l{lid}.w13_kin" in fkeys:
                    w13_kin = sf.get_tensor(f"l{lid}.w13_kin").numpy().astype(int).tolist()
                    w2_kin = sf.get_tensor(f"l{lid}.w2_kin").numpy().astype(int).tolist()
                else:
                    tcq30 = sf.get_tensor(f"l{lid}.tcq30_mask").numpy().astype(bool)
                    w13_kin = [6 if m else 5 for m in tcq30]
                    w2_kin = list(w13_kin)

                for proj, kin_list, M_dim, K_dim, is_w13 in (
                    ("w13", w13_kin, 2 * n_ff_exp, n_embd, True),
                    ("w2",  w2_kin,  n_embd,       n_ff_exp, False),
                ):
                    # Per-expert row_rms [n_expert, M_dim] F16 (1.0 for non-TCVQ experts)
                    rms_table = np.ones((n_expert, M_dim), dtype=np.float16)

                    # Group experts by bucket index 0..6
                    bucket_eids: dict[int, list[int]] = {b: [] for b in range(7)}
                    for eid, k_val in enumerate(kin_list):
                        if k_val not in BUCKET_IDX_BY_K:
                            raise ValueError(f"Unsupported expert k_val={k_val} at l{lid}.{proj}.e{eid}")
                        bucket_eids[BUCKET_IDX_BY_K[k_val]].append(eid)

                    for b_idx in range(7):
                        eids = bucket_eids[b_idx]
                        if not eids:
                            continue
                        n_b = len(eids)
                        id_map = np.full((n_expert, 1), -1, dtype=np.int32)
                        for slot, eid in enumerate(eids):
                            id_map[eid, 0] = slot

                        base_tname = f"blk.{lid}.selenite_{proj}_b{b_idx}"

                        if b_idx <= 4:
                            # Native bit-exact TCVQ256 k_in = 3 + b_idx
                            k_in = 3 + b_idx
                            tier_totals[f"k{k_in}"] += n_b
                            qt = TCVQ_GGML_TYPE_BY_K[k_in]
                            n_grp = K_dim // 128
                            row_bytes = n_grp * (2 + 8 * k_in)
                            w_blocks = np.empty((n_b, M_dim, row_bytes), dtype=np.uint8) if writer is not None else None
                            for slot, eid in enumerate(eids):
                                ek = f"l{lid}.{proj}.e{eid}"
                                rms_k, rel_k = f"{ek}.row_rms", f"{ek}.rel_u8"
                                rms_e = (scales_map[rms_k] if (scales_map and rms_k in scales_map) else sf.get_tensor(rms_k)).to(torch.float16).numpy()
                                if is_w13:
                                    rms_e = np.concatenate([rms_e[0::2], rms_e[1::2]], axis=0)
                                rms_table[eid] = rms_e
                                if w_blocks is not None:
                                    pk_e = sf.get_tensor(f"{ek}.packed").numpy()
                                    rel_e = (scales_map[rel_k] if (scales_map and rel_k in scales_map) else sf.get_tensor(rel_k)).numpy()
                                    if is_w13:
                                        pk_e = np.concatenate([pk_e[0::2], pk_e[1::2]], axis=0)
                                        rel_e = np.concatenate([rel_e[0::2], rel_e[1::2]], axis=0)
                                    w_blocks[slot] = pack_tcvq256_ggml_blocks(pk_e, rel_e, k_in, trellis_mode)
                            _record_stats(qt, (n_b, M_dim, K_dim))
                            _record_stats(GGMLQuantizationType.I32, (n_expert, 1))
                            if writer is not None:
                                assert w_blocks is not None
                                writer.add_tensor(f"{base_tname}.weight", w_blocks, raw_dtype=qt)
                                writer.add_tensor(f"{base_tname}.id_map", id_map, raw_dtype=GGMLQuantizationType.I32)

                        elif b_idx == 5:
                            # Native bit-exact NVFP4 (ZERO re-quantization!)
                            tier_totals["nvfp4"] += n_b
                            row_bytes = (K_dim // 64) * 36
                            w_blocks = np.empty((n_b, M_dim, row_bytes), dtype=np.uint8) if writer is not None else None
                            outer_scales = np.empty((n_b,), dtype=np.float32)
                            for slot, eid in enumerate(eids):
                                ek = f"l{lid}.{proj}.e{eid}"
                                if ek not in nvfp4_map:
                                    raise KeyError(f"Missing lossless NVFP4 entry {ek}")
                                wp_u8, sf_u8, osc = nvfp4_map[ek]
                                outer_scales[slot] = np.float32(osc)
                                if w_blocks is not None:
                                    if is_w13:
                                        b0 = repack_nvfp4_rows_to_ggml(wp_u8[0::2], sf_u8[0::2], ek)
                                        b1 = repack_nvfp4_rows_to_ggml(wp_u8[1::2], sf_u8[1::2], ek)
                                        w_blocks[slot] = np.concatenate([b0, b1], axis=0)
                                    else:
                                        w_blocks[slot] = repack_nvfp4_rows_to_ggml(wp_u8, sf_u8, ek)
                            _record_stats(GGMLQuantizationType.NVFP4, (n_b, M_dim, K_dim))
                            _record_stats(GGMLQuantizationType.I32, (n_expert, 1))
                            _record_stats(GGMLQuantizationType.F32, (n_b,))
                            if writer is not None:
                                assert w_blocks is not None
                                writer.add_tensor(f"{base_tname}.weight", w_blocks, raw_dtype=GGMLQuantizationType.NVFP4)
                                writer.add_tensor(f"{base_tname}.scale", outer_scales, raw_dtype=GGMLQuantizationType.F32)
                                writer.add_tensor(f"{base_tname}.id_map", id_map, raw_dtype=GGMLQuantizationType.I32)

                        else:
                            # Bucket 6: rare int5 Hadamard experts -> decoded primal Q6_K / Q8_0
                            tier_totals["int5"] += n_b
                            qt = resolve_quant_type(int5_qt, (M_dim, K_dim))
                            bs, ts = gguf.GGML_QUANT_SIZES[qt]
                            q_parts: list[np.ndarray] = []
                            for eid in eids:
                                ek = f"l{lid}.{proj}.e{eid}"
                                k_pk, k_sc = f"{ek}.int5_packed", f"{ek}.int5_scales"
                                if writer is not None:
                                    pk_t = scales_map[k_pk] if (scales_map and k_pk in scales_map) else sf.get_tensor(k_pk)
                                    sc_t = scales_map[k_sc] if (scales_map and k_sc in scales_map) else sf.get_tensor(k_sc)
                                    sr_e = sR_w13 if is_w13 else sR_w2[eid]
                                    mat = decode_int5_had_matrix_torch(pk_t, sc_t, sR=sr_e, sL=None).numpy()
                                    if is_w13:
                                        mat = np.concatenate([mat[0::2], mat[1::2]], axis=0)
                                    q_parts.append(quantize_tensor_np(mat, qt))
                            _record_stats(qt, (n_b, M_dim, K_dim))
                            _record_stats(GGMLQuantizationType.I32, (n_expert, 1))
                            if writer is not None:
                                stacked = np.ascontiguousarray(np.stack(q_parts, axis=0))
                                writer.add_tensor(f"{base_tname}.weight", stacked, raw_dtype=qt)
                                writer.add_tensor(f"{base_tname}.id_map", id_map, raw_dtype=GGMLQuantizationType.I32)

                    # Write per-layer row_rms (F16) and sR (F32)
                    _record_stats(GGMLQuantizationType.F16, rms_table.shape)
                    if writer is not None:
                        writer.add_tensor(f"blk.{lid}.selenite_{proj}_rms", rms_table, raw_dtype=GGMLQuantizationType.F16)

            _record_stats(GGMLQuantizationType.F32, sR_w13.shape)
            _record_stats(GGMLQuantizationType.F32, sR_w2.shape)
            if writer is not None:
                writer.add_tensor(f"blk.{lid}.selenite_w13_sr", sR_w13, raw_dtype=GGMLQuantizationType.F32)
                writer.add_tensor(f"blk.{lid}.selenite_w2_sr", sR_w2, raw_dtype=GGMLQuantizationType.F32)

        total_est = sum(bytes_by_qt.values())
        print(f"[export] Model     : {model_path} (arch={arch_str}, trellis={trellis_mode})")
        print(f"[export] Experts   : {tier_totals} (total={sum(tier_totals.values())})")
        for qn in sorted(counts_by_qt):
            print(f"           {qn:26s}: {counts_by_qt[qn]:4d} tensors ({bytes_by_qt[qn] / 1e6:8.2f} MB)")
        print(f"           {'TOTAL PAYLOAD':26s}: {sum(counts_by_qt.values()):4d} tensors ({total_est / 1e9:8.4f} GB)")

        if writer is not None:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file(progress=False)
            writer.close()
            result["model_actual_bytes"] = model_path.stat().st_size
            print(f"[export] Wrote {model_path} ({model_path.stat().st_size / 1e9:.4f} GB) in {time.perf_counter() - t0:.2f}s")

        result["model_path"] = str(model_path)
        result["tier_totals"] = tier_totals
        result["counts_by_qtype"] = counts_by_qt
        result["est_bytes"] = total_est
        result["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return result


# =====================================================================================
# End-to-End Synthetic Self-Test (Sharded v6 + Unified .glcu + Bit-Exact Parity + CLI)
# =====================================================================================
def _pack_6bit_g64_torch(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    orig = [int(s) for s in t.shape]
    flat = t.float().reshape(-1)
    pad = (-flat.numel()) % 64
    if pad:
        flat = torch.cat([flat, torch.zeros(pad)])
    g = flat.view(-1, 64)
    sc = (g.abs().amax(dim=-1) / 31.0).to(torch.float16)
    safe = torch.where(sc.float() > 0, sc.float(), torch.ones_like(sc.float()))
    q = torch.where(sc.float().unsqueeze(1) > 0, torch.round(g / safe.unsqueeze(1)).clamp(-31, 31), torch.zeros_like(g)).to(torch.int32)
    u = (q + 31).reshape(-1, 4)
    b24 = u[:, 0] | (u[:, 1] << 6) | (u[:, 2] << 12) | (u[:, 3] << 18)
    pk = torch.stack([b24 & 0xFF, (b24 >> 8) & 0xFF, (b24 >> 16) & 0xFF], dim=-1).reshape(-1).to(torch.uint8)
    return pk.contiguous(), sc.contiguous(), orig


def _pack_q6h_torch(w: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = w.shape
    sR = torch.from_numpy(splitmix64_signs_np(K, seed))
    x = fwht_128_torch(w.float() * sR.unsqueeze(0))
    if M % 128 == 0:
        sL = torch.from_numpy(splitmix64_signs_np(M, seed + 1337))
        x = fwht_128_torch((x * sL.unsqueeze(1)).T).T
    xg = x.view(M, K // 128, 128)
    sc = (xg.abs().amax(dim=-1) / 31.0).to(torch.float16)
    safe = torch.where(sc.float() > 0, sc.float(), torch.ones_like(sc.float()))
    q = torch.round(xg / safe.unsqueeze(-1)).clamp(-31, 31).to(torch.int32)
    u = (q + 31).view(M, K // 128, 32, 4)
    b24 = u[..., 0] | (u[..., 1] << 6) | (u[..., 2] << 12) | (u[..., 3] << 18)
    pk = torch.stack([b24 & 0xFF, (b24 >> 8) & 0xFF, (b24 >> 16) & 0xFF], dim=-1).reshape(M, K // 128, 96).to(torch.uint8)
    return pk.contiguous(), sc.contiguous()


def _pack_int5_had_torch(w: torch.Tensor, sR: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = w.shape
    x = fwht_128_torch(w.float() * torch.from_numpy(sR).unsqueeze(0))
    xg = x.view(M, K // 128, 128)
    sc = (xg.abs().amax(dim=-1) / 15.0).to(torch.float16)
    safe = torch.where(sc.float() > 0, sc.float(), torch.ones_like(sc.float()))
    q = torch.round(xg / safe.unsqueeze(-1)).clamp(-15, 15).to(torch.int64)
    u = (q + 15).view(M, K // 128, 16, 8)
    b40 = torch.zeros((M, K // 128, 16), dtype=torch.int64)
    for j in range(8):
        b40 |= (u[..., j] & 0x1F) << (5 * j)
    pk = torch.stack([(b40 >> (8 * b)) & 0xFF for b in range(5)], dim=-1).reshape(M, K // 128, 80).to(torch.uint8)
    return pk.contiguous(), sc.contiguous()


def _write_synthetic_sln3(dst_path: Path, items: dict[str, tuple[np.ndarray, np.ndarray, float, float]]) -> None:
    cctx = zstd.ZstdCompressor(level=3)
    blobs: list[bytes] = []
    s_parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    r_off = 0
    for k in sorted(items.keys()):
        w_u8, sc_u8, amax, denom = items[k]
        lo = np.where((w_u8 & 0x0F) == 8, 0, w_u8 & 0x0F).astype(np.uint8).ravel()
        hi = np.where(((w_u8 >> 4) & 0x0F) == 8, 0, (w_u8 >> 4) & 0x0F).astype(np.uint8).ravel()
        nib = np.empty(lo.size * 2, dtype=np.uint8)
        nib[0::2] = lo
        nib[1::2] = hi
        fr, cu = _fit_rans_freqs(nib, 16, prob_bits=12)
        blob = fr.tobytes() + rans4_encode_bytes(nib, fr, cu, prob_bits=12)
        sc_b = sc_u8.tobytes()
        blobs.append(blob)
        s_parts.append(sc_b)
        entries.append({
            "k": k, "M": int(w_u8.shape[0]), "K": int(w_u8.shape[1]) * 2,
            "amax": float(amax), "denom": float(denom),
            "nw": int(nib.size), "r_off": r_off, "r_len": len(blob), "ns": len(sc_b),
        })
        r_off += len(blob)
    hdr_c = cctx.compress(json.dumps({"schema": "selenite.nvfp4_sln3.v1", "prob_bits": 12, "entries": entries}).encode("utf-8"))
    st_w = b"".join(blobs)
    st_s = cctx.compress(b"".join(s_parts))
    with open(dst_path, "wb") as f:
        f.write(b"SLN3")
        f.write(struct.pack("<IQQ", len(hdr_c), len(st_w), len(st_s)))
        f.write(hdr_c)
        f.write(st_w)
        f.write(st_s)


def _pack_synthetic_glcu(src_dir: Path, out_dir: Path, glcu_name: str = "synth.glcu") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        if (src_dir / fn).is_file():
            shutil.copy2(src_dir / fn, out_dir / fn)
    entry_files = [
        p for p in sorted(src_dir.iterdir())
        if p.is_file() and p.name not in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")
    ]
    blob_path = out_dir / glcu_name
    entries_meta: dict[str, dict[str, Any]] = {}
    with open(blob_path, "wb") as fh:
        fh.write(b"\x00" * ALIGN_BYTES)
        for fp in entry_files:
            off = fh.tell()
            assert off % ALIGN_BYTES == 0
            data = fp.read_bytes()
            fh.write(data)
            pad = ((fh.tell() + ALIGN_BYTES - 1) & ~(ALIGN_BYTES - 1)) - fh.tell()
            if pad:
                fh.write(b"\x00" * pad)
            entries_meta[fp.name] = {
                "offset": off,
                "nbytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        idx_off = fh.tell()
        idx_bytes = json.dumps({"entries": entries_meta, "entry_order": [p.name for p in entry_files]}).encode("utf-8")
        fh.write(idx_bytes)
        idx_sha = hashlib.sha256(idx_bytes).hexdigest()
        fh.seek(0)
        fh.write(
            struct.pack(
                GLCU_HEADER_FMT,
                GLCU_MAGIC,
                GLCU_FORMAT_VERSION,
                0,
                idx_off,
                len(idx_bytes),
                ALIGN_BYTES,
                len(entries_meta),
                bytes.fromhex(idx_sha[:32]),
            )
        )
    idx_manifest = {"schema": "georefine.glc_uni.checkpoint.v1", "blob_file": glcu_name, "blob_bytes": blob_path.stat().st_size}
    (out_dir / "glc_uni_index.json").write_text(json.dumps(idx_manifest, indent=2), encoding="utf-8")


def verify_hf_transformers528_mapping() -> None:
    """Unit test covering ALL 28 HF transformers 5.28 Inkling2LoopForConditionalGeneration non-expert text key
    patterns and exact 24-layer Inkling-2-Mini shapes, verifying zero unmapped keys, zero duplicate GGUF names,
    exact `inkling2.cpp` / `inkling2-loop.cpp` shapes, exact `static_weight` flip+transpose, exact
    `relative_position_bias.proj` transpose, exact `message_input.query` split, and `extract_loop_config`."""
    n_layer = 24
    full_layers = {5, 11, 17, 23}
    core_start, core_end = 6, 18
    n_core = core_end - core_start
    n_embd = 2304
    n_head = 24
    n_kv = 8
    head_dim = 128
    d_rel = 16
    rel_extent = 1024
    conv_k = 4
    n_expert = 128
    gate_rank = 64

    # Verify extract_loop_config on BOTH flat transformers 5.28 keys and legacy nested loop_config dict
    lc_flat = extract_loop_config({
        "loop_layer_index_start": core_start,
        "loop_layer_index_end": core_end,
        "loop_num_passes": 2,
        "loop_gate_rank": gate_rank,
    })
    lc_dict = extract_loop_config({
        "loop_config": {
            "core_start": core_start,
            "core_end": core_end,
            "num_passes": 2,
            "gate_rank": gate_rank,
            "is_varloop": False,
        }
    })
    assert lc_flat == lc_dict == {
        "core_start": 6,
        "core_end": 18,
        "num_passes": 2,
        "gate_rank": 64,
        "is_varloop": False,
    }, f"extract_loop_config mismatch: {lc_flat} vs {lc_dict}"

    # Build a complete 24-layer HF transformers 5.28 non-expert text state dict with exact real shapes
    # (use small numeric sentinel tensors for transform checks + exact shapes via empty/arange)
    sd: dict[str, torch.Tensor] = {}
    sd["model.language_model.embed_tokens.weight"] = torch.empty(256, n_embd)
    sd["model.language_model.embed_tokens.embed_norm.weight"] = torch.empty(n_embd)
    sd["lm_head.weight"] = torch.empty(256, n_embd)
    sd["model.language_model.norm.weight"] = torch.empty(n_embd)
    sd["model.language_model.final_input.query"] = torch.empty(n_embd)
    msg_q_ref = torch.arange(n_core * 4 * n_embd, dtype=torch.float32).reshape(n_core, 4, n_embd)
    sd["model.language_model.message_input.query"] = msg_q_ref

    k_static_ref = torch.arange(conv_k * (n_kv * head_dim), dtype=torch.float32).reshape(conv_k, n_kv * head_dim)
    rel_proj_ref = torch.arange(d_rel * rel_extent, dtype=torch.float32).reshape(d_rel, rel_extent)

    for i in range(n_layer):
        is_full = i in full_layers
        p = f"model.language_model.layers.{i}"
        if i > 0:
            sd[f"{p}.attention_input.query"] = torch.empty((3, n_embd) if is_full else (n_embd,))
        sd[f"{p}.mlp_input.query"] = torch.empty(n_embd)
        if not is_full:
            sd[f"{p}.input_layernorm.weight"] = torch.empty(n_embd)
        else:
            sd[f"{p}.q_input_layernorm.weight"] = torch.empty(n_embd)
            sd[f"{p}.k_input_layernorm.weight"] = torch.empty(n_embd)
            sd[f"{p}.v_input_layernorm.weight"] = torch.empty(n_embd)
        sd[f"{p}.post_attention_layernorm.weight"] = torch.empty(n_embd)
        sd[f"{p}.post_attention_convolution.conv1d.weight"] = torch.empty(n_embd, 1, conv_k)
        sd[f"{p}.post_mlp_convolution.conv1d.weight"] = torch.empty(n_embd, 1, conv_k)
        sd[f"{p}.mlp.gate.weight"] = torch.empty(n_expert, n_embd)
        sd[f"{p}.mlp.gate.e_score_correction_bias"] = torch.empty(n_expert)
        sd[f"{p}.self_attn.q_proj.linear.weight"] = torch.empty(n_head * head_dim, n_embd)
        sd[f"{p}.self_attn.k_proj.linear.weight"] = torch.empty(n_kv * head_dim, n_embd)
        sd[f"{p}.self_attn.v_proj.linear.weight"] = torch.empty(n_kv * head_dim, n_embd)
        sd[f"{p}.self_attn.o_proj.linear.weight"] = torch.empty(n_embd, n_head * head_dim)
        sd[f"{p}.self_attn.o_proj.gate_proj.weight"] = torch.empty(n_head * head_dim, n_embd)
        sd[f"{p}.self_attn.sink_proj.weight"] = torch.empty(n_head, n_embd)
        if not is_full:
            sd[f"{p}.self_attn.k_proj.sconv.conv1d.weight"] = torch.empty(n_kv * head_dim, 1, conv_k)
            sd[f"{p}.self_attn.v_proj.sconv.conv1d.weight"] = torch.empty(n_kv * head_dim, 1, conv_k)
        else:
            sd[f"{p}.self_attn.k_proj.sconv.static_weight"] = k_static_ref if i == 5 else torch.empty(conv_k, n_kv * head_dim)
            sd[f"{p}.self_attn.v_proj.sconv.static_weight"] = torch.empty(conv_k, n_kv * head_dim)
            sd[f"{p}.self_attn.k_proj.sconv.weight_proj.weight"] = torch.empty(n_kv * conv_k, n_embd)
            sd[f"{p}.self_attn.v_proj.sconv.weight_proj.weight"] = torch.empty(n_kv * conv_k, n_embd)
        sd[f"{p}.self_attn.q_proj.norm"] = torch.empty(n_head, head_dim)
        sd[f"{p}.self_attn.relative_position_bias.linear.weight"] = torch.empty(n_head * d_rel, n_embd)
        sd[f"{p}.self_attn.relative_position_bias.norm"] = torch.empty(n_head, d_rel)
        sd[f"{p}.self_attn.relative_position_bias.proj"] = rel_proj_ref if i == 0 else torch.empty(d_rel, rel_extent)
        if core_start <= i < core_end:
            for ctrl in ("q", "k", "v", "mlp"):
                sd[f"{p}.{ctrl}_message_gate.down_proj.weight"] = torch.empty(gate_rank, 2 * n_embd)
                sd[f"{p}.{ctrl}_message_gate.forget_gate_proj.weight"] = torch.empty(n_embd, gate_rank)
                sd[f"{p}.{ctrl}_message_gate.message_gate_proj.weight"] = torch.empty(n_embd, gate_rank)

    tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.INKLING2_LOOP, n_layer)
    cross_pass_buf: dict[str, torch.Tensor] = {}
    mapped: dict[str, torch.Tensor] = {}
    for orig_k, t in sorted(sd.items()):
        outs = map_and_transform_text_tensor(orig_k, t, tensor_map, lc_flat, cross_pass_buf)
        assert outs, f"Key mapped to empty list: {orig_k}"
        for gname, xformed in outs:
            assert gname not in mapped, f"Duplicate GGUF tensor name {gname!r} from {orig_k!r}"
            mapped[gname] = xformed
            # Verify all control / norm / conv / router / message gate tensors remain bit-exact F32
            if not any(gname.endswith(s) for s in (
                "token_embd.weight", "output.weight",
                ".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                ".attn_output.weight", ".attn_gate.weight", ".attn_rel.weight",
            )):
                assert is_bit_exact_text_tensor(orig_k, gname, tuple(xformed.shape)), (
                    f"Expected bit-exact F32 protection for {orig_k!r} -> {gname!r}"
                )

    # Verify exact expected GGUF tensor set & PyTorch shapes (reversed GGML ne[] order) matching inkling2.cpp + inkling2-loop.cpp
    expected_shapes: dict[str, tuple[int, ...]] = {
        "token_embd.weight": (256, n_embd),
        "token_embd_norm.weight": (n_embd,),
        "output.weight": (256, n_embd),
        "output_norm.weight": (n_embd,),
        "output_res_query.weight": (n_embd,),
    }
    for i in range(n_layer):
        is_full = i in full_layers
        expected_shapes[f"blk.{i}.attn_q.weight"] = (n_head * head_dim, n_embd)
        expected_shapes[f"blk.{i}.attn_k.weight"] = (n_kv * head_dim, n_embd)
        expected_shapes[f"blk.{i}.attn_v.weight"] = (n_kv * head_dim, n_embd)
        expected_shapes[f"blk.{i}.attn_output.weight"] = (n_embd, n_head * head_dim)
        expected_shapes[f"blk.{i}.attn_gate.weight"] = (n_head * head_dim, n_embd)
        expected_shapes[f"blk.{i}.attn_q_clip.weight"] = (n_head, head_dim)
        expected_shapes[f"blk.{i}.attn_sink_proj.weight"] = (n_head, n_embd)
        expected_shapes[f"blk.{i}.attn_rel.weight"] = (n_head * d_rel, n_embd)
        expected_shapes[f"blk.{i}.attn_rel_bias.weight"] = (rel_extent, d_rel)
        expected_shapes[f"blk.{i}.attn_rel_clip.weight"] = (n_head, d_rel)
        expected_shapes[f"blk.{i}.attn_k_conv.weight"] = (n_kv * head_dim, conv_k)
        expected_shapes[f"blk.{i}.attn_v_conv.weight"] = (n_kv * head_dim, conv_k)
        expected_shapes[f"blk.{i}.attn_post_conv.weight"] = (n_embd, conv_k)
        expected_shapes[f"blk.{i}.ffn_post_conv.weight"] = (n_embd, conv_k)
        if not is_full:
            expected_shapes[f"blk.{i}.attn_norm.weight"] = (n_embd,)
        else:
            expected_shapes[f"blk.{i}.attn_q_inp_norm.weight"] = (n_embd,)
            expected_shapes[f"blk.{i}.attn_k_inp_norm.weight"] = (n_embd,)
            expected_shapes[f"blk.{i}.attn_v_inp_norm.weight"] = (n_embd,)
            expected_shapes[f"blk.{i}.attn_k_conv_proj.weight"] = (n_kv * conv_k, n_embd)
            expected_shapes[f"blk.{i}.attn_v_conv_proj.weight"] = (n_kv * conv_k, n_embd)
        if i > 0:
            expected_shapes[f"blk.{i}.attn_res_query.weight"] = (3, n_embd) if is_full else (n_embd,)
        expected_shapes[f"blk.{i}.ffn_res_query.weight"] = (n_embd,)
        expected_shapes[f"blk.{i}.ffn_norm.weight"] = (n_embd,)
        expected_shapes[f"blk.{i}.ffn_gate_inp.weight"] = (n_expert, n_embd)
        expected_shapes[f"blk.{i}.exp_probs_b.bias"] = (n_expert,)
        if core_start <= i < core_end:
            expected_shapes[f"blk.{i}.loop_msg_query.weight"] = (4, n_embd)
            for ctrl in ("q", "k", "v", "ffn"):
                expected_shapes[f"blk.{i}.loop_{ctrl}_ctrl_down.weight"] = (gate_rank, 2 * n_embd)
                expected_shapes[f"blk.{i}.loop_{ctrl}_ctrl_gain.weight"] = (n_embd, gate_rank)
                expected_shapes[f"blk.{i}.loop_{ctrl}_ctrl_forget.weight"] = (n_embd, gate_rank)

    missing = sorted(set(expected_shapes) - set(mapped))
    extra = sorted(set(mapped) - set(expected_shapes))
    assert not missing and not extra, f"HF 5.28 GGUF key mismatch: missing={missing[:8]}, extra={extra[:8]}"
    for gname, exp_shp in expected_shapes.items():
        got_shp = tuple(int(d) for d in mapped[gname].shape)
        assert got_shp == exp_shp, f"Shape mismatch on {gname}: got {got_shp}, expected {exp_shp}"

    # Verify exact numerical layout transforms
    assert torch.equal(mapped["blk.5.attn_k_conv.weight"], k_static_ref.flip(0).T.contiguous())
    assert torch.equal(mapped["blk.0.attn_rel_bias.weight"], rel_proj_ref.T.contiguous())
    for idx in range(n_core):
        assert torch.equal(mapped[f"blk.{core_start + idx}.loop_msg_query.weight"], msg_q_ref[idx])

    print(
        f"[self-test] HF transformers 5.28 text key mapping unit test PASSED "
        f"({len(sd)} HF keys -> {len(mapped)} GGUF tensors across 24 layers, 0 missing, 0 duplicates)!"
    )


def run_self_test(work_root: Path | None = None, llama_cli_path: Path | None = None) -> int:
    """Build a synthetic Selenite v6 Inkling2Loop + Inkling2v checkpoint covering ALL 7 expert tiers
    and HF transformers 5.28 text keys, export from BOTH sharded v6 and Unified `.glcu`, verify
    0.0e+00 bit-exact TCVQ256 & NVFP4 roundtrip, and optionally verify real inference via `llama-cli`!
    """
    t0 = time.perf_counter()
    verify_hf_transformers528_mapping()
    if work_root is None:
        work_root = _SCRIPT_DIR / "build" / "selenite_inkling2_selftest"
    if work_root.exists():
        shutil.rmtree(work_root)
    src_dir = work_root / "v6_sharded"
    uni_dir = work_root / "v6_unified_glcu"
    out_sharded = work_root / "gguf_from_sharded"
    out_unified = work_root / "gguf_from_unified"
    src_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20270101)
    torch.manual_seed(20270101)

    # Dimensions chosen so every layer exercises all Inkling2Loop + TCVQ256 + NVFP4 + Inkling2v paths cleanly
    n_layer = 4
    n_embd = 256
    n_ff_exp = 128
    n_expert = 7          # 1 expert per tier: k3, k4, k5, k6, k7, NVFP4, int5!
    n_expert_used = 4
    n_head = 4
    n_head_kv = 2
    head_dim = 64
    d_rel = 32
    rel_extent = 16
    swa_window = 16
    conv_k = 4
    n_vocab_unpadded = 64
    n_vocab_padded = 64
    attn_res_block = 2
    loop_cfg = {"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 32, "is_varloop": False}
    vis_hidden = 256
    vis_inter = 512
    vis_heads = 4
    vis_layers = 2
    vis_patch = 8
    vis_grid = 4

    cfg = {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": n_embd,
            "intermediate_size": n_ff_exp,
            "moe_intermediate_size": n_ff_exp,
            "num_hidden_layers": n_layer,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_head_kv,
            "head_dim": head_dim,
            "swa_num_attention_heads": n_head,
            "swa_num_key_value_heads": n_head_kv,
            "swa_head_dim": head_dim,
            "num_local_experts": n_expert,
            "num_experts_per_tok": n_expert_used,
            "vocab_size": n_vocab_padded,
            "unpadded_vocab_size": n_vocab_unpadded,
            "eos_token_id": 2,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "sliding_window_size": swa_window,
            "layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
            "sconv_kernel_size": conv_k,
            "routed_scaling_factor": 1.0,
            "mlp_gate_softcap": 3.0,
            "mlp_up_softcap": 3.0,
            "n_layers_per_attn_res_block": attn_res_block,
            "final_logit_softcapping": 30.0,
            "d_rel": d_rel,
            "rel_extent": rel_extent,
            "qk_l2_clip_threshold": 16.0,
            "rel_l2_clip_threshold": 16.0,
            "log_scaling_n_floor": 16,
            "log_scaling_alpha": 0.1,
            "loop_layer_index_start": loop_cfg["core_start"],
            "loop_layer_index_end": loop_cfg["core_end"],
            "loop_num_passes": loop_cfg["num_passes"],
            "loop_gate_rank": loop_cfg["gate_rank"],
        },
        "vision_config": {
            "hidden_size": vis_hidden,
            "intermediate_size": vis_inter,
            "num_hidden_layers": vis_layers,
            "num_attention_heads": vis_heads,
            "native_patch_size": vis_patch,
            "adapter_merge_size": 2,
            "posemb_grid_size": vis_grid,
            "layer_norm_eps": 1e-6,
            "num_channels": 3,
            "hidden_act": "gelu",
        },
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (src_dir / "preprocessor_config.json").write_text(
        json.dumps({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}), encoding="utf-8"
    )

    # Minimal valid GPT-2 BPE tokenizer.json (with valid merges so llama.cpp loads vocab cleanly!)
    vocab_dict: dict[str, int] = {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2}
    for i in range(3, n_vocab_unpadded - 1):
        vocab_dict[chr(33 + ((i - 3) % 90)) + ("" if i < 93 else f"_{i}")] = i
    vocab_dict["!!"] = n_vocab_unpadded - 1
    tok_json = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab_dict, "merges": ["! !"]},
        "added_tokens": [
            {"id": 0, "content": "<|pad|>", "special": True},
            {"id": 1, "content": "<|bos|>", "special": True},
            {"id": 2, "content": "<|eos|>", "special": True},
        ],
    }
    (src_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|eos|>"}), encoding="utf-8")

    # Custom GLA-perturbed codebooks (proves runtime LUT override, not just default SplitMix64!)
    cb_tensors: dict[str, torch.Tensor] = {"rel_u8_lut": torch.from_numpy(REL_U8_LUT_NP.copy())}
    cb_map_ref: dict[int, np.ndarray] = {}
    for k_in in (3, 4, 5, 6, 7):
        cb = build_tcvq256_codebook_np(k_in)
        cb = (cb + rng.normal(0.0, 0.03, size=cb.shape).astype(np.float32)).astype(np.float32)
        cb_map_ref[k_in] = cb
        cb_tensors[f"cb_k{k_in}"] = torch.from_numpy(cb)
    save_file(cb_tensors, str(src_dir / "glcu_codebooks.safetensors"))

    # Bit-packed QRNG signs
    sR_w13_bits = torch.from_numpy(rng.integers(0, 256, size=(n_layer, n_embd // 8), dtype=np.uint8))
    sR_w2_bits = torch.from_numpy(rng.integers(0, 256, size=(n_layer, n_expert, n_ff_exp // 8), dtype=np.uint8))
    save_file({"sR_w13_bits": sR_w13_bits, "sR_w2_bits": sR_w2_bits}, str(src_dir / "glcu_qrng_signs.safetensors"))

    # Build non_experts.glcu6.safetensors (all Inkling2Loop text non-experts + full Inkling2v vision!)
    ne_tensors: dict[str, torch.Tensor] = {}
    shapes_meta: dict[str, list[int]] = {}
    q6h_meta: dict[str, dict[str, Any]] = {}
    q5h_meta: dict[str, dict[str, Any]] = {}

    def _add_raw(k: str, t: torch.Tensor) -> None:
        ne_tensors[f"raw::{k}"] = t.contiguous()

    def _add_q6(k: str, t: torch.Tensor) -> None:
        pk, sc, shp = _pack_6bit_g64_torch(t)
        ne_tensors[f"q6::{k}.packed"] = pk
        ne_tensors[f"q6::{k}.scales"] = sc
        shapes_meta[k] = shp

    def _add_q6h(k: str, t: torch.Tensor, seed: int) -> None:
        pk, sc = _pack_q6h_torch(t, seed)
        ne_tensors[f"q6h::{k}.packed"] = pk
        ne_tensors[f"q6h::{k}.scales"] = sc
        q6h_meta[k] = {"seed": seed, "use_left_had": True}

    def _add_q5h(k: str, t: torch.Tensor, seed: int) -> None:
        sR = splitmix64_signs_np(t.shape[1], seed)
        pk, sc = _pack_int5_had_torch(t, sR)
        ne_tensors[f"q5h::{k}.packed"] = pk
        ne_tensors[f"q5h::{k}.scales"] = sc
        q5h_meta[k] = {"seed": seed, "use_left_had": False}

    # Text root tensors
    _add_raw("model.language_model.embed_tokens.weight", torch.randn(n_vocab_padded, n_embd) * 0.05)
    _add_raw("model.language_model.embed_tokens.embed_norm.weight", torch.ones(n_embd))
    _add_raw("lm_head.weight", torch.randn(n_vocab_padded, n_embd) * 0.05)
    _add_raw("model.language_model.norm.weight", torch.ones(n_embd))
    _add_raw("model.language_model.final_input.query", torch.randn(n_embd) * 0.05)

    # Loop cross-pass message queries (HF transformers 5.28 stacked [n_core, 4, n_embd])
    n_core = loop_cfg["core_end"] - loop_cfg["core_start"]
    _add_raw("model.language_model.message_input.query", torch.randn(n_core, 4, n_embd) * 0.05)

    # Per-layer Inkling2Loop non-experts (HF transformers 5.28 key layout)
    for i in range(n_layer):
        is_swa = cfg["text_config"]["layer_types"][i] == "hybrid_sliding"
        ext = swa_window if is_swa else rel_extent
        p = f"model.language_model.layers.{i}"
        q_fn = _add_q5h if is_swa else _add_q6h
        q_fn(f"{p}.self_attn.q_proj.linear.weight", torch.randn(n_head * head_dim, n_embd) * 0.04, 1000 + i * 10 + 0)
        q_fn(f"{p}.self_attn.k_proj.linear.weight", torch.randn(n_head_kv * head_dim, n_embd) * 0.04, 1000 + i * 10 + 1)
        q_fn(f"{p}.self_attn.v_proj.linear.weight", torch.randn(n_head_kv * head_dim, n_embd) * 0.04, 1000 + i * 10 + 2)
        q_fn(f"{p}.self_attn.o_proj.linear.weight", torch.randn(n_embd, n_head * head_dim) * 0.04, 1000 + i * 10 + 3)
        q_fn(f"{p}.self_attn.o_proj.gate_proj.weight", torch.randn(n_head * head_dim, n_embd) * 0.04, 1000 + i * 10 + 4)
        _add_raw(f"{p}.self_attn.q_proj.norm", torch.ones(n_head, head_dim))
        _add_raw(f"{p}.self_attn.sink_proj.weight", torch.randn(n_head, n_embd) * 0.04)
        _add_raw(f"{p}.self_attn.relative_position_bias.linear.weight", torch.randn(n_head * d_rel, n_embd) * 0.04)
        _add_raw(f"{p}.self_attn.relative_position_bias.proj", torch.randn(d_rel, ext) * 0.04)
        _add_raw(f"{p}.self_attn.relative_position_bias.norm", torch.ones(n_head, d_rel))
        _add_raw(f"{p}.post_attention_convolution.conv1d.weight", torch.randn(n_embd, 1, conv_k) * 0.04)
        _add_raw(f"{p}.post_mlp_convolution.conv1d.weight", torch.randn(n_embd, 1, conv_k) * 0.04)

        if is_swa:
            _add_raw(f"{p}.input_layernorm.weight", torch.ones(n_embd))
            _add_raw(f"{p}.self_attn.k_proj.sconv.conv1d.weight", torch.randn(n_head_kv * head_dim, 1, conv_k) * 0.04)
            _add_raw(f"{p}.self_attn.v_proj.sconv.conv1d.weight", torch.randn(n_head_kv * head_dim, 1, conv_k) * 0.04)
        else:
            _add_raw(f"{p}.q_input_layernorm.weight", torch.ones(n_embd))
            _add_raw(f"{p}.k_input_layernorm.weight", torch.ones(n_embd))
            _add_raw(f"{p}.v_input_layernorm.weight", torch.ones(n_embd))
            _add_raw(f"{p}.self_attn.k_proj.sconv.static_weight", torch.randn(conv_k, n_head_kv * head_dim) * 0.04)
            _add_raw(f"{p}.self_attn.v_proj.sconv.static_weight", torch.randn(conv_k, n_head_kv * head_dim) * 0.04)
            _add_raw(f"{p}.self_attn.k_proj.sconv.weight_proj.weight", torch.randn(n_head_kv * conv_k, n_embd) * 0.04)
            _add_raw(f"{p}.self_attn.v_proj.sconv.weight_proj.weight", torch.randn(n_head_kv * conv_k, n_embd) * 0.04)

        if i > 0:
            _add_raw(f"{p}.attention_input.query", torch.randn((n_embd,) if is_swa else (3, n_embd)) * 0.05)
        _add_raw(f"{p}.mlp_input.query", torch.randn(n_embd) * 0.05)
        _add_raw(f"{p}.post_attention_layernorm.weight", torch.ones(n_embd))
        _add_raw(f"{p}.mlp.gate.weight", torch.randn(n_expert, n_embd) * 0.05)
        _add_raw(f"{p}.mlp.gate.e_score_correction_bias", torch.zeros(n_expert))

        if loop_cfg["core_start"] <= i < loop_cfg["core_end"]:
            rk = loop_cfg["gate_rank"]
            for ctrl in ("q", "k", "v", "mlp"):
                _add_raw(f"{p}.{ctrl}_message_gate.down_proj.weight", torch.randn(rk, 2 * n_embd) * 0.04)
                _add_raw(f"{p}.{ctrl}_message_gate.message_gate_proj.weight", torch.randn(n_embd, rk) * 0.04)
                _add_raw(f"{p}.{ctrl}_message_gate.forget_gate_proj.weight", torch.randn(n_embd, rk) * 0.04)

    # Full Inkling2v Vision Tower + Merger (q6 + raw)
    _add_raw("model.vision_tower.embeddings.class_embedding", torch.randn(vis_hidden) * 0.02)
    _add_raw("model.vision_tower.embeddings.cls_position_embedding", torch.randn(vis_hidden) * 0.02)
    _add_raw("model.vision_tower.embeddings.patch_embedding.weight", torch.randn(vis_hidden, vis_patch * vis_patch * 3) * 0.02)
    _add_raw("model.vision_tower.embeddings.patch_embedding.bias", torch.zeros(vis_hidden))
    _add_raw("model.vision_tower.embeddings.position_embedding", torch.randn(vis_grid * vis_grid, vis_hidden) * 0.02)
    _add_raw("model.vision_tower.pre_layernorm.weight", torch.ones(vis_hidden))
    _add_raw("model.vision_tower.pre_layernorm.bias", torch.zeros(vis_hidden))
    for vl in range(vis_layers):
        vp = f"model.vision_tower.layers.{vl}"
        _add_raw(f"{vp}.layernorm_before.weight", torch.ones(vis_hidden))
        _add_raw(f"{vp}.layernorm_before.bias", torch.zeros(vis_hidden))
        _add_raw(f"{vp}.layernorm_after.weight", torch.ones(vis_hidden))
        _add_raw(f"{vp}.layernorm_after.bias", torch.zeros(vis_hidden))
        _add_raw(f"{vp}.lambda_1", torch.ones(vis_hidden) * 0.1)
        _add_raw(f"{vp}.lambda_2", torch.ones(vis_hidden) * 0.1)
        for sub, out_d, in_d in (
            ("self_attn.q_proj", vis_hidden, vis_hidden),
            ("self_attn.k_proj", vis_hidden, vis_hidden),
            ("self_attn.v_proj", vis_hidden, vis_hidden),
            ("self_attn.out_proj", vis_hidden, vis_hidden),
            ("mlp.fc1", vis_inter, vis_hidden),
            ("mlp.fc2", vis_hidden, vis_inter),
        ):
            _add_q6(f"{vp}.{sub}.weight", torch.randn(out_d, in_d) * 0.04)
            _add_raw(f"{vp}.{sub}.bias", torch.zeros(out_d))
    _add_q6("model.vision_tower.merger.linear_1.weight", torch.randn(n_embd, vis_hidden * 4) * 0.04)
    _add_raw("model.vision_tower.merger.linear_1.bias", torch.zeros(n_embd))
    _add_q6("model.vision_tower.merger.linear_2.weight", torch.randn(n_embd, n_embd) * 0.04)
    _add_raw("model.vision_tower.merger.linear_2.bias", torch.zeros(n_embd))

    save_file(ne_tensors, str(src_dir / "non_experts.glcu6.safetensors"))
    ne_meta = {
        "schema": "georefine.glcu6_non_experts.v3_canonical",
        "trellis_prefix_mode": "row_zero",
        "expert_use_sL": False,
        "shapes": shapes_meta,
        "q6h_meta": q6h_meta,
        "q5h_meta": q5h_meta,
        "n_bit_exact_raw_tensors": sum(1 for k in ne_tensors if k.startswith("raw::")),
        "n_q6_tensors": sum(1 for k in ne_tensors if k.startswith("q6::") and k.endswith(".packed")),
        "n_q6h_tensors": sum(1 for k in ne_tensors if k.startswith("q6h::") and k.endswith(".packed")),
        "n_q5h_tensors": sum(1 for k in ne_tensors if k.startswith("q5h::") and k.endswith(".packed")),
        "n_vision_tensors_intact": sum(1 for k in ne_tensors if "vision_tower" in k),
    }
    (src_dir / "non_experts.glcu6.meta.json").write_text(json.dumps(ne_meta, indent=2), encoding="utf-8")

    # Build experts covering ALL 7 tiers (k3, k4, k5, k6, k7, NVFP4 SLN3, int5) per layer!
    tier_schedule = [3, 4, 5, 6, 7, 10, 9]
    nvfp4_items: dict[str, tuple[np.ndarray, np.ndarray, float, float]] = {}
    ref_tcvq_records: list[tuple[int, str, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    ref_nvfp4_records: list[tuple[int, str, int, np.ndarray, np.ndarray, float]] = []

    for lid in range(n_layer):
        shard_t: dict[str, torch.Tensor] = {
            f"l{lid}.w13_kin": torch.tensor(tier_schedule, dtype=torch.uint8),
            f"l{lid}.w2_kin": torch.tensor(tier_schedule, dtype=torch.uint8),
        }
        sR13 = unpack_qrng_signs_np(sR_w13_bits[lid])
        sR2_all = unpack_qrng_signs_np(sR_w2_bits[lid])
        for proj, M_dim, K_dim in (("w13", 2 * n_ff_exp, n_embd), ("w2", n_embd, n_ff_exp)):
            n_grp = K_dim // 128
            for eid, k_val in enumerate(tier_schedule):
                ek = f"l{lid}.{proj}.e{eid}"
                if k_val in (3, 4, 5, 6, 7):
                    syms = rng.integers(0, 1 << k_val, size=(M_dim, n_grp, 64), dtype=np.uint16)
                    pk = pack_symbols_bitstream_np(syms, k_val)
                    rms = rng.uniform(0.02, 0.08, size=(M_dim,)).astype(np.float16)
                    rel = rng.integers(0, 256, size=(M_dim, n_grp), dtype=np.uint8)
                    shard_t[f"{ek}.packed"] = torch.from_numpy(pk)
                    shard_t[f"{ek}.row_rms"] = torch.from_numpy(rms)
                    shard_t[f"{ek}.rel_u8"] = torch.from_numpy(rel)
                    if lid == 0:
                        ref_tcvq_records.append((lid, proj, eid, k_val, pk, rms, rel))
                elif k_val == 10:
                    w_u8 = rng.integers(0, 256, size=(M_dim, K_dim // 2), dtype=np.uint8)
                    # Canonicalize -0 nibbles (8 -> 0) and ensure positive finite E4M3 scales (1..120)
                    lo = np.where((w_u8 & 0x0F) == 8, 0, w_u8 & 0x0F)
                    hi = np.where(((w_u8 >> 4) & 0x0F) == 8, 0, (w_u8 >> 4) & 0x0F)
                    w_u8 = (lo | (hi << 4)).astype(np.uint8)
                    sc_u8 = rng.integers(16, 88, size=(M_dim, K_dim // 16), dtype=np.uint8)
                    amax, denom = 0.75 + 0.05 * lid, 2688.0
                    nvfp4_items[ek] = (w_u8, sc_u8, amax, denom)
                    if lid == 0:
                        ref_nvfp4_records.append((lid, proj, eid, w_u8, sc_u8, amax / denom))
                elif k_val == 9:
                    sr_e = sR13 if proj == "w13" else sR2_all[eid]
                    pk5, sc5 = _pack_int5_had_torch(torch.randn(M_dim, K_dim) * 0.04, sr_e)
                    shard_t[f"{ek}.int5_packed"] = pk5
                    shard_t[f"{ek}.int5_scales"] = sc5
        save_file(shard_t, str(src_dir / f"experts_layer_{lid:02d}.glcu_tcvq256.safetensors"))

    _write_synthetic_sln3(src_dir / "experts_nvfp4_lossless.glcu.zst", nvfp4_items)
    _pack_synthetic_glcu(src_dir, uni_dir)

    # 1. Export from sharded v6 dir AND Unified .glcu archive
    res_s = export_selenite_inkling2(src_dir, out_sharded, vocab_qtype_name="q8_0", attn_q6_name="q6_k", attn_q5_name="q5_k")
    res_u = export_selenite_inkling2(uni_dir, out_unified, vocab_qtype_name="q8_0", attn_q6_name="q6_k", attn_q5_name="q5_k")

    # 2. Verify byte-for-byte identical GGUFs from sharded vs Unified .glcu!
    for fn in ("Selenite-Inkling-2-Mini-Lattice.gguf", "mmproj-Selenite-Inkling-2-Mini-q6.gguf"):
        b_s = (out_sharded / fn).read_bytes()
        b_u = (out_unified / fn).read_bytes()
        assert b_s == b_u, f"Sharded vs Unified .glcu export mismatch on {fn}!"
    print("[self-test] Sharded v6 vs Unified .glcu GGUF exports are 100% BYTE-IDENTICAL!")

    # 3. Verify GGUF schema, tensor types, and 0.0e+00 bit-exact TCVQ256 & NVFP4 roundtrip via GGUFReader!
    reader = GGUFReader(str(out_sharded / "Selenite-Inkling-2-Mini-Lattice.gguf"))
    t_by_name = {t.name: t for t in reader.tensors}
    assert reader.get_field("selenite.tcvq256").contents() is True
    assert reader.get_field("general.architecture").contents() == "inkling2_loop"
    cb_gguf = {k: np.array(t_by_name[f"selenite.tcvq256.cb_k{k}"].data, dtype=np.float32).reshape(-1, 2) for k in (3, 4, 5, 6, 7)}
    rel_lut_gguf = np.array(t_by_name["selenite.tcvq256.rel_u8_lut"].data, dtype=np.float32)

    for lid, proj, eid, k_val, pk_ref, rms_ref, rel_ref in ref_tcvq_records:
        b_idx = BUCKET_IDX_BY_K[k_val]
        wt = t_by_name[f"blk.{lid}.selenite_{proj}_b{b_idx}.weight"]
        assert wt.tensor_type == TCVQ_GGML_TYPE_BY_K[k_val]
        M_dim, n_grp, _ = pk_ref.shape
        blk_bytes = 2 + 8 * k_val
        raw_u8 = np.array(wt.data, dtype=np.uint8).reshape(1, M_dim, n_grp * blk_bytes)[0]
        got_rot = decode_tcvq256_ggml_blocks_np(raw_u8, k_val, cb_gguf[k_val], rel_lut_gguf)

        # Reference row_zero decode directly from original packed symbols (with [0::2, 1::2] for w13)
        pk_chk = np.concatenate([pk_ref[0::2], pk_ref[1::2]], axis=0) if proj == "w13" else pk_ref
        rel_chk = np.concatenate([rel_ref[0::2], rel_ref[1::2]], axis=0) if proj == "w13" else rel_ref
        syms_row = unpack_symbols_bitstream_np(pk_chk, k_val).reshape(M_dim, n_grp * 64).astype(np.int64)
        if k_val == 3:
            s_pad = np.pad(syms_row, ((0, 0), (3, 0)), constant_values=0)
            prev_st = ((s_pad[:, :-3] << 6) | (s_pad[:, 1:-2] << 3) | s_pad[:, 2:-1]) & 0xFF
            lut_idx = ((prev_st << 3) | s_pad[:, 3:]).reshape(M_dim, n_grp, 64)
        else:
            s_pad = np.pad(syms_row, ((0, 0), (2, 0)), constant_values=0)
            prev_st = ((s_pad[:, :-2] << k_val) | s_pad[:, 1:-1]) & 0xFF
            lut_idx = ((prev_st << k_val) | s_pad[:, 2:]).reshape(M_dim, n_grp, 64)
        exp_rot = (cb_map_ref[k_val][lut_idx] * REL_U8_LUT_NP[rel_chk][:, :, None, None]).reshape(M_dim, n_grp * 128)
        diff = float(np.max(np.abs(got_rot - exp_rot)))
        assert diff == 0.0, f"TCVQ256 k={k_val} {proj} roundtrip diff={diff}"
    print("[self-test] TCVQ256 k={3,4,5,6,7} row_zero GGUF roundtrip: max_abs_diff = 0.0e+00 (BIT-EXACT)!")

    for lid, proj, eid, w_u8, sc_u8, osc in ref_nvfp4_records:
        wt = t_by_name[f"blk.{lid}.selenite_{proj}_b5.weight"]
        sc_t = t_by_name[f"blk.{lid}.selenite_{proj}_b5.scale"]
        assert wt.tensor_type == GGMLQuantizationType.NVFP4
        M_dim, K_dim = w_u8.shape[0], w_u8.shape[1] * 2
        raw_u8 = np.array(wt.data, dtype=np.uint8).reshape(1, M_dim, (K_dim // 64) * 36)[0]
        got_nv = decode_ggml_nvfp4_rows_np(raw_u8, float(np.array(sc_t.data, dtype=np.float32)[0]))

        # Reference HF NVFP4 dequant (with [0::2, 1::2] for w13)
        w_chk = np.concatenate([w_u8[0::2], w_u8[1::2]], axis=0) if proj == "w13" else w_u8
        s_chk = np.concatenate([sc_u8[0::2], sc_u8[1::2]], axis=0) if proj == "w13" else sc_u8
        lo = NVFP4_E2M1_LUT_NP[w_chk & 0x0F]
        hi = NVFP4_E2M1_LUT_NP[w_chk >> 4]
        vals = np.stack([lo, hi], axis=-1).reshape(M_dim, K_dim // 16, 16)
        sf_f32 = torch.from_numpy(s_chk).view(torch.float8_e4m3fn).float().numpy()
        exp_nv = (vals * sf_f32[:, :, None] * np.float32(osc)).reshape(M_dim, K_dim)
        diff = float(np.max(np.abs(got_nv - exp_nv)))
        assert diff == 0.0, f"NVFP4 {proj} roundtrip diff={diff}"
    print("[self-test] NVFP4 lossless SLN3 -> GGML block_nvfp4 roundtrip: max_abs_diff = 0.0e+00 (BIT-EXACT)!")

    # Verify mmproj GGUF metadata & required inkling2v tensors
    mm_reader = GGUFReader(str(out_sharded / "mmproj-Selenite-Inkling-2-Mini-q6.gguf"))
    assert mm_reader.get_field("general.architecture").contents() == "clip"
    assert mm_reader.get_field("clip.vision.projector_type").contents() == "inkling2v"
    assert mm_reader.get_field("clip.has_vision_encoder").contents() is True
    mm_names = {t.name for t in mm_reader.tensors}
    for req in (
        "v.class_embd", "v.class_position_embd.weight", "v.position_embd.weight",
        "v.patch_embd.weight", "v.patch_embd.bias", "v.pre_ln.weight", "v.pre_ln.bias",
        "v.blk.0.ls1.weight", "v.blk.0.ls2.weight", "mm.1.weight", "mm.2.weight",
    ):
        assert req in mm_names, f"Missing required inkling2v mmproj tensor: {req}"
    print(f"[self-test] mmproj inkling2v GGUF schema verified ({len(mm_names)} tensors)!")

    # 4. Optional live llama-cli verification (if binary exists)
    if llama_cli_path is None:
        cand = _SCRIPT_DIR / "build" / "bin" / "llama-cli"
        if cand.is_file():
            llama_cli_path = cand
    if llama_cli_path is not None and llama_cli_path.is_file():
        model_gguf = out_sharded / "Selenite-Inkling-2-Mini-Lattice.gguf"
        for label, extra_args in (("CPU", ["-ngl", "0"]), ("GPU/Metal", ["-ngl", "99"])):
            cmd = [
                str(llama_cli_path),
                "-m", str(model_gguf),
                "-p", "!",
                "-n", "4",
                "--temp", "0",
                "--no-display-prompt",
                "--single-turn",
                *extra_args,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                print(f"[self-test] llama-cli ({label}) FAILED (rc={proc.returncode}):\n{proc.stderr[-1000:]}")
                return 1
            print(f"[self-test] llama-cli ({label}) forward & 4-token generation PASSED!")

    print(f"[self-test] ALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export certified Selenite v6 Inkling-2-Mini (sharded or Unified .glcu) directly to GGUF + mmproj."
    )
    p.add_argument("--model-dir", type=Path, default=None, help="Path to Selenite v6 directory (sharded or Unified .glcu).")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for GGUF files.")
    p.add_argument("--model-filename", type=str, default="Selenite-Inkling-2-Mini-Lattice.gguf")
    p.add_argument("--mmproj-filename", type=str, default="mmproj-Selenite-Inkling-2-Mini-q6.gguf")
    p.add_argument("--model-name", type=str, default="Selenite-Inkling-2-Mini-Lattice")
    p.add_argument("--vocab-qtype", type=str, default="q4_k", choices=sorted(_QTYPE_BY_NAME))
    p.add_argument("--attn-q6-qtype", type=str, default="q6_k", choices=sorted(_QTYPE_BY_NAME))
    p.add_argument("--attn-q5-qtype", type=str, default="q5_k", choices=sorted(_QTYPE_BY_NAME))
    p.add_argument("--int5-qtype", type=str, default="q6_k", choices=sorted(_QTYPE_BY_NAME))
    p.add_argument("--mmproj-qtype", type=str, default="q6_k", choices=sorted(_QTYPE_BY_NAME))
    p.add_argument("--no-mmproj", action="store_true", help="Skip exporting the vision mmproj GGUF.")
    p.add_argument("--mmproj-only", action="store_true", help="Export only the vision mmproj GGUF.")
    p.add_argument("--dry-run", action="store_true", help="Validate mappings and byte sizes without writing GGUF files.")
    p.add_argument("--self-test", action="store_true", help="Run full synthetic end-to-end self-test.")
    p.add_argument("--self-test-dir", type=Path, default=None, help="Optional directory for --self-test outputs.")
    p.add_argument("--llama-cli", type=Path, default=None, help="Optional llama-cli binary for --self-test live check.")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.self_test:
        return run_self_test(work_root=args.self_test_dir, llama_cli_path=args.llama_cli)
    if args.model_dir is None or args.out_dir is None:
        raise SystemExit("Error: --model-dir and --out-dir are required (or pass --self-test)")
    export_selenite_inkling2(
        args.model_dir,
        args.out_dir,
        model_filename=args.model_filename,
        mmproj_filename=args.mmproj_filename,
        model_name=args.model_name,
        vocab_qtype_name=args.vocab_qtype,
        attn_q6_name=args.attn_q6_qtype,
        attn_q5_name=args.attn_q5_qtype,
        int5_qtype_name=args.int5_qtype,
        mmproj_qtype_name=args.mmproj_qtype,
        export_mmproj=not args.no_mmproj,
        mmproj_only=args.mmproj_only,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
