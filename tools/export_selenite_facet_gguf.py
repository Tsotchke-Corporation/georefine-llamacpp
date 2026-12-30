#!/usr/bin/env python3
"""Direct GGUF exporter for GeoRefine Selenite-Facet (.glcu / BW16) checkpoints.

Supports ALL 4 public Selenite-Facet models natively using `GGML_TYPE_GEOREFINE_BW16` (147):
  1. `Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet` (`qwen35`, `bw16_gsr64`)
  2. `Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet` (`qwen35`, `bw16_gsr64`)
  3. `Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet` (`qwen4exp`, `bw16_pack6_moe` + `bw16_pack6_linear`)
  4. `Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Facet` (`qwen4exp`, `bw16_pack6_moe` + `bw16_pack6_linear`)

Block format (`block_georefine_bw16`, GGML type 147, 54 B / 64 weights = 6.75 bpw):
  - `d`      : IEEE-754 float16 (2 B) — GSR-64 group scale
  - `cid[4]` : uint8[4] (4 B)         — RM(1,4) codeword index (0..31) per 16D Lambda_16 sub-block
  - `qs[48]` : uint8[48] (48 B)       — 4 x 12 B (3 x uint32 LE) packing 16 x 6-bit biased codes
                                        `q = z + 32` in `[0..63]` (`z in [-32..+31]`)
  - Reconstruction:
      `w[16*s + j] = d * (2 * (q[16*s + j] - 32) + ((RM14[cid[s] & 31] >> j) & 1))`
  - For `bw16_pack6` tensors without RM(1,4) parity (`w = scale * z`), setting `cid = 0`
    (`RM14[0] = 0x0000`) and `d = 0.5 * scale` yields `d * (2*z + 0) == scale * z` bit-exactly.
  - For rare GSR-64 groups containing outliers (`|z| > 31`), the exporter rescales that single
    64-weight group's `d` so all 64 weights fit in `[-32..+31]` without clipping.

Also supports optional `--export-mmproj` / `--mmproj-only` lossless BF16 vision encoder export
and `--self-test` for fast synthetic Python -> GGUF -> C++ `dequantize_row_georefine_bw16` parity.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch

# Prefer local georefine-llamacpp gguf-py with GGMLQuantizationType.GEOREFINE_BW16 = 147
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_GGUF_PY_DIR = _REPO_ROOT / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

GLC_UNI_INDEX_FILENAME = "glc_uni_index.json"
QK_GEOREFINE_BW16 = 64
BW16_BLOCK_BYTES = 54
BW16_COVOL = float(2.0 ** 0.75)

# 32-entry RM(1,4) first-order Reed-Muller codeword masks (exact parity with ggml-quants.c)
RM14_MASKS_U16 = np.array(
    [
        0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
        0xFF00, 0x55AA, 0x33CC, 0x9966, 0x0FF0, 0xA55A, 0xC33C, 0x6996,
        0xFFFF, 0x5555, 0x3333, 0x9999, 0x0F0F, 0xA5A5, 0xC3C3, 0x6969,
        0x00FF, 0xAA55, 0xCC33, 0x6699, 0xF00F, 0x5AA5, 0x3CC3, 0x9669,
    ],
    dtype=np.uint16,
)

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_MTP_LAYER_RE = re.compile(r"^mtp\.layers\.(\d+)\.(.+)$")
_VISUAL_BLOCK_RE = re.compile(r"^model\.visual\.blocks\.(\d+)\.(.+)$")


# ---------------------------------------------------------------------------
# GLC-UNI1 decoder discovery
# ---------------------------------------------------------------------------

def _import_glcu_decoders(
    georefine_repo: Path | None = None,
) -> tuple[Callable[..., Any], Callable[..., torch.Tensor]]:
    candidates: list[Path] = []
    if georefine_repo is not None:
        candidates.append(georefine_repo)
    candidates.extend([
        Path("/Users/tyr/Desktop/attention/.worktrees/focal27-sensitivity-20261220"),
        Path("/Users/tyr/Desktop/attention/.worktrees/focal35-recovery-01a27cdd"),
        Path("/Users/tyr/Desktop/attention"),
    ])
    for cand in candidates:
        if (cand / "experiments" / "georefine" / "_glc_universal.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            break
    try:
        from experiments.georefine._glc_universal import decode_torch_universal, decode_universal
        return decode_universal, decode_torch_universal
    except ImportError as exc:
        raise ImportError(
            "Unable to import `experiments.georefine._glc_universal`. "
            "Pass `--georefine-repo /path/to/attention` containing `experiments/georefine/_glc_universal.py`."
        ) from exc


# ---------------------------------------------------------------------------
# Native GGML_TYPE_GEOREFINE_BW16 (147) Packer & Reference Unpacker
# ---------------------------------------------------------------------------

def pack_bw16_blocks(
    z_codes: np.ndarray,
    scales: np.ndarray,
    *,
    cid: np.ndarray | None = None,
    delta: float = 1.0,
    row_perm: np.ndarray | None = None,
) -> tuple[np.ndarray, GGMLQuantizationType, tuple[int, ...], dict[str, int]]:
    """Pack BW16 `(z_codes, cid, scales)` directly into `block_georefine_bw16` bytes (54 B / 64 weights).

    Supports both 2D `(M, K)` and 3D MoE `(E, M, K)` tensors with `K % 64 == 0`.
    - When `cid is not None`: `w = (2 * z + parity(cid)) * scales * delta` (Barnes-Wall Lambda_16).
    - When `cid is None`:     `w = z * scales * delta` (BW16-Pack6; encoded bit-exactly with
                              `cid = 0` and `d = 0.5 * scales * delta`).
    - Any 64-weight group with `max(|z|) <= 31` is packed bit-exactly with zero re-quantization.
    - Rare outlier groups (`max(|z|) > 31`) are rescaled per-group so all 64 weights fit inside
      `[-31, 31]` without clipping.
    """
    z_arr = np.ascontiguousarray(z_codes, dtype=np.int16)
    if z_arr.ndim not in (2, 3):
        raise ValueError(f"pack_bw16_blocks expects 2D or 3D z_codes, got shape {z_arr.shape}")
    orig_shape = tuple(int(d) for d in z_arr.shape)
    K = orig_shape[-1]
    if K % QK_GEOREFINE_BW16 != 0:
        raise ValueError(f"GEOREFINE_BW16 requires K % 64 == 0, got shape {orig_shape}")
    nb = K // QK_GEOREFINE_BW16
    leading_shape = orig_shape[:-1]
    n_rows = int(math.prod(leading_shape))

    z2d = z_arr.reshape(n_rows, K)
    sc = np.asarray(scales, dtype=np.float32)
    if sc.ndim == 0:
        sc2d = np.full((n_rows, nb), float(sc), dtype=np.float32)
    elif sc.shape == leading_shape:
        sc2d = np.broadcast_to(sc.reshape(n_rows, 1), (n_rows, nb)).copy()
    elif sc.shape == (*leading_shape, nb):
        sc2d = np.ascontiguousarray(sc.reshape(n_rows, nb), dtype=np.float32).copy()
    else:
        raise ValueError(f"Incompatible scales shape {sc.shape} for z_codes shape {orig_shape}")

    if cid is not None:
        cid2d = np.ascontiguousarray(cid, dtype=np.uint8).reshape(n_rows, nb, 4).copy()
        sc2d = sc2d * np.float32(delta)
    else:
        cid2d = np.zeros((n_rows, nb, 4), dtype=np.uint8)
        sc2d = sc2d * np.float32(0.5 * delta)

    if row_perm is not None:
        if z_arr.ndim != 2:
            raise ValueError("row_perm is only supported for 2D tensors")
        z2d = np.ascontiguousarray(z2d[row_perm])
        sc2d = np.ascontiguousarray(sc2d[row_perm])
        cid2d = np.ascontiguousarray(cid2d[row_perm])

    z_blk = z2d.reshape(n_rows, nb, 64)
    cid_blk = cid2d & np.uint8(31)

    # Identify rare outlier groups (|z| > 31 or z < -32) and rescale per-group to avoid clipping
    max_abs = np.max(np.abs(z_blk), axis=-1)  # (n_rows, nb)
    outlier_mask = max_abs > 31
    n_outlier_groups = int(np.sum(outlier_mask))
    if n_outlier_groups > 0:
        o_rows, o_blks = np.nonzero(outlier_mask)
        for r_idx, b_idx in zip(o_rows.tolist(), o_blks.tolist()):
            zb = z_blk[r_idx, b_idx].astype(np.float32)
            cb = cid_blk[r_idx, b_idx]
            # Reconstruct exact unscaled integer lattice values v = 2*z + parity
            par = np.empty(64, dtype=np.float32)
            for s in range(4):
                m = int(RM14_MASKS_U16[cb[s]])
                for j in range(16):
                    par[s * 16 + j] = float((m >> j) & 1)
            v = 2.0 * zb + par
            vmax = float(np.max(np.abs(v)))
            # Scale up d so v / ratio fits in [-62, 62] (z in [-31, 31], cid = 0)
            ratio = vmax / 62.0
            sc2d[r_idx, b_idx] = sc2d[r_idx, b_idx] * ratio
            z_blk[r_idx, b_idx] = np.clip(np.rint(v / (2.0 * ratio)), -31, 31).astype(np.int16)
            cid_blk[r_idx, b_idx] = 0

    # Pack 6-bit biased codes q = z + 32 in [0..63] into 3 x uint32 LE per 16D sub-block
    q = (z_blk.reshape(n_rows, nb, 4, 16).astype(np.int32) + 32).astype(np.uint32)
    p0 = (
        q[..., 0]
        | (q[..., 1] << 6)
        | (q[..., 2] << 12)
        | (q[..., 3] << 18)
        | (q[..., 4] << 24)
        | ((q[..., 5] & 3) << 30)
    )
    p1 = (
        (q[..., 5] >> 2)
        | (q[..., 6] << 4)
        | (q[..., 7] << 10)
        | (q[..., 8] << 16)
        | (q[..., 9] << 22)
        | ((q[..., 10] & 15) << 28)
    )
    p2 = (
        (q[..., 10] >> 4)
        | (q[..., 11] << 2)
        | (q[..., 12] << 8)
        | (q[..., 13] << 14)
        | (q[..., 14] << 20)
        | (q[..., 15] << 26)
    )
    # Interleave (p0, p1, p2) per sub-block -> (n_rows, nb, 4, 3) uint32 -> 48 bytes
    qs_u32 = np.ascontiguousarray(np.stack([p0, p1, p2], axis=-1), dtype="<u4")
    qs_bytes = qs_u32.view(np.uint8).reshape(n_rows, nb, 48)
    d_bytes = np.ascontiguousarray(sc2d, dtype="<f2").view(np.uint8).reshape(n_rows, nb, 2)

    blocks = np.empty((n_rows, nb, BW16_BLOCK_BYTES), dtype=np.uint8)
    blocks[:, :, 0:2] = d_bytes
    blocks[:, :, 2:6] = cid_blk
    blocks[:, :, 6:54] = qs_bytes

    out_shape = (*leading_shape, nb * BW16_BLOCK_BYTES)
    stats = {"total_groups": n_rows * nb, "outlier_groups_rescaled": n_outlier_groups}
    return blocks.reshape(out_shape), GGMLQuantizationType.GEOREFINE_BW16, orig_shape, stats


def unpack_bw16_blocks_f32(packed_bytes: np.ndarray, logical_shape: tuple[int, ...]) -> np.ndarray:
    """Exact Python reference dequantizer matching C++ `dequantize_row_georefine_bw16`."""
    K = int(logical_shape[-1])
    nb = K // QK_GEOREFINE_BW16
    n_rows = int(math.prod(logical_shape[:-1]))
    raw = np.ascontiguousarray(packed_bytes, dtype=np.uint8).reshape(n_rows, nb, BW16_BLOCK_BYTES)

    d = raw[:, :, 0:2].copy().view("<f2").reshape(n_rows, nb).astype(np.float32)
    cid = raw[:, :, 2:6] & np.uint8(31)
    qs_u32 = raw[:, :, 6:54].copy().view("<u4").reshape(n_rows, nb, 4, 3)
    w0, w1, w2 = qs_u32[..., 0], qs_u32[..., 1], qs_u32[..., 2]

    q = np.empty((n_rows, nb, 4, 16), dtype=np.int32)
    q[..., 0] = (w0 & 0x3F).astype(np.int32) - 32
    q[..., 1] = ((w0 >> 6) & 0x3F).astype(np.int32) - 32
    q[..., 2] = ((w0 >> 12) & 0x3F).astype(np.int32) - 32
    q[..., 3] = ((w0 >> 18) & 0x3F).astype(np.int32) - 32
    q[..., 4] = ((w0 >> 24) & 0x3F).astype(np.int32) - 32
    q[..., 5] = (((w0 >> 30) & 0x03) | ((w1 & 0x0F) << 2)).astype(np.int32) - 32
    q[..., 6] = ((w1 >> 4) & 0x3F).astype(np.int32) - 32
    q[..., 7] = ((w1 >> 10) & 0x3F).astype(np.int32) - 32
    q[..., 8] = ((w1 >> 16) & 0x3F).astype(np.int32) - 32
    q[..., 9] = ((w1 >> 22) & 0x3F).astype(np.int32) - 32
    q[..., 10] = (((w1 >> 28) & 0x0F) | ((w2 & 0x03) << 4)).astype(np.int32) - 32
    q[..., 11] = ((w2 >> 2) & 0x3F).astype(np.int32) - 32
    q[..., 12] = ((w2 >> 8) & 0x3F).astype(np.int32) - 32
    q[..., 13] = ((w2 >> 14) & 0x3F).astype(np.int32) - 32
    q[..., 14] = ((w2 >> 20) & 0x3F).astype(np.int32) - 32
    q[..., 15] = ((w2 >> 26) & 0x3F).astype(np.int32) - 32

    masks = RM14_MASKS_U16[cid]  # (n_rows, nb, 4) uint16
    bits = ((masks[..., None] >> np.arange(16, dtype=np.uint16)) & np.uint16(1)).astype(np.int32)
    vals = (2 * q + bits).astype(np.float32) * d[:, :, None, None]
    return vals.reshape(logical_shape)


# ---------------------------------------------------------------------------
# Helpers for GDN V-head reorder, quantization, and GLCU streaming
# ---------------------------------------------------------------------------

def gdn_v_row_permutation(num_k_heads: int, num_v_heads: int, head_dim: int) -> np.ndarray:
    num_v_per_k = num_v_heads // num_k_heads
    n = num_v_heads * head_dim
    return np.arange(n, dtype=np.int64).reshape(num_k_heads, num_v_per_k, head_dim).transpose(1, 0, 2).reshape(n)


def quantize_2d_chunked(w_f32: np.ndarray, qtype: GGMLQuantizationType, chunk_rows: int = 4096) -> np.ndarray:
    if qtype == GGMLQuantizationType.F32:
        return np.ascontiguousarray(w_f32, dtype=np.float32)
    if qtype == GGMLQuantizationType.F16:
        return np.ascontiguousarray(w_f32, dtype=np.float16)
    if qtype == GGMLQuantizationType.BF16:
        return np.ascontiguousarray(torch.from_numpy(w_f32).to(torch.bfloat16).view(torch.uint16).numpy())
    R, N = w_f32.shape
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    row_bytes = (N // bs) * ts
    out = np.empty((R, row_bytes), dtype=np.uint8)
    for r0 in range(0, R, chunk_rows):
        r1 = min(r0 + chunk_rows, R)
        out[r0:r1] = gguf.quants.quantize(np.ascontiguousarray(w_f32[r0:r1], dtype=np.float32), qtype)
    return out


def unpack_bw16_pack6_z_from_planes(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    esc_row_ptr: np.ndarray | None,
    esc_col: np.ndarray | None,
    esc_z: np.ndarray | None,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Reconstruct exact signed int8 z_codes from BW16-Pack6 bitplanes + CSR escapes."""
    K = int(shape[-1])
    n_sb = K // 16
    n_rows = int(math.prod(shape[:-1]))
    w0 = np.ascontiguousarray(p0, dtype="<u4").reshape(n_rows, n_sb)
    w1 = np.ascontiguousarray(p1, dtype="<u4").reshape(n_rows, n_sb)
    w2 = np.ascontiguousarray(p2, dtype="<u4").reshape(n_rows, n_sb)

    z = np.empty((n_rows, n_sb, 16), dtype=np.int8)
    z[..., 0] = ((w0 & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 1] = (((w0 >> 6) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 2] = (((w0 >> 12) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 3] = (((w0 >> 18) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 4] = (((w0 >> 24) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 5] = ((((w0 >> 30) & 0x03) | ((w1 & 0x0F) << 2)).astype(np.int32) - 32).astype(np.int8)
    z[..., 6] = (((w1 >> 4) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 7] = (((w1 >> 10) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 8] = (((w1 >> 16) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 9] = (((w1 >> 22) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 10] = ((((w1 >> 28) & 0x0F) | ((w2 & 0x03) << 4)).astype(np.int32) - 32).astype(np.int8)
    z[..., 11] = (((w2 >> 2) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 12] = (((w2 >> 8) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 13] = (((w2 >> 14) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 14] = (((w2 >> 20) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z[..., 15] = (((w2 >> 26) & 0x3F).astype(np.int32) - 32).astype(np.int8)
    z2d = z.reshape(n_rows, K)

    if esc_row_ptr is not None and esc_col is not None and esc_z is not None and esc_z.size > 0:
        rptr = np.asarray(esc_row_ptr, dtype=np.int64).reshape(-1)
        ecol = np.asarray(esc_col, dtype=np.int64).reshape(-1)
        ez = np.asarray(esc_z, dtype=np.int8).reshape(-1)
        if rptr.size == n_rows + 1:
            for r in range(n_rows):
                a, b = int(rptr[r]), int(rptr[r + 1])
                if b > a:
                    z2d[r, ecol[a:b]] = ez[a:b]
    return z2d.reshape(shape)


class LazyGLCUReader:
    """Streams individual tensors from a single-blob or sharded `.glcu` Facet checkpoint."""

    def __init__(self, model_dir: Path, georefine_repo: Path | None = None) -> None:
        self.model_dir = model_dir
        idx_path = model_dir / GLC_UNI_INDEX_FILENAME
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing {GLC_UNI_INDEX_FILENAME} in {model_dir}")
        self.index: dict[str, Any] = json.loads(idx_path.read_text(encoding="utf-8"))
        self.tensors: dict[str, dict[str, Any]] = self.index["tensors"]
        self.default_blob: str = self.index.get("blob_file", "")
        self._fhs: dict[str, Any] = {}
        self._decode_universal, self._decode_torch = _import_glcu_decoders(georefine_repo)

    def _get_fh(self, entry: Mapping[str, Any]):
        fname = str(entry.get("shard_file") or self.default_blob)
        fh = self._fhs.get(fname)
        if fh is None:
            fh = (self.model_dir / fname).open("rb")
            self._fhs[fname] = fh
        return fh

    def read_wire(self, name: str) -> bytes:
        ent = self.tensors[name]
        fh = self._get_fh(ent)
        fh.seek(int(ent["offset"]))
        return fh.read(int(ent["nbytes"]))

    def load_torch_tensor(self, name: str) -> torch.Tensor:
        ent = self.tensors[name]
        wire = self.read_wire(name)
        return self._decode_torch(wire)

    def load_bw16_gsr64(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Decode `kind == 'bw16_gsr64'` -> `(z_codes[M,K], cid[M,K/16], scales_f16[M,K/64], meta)`."""
        ent = self.tensors[name]
        wire = self.read_wire(name)
        dec = self._decode_universal(wire)
        M, K = int(ent["shape"][0]), int(ent["shape"][1])
        z_codes = np.ascontiguousarray(dec["z_codes"].view(np.int8).reshape(M, K))
        cid = np.ascontiguousarray(dec["cid"].reshape(M, K // 16), dtype=np.uint8)
        scales_f16 = np.ascontiguousarray(dec["scales"].view(np.float16).reshape(M, K // 64))
        return z_codes, cid, scales_f16, ent

    def load_bw16_pack6(self, name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Decode `kind in ('bw16_pack6_moe', 'bw16_pack6_linear')` -> `(z_codes, scales_f16, meta)`."""
        ent = self.tensors[name]
        wire = self.read_wire(name)
        dec = self._decode_universal(wire)
        shape = tuple(int(d) for d in ent["shape"])
        if "z_codes" in dec:
            z_codes = np.ascontiguousarray(dec["z_codes"].view(np.int8).reshape(shape))
        else:
            z_codes = unpack_bw16_pack6_z_from_planes(
                dec["p0"], dec["p1"], dec["p2"],
                dec.get("esc_row_ptr"), dec.get("esc_col"), dec.get("esc_z"),
                shape,
            )
        sc_raw = dec.get("group_scale") if "group_scale" in dec else dec.get("scales", dec.get("row_scale"))
        scales_f16 = np.ascontiguousarray(sc_raw.view(np.float16))
        return z_codes, scales_f16, ent

    def close(self) -> None:
        for fh in self._fhs.values():
            fh.close()
        self._fhs.clear()


# ---------------------------------------------------------------------------
# Tensor Name Mapping (Qwen3.8-27B `qwen35` & Qwen4-35B-A3B `qwen4exp`)
# ---------------------------------------------------------------------------

def map_qwen35_tensor_name(name: str, n_layer: int) -> tuple[str | None, str]:
    """Map HF Qwen3.5/3.8 tensor name to `(gguf_name, transform_tag)`."""
    if name == "model.language_model.embed_tokens.weight":
        return "token_embd.weight", "vocab"
    if name == "lm_head.weight":
        return "output.weight", "vocab"
    if name == "model.language_model.norm.weight":
        return "output_norm.weight", "rmsnorm_plus1"

    m = _LAYER_RE.match(name)
    if m:
        il, sub = int(m.group(1)), m.group(2)
    else:
        mm = _MTP_LAYER_RE.match(name)
        if not mm:
            if name == "mtp.pre_fc_norm_embedding.weight":
                return f"blk.{n_layer}.nextn.enorm.weight", "rmsnorm_plus1"
            if name == "mtp.pre_fc_norm_hidden.weight":
                return f"blk.{n_layer}.nextn.hnorm.weight", "rmsnorm_plus1"
            if name == "mtp.norm.weight":
                return f"blk.{n_layer}.nextn.shared_head_norm.weight", "rmsnorm_plus1"
            if name == "mtp.fc.weight":
                return f"blk.{n_layer}.nextn.eh_proj.weight", "linear"
            return None, "skip"
        il, sub = n_layer + int(mm.group(1)), mm.group(2)

    table = {
        "input_layernorm.weight": ("attn_norm.weight", "rmsnorm_plus1"),
        "post_attention_layernorm.weight": ("post_attention_norm.weight", "rmsnorm_plus1"),
        "self_attn.q_proj.weight": ("attn_q.weight", "linear"),
        "self_attn.k_proj.weight": ("attn_k.weight", "linear"),
        "self_attn.v_proj.weight": ("attn_v.weight", "linear"),
        "self_attn.o_proj.weight": ("attn_output.weight", "linear"),
        "self_attn.q_norm.weight": ("attn_q_norm.weight", "rmsnorm_plus1"),
        "self_attn.k_norm.weight": ("attn_k_norm.weight", "rmsnorm_plus1"),
        "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "gdn_qkv"),
        "linear_attn.in_proj_z.weight": ("attn_gate.weight", "gdn_z"),
        "linear_attn.in_proj_a.weight": ("ssm_alpha.weight", "ssm_proj_v"),
        "linear_attn.in_proj_b.weight": ("ssm_beta.weight", "ssm_proj_v"),
        "linear_attn.out_proj.weight": ("ssm_out.weight", "linear"),
        "linear_attn.conv1d.weight": ("ssm_conv1d.weight", "ssm_conv1d"),
        "linear_attn.A_log": ("ssm_a", "ssm_a_neg_exp"),
        "linear_attn.dt_bias": ("ssm_dt.bias", "ssm_dt_bias"),
        "linear_attn.norm.weight": ("ssm_norm.weight", "ssm_norm_raw"),
        "mlp.gate_proj.weight": ("ffn_gate.weight", "linear"),
        "mlp.up_proj.weight": ("ffn_up.weight", "linear"),
        "mlp.down_proj.weight": ("ffn_down.weight", "linear"),
    }
    if sub not in table:
        return None, "skip"
    suffix, tag = table[sub]
    return f"blk.{il}.{suffix}", tag


def map_qwen4_tensor_name(name: str, n_layer: int) -> tuple[str | None, str]:
    """Map HF Qwen4-35B-A3B (`qwen4exp`) tensor name to `(gguf_name, transform_tag)`."""
    if name == "model.language_model.embed_tokens.weight":
        return "token_embd.weight", "vocab"
    if name == "lm_head.weight":
        return "output.weight", "vocab"
    if name == "model.language_model.norm.weight":
        return "output_norm.weight", "rmsnorm_plus1"

    m = _LAYER_RE.match(name)
    if not m:
        return None, "skip"
    il, sub = int(m.group(1)), m.group(2)

    moe_table = {
        "mlp.gate.weight": ("ffn_gate_inp.weight", "protected_f32"),
        "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "protected_f32"),
        "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "protected_bf16"),
        "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "protected_bf16"),
        "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "protected_bf16"),
        "mlp.experts.gate_up_proj": ("ffn_gate_up_exps.weight", "moe_gate_up"),
        "mlp.experts.down_proj": ("ffn_down_exps.weight", "moe_down"),
    }
    if sub in moe_table:
        suffix, tag = moe_table[sub]
        return f"blk.{il}.{suffix}", tag

    gname, tag = map_qwen35_tensor_name(name, n_layer)
    return gname, tag


def map_visual_to_mmproj(src_name: str) -> list[tuple[str, str, GGMLQuantizationType]]:
    """Map Qwen3.5/Qwen4 vision encoder tensor names to lossless BF16 mmproj GGUF names."""
    if src_name == "model.visual.patch_embed.proj.weight":
        return [
            ("v.patch_embd.weight", "patch_conv_t0", GGMLQuantizationType.BF16),
            ("v.patch_embd.weight.1", "patch_conv_t1", GGMLQuantizationType.BF16),
        ]
    static = {
        "model.visual.patch_embed.proj.bias": ("v.patch_embd.bias", "raw", GGMLQuantizationType.F32),
        "model.visual.pos_embed.weight": ("v.position_embd.weight", "raw", GGMLQuantizationType.BF16),
        "model.visual.merger.norm.weight": ("v.post_ln.weight", "raw", GGMLQuantizationType.F32),
        "model.visual.merger.norm.bias": ("v.post_ln.bias", "raw", GGMLQuantizationType.F32),
        "model.visual.merger.linear_fc1.weight": ("mm.0.weight", "raw", GGMLQuantizationType.BF16),
        "model.visual.merger.linear_fc1.bias": ("mm.0.bias", "raw", GGMLQuantizationType.F32),
        "model.visual.merger.linear_fc2.weight": ("mm.2.weight", "raw", GGMLQuantizationType.BF16),
        "model.visual.merger.linear_fc2.bias": ("mm.2.bias", "raw", GGMLQuantizationType.F32),
    }
    if src_name in static:
        return [static[src_name]]
    mb = _VISUAL_BLOCK_RE.match(src_name)
    if not mb:
        return []
    bidx, sub = int(mb.group(1)), mb.group(2)
    bmap = {
        "norm1.weight": ("ln1.weight", GGMLQuantizationType.F32),
        "norm1.bias": ("ln1.bias", GGMLQuantizationType.F32),
        "norm2.weight": ("ln2.weight", GGMLQuantizationType.F32),
        "norm2.bias": ("ln2.bias", GGMLQuantizationType.F32),
        "attn.qkv.weight": ("attn_qkv.weight", GGMLQuantizationType.BF16),
        "attn.qkv.bias": ("attn_qkv.bias", GGMLQuantizationType.F32),
        "attn.proj.weight": ("attn_out.weight", GGMLQuantizationType.BF16),
        "attn.proj.bias": ("attn_out.bias", GGMLQuantizationType.F32),
        "mlp.linear_fc1.weight": ("ffn_up.weight", GGMLQuantizationType.BF16),
        "mlp.linear_fc1.bias": ("ffn_up.bias", GGMLQuantizationType.F32),
        "mlp.linear_fc2.weight": ("ffn_down.weight", GGMLQuantizationType.BF16),
        "mlp.linear_fc2.bias": ("ffn_down.bias", GGMLQuantizationType.F32),
    }
    if sub not in bmap:
        return []
    suf, qt = bmap[sub]
    return [(f"v.blk.{bidx}.{suf}", "raw", qt)]


# ---------------------------------------------------------------------------
# Metadata Writers
# ---------------------------------------------------------------------------

def write_tokenizer_metadata(writer: GGUFWriter, model_dir: Path, is_qwen4: bool) -> None:
    tok_dir = model_dir / "tokenizer-compat" if (model_dir / "tokenizer-compat" / "tokenizer.json").is_file() else model_dir
    tok_json = tok_dir / "tokenizer.json"
    if not tok_json.is_file():
        return
    data = json.loads(tok_json.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data["model"]["vocab"]
    added = {a["id"]: a for a in data.get("added_tokens", [])}
    max_id = max(max(vocab.values()), max(added.keys(), default=0))
    tokens = [""] * (max_id + 1)
    toktypes = [gguf.TokenType.NORMAL] * (max_id + 1)
    for tok, tid in vocab.items():
        tokens[tid] = tok
    for tid, info in added.items():
        tokens[tid] = info["content"]
        toktypes[tid] = gguf.TokenType.CONTROL if info.get("special") else gguf.TokenType.USER_DEFINED

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen4" if is_qwen4 else "qwen35")
    writer.add_token_list(tokens)
    writer.add_token_types(toktypes)
    special_vocab = gguf.SpecialVocab(tok_dir, load_merges=True)
    special_vocab.add_to_gguf(writer)


def write_facet_metadata(
    writer: GGUFWriter,
    text_cfg: Mapping[str, Any],
    *,
    model_name: str,
    is_qwen4: bool,
    include_mtp: bool,
    fwht64_weight_names: list[str],
) -> None:
    n_layer = int(text_cfg["num_hidden_layers"])
    n_mtp = int(text_cfg.get("mtp_num_hidden_layers", 0)) if include_mtp else 0
    block_count = n_layer + n_mtp

    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_name(model_name)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q6_K)

    writer.add_block_count(block_count)
    writer.add_context_length(int(text_cfg.get("max_position_embeddings", 262144)))
    writer.add_embedding_length(int(text_cfg["hidden_size"]))
    if is_qwen4:
        writer.add_expert_count(int(text_cfg["num_experts"]))
        writer.add_expert_used_count(int(text_cfg["num_experts_per_tok"]))
        writer.add_expert_feed_forward_length(int(text_cfg["moe_intermediate_size"]))
        writer.add_expert_shared_feed_forward_length(int(text_cfg["shared_expert_intermediate_size"]))
        if "hc_count" in text_cfg:
            writer.add_hyper_connection_count(int(text_cfg["hc_count"]))
        if "hc_lowrank" in text_cfg:
            writer.add_hyper_connection_low_rank(int(text_cfg["hc_lowrank"]))
        if "indexer_n_heads" in text_cfg:
            writer.add_indexer_head_count(int(text_cfg["indexer_n_heads"]))
            writer.add_indexer_key_length(int(text_cfg["indexer_head_dim"]))
            writer.add_indexer_top_k(int(text_cfg["indexer_budget"]))
    else:
        writer.add_feed_forward_length(int(text_cfg["intermediate_size"]))

    writer.add_head_count(int(text_cfg["num_attention_heads"]))
    writer.add_head_count_kv(int(text_cfg["num_key_value_heads"]))
    head_dim = int(text_cfg["head_dim"])
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(float(text_cfg["rms_norm_eps"]))

    rope_params = text_cfg.get("rope_parameters") or {}
    partial_rotary = float(rope_params.get("partial_rotary_factor", text_cfg.get("partial_rotary_factor", 0.25)))
    writer.add_rope_dimension_count(int(round(head_dim * partial_rotary)))
    writer.add_rope_freq_base(float(rope_params.get("rope_theta", 10000000.0)))

    writer.add_ssm_conv_kernel(int(text_cfg["linear_conv_kernel_dim"]))
    writer.add_ssm_state_size(int(text_cfg["linear_key_head_dim"]))
    writer.add_ssm_group_count(int(text_cfg["linear_num_key_heads"]))
    writer.add_ssm_time_step_rank(int(text_cfg["linear_num_value_heads"]))
    writer.add_ssm_inner_size(int(text_cfg["linear_value_head_dim"]) * int(text_cfg["linear_num_value_heads"]))

    if "full_attention_interval" in text_cfg:
        writer.add_full_attention_interval(int(text_cfg["full_attention_interval"]))
    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == n_layer:
        writer.add_recurrent_layers([t == "linear_attention" for t in layer_types] + [False] * n_mtp)
    if n_mtp > 0:
        writer.add_nextn_predict_layers(n_mtp)

    if fwht64_weight_names:
        writer.add_uint32("prism.hadamard.version", 1)
        writer.add_uint32("prism.hadamard.block_size", 64)
        writer.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
        writer.add_string("prism.hadamard.axis", "input-last-dimension")
        writer.add_string("prism.hadamard.sign_mode", "identity")
        writer.add_array("prism.hadamard.weight_names", sorted(fwht64_weight_names))
        writer.add_bool("prism.hadamard.gdn_v_grouped", True)


# ---------------------------------------------------------------------------
# Export Driver (Text Model + Optional Lossless BF16 mmproj)
# ---------------------------------------------------------------------------

def export_mmproj(
    reader: LazyGLCUReader,
    cfg: Mapping[str, Any],
    out_path: Path,
    *,
    model_name: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    vis_cfg = cfg.get("vision_config")
    if not vis_cfg:
        return {"count": 0, "skipped": True}
    vis_keys = [k for k in sorted(reader.tensors) if k.startswith("model.visual.")]
    if dry_run:
        return {"source_count": len(vis_keys), "out_path": str(out_path)}

    writer = GGUFWriter(path=out_path, arch=gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.MMPROJ])
    writer.add_type(gguf.GGUFType.MMPROJ)
    writer.add_name(f"{model_name}-mmproj")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    writer.add_clip_has_vision_encoder(True)
    writer.add_clip_projector_type(gguf.VisionProjectorType.QWEN3VL)
    writer.add_vision_use_gelu(True)
    text_cfg = cfg.get("text_config", cfg)
    writer.add_vision_projection_dim(int(text_cfg["hidden_size"]))
    writer.add_vision_patch_size(int(vis_cfg.get("patch_size", 16)))
    writer.add_vision_embedding_length(int(vis_cfg.get("hidden_size", 1152)))
    writer.add_vision_feed_forward_length(int(vis_cfg.get("intermediate_size", 4304)))
    writer.add_vision_block_count(int(vis_cfg.get("depth", 27)))
    writer.add_vision_head_count(int(vis_cfg.get("num_heads", 16)))
    writer.add_vision_spatial_merge_size(int(vis_cfg.get("spatial_merge_size", 2)))

    n_written = 0
    for k in vis_keys:
        mappings = map_visual_to_mmproj(k)
        if not mappings:
            continue
        ent = reader.tensors[k]
        if ent.get("kind") == "bw16_pack6_linear":
            z, sc, _ = reader.load_bw16_pack6(k)
            w_f32 = z.astype(np.float32) * sc.astype(np.float32).repeat(64, axis=-1) if sc.ndim == 2 else z.astype(np.float32) * sc.astype(np.float32)[:, None]
            t = torch.from_numpy(w_f32)
        else:
            t = reader.load_torch_tensor(k)
        for gname, xform, qt in mappings:
            sub = t[:, :, 0, :, :] if xform == "patch_conv_t0" else (t[:, :, 1, :, :] if xform == "patch_conv_t1" else t)
            if qt == GGMLQuantizationType.BF16:
                arr = np.ascontiguousarray(sub.detach().cpu().to(torch.bfloat16).view(torch.uint16).numpy())
            else:
                arr = np.ascontiguousarray(sub.detach().cpu().float().numpy(), dtype=np.float32)
            writer.add_tensor(gname, arr, raw_dtype=qt)
            n_written += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    return {"written": n_written, "out_path": str(out_path), "actual_bytes": out_path.stat().st_size}


def export_model(args: argparse.Namespace) -> None:
    t0 = time.time()
    model_dir: Path = args.model_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    model_type = str(text_cfg.get("model_type", cfg.get("model_type", "")))
    is_qwen4 = "qwen4" in model_type.lower()
    arch = "qwen4exp" if is_qwen4 else "qwen35"
    n_layer = int(text_cfg["num_hidden_layers"])
    model_name = args.model_name or model_dir.name

    reader = LazyGLCUReader(model_dir, georefine_repo=Path(args.georefine_repo) if args.georefine_repo else None)

    if args.export_mmproj or args.mmproj_only:
        mmproj_path = out_dir / (args.mmproj_filename or f"mmproj-{model_name}-BF16.gguf")
        mm_summary = export_mmproj(reader, cfg, mmproj_path, model_name=model_name, dry_run=args.dry_run)
        print(f"[export] mmproj: {json.dumps(mm_summary)}")
        if args.mmproj_only:
            reader.close()
            return

    num_k = int(text_cfg["linear_num_key_heads"])
    num_v = int(text_cfg["linear_num_value_heads"])
    k_dim = int(text_cfg["linear_key_head_dim"])
    v_dim = int(text_cfg["linear_value_head_dim"])
    v_perm_full = gdn_v_row_permutation(num_k, num_v, v_dim)
    v_perm_1d = gdn_v_row_permutation(num_k, num_v, 1)
    qkv_perm = np.concatenate([
        np.arange(num_k * k_dim, dtype=np.int64),
        np.arange(num_k * k_dim, 2 * num_k * k_dim, dtype=np.int64),
        2 * num_k * k_dim + v_perm_full,
    ])

    vocab_qtype = getattr(GGMLQuantizationType, args.vocab_qtype.upper())
    plan: list[tuple[str, str, str, str]] = []
    fwht64_names: list[str] = []
    for src_name, ent in sorted(reader.tensors.items()):
        if src_name.startswith("model.visual."):
            continue
        if args.no_mtp and src_name.startswith("mtp."):
            continue
        gname, tag = map_qwen4_tensor_name(src_name, n_layer) if is_qwen4 else map_qwen35_tensor_name(src_name, n_layer)
        if gname is None:
            continue
        kind = str(ent.get("kind", "torch_tensor"))
        plan.append((src_name, gname, tag, kind))
        if kind in ("bw16_gsr64", "bw16_pack6_moe", "bw16_pack6_linear"):
            if tag == "moe_gate_up":
                fwht64_names.extend([gname.replace("ffn_gate_up_exps", "ffn_gate_exps"), gname.replace("ffn_gate_up_exps", "ffn_up_exps")])
            else:
                fwht64_names.append(gname)

    print(f"[export] arch={arch} n_layer={n_layer} planned_tensors={len(plan)} bw16_fwht64={len(fwht64_names)}")
    if args.dry_run:
        reader.close()
        return

    out_gguf = out_dir / (args.model_filename or f"{model_name}.gguf")
    writer = GGUFWriter(path=out_gguf, arch=arch)
    write_facet_metadata(
        writer, text_cfg,
        model_name=model_name,
        is_qwen4=is_qwen4,
        include_mtp=not args.no_mtp,
        fwht64_weight_names=fwht64_names,
    )
    write_tokenizer_metadata(writer, model_dir, is_qwen4=is_qwen4)

    total_groups = 0
    total_outliers = 0
    for idx, (src_name, gname, tag, kind) in enumerate(plan):
        if kind == "bw16_gsr64":
            z, cid, sc_f16, ent = reader.load_bw16_gsr64(src_name)
            row_perm = qkv_perm if tag == "gdn_qkv" else (v_perm_full if tag == "gdn_z" else None)
            delta = float(ent.get("delta", 1.0))
            if ent.get("seed_in") is not None and ent.get("seed_out") is not None:
                delta = delta / BW16_COVOL
            packed, qtype, _, st = pack_bw16_blocks(z, sc_f16, cid=cid, delta=delta, row_perm=row_perm)
            total_groups += st["total_groups"]
            total_outliers += st["outlier_groups_rescaled"]
            writer.add_tensor(gname, packed, raw_dtype=qtype)
        elif kind in ("bw16_pack6_moe", "bw16_pack6_linear"):
            z, sc_f16, ent = reader.load_bw16_pack6(src_name)
            if tag == "moe_gate_up":
                half_n = z.shape[1] // 2
                for sub_idx, sub_name in enumerate((
                    gname.replace("ffn_gate_up_exps", "ffn_gate_exps"),
                    gname.replace("ffn_gate_up_exps", "ffn_up_exps"),
                )):
                    sl = slice(0, half_n) if sub_idx == 0 else slice(half_n, z.shape[1])
                    packed, qtype, _, st = pack_bw16_blocks(z[:, sl, :], sc_f16[:, sl, :], cid=None, delta=1.0)
                    total_groups += st["total_groups"]
                    total_outliers += st["outlier_groups_rescaled"]
                    writer.add_tensor(sub_name, packed, raw_dtype=qtype)
            else:
                row_perm = qkv_perm if tag == "gdn_qkv" else (v_perm_full if tag == "gdn_z" else None)
                packed, qtype, _, st = pack_bw16_blocks(z, sc_f16, cid=None, delta=1.0, row_perm=row_perm)
                total_groups += st["total_groups"]
                total_outliers += st["outlier_groups_rescaled"]
                writer.add_tensor(gname, packed, raw_dtype=qtype)
        else:
            t = reader.load_torch_tensor(src_name)
            t_f32 = t.detach().cpu().float().numpy()
            if tag == "vocab":
                q_arr = quantize_2d_chunked(t_f32, vocab_qtype)
                writer.add_tensor(gname, q_arr, raw_dtype=vocab_qtype)
            elif tag == "rmsnorm_plus1":
                writer.add_tensor(gname, np.ascontiguousarray(t_f32 + 1.0, dtype=np.float32), raw_dtype=GGMLQuantizationType.F32)
            elif tag == "ssm_norm_raw" or tag == "protected_f32":
                writer.add_tensor(gname, np.ascontiguousarray(t_f32, dtype=np.float32), raw_dtype=GGMLQuantizationType.F32)
            elif tag == "ssm_a_neg_exp":
                writer.add_tensor(gname, np.ascontiguousarray(-np.exp(t_f32[v_perm_1d]), dtype=np.float32), raw_dtype=GGMLQuantizationType.F32)
            elif tag == "ssm_dt_bias":
                writer.add_tensor(gname, np.ascontiguousarray(t_f32[v_perm_1d], dtype=np.float32), raw_dtype=GGMLQuantizationType.F32)
            elif tag == "ssm_conv1d":
                writer.add_tensor(gname, np.ascontiguousarray(np.squeeze(t_f32)[qkv_perm], dtype=np.float32), raw_dtype=GGMLQuantizationType.F32)
            elif tag == "ssm_proj_v":
                writer.add_tensor(gname, np.ascontiguousarray(t_f32[v_perm_1d], dtype=np.float16), raw_dtype=GGMLQuantizationType.F16)
            else:
                arr_bf16 = np.ascontiguousarray(t.detach().cpu().to(torch.bfloat16).view(torch.uint16).numpy())
                writer.add_tensor(gname, arr_bf16, raw_dtype=GGMLQuantizationType.BF16)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(plan):
            print(f"[export] Processed {idx + 1}/{len(plan)} tensors")

    print(f"[export] Writing {out_gguf} (bw16_groups={total_groups}, rescaled_outlier_groups={total_outliers}) ...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    reader.close()
    print(f"[export] DONE in {time.time() - t0:.1f}s -> {out_gguf} ({out_gguf.stat().st_size / (1024 ** 3):.3f} GiB)")


# ---------------------------------------------------------------------------
# Fast Synthetic Round-Trip Smoke Test (Python -> GGUF -> C++ dequantize_row)
# ---------------------------------------------------------------------------

def run_self_test(scratch_dir: Path, libggml_path: Path | None = None) -> None:
    """Verify Python pack_bw16_blocks -> GGUF -> GGUFReader -> C++ dequantize_row_georefine_bw16."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = scratch_dir / "selftest_georefine_bw16.gguf"
    rng = np.random.default_rng(20261230)

    # 1. Synthetic 2D bw16_gsr64 tensor (with RM14 cid parity, no escapes -> bit-exact)
    M2, K2 = 32, 256
    z2 = rng.integers(-31, 32, size=(M2, K2), dtype=np.int8)
    cid2 = rng.integers(0, 32, size=(M2, K2 // 16), dtype=np.uint8)
    sc2 = rng.uniform(0.01, 0.25, size=(M2, K2 // 64)).astype(np.float16)
    packed2, qtype2, shape2, st2 = pack_bw16_blocks(z2, sc2, cid=cid2, delta=1.0)
    assert qtype2 == GGMLQuantizationType.GEOREFINE_BW16
    assert st2["outlier_groups_rescaled"] == 0
    assert packed2.shape == (M2, (K2 // 64) * BW16_BLOCK_BYTES)

    # Exact mathematical ground truth for 2D bw16_gsr64
    masks2 = RM14_MASKS_U16[cid2]
    bits2 = ((masks2[..., None] >> np.arange(16, dtype=np.uint16)) & np.uint16(1)).astype(np.float32).reshape(M2, K2)
    ref2 = (2.0 * z2.astype(np.float32) + bits2) * np.repeat(sc2.astype(np.float32), 64, axis=1)

    # 2. Synthetic 3D MoE bw16_pack6_moe tensor (cid=None, includes an outlier group |z|>31)
    E3, M3, K3 = 4, 16, 128
    z3 = rng.integers(-31, 32, size=(E3, M3, K3), dtype=np.int8)
    z3[1, 3, 7] = 62  # trigger per-group outlier rescale path
    sc3 = rng.uniform(0.02, 0.20, size=(E3, M3, K3 // 64)).astype(np.float16)
    packed3, qtype3, shape3, st3 = pack_bw16_blocks(z3, sc3, cid=None, delta=1.0)
    assert qtype3 == GGMLQuantizationType.GEOREFINE_BW16
    assert st3["outlier_groups_rescaled"] == 1
    assert packed3.shape == (E3, M3, (K3 // 64) * BW16_BLOCK_BYTES)

    # Write GGUF
    writer = GGUFWriter(path=gguf_path, arch="qwen35")
    writer.add_name("selftest-georefine-bw16")
    writer.add_tensor("blk.0.ffn_down.weight", packed2, raw_dtype=GGMLQuantizationType.GEOREFINE_BW16)
    writer.add_tensor("blk.0.ffn_down_exps.weight", packed3, raw_dtype=GGMLQuantizationType.GEOREFINE_BW16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Read back GGUF
    reader = GGUFReader(str(gguf_path))
    by_name = {t.name: t for t in reader.tensors}
    t2 = by_name["blk.0.ffn_down.weight"]
    t3 = by_name["blk.0.ffn_down_exps.weight"]
    assert t2.tensor_type == GGMLQuantizationType.GEOREFINE_BW16
    assert t3.tensor_type == GGMLQuantizationType.GEOREFINE_BW16
    assert tuple(int(x) for x in t2.shape) == (K2, M2)
    assert tuple(int(x) for x in t3.shape) == (K3, M3, E3)

    # Verify Python unpacker vs ground truth
    py_dec2 = unpack_bw16_blocks_f32(t2.data, shape2)
    py_dec3 = unpack_bw16_blocks_f32(t3.data, shape3)
    max_err_2d = float(np.max(np.abs(py_dec2 - ref2)))
    assert max_err_2d == 0.0, f"2D BW16 non-outlier roundtrip not bit-exact: max_err={max_err_2d}"

    # Verify against C++ dequantize_row_georefine_bw16 via ctypes!
    if libggml_path is None:
        for cand in (
            _REPO_ROOT / "build-metal" / "bin" / "libggml-base.dylib",
            _REPO_ROOT / "build-metal" / "ggml" / "src" / "libggml-base.dylib",
            _REPO_ROOT / "build" / "bin" / "libggml-base.so",
        ):
            if cand.is_file():
                libggml_path = cand
                break
    if libggml_path is None or not libggml_path.is_file():
        raise FileNotFoundError("Could not locate libggml-base shared library for C++ dequantize_row parity check")

    lib = ctypes.CDLL(str(libggml_path))
    fn = lib.dequantize_row_georefine_bw16
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None

    # Compare every element of both 2D and 3D tensors between Python and C++
    for label, tensor, py_dec in (("2D bw16_gsr64", t2, py_dec2), ("3D bw16_pack6_moe", t3, py_dec3)):
        raw_bytes = np.ascontiguousarray(tensor.data, dtype=np.uint8)
        n_elem = int(py_dec.size)
        cpp_out = np.empty(n_elem, dtype=np.float32)
        fn(raw_bytes.ctypes.data, cpp_out.ctypes.data, ctypes.c_int64(n_elem))
        cpp_out = cpp_out.reshape(py_dec.shape)
        diff = float(np.max(np.abs(cpp_out - py_dec)))
        exact = bool(np.array_equal(cpp_out.view(np.uint32), py_dec.view(np.uint32)))
        print(f"[PASS] self-test {label:<18s}: shape={py_dec.shape} max_abs={diff:.3e} bit_exact_f32={exact}")
        assert exact and diff == 0.0, f"C++ vs Python mismatch on {label}: max_abs={diff}"

    # Also verify non-outlier elements of 3D MoE tensor match exact z * sc
    ref3 = z3.astype(np.float32) * np.repeat(sc3.astype(np.float32), 64, axis=-1)
    # Mask out the single outlier group (e=1, r=3, blk=0)
    mask3 = np.ones_like(ref3, dtype=bool)
    mask3[1, 3, :64] = False
    max_non_out_3d = float(np.max(np.abs(py_dec3[mask3] - ref3[mask3])))
    max_out_3d = float(np.max(np.abs(py_dec3[1, 3, :64] - ref3[1, 3, :64])))
    peak_out_3d = float(np.max(np.abs(ref3[1, 3, :64])))
    rel_out_3d = max_out_3d / (peak_out_3d + 1e-12)
    print(
        f"[PASS] self-test 3D non-outlier exactness: max_abs={max_non_out_3d:.3e}, "
        f"outlier_group_max_abs={max_out_3d:.3e} (rel_peak={rel_out_3d:.4f})"
    )
    assert max_non_out_3d < 1e-6
    assert rel_out_3d < 0.02  # <= 1/(2*31) quantization half-step of rescaled 6-bit group

    gguf_path.unlink(missing_ok=True)
    print("ALL EXPORT_SELENITE_FACET_GGUF SELF-TESTS PASSED (BIT-EXACT PYTHON <-> GGUF <-> C++ PARITY)!")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export GeoRefine Selenite-Facet (.glcu / BW16) checkpoints to native GGUF.")
    p.add_argument("--model-dir", type=Path, default=None, help="Path to Selenite-Facet checkpoint directory.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for GGUF files.")
    p.add_argument("--model-filename", type=str, default=None, help="Output GGUF filename.")
    p.add_argument("--model-name", type=str, default=None, help="GGUF general.name metadata value.")
    p.add_argument("--export-mmproj", action="store_true", help="Also export lossless BF16 vision mmproj GGUF.")
    p.add_argument("--mmproj-only", action="store_true", help="Export only the vision mmproj GGUF.")
    p.add_argument("--mmproj-filename", type=str, default=None, help="Output mmproj GGUF filename.")
    p.add_argument("--vocab-qtype", type=str, default="q8_0", choices=["q8_0", "q4_0", "f16", "bf16", "f32"])
    p.add_argument("--no-mtp", action="store_true", help="Exclude MTP draft head.")
    p.add_argument("--georefine-repo", type=str, default=None, help="Path to attention repo with _glc_universal.py.")
    p.add_argument("--dry-run", action="store_true", help="Validate plan without writing GGUF files.")
    p.add_argument("--self-test", action="store_true", help="Run synthetic Python -> GGUF -> C++ dequantize_row parity test.")
    p.add_argument("--scratch-dir", type=Path, default=_REPO_ROOT / ".scratch", help="Scratch directory for --self-test.")
    p.add_argument("--libggml", type=Path, default=None, help="Optional path to libggml-base shared library for --self-test.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.self_test:
        run_self_test(args.scratch_dir, libggml_path=args.libggml)
        return
    if args.model_dir is None or args.out_dir is None:
        raise SystemExit("--model-dir and --out-dir are required unless --self-test is set")
    export_model(args)


if __name__ == "__main__":
    main()
