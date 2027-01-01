#!/usr/bin/env python3
"""Direct GGUF exporter for GeoRefine Selenite-Qwen3.8-27B-Focal safetensors.

Converts a staged `georefine.focal_e8_safetensors.v1` directory directly into:
  1. `<out-dir>/Selenite-Qwen3.8-27B-Focal.gguf` (qwen35 language model + MTP)
  2. `<out-dir>/selenite-focal-lora.gguf` (rank-16 low-rank adapters as GGUF LoRA)
  3. `<out-dir>/mmproj-Selenite-Qwen3.8-27B-Focal-BF16.gguf` (optional `--export-mmproj` lossless BF16 Qwen3.5 vision encoder)

Key properties:
  - ZERO re-quantization for `e8_linears`: packs `scales_fp16 / codebook_rms` and
    `packed_tiles` uint32 words directly into GGML `GEOREFINE_E8_13B` (144),
    `GEOREFINE_E8_14B` (145), and `GEOREFINE_E8_12B_2S` (146) blocks.
  - Exact Qwen3.5 (`qwen35.cpp`) transforms verified against `conversion/qwen.py`:
      * GDN V-head grouped -> tiled row/channel reorder on `in_proj_qkv` (V slice),
        `in_proj_z`, `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`.
      * `linear_attn.out_proj` kept in grouped V order with `prism.hadamard.gdn_v_grouped = True`
        so the runtime permutes activations before Kronecker Hadamard rotation.
      * `A_log -> -exp(A_log)`.
      * `conv1d.weight` squeezed from `(C, 1, K)` to `(C, K)`.
      * Qwen3.5 RMSNorm `+1.0` offset on all `*norm.weight` EXCEPT `linear_attn.norm.weight`.
      * MTP (`mtp.*`) mapped to block `n_layer` (64) with `qwen35.nextn_predict_layers = 1`.
  - Streams safetensors shards lazily so peak RAM stays bounded during 27B export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from safetensors import safe_open

# Use the local georefine-llamacpp gguf-py with GEOREFINE_E8_{13B,14B,12B_2S} types
_SCRIPT_DIR = Path(__file__).resolve().parent
_GGUF_PY_DIR = _SCRIPT_DIR / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGUFValueType, GGUFWriter  # noqa: E402


DEFAULT_MODEL_DIR = Path(
    "/Volumes/Sukkah/Project-Artifacts/attention/focal-sensitivity-20261220/hf_release_selenite_qwen38_27b_focal"
)
QUANT_MANIFEST_FILENAME = "georefine_quant_manifest.json"
SAFETENSORS_INDEX_FILENAME = "model.safetensors.index.json"
FOCAL_E8_SAFETENSORS_SCHEMA = "georefine.focal_e8_safetensors.v1"

# Exact codebook RMS values (verified against `_focal_lattice.py` & `focal_e8_serving.py`)
CODEBOOK_RMS = {
    "12b_iso": 0.8100925873,
    "13b": 0.8569568251,
    "14b": 0.9375,
}

_TORCH_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint16": torch.uint16,
    "uint32": torch.uint32,
    "uint64": torch.uint64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bool": torch.bool,
}

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_MTP_LAYER_RE = re.compile(r"^mtp\.layers\.(\d+)\.(.+)$")


# ---------------------------------------------------------------------------
# GLC-UNI1 loader discovery
# ---------------------------------------------------------------------------

def _import_glcu_decoder(georefine_repo: Path | None = None) -> Callable[..., torch.Tensor]:
    candidates: list[Path] = []
    if georefine_repo is not None:
        candidates.append(georefine_repo)
    candidates.extend([
        Path("/Users/tyr/Desktop/attention/.worktrees/focal27-sensitivity-20261220"),
        Path("/Users/tyr/Desktop/attention"),
    ])
    for cand in candidates:
        if (cand / "experiments" / "georefine" / "_glc_universal.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            break
    try:
        from experiments.georefine._glc_universal import decode_torch_universal
        return decode_torch_universal
    except ImportError as exc:
        raise ImportError(
            "Unable to import `experiments.georefine._glc_universal.decode_torch_universal`. "
            "Pass `--georefine-repo /path/to/attention` pointing to a checkout containing "
            "`experiments/georefine/_glc_universal.py`."
        ) from exc


# ---------------------------------------------------------------------------
# Deterministic Hadamard sign vector (bit-exact match to `_focal_lattice.py`)
# ---------------------------------------------------------------------------

def deterministic_block_signs(label: str, nblocks: int, block_size: int = 128, seed: int = 0) -> np.ndarray:
    """Deterministic +/-1 int32 sign vector derived from SHA-256."""
    if block_size != 128:
        raise ValueError("deterministic_block_signs only supports block_size=128")
    signs = np.empty((nblocks, 128), dtype=np.int32)
    prefix = b"focal-lattice-v1\0" + label.encode("utf-8") + b"\0"
    for b in range(nblocks):
        digest = hashlib.sha256(prefix + struct.pack("<IB", b, seed & 0xFF)).digest()
        bits = np.unpackbits(np.frombuffer(digest[:16], dtype=np.uint8), bitorder="little")
        signs[b] = np.where(bits == 1, -1, 1).astype(np.int32)
    return signs


# ---------------------------------------------------------------------------
# Lazy safetensors + GLC-UNI1 reader
# ---------------------------------------------------------------------------

class LazyFocalSafetensors:
    """Streams individual tensors from sharded Focal-E8 safetensors on demand."""

    def __init__(
        self,
        model_dir: Path,
        decode_glcu: Callable[..., torch.Tensor] | None = None,
        verify_sha256: bool = False,
    ) -> None:
        self.model_dir = model_dir
        self._decode_glcu = decode_glcu
        self.manifest = self._load_json(model_dir / QUANT_MANIFEST_FILENAME)
        if self.manifest.get("schema") != FOCAL_E8_SAFETENSORS_SCHEMA:
            raise ValueError(f"Unexpected manifest schema: {self.manifest.get('schema')!r}")
        self.index = self._load_json(model_dir / SAFETENSORS_INDEX_FILENAME)
        self.weight_map: dict[str, str] = self.index["weight_map"]
        self.payload_tree: dict[str, Any] = self.manifest["payload_tree"]
        self._shards: dict[str, Any] = {}

        if verify_sha256:
            shards_meta = self.manifest.get("shards") or {}
            for shard_name, meta in sorted(shards_meta.items()):
                shard_path = model_dir / shard_name
                h = hashlib.sha256()
                with open(shard_path, "rb") as fh:
                    while chunk := fh.read(1 << 20):
                        h.update(chunk)
                exp = str(meta.get("sha256", "")).strip().lower()
                if h.hexdigest() != exp:
                    raise ValueError(f"SHA-256 mismatch for {shard_name}: got {h.hexdigest()}, expected {exp}")

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return obj

    def _get_shard(self, shard_name: str) -> Any:
        sf = self._shards.get(shard_name)
        if sf is None:
            sf = safe_open(os.fspath(self.model_dir / shard_name), framework="pt", device="cpu")
            self._shards[shard_name] = sf
        return sf

    def close(self) -> None:
        self._shards.clear()

    def load_tensor(self, node: Any) -> torch.Tensor:
        if isinstance(node, torch.Tensor):
            return node
        if not isinstance(node, Mapping):
            raise ValueError(f"Expected tensor descriptor mapping, got {type(node).__name__}")
        if node.get("_glcu") is True:
            if self._decode_glcu is None:
                raise RuntimeError("GLC-UNI1 decoder not initialized")
            wire_u8 = self.load_tensor(node["wire_u8"])
            dtype_name = str(node["dtype"])
            shape = [int(d) for d in node["shape"]]
            wire_bytes = bytes(wire_u8.detach().cpu().contiguous().numpy().tobytes())
            return self._decode_glcu(wire_bytes, _TORCH_DTYPE_BY_NAME[dtype_name], shape)
        if "__georefine_tensor__" in node:
            key = str(node["__georefine_tensor__"])
            shard_name = self.weight_map[key]
            t = self._get_shard(shard_name).get_tensor(key)
            exp_shape = node.get("shape")
            if exp_shape is not None and list(t.shape) != list(exp_shape):
                raise ValueError(f"Shape mismatch for {key}: expected {exp_shape}, got {list(t.shape)}")
            return t
        raise ValueError(f"Unrecognized tensor descriptor keys: {list(node.keys())}")


# ---------------------------------------------------------------------------
# Unpackers for int8 / int4 / int3 / hub_mixed_vocab
# ---------------------------------------------------------------------------

def unpack_int4(entry: Mapping[str, Any], loader: LazyFocalSafetensors) -> torch.Tensor:
    M, N = int(entry["shape"][0]), int(entry["shape"][1])
    gs = int(entry.get("group_size", 128))
    p = loader.load_tensor(entry["packed_u4"])
    s = loader.load_tensor(entry["scales_fp16"]).float().unsqueeze(-1)
    mins = entry.get("mins_fp16")
    zeros = entry.get("zeros_fp16") if entry.get("zeros_fp16") is not None else entry.get("zeros")
    if mins is not None:
        m = loader.load_tensor(mins).float().unsqueeze(-1)
        lo = (p & 0x0F).to(torch.float32)
        hi = ((p >> 4) & 0x0F).to(torch.float32)
        q = torch.stack([lo, hi], dim=-1).reshape(M, N // gs, gs)
        return (q * s + m).reshape(M, N)
    if zeros is not None:
        z = loader.load_tensor(zeros).float().unsqueeze(-1)
        lo = (p & 0x0F).to(torch.float32)
        hi = ((p >> 4) & 0x0F).to(torch.float32)
        q = torch.stack([lo, hi], dim=-1).reshape(M, N // gs, gs)
        return ((q - z) * s).reshape(M, N)
    lo = (p & 0x0F).to(torch.int8) - 8
    hi = ((p >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(M, N // gs, gs).float()
    return (q * s).reshape(M, N)


def unpack_int8(entry: Mapping[str, Any], loader: LazyFocalSafetensors) -> torch.Tensor:
    q = loader.load_tensor(entry["packed_i8"]).float()
    s = loader.load_tensor(entry["scales_fp16"]).float()
    if s.ndim == 2:
        M, N = int(entry["shape"][0]), int(entry["shape"][1])
        gs = int(entry.get("group_size", N // max(int(s.shape[1]), 1)))
        return (q.reshape(M, N // gs, gs) * s.unsqueeze(-1)).reshape(M, N)
    return q * s.unsqueeze(1)


def unpack_int3(entry: Mapping[str, Any], loader: LazyFocalSafetensors) -> torch.Tensor:
    M, N = int(entry["shape"][0]), int(entry["shape"][1])
    p = loader.load_tensor(entry["packed_u3"]).reshape(-1, 3).to(torch.int32)
    bits24 = p[:, 0] | (p[:, 1] << 8) | (p[:, 2] << 16)
    q = torch.stack([((bits24 >> (3 * k)) & 0x7).float() for k in range(8)], dim=-1).reshape(M, N // 128, 128)
    s = loader.load_tensor(entry["scales_fp16"]).float().unsqueeze(-1)
    mn = loader.load_tensor(entry["mins_fp16"]).float().unsqueeze(-1)
    return (q * s + mn).reshape(M, N)


def unpack_hub_mixed_vocab(entry: Mapping[str, Any], loader: LazyFocalSafetensors) -> np.ndarray:
    V, D = int(entry["shape"][0]), int(entry["shape"][1])
    out = np.empty((V, D), dtype=np.float32)
    if entry.get("int8_rows") is not None:
        idx = loader.load_tensor(entry["int8_indices"]).numpy().astype(np.int64)
        out[idx] = unpack_int8(entry["int8_rows"], loader).numpy()
    if entry.get("int4_rows") is not None:
        idx = loader.load_tensor(entry["int4_indices"]).numpy().astype(np.int64)
        out[idx] = unpack_int4(entry["int4_rows"], loader).numpy()
    if entry.get("int3_rows") is not None:
        idx = loader.load_tensor(entry["int3_indices"]).numpy().astype(np.int64)
        out[idx] = unpack_int3(entry["int3_rows"], loader).numpy()
    if entry.get("bf16_rows") is not None and entry.get("bf16_indices") is not None:
        idx = loader.load_tensor(entry["bf16_indices"]).numpy().astype(np.int64)
        if idx.size > 0:
            out[idx] = loader.load_tensor(entry["bf16_rows"]).float().numpy()
    return out


# ---------------------------------------------------------------------------
# Direct zero-requantization E8 block packing (GGML types 144, 145, 146)
# ---------------------------------------------------------------------------

def gdn_v_row_permutation(num_k_heads: int, num_v_heads: int, head_dim: int) -> np.ndarray:
    """Grouped (by K head) -> tiled permutation matching `_LinearAttentionVReorderBase._reorder_v_heads`."""
    num_v_per_k = num_v_heads // num_k_heads
    n = num_v_heads * head_dim
    return np.arange(n, dtype=np.int64).reshape(num_k_heads, num_v_per_k, head_dim).transpose(1, 0, 2).reshape(n)


def pack_e8_blocks(
    entry: Mapping[str, Any],
    loader: LazyFocalSafetensors,
    row_perm: np.ndarray | None = None,
) -> tuple[np.ndarray, GGMLQuantizationType, tuple[int, int]]:
    """Pack Focal-E8 `packed_tiles` + `scales_fp16` directly into GGML block bytes (zero requantization)."""
    if entry.get("sparse128_packed_u8") is not None or entry.get("sparse128_scales_fp16") is not None:
        raise ValueError(
            "FAIL-CLOSED: GGML GEOREFINE_E8 blocks do not carry sparse128 residuals; refusing silent drop"
        )
    M, N = int(entry["shape"][0]), int(entry["shape"][1])
    bits = int(entry["bits"])
    gs = int(entry.get("group_size", 256))
    if gs != 256 or N % 256 != 0:
        raise ValueError(f"GEOREFINE_E8 requires group_size=256 and N%256==0, got gs={gs}, shape=({M},{N})")
    nb = N // 256
    unit_rms = bool(entry.get("unit_rms_scales", True))
    is_two_stage = bool(entry.get("two_stage", False)) or ("packed_tiles_res" in entry)

    scales1 = loader.load_tensor(entry["scales_fp16"]).float().numpy()
    if scales1.shape != (M, nb):
        raise ValueError(f"scales_fp16 shape mismatch: expected {(M, nb)}, got {scales1.shape}")

    pt1_t = loader.load_tensor(entry["packed_tiles"])
    pt1_np = np.ascontiguousarray(pt1_t.detach().cpu().numpy())
    if pt1_np.dtype != np.uint32:
        pt1_np = pt1_np.view(np.uint32)
    pt1_u32 = np.ascontiguousarray(pt1_np, dtype="<u4").reshape(M, nb, bits)

    if is_two_stage:
        if bits != 12:
            raise ValueError(f"Two-stage GEOREFINE_E8 only supports 12-bit iso, got bits={bits}")
        scales2 = loader.load_tensor(entry["scales_fp16_res"]).float().numpy()
        if scales2.shape != (M, nb):
            raise ValueError(f"scales_fp16_res shape mismatch: expected {(M, nb)}, got {scales2.shape}")
        pt2_t = loader.load_tensor(entry["packed_tiles_res"])
        pt2_np = np.ascontiguousarray(pt2_t.detach().cpu().numpy())
        if pt2_np.dtype != np.uint32:
            pt2_np = pt2_np.view(np.uint32)
        pt2_u32 = np.ascontiguousarray(pt2_np, dtype="<u4").reshape(M, nb, 12)

        if row_perm is not None:
            scales1 = scales1[row_perm]
            scales2 = scales2[row_perm]
            pt1_u32 = pt1_u32[row_perm]
            pt2_u32 = pt2_u32[row_perm]

        if unit_rms:
            rms = CODEBOOK_RMS["12b_iso"]
            scales1 = scales1 / rms
            scales2 = scales2 / rms

        d1_bytes = np.ascontiguousarray(scales1, dtype="<f2").view(np.uint8).reshape(M, nb, 2)
        d2_bytes = np.ascontiguousarray(scales2, dtype="<f2").view(np.uint8).reshape(M, nb, 2)
        qs1_bytes = np.ascontiguousarray(pt1_u32, dtype="<u4").view(np.uint8).reshape(M, nb, 48)
        qs2_bytes = np.ascontiguousarray(pt2_u32, dtype="<u4").view(np.uint8).reshape(M, nb, 48)

        # struct block_georefine_e8_12b_2s { ggml_half d1; ggml_half d2; uint8_t qs1[48]; uint8_t qs2[48]; } (100 B)
        blocks = np.empty((M, nb, 100), dtype=np.uint8)
        blocks[:, :, 0:2] = d1_bytes
        blocks[:, :, 2:4] = d2_bytes
        blocks[:, :, 4:52] = qs1_bytes
        blocks[:, :, 52:100] = qs2_bytes
        return blocks.reshape(M, nb * 100), GGMLQuantizationType.GEOREFINE_E8_12B_2S, (M, N)

    if bits == 13:
        rms_key = "13b"
        qtype = GGMLQuantizationType.GEOREFINE_E8_13B
        qs_nbytes = 52
    elif bits == 14:
        rms_key = "14b"
        qtype = GGMLQuantizationType.GEOREFINE_E8_14B
        qs_nbytes = 56
    else:
        raise ValueError(f"Unsupported single-stage GEOREFINE_E8 bitwidth: {bits}")

    if row_perm is not None:
        scales1 = scales1[row_perm]
        pt1_u32 = pt1_u32[row_perm]

    if unit_rms:
        scales1 = scales1 / CODEBOOK_RMS[rms_key]

    d_bytes = np.ascontiguousarray(scales1, dtype="<f2").view(np.uint8).reshape(M, nb, 2)
    qs_bytes = np.ascontiguousarray(pt1_u32, dtype="<u4").view(np.uint8).reshape(M, nb, qs_nbytes)

    # struct block_georefine_e8_{13b,14b} { ggml_half d; uint8_t qs[52|56]; } (54 B | 58 B)
    blk_bytes = 2 + qs_nbytes
    blocks = np.empty((M, nb, blk_bytes), dtype=np.uint8)
    blocks[:, :, 0:2] = d_bytes
    blocks[:, :, 2:blk_bytes] = qs_bytes
    return blocks.reshape(M, nb * blk_bytes), qtype, (M, N)


# ---------------------------------------------------------------------------
# Vectorized Q4_K quantizer (gguf-py only implements Q4_K.dequantize_blocks)
# ---------------------------------------------------------------------------

def quantize_q4_k_chunk(w_f32: np.ndarray) -> np.ndarray:
    """Quantize a 2D float32 array `(R, N)` (N % 256 == 0) into GGML `Q4_K` blocks (`144 B / 256`)."""
    R, N = w_f32.shape
    if N % 256 != 0:
        raise ValueError(f"Q4_K requires N % 256 == 0, got N={N}")
    nb = N // 256
    n_blocks = R * nb

    # Reshape into (n_blocks, 8 sub-blocks, 32 weights)
    x = w_f32.reshape(n_blocks, 8, 32)
    xmin = np.minimum(x.min(axis=-1), 0.0)
    xmax = np.maximum(x.max(axis=-1), 0.0)

    scales = (xmax - xmin) / 15.0  # >= 0
    mins = -xmin                   # >= 0

    max_scale = scales.max(axis=-1, keepdims=True)
    max_min = mins.max(axis=-1, keepdims=True)

    d_f16 = (max_scale / 63.0).astype(np.float16)
    dmin_f16 = (max_min / 63.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)

    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    inv_dm = np.where(dmin_f32 > 0.0, 1.0 / np.where(dmin_f32 > 0.0, dmin_f32, 1.0), 0.0)

    sc = np.clip(np.rint(scales * inv_d), 0, 63).astype(np.uint8)     # (n_blocks, 8)
    mn = np.clip(np.rint(mins * inv_dm), 0, 63).astype(np.uint8)      # (n_blocks, 8)

    eff_d = (d_f32 * sc.astype(np.float32))[..., None]                # (n_blocks, 8, 1)
    eff_m = (dmin_f32 * mn.astype(np.float32))[..., None]             # (n_blocks, 8, 1)
    inv_eff_d = np.where(eff_d > 0.0, 1.0 / np.where(eff_d > 0.0, eff_d, 1.0), 0.0)

    q = np.clip(np.rint((x + eff_m) * inv_eff_d), 0, 15).astype(np.uint8)  # (n_blocks, 8, 32)

    # Pack 12-byte scales matching Q4_K.get_scale_min in gguf/quants.py
    packed_scales = np.empty((n_blocks, 12), dtype=np.uint8)
    packed_scales[:, 0:4] = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] & 0x30) << 2)
    packed_scales[:, 4:8] = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] & 0x30) << 2)
    packed_scales[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)

    # Pack 128-byte qs: pairs (0,1), (2,3), (4,5), (6,7) -> low/high nibbles
    q_pairs = q.reshape(n_blocks, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << 4)).reshape(n_blocks, 128)

    out = np.empty((n_blocks, 144), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d_f16, dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = np.ascontiguousarray(dmin_f16, dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:16] = packed_scales
    out[:, 16:144] = qs
    return out.reshape(R, nb * 144)


def quantize_2d_chunked(w_f32: np.ndarray, qtype: GGMLQuantizationType, chunk_rows: int = 4096) -> np.ndarray:
    """Quantize a 2D float32 matrix in row chunks to bound temporary memory."""
    R, N = w_f32.shape
    if qtype == GGMLQuantizationType.F32:
        return np.ascontiguousarray(w_f32, dtype=np.float32)
    if qtype == GGMLQuantizationType.F16:
        return np.ascontiguousarray(w_f32, dtype=np.float16)

    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    if N % block_size != 0:
        raise ValueError(f"{qtype.name} requires N % {block_size} == 0, got N={N}")
    row_bytes = (N // block_size) * type_size
    out = np.empty((R, row_bytes), dtype=np.uint8)

    for start in range(0, R, chunk_rows):
        end = min(start + chunk_rows, R)
        chunk = np.ascontiguousarray(w_f32[start:end], dtype=np.float32)
        if qtype == GGMLQuantizationType.Q4_K:
            out[start:end] = quantize_q4_k_chunk(chunk)
        else:
            out[start:end] = gguf.quants.quantize(chunk, qtype)
    return out


# ---------------------------------------------------------------------------
# Tensor name mapping (verified against qwen35.cpp & conversion/qwen.py)
# ---------------------------------------------------------------------------

def map_e8_name_to_gguf(name: str, n_layer: int) -> tuple[str, int, str]:
    """Map an `e8_linears` module name (no `.weight`) to `(gguf_name, bid, kind)`."""
    if name == "mtp.fc":
        return f"blk.{n_layer}.nextn.eh_proj.weight", n_layer, "mtp.eh_proj"

    m = _LAYER_RE.match(name)
    if m:
        bid = int(m.group(1))
        rest = m.group(2)
    else:
        mm = _MTP_LAYER_RE.match(name)
        if not mm:
            raise ValueError(f"Unrecognized e8_linears key: {name!r}")
        bid = n_layer + int(mm.group(1))
        rest = mm.group(2)

    table = {
        "linear_attn.in_proj_qkv": f"blk.{bid}.attn_qkv.weight",
        "linear_attn.in_proj_z":   f"blk.{bid}.attn_gate.weight",
        "linear_attn.out_proj":    f"blk.{bid}.ssm_out.weight",
        "self_attn.q_proj":        f"blk.{bid}.attn_q.weight",
        "self_attn.o_proj":        f"blk.{bid}.attn_output.weight",
        "mlp.gate_proj":           f"blk.{bid}.ffn_gate.weight",
        "mlp.up_proj":             f"blk.{bid}.ffn_up.weight",
        "mlp.down_proj":           f"blk.{bid}.ffn_down.weight",
    }
    if rest not in table:
        raise ValueError(f"Unrecognized e8_linears submodule {rest!r} in {name!r}")
    return table[rest], bid, rest


def map_int8_name_to_gguf(name: str, n_layer: int) -> tuple[str, int]:
    """Map an `int8_tensors` weight name to `(gguf_name, bid)`."""
    bare = name[:-7] if name.endswith(".weight") else name
    m = _LAYER_RE.match(bare)
    if m:
        bid = int(m.group(1))
        rest = m.group(2)
    else:
        mm = _MTP_LAYER_RE.match(bare)
        if not mm:
            raise ValueError(f"Unrecognized int8_tensors key: {name!r}")
        bid = n_layer + int(mm.group(1))
        rest = mm.group(2)

    table = {
        "self_attn.k_proj": f"blk.{bid}.attn_k.weight",
        "self_attn.v_proj": f"blk.{bid}.attn_v.weight",
    }
    if rest not in table:
        raise ValueError(f"Unrecognized int8_tensors submodule {rest!r} in {name!r}")
    return table[rest], bid


def map_dense_small_to_gguf(name: str, n_layer: int) -> tuple[str, str]:
    """Map a `dense_small` tensor name to `(gguf_name, transform_kind)`."""
    if name == "model.language_model.norm.weight":
        return "output_norm.weight", "rmsnorm_plus1"
    if name == "mtp.pre_fc_norm_embedding.weight":
        return f"blk.{n_layer}.nextn.enorm.weight", "rmsnorm_plus1"
    if name == "mtp.pre_fc_norm_hidden.weight":
        return f"blk.{n_layer}.nextn.hnorm.weight", "rmsnorm_plus1"
    if name == "mtp.norm.weight":
        return f"blk.{n_layer}.nextn.shared_head_norm.weight", "rmsnorm_plus1"

    m = _LAYER_RE.match(name)
    if m:
        bid = int(m.group(1))
        rest = m.group(2)
    else:
        mm = _MTP_LAYER_RE.match(name)
        if not mm:
            raise ValueError(f"Unrecognized dense_small key: {name!r}")
        bid = n_layer + int(mm.group(1))
        rest = mm.group(2)

    table = {
        "input_layernorm.weight":          (f"blk.{bid}.attn_norm.weight",           "rmsnorm_plus1"),
        "post_attention_layernorm.weight": (f"blk.{bid}.post_attention_norm.weight", "rmsnorm_plus1"),
        "self_attn.q_norm.weight":         (f"blk.{bid}.attn_q_norm.weight",         "rmsnorm_plus1"),
        "self_attn.k_norm.weight":         (f"blk.{bid}.attn_k_norm.weight",         "rmsnorm_plus1"),
        "linear_attn.norm.weight":         (f"blk.{bid}.ssm_norm.weight",            "ssm_norm_raw"),
        "linear_attn.A_log":               (f"blk.{bid}.ssm_a",                      "ssm_a_neg_exp"),
        "linear_attn.dt_bias":             (f"blk.{bid}.ssm_dt.bias",                "ssm_dt_bias"),
        "linear_attn.conv1d.weight":       (f"blk.{bid}.ssm_conv1d.weight",          "ssm_conv1d"),
        "linear_attn.in_proj_a.weight":    (f"blk.{bid}.ssm_alpha.weight",           "ssm_proj_v"),
        "linear_attn.in_proj_b.weight":    (f"blk.{bid}.ssm_beta.weight",            "ssm_proj_v"),
    }
    if rest not in table:
        raise ValueError(f"Unrecognized dense_small submodule {rest!r} in {name!r}")
    return table[rest]


def is_mtp_key(name: str) -> bool:
    return name == "mtp" or name.startswith("mtp.") or ".mtp." in name


# ---------------------------------------------------------------------------
# Tokenizer & GGUF metadata writers (exact Qwen3.5 / qwen35.cpp parity)
# ---------------------------------------------------------------------------

def _does_token_look_special(token: str) -> bool:
    return token in ("<pad>", "<mask>", "<2mass>", "[@BOS@]") or (
        token.startswith("<|") and token.endswith("|>")
    )


def write_qwen35_vocab(writer: GGUFWriter, model_dir: Path, vocab_size: int) -> None:
    """Write exact Qwen3.5 GPT-2 BPE tokenizer metadata matching `conversion/base.py`."""
    tok_json_path = model_dir / "tokenizer.json"
    with open(tok_json_path, "r", encoding="utf-8") as fh:
        tj = json.load(fh)

    base_vocab: dict[str, int] = tj["model"]["vocab"]
    added_by_id: dict[int, dict[str, Any]] = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    rev_vocab: dict[int, str] = {int(idx): tok for tok, idx in base_vocab.items()}
    for idx, entry in added_by_id.items():
        rev_vocab[idx] = str(entry["content"])

    tokens: list[str] = []
    toktypes: list[int] = []
    for i in range(vocab_size):
        if i in added_by_id:
            content = str(added_by_id[i]["content"])
            tokens.append(content)
            if bool(added_by_id[i].get("special", False)) or _does_token_look_special(content):
                toktypes.append(int(gguf.TokenType.CONTROL))
            else:
                toktypes.append(int(gguf.TokenType.USER_DEFINED))
        elif i in rev_vocab:
            tokens.append(rev_vocab[i])
            toktypes.append(int(gguf.TokenType.NORMAL))
        else:
            tokens.append(f"[PAD{i}]")
            toktypes.append(int(gguf.TokenType.UNUSED))

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen35")
    writer.add_token_list(tokens)
    writer.add_token_types(toktypes)

    special_vocab = gguf.SpecialVocab(model_dir, load_merges=True)
    special_vocab.add_to_gguf(writer)


def write_qwen35_metadata(
    writer: GGUFWriter,
    text_cfg: Mapping[str, Any],
    *,
    model_name: str,
    include_mtp: bool,
    hadamard_5120_names: list[str],
    kronecker_names: list[str],
) -> None:
    n_layer = int(text_cfg["num_hidden_layers"])
    n_mtp = int(text_cfg.get("mtp_num_hidden_layers", 0)) if include_mtp else 0
    block_count = n_layer + n_mtp

    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_name(model_name)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_K_M)

    writer.add_block_count(block_count)
    writer.add_context_length(int(text_cfg["max_position_embeddings"]))
    writer.add_embedding_length(int(text_cfg["hidden_size"]))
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

    mrope_section = list(rope_params.get("mrope_section", [11, 11, 10]))
    while len(mrope_section) < 4:
        mrope_section.append(0)
    writer.add_rope_dimension_sections(mrope_section[:4])

    # Gated Delta Net (SSM) parameters
    writer.add_ssm_conv_kernel(int(text_cfg["linear_conv_kernel_dim"]))
    writer.add_ssm_state_size(int(text_cfg["linear_key_head_dim"]))
    writer.add_ssm_group_count(int(text_cfg["linear_num_key_heads"]))
    writer.add_ssm_time_step_rank(int(text_cfg["linear_num_value_heads"]))
    writer.add_ssm_inner_size(int(text_cfg["linear_value_head_dim"]) * int(text_cfg["linear_num_value_heads"]))

    full_attn_interval = int(text_cfg.get("full_attention_interval", 4))
    writer.add_full_attention_interval(full_attn_interval)
    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == n_layer:
        recurrent = [t == "linear_attention" for t in layer_types] + [False] * n_mtp
        writer.add_recurrent_layers(recurrent)
    if n_mtp > 0:
        writer.add_nextn_predict_layers(n_mtp)

    # Prism Hadamard (5120-wide signed Sylvester WHT-128) + GeoRefine Kronecker metadata
    if hadamard_5120_names:
        signs_5120 = deterministic_block_signs("residual", 5120 // 128, 128, seed=0).reshape(-1)
        writer.add_uint32("prism.hadamard.version", 1)
        writer.add_uint32("prism.hadamard.block_size", 128)
        writer.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
        writer.add_string("prism.hadamard.axis", "input-last-dimension")
        writer.add_string("prism.hadamard.sign_mode", "explicit")
        writer.add_key_value(
            "prism.hadamard.sign_widths",
            [5120],
            GGUFValueType.ARRAY,
            GGUFValueType.INT32,
        )
        writer.add_key_value(
            "prism.hadamard.sign_values",
            signs_5120.tolist(),
            GGUFValueType.ARRAY,
            GGUFValueType.INT32,
        )
        writer.add_array("prism.hadamard.weight_names", sorted(hadamard_5120_names))
        writer.add_bool("prism.hadamard.gdn_v_grouped", True)

    if kronecker_names:
        writer.add_array("georefine.focal.kronecker_weight_names", sorted(kronecker_names))


# ---------------------------------------------------------------------------
# LoRA GGUF exporter
# ---------------------------------------------------------------------------

def export_lora_gguf(
    lowrank_adapters: Mapping[str, Any],
    loader: LazyFocalSafetensors,
    out_path: Path,
    *,
    n_layer: int,
    lora_outtype: str = "f16",
    dry_run: bool = False,
    qkv_perm: np.ndarray | None = None,
    v_perm_full: np.ndarray | None = None,
) -> dict[str, Any]:
    if not lowrank_adapters:
        return {"count": 0, "out_path": str(out_path), "est_bytes": 0}

    out_dtype = np.float16 if lora_outtype == "f16" else np.float32
    ggml_dtype = GGMLQuantizationType.F16 if lora_outtype == "f16" else GGMLQuantizationType.F32
    elem_bytes = 2 if lora_outtype == "f16" else 4

    # Compute common adapter.lora.alpha = scale * rank so llama.cpp's (alpha / rank) == scale
    first_ad = next(iter(lowrank_adapters.values()))
    first_rank = int(first_ad["lora_A"]["shape"][0])
    first_scale = float(first_ad.get("scale", 1.0))
    common_alpha = float(first_scale * first_rank)

    planned: list[tuple[str, str, str, list[int], list[int], float]] = []
    est_bytes = 0
    for name, ad in sorted(lowrank_adapters.items()):
        gguf_base, _, kind = map_e8_name_to_gguf(name, n_layer)
        a_shape = [int(d) for d in ad["lora_A"]["shape"]]
        b_shape = [int(d) for d in ad["lora_B"]["shape"]]
        scale = float(ad.get("scale", 1.0))
        planned.append((name, gguf_base, kind, a_shape, b_shape, scale))
        est_bytes += (math.prod(a_shape) + math.prod(b_shape)) * elem_bytes

    if dry_run:
        return {
            "count": len(planned),
            "alpha": common_alpha,
            "out_path": str(out_path),
            "est_bytes": est_bytes,
            "tensors": [p[1] for p in planned],
        }

    writer = GGUFWriter(path=out_path, arch="qwen35")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, common_alpha)

    for name, gguf_base, kind, a_shape, b_shape, scale in planned:
        ad = lowrank_adapters[name]
        rank = a_shape[0]
        la = loader.load_tensor(ad["lora_A"]).float().numpy()
        lb = loader.load_tensor(ad["lora_B"]).float().numpy()

        # Apply exact 3:1 GDN V/Z head permutation matching qwen35.cpp + build_lora_mm:
        #   - in_proj_qkv: output rows V slice grouped -> tiled (B'_qkv = B[qkv_perm, :])
        #   - in_proj_z  : output rows grouped -> tiled (B'_z = B[v_perm_full, :])
        #   - out_proj   : build_lora_mm feeds raw TILED `cur` to lora_a (A'_out = A[:, v_perm_full])
        if kind == "linear_attn.in_proj_qkv":
            if qkv_perm is None or lb.shape[0] != int(qkv_perm.shape[0]):
                raise ValueError(f"GDN in_proj_qkv LoRA permutation mismatch for {name!r}: B={lb.shape}")
            lb = lb[qkv_perm, :]
        elif kind == "linear_attn.in_proj_z":
            if v_perm_full is None or lb.shape[0] != int(v_perm_full.shape[0]):
                raise ValueError(f"GDN in_proj_z LoRA permutation mismatch for {name!r}: B={lb.shape}")
            lb = lb[v_perm_full, :]
        elif kind == "linear_attn.out_proj":
            if v_perm_full is None or la.shape[1] != int(v_perm_full.shape[0]):
                raise ValueError(f"GDN out_proj LoRA permutation mismatch for {name!r}: A={la.shape}")
            la = la[:, v_perm_full]

        # Fold any residual scale difference into lora_B so llama.cpp applies exact `scale`
        eff_llama_scale = common_alpha / float(rank)
        if abs(scale - eff_llama_scale) > 1e-7:
            lb = lb * (scale / eff_llama_scale)

        la_out = np.ascontiguousarray(la, dtype=out_dtype)
        lb_out = np.ascontiguousarray(lb, dtype=out_dtype)
        writer.add_tensor(f"{gguf_base}.lora_a", la_out, raw_dtype=ggml_dtype)
        writer.add_tensor(f"{gguf_base}.lora_b", lb_out, raw_dtype=ggml_dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    return {
        "count": len(planned),
        "alpha": common_alpha,
        "out_path": str(out_path),
        "est_bytes": est_bytes,
        "actual_bytes": out_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Vision mmproj GGUF exporter (Qwen3.5 / Qwen3VL lossless BF16)
# ---------------------------------------------------------------------------

_VISUAL_BLK_RE = re.compile(r"^visual\.blocks\.(\d+)\.(.+)$")
_VISUAL_DS_RE = re.compile(r"^visual\.deepstack_merger_list\.(\d+)\.(.+)$")

_VISUAL_BLK_SUFFIX_MAP: dict[str, str] = {
    "attn.qkv.weight":       "attn_qkv.weight",
    "attn.qkv.bias":         "attn_qkv.bias",
    "attn.proj.weight":      "attn_out.weight",
    "attn.proj.bias":        "attn_out.bias",
    "mlp.linear_fc1.weight": "ffn_up.weight",
    "mlp.linear_fc1.bias":   "ffn_up.bias",
    "mlp.linear_fc2.weight": "ffn_down.weight",
    "mlp.linear_fc2.bias":   "ffn_down.bias",
    "norm1.weight":          "ln1.weight",
    "norm1.bias":            "ln1.bias",
    "norm2.weight":          "ln2.weight",
    "norm2.bias":            "ln2.bias",
}


def expected_qwen3vl_mmproj_tensors(vision_cfg: Mapping[str, Any]) -> set[str]:
    depth = int(vision_cfg["depth"])
    exp: set[str] = {
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "v.post_ln.weight",
        "v.post_ln.bias",
        "mm.0.weight",
        "mm.0.bias",
        "mm.2.weight",
        "mm.2.bias",
    }
    for il in range(depth):
        for suffix in _VISUAL_BLK_SUFFIX_MAP.values():
            exp.add(f"v.blk.{il}.{suffix}")
    for idx in vision_cfg.get("deepstack_visual_indexes", []):
        for sub in ("norm", "fc1", "fc2"):
            exp.add(f"v.deepstack.{int(idx)}.{sub}.weight")
            exp.add(f"v.deepstack.{int(idx)}.{sub}.bias")
    return exp


def map_visual_name_to_gguf(
    src_name: str,
    vision_cfg: Mapping[str, Any],
) -> list[tuple[str, str]]:
    """Map HF `model.visual.*` tensor name to `(gguf_name, xform)` entries matching `conversion/qwen3vl.py`."""
    name = src_name[len("model."):] if src_name.startswith("model.") else src_name
    if not name.startswith("visual."):
        raise ValueError(f"Expected visual.* tensor, got {src_name!r}")

    if name == "visual.patch_embed.proj.weight":
        return [
            ("v.patch_embd.weight", "patch_conv_t0"),
            ("v.patch_embd.weight.1", "patch_conv_t1"),
        ]
    if name == "visual.patch_embed.proj.bias":
        return [("v.patch_embd.bias", "identity")]
    if name == "visual.pos_embed.weight":
        return [("v.position_embd.weight", "identity")]
    if name == "visual.merger.norm.weight":
        return [("v.post_ln.weight", "identity")]
    if name == "visual.merger.norm.bias":
        return [("v.post_ln.bias", "identity")]
    if name == "visual.merger.linear_fc1.weight":
        return [("mm.0.weight", "identity")]
    if name == "visual.merger.linear_fc1.bias":
        return [("mm.0.bias", "identity")]
    if name == "visual.merger.linear_fc2.weight":
        return [("mm.2.weight", "identity")]
    if name == "visual.merger.linear_fc2.bias":
        return [("mm.2.bias", "identity")]

    m_blk = _VISUAL_BLK_RE.match(name)
    if m_blk:
        il = int(m_blk.group(1))
        rest = m_blk.group(2)
        if rest not in _VISUAL_BLK_SUFFIX_MAP:
            raise ValueError(f"Unmapped visual block tensor: {src_name!r}")
        return [(f"v.blk.{il}.{_VISUAL_BLK_SUFFIX_MAP[rest]}", "identity")]

    m_ds = _VISUAL_DS_RE.match(name)
    if m_ds:
        ds_pos = int(m_ds.group(1))
        rest = m_ds.group(2)
        ds_indexes = vision_cfg.get("deepstack_visual_indexes", [])
        idx = int(ds_indexes[ds_pos])
        if rest.startswith("norm."):
            return [(f"v.deepstack.{idx}.norm.{rest.split('.', 1)[1]}", "identity")]
        if rest.startswith("linear_fc1."):
            return [(f"v.deepstack.{idx}.fc1.{rest.split('.', 1)[1]}", "identity")]
        if rest.startswith("linear_fc2."):
            return [(f"v.deepstack.{idx}.fc2.{rest.split('.', 1)[1]}", "identity")]
        raise ValueError(f"Unmapped deepstack tensor: {src_name!r}")

    raise ValueError(f"Unmapped visual tensor: {src_name!r}")


def _mmproj_target_qtype(gname: str, out_shape: tuple[int, ...]) -> GGMLQuantizationType:
    """Lossless BF16 mmproj dtype policy matching `MmprojModel.tensor_force_quant` + `ModelBase.prepare_tensors`."""
    # Conv2D patch embeddings require F32 under MOSTLY_BF16 (lossless upcast from BF16)
    if ".patch_embd.weight" in gname or ".patch_merger.weight" in gname:
        return GGMLQuantizationType.F32
    # 1D tensors (biases, layer norms) are stored as F32 (lossless upcast from BF16)
    if len(out_shape) <= 1 or gname.endswith("_norm.weight"):
        return GGMLQuantizationType.F32
    return GGMLQuantizationType.BF16


def export_mmproj_gguf(
    glc_uni1_tensors: Mapping[str, Any],
    loader: LazyFocalSafetensors,
    model_dir: Path,
    out_path: Path,
    cfg: Mapping[str, Any],
    model_name: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    vision_cfg = cfg.get("vision_config")
    if not isinstance(vision_cfg, Mapping):
        raise ValueError("config.json is missing `vision_config`; cannot export vision mmproj.")
    text_cfg = cfg.get("text_config") or cfg
    n_embd_text = int(text_cfg.get("hidden_size") or vision_cfg["out_hidden_size"])

    preproc_path = model_dir / "preprocessor_config.json"
    preproc_cfg: dict[str, Any] = {}
    if preproc_path.is_file():
        with open(preproc_path, "r", encoding="utf-8") as fh:
            preproc_cfg = json.load(fh)

    depth = int(vision_cfg["depth"])
    patch_size = int(vision_cfg["patch_size"])
    num_pos = int(vision_cfg.get("num_position_embeddings", 2304))
    image_size = int(vision_cfg.get("image_size") or int(round(math.sqrt(num_pos)) * patch_size))
    hidden_size = int(vision_cfg["hidden_size"])
    intermediate_size = int(vision_cfg["intermediate_size"])
    num_heads = int(vision_cfg["num_heads"])
    spatial_merge_size = int(vision_cfg.get("spatial_merge_size", 2))
    rms_norm_eps = float(text_cfg.get("rms_norm_eps", 1e-6))
    ds_indices = set(int(i) for i in vision_cfg.get("deepstack_visual_indexes", []))
    is_deepstack_layers = [i in ds_indices for i in range(depth)]
    image_mean = [float(x) for x in preproc_cfg.get("image_mean", [0.5, 0.5, 0.5])]
    image_std = [float(x) for x in preproc_cfg.get("image_std", [0.5, 0.5, 0.5])]

    visual_keys = sorted(
        k for k in glc_uni1_tensors.keys()
        if k.startswith("model.visual.") or k.startswith("visual.")
    )
    if not visual_keys:
        raise ValueError("No `model.visual.*` tensors found in `glc_uni1_tensors`.")

    # Plan and validate all tensors fail-closed before writing
    plan: list[tuple[str, list[tuple[str, str, tuple[int, ...], GGMLQuantizationType]]]] = []
    planned_names: set[str] = set()
    est_bytes_by_qtype: dict[str, int] = {}
    counts_by_qtype: dict[str, int] = {}

    for src_name in visual_keys:
        node = glc_uni1_tensors[src_name]
        raw_shape = tuple(int(d) for d in node["shape"])
        mapped = map_visual_name_to_gguf(src_name, vision_cfg)
        outputs: list[tuple[str, str, tuple[int, ...], GGMLQuantizationType]] = []
        for gname, xform in mapped:
            if gname in planned_names:
                raise ValueError(f"Duplicate mmproj GGUF tensor name: {gname}")
            planned_names.add(gname)
            if xform in ("patch_conv_t0", "patch_conv_t1"):
                if len(raw_shape) != 5 or raw_shape[2] != 2:
                    raise ValueError(f"Expected 5D Conv3D with temporal_patch_size=2 for {src_name}, got {raw_shape}")
                out_shape = (raw_shape[0], raw_shape[1], raw_shape[3], raw_shape[4])
            else:
                out_shape = raw_shape
            qt = _mmproj_target_qtype(gname, out_shape)
            bs, ts = gguf.GGML_QUANT_SIZES[qt]
            nbytes = (math.prod(out_shape) // bs) * ts
            est_bytes_by_qtype[qt.name] = est_bytes_by_qtype.get(qt.name, 0) + nbytes
            counts_by_qtype[qt.name] = counts_by_qtype.get(qt.name, 0) + 1
            outputs.append((gname, xform, out_shape, qt))
        plan.append((src_name, outputs))

    expected = expected_qwen3vl_mmproj_tensors(vision_cfg)
    missing = sorted(expected - planned_names)
    extra = sorted(planned_names - expected)
    if missing or extra:
        raise RuntimeError(
            f"mmproj tensor set mismatch vs Qwen3VLVisionModel! "
            f"missing={missing[:10]} ({len(missing)}), extra={extra[:10]} ({len(extra)})"
        )

    est_total = sum(est_bytes_by_qtype.values())
    summary: dict[str, Any] = {
        "source_count": len(visual_keys),
        "gguf_count": len(planned_names),
        "out_path": str(out_path),
        "est_bytes": est_total,
        "counts_by_qtype": counts_by_qtype,
        "est_bytes_by_qtype": est_bytes_by_qtype,
    }
    if dry_run:
        return summary

    writer = GGUFWriter(path=out_path, arch=gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.MMPROJ])
    writer.add_type(gguf.GGUFType.MMPROJ)
    writer.add_name(f"{model_name}-mmproj")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    writer.add_clip_has_vision_encoder(True)
    writer.add_clip_projector_type(gguf.VisionProjectorType.QWEN3VL)
    writer.add_vision_use_gelu(True)
    writer.add_vision_projection_dim(n_embd_text)
    writer.add_vision_image_size(image_size)
    writer.add_vision_patch_size(patch_size)
    writer.add_vision_embedding_length(hidden_size)
    writer.add_vision_feed_forward_length(intermediate_size)
    writer.add_vision_block_count(depth)
    writer.add_vision_head_count(num_heads)
    writer.add_vision_spatial_merge_size(spatial_merge_size)
    writer.add_vision_attention_layernorm_eps(rms_norm_eps)
    writer.add_vision_is_deepstack_layers(is_deepstack_layers)
    writer.add_vision_image_mean(image_mean)
    writer.add_vision_image_std(image_std)

    for idx, (src_name, outputs) in enumerate(plan):
        t = loader.load_tensor(glc_uni1_tensors[src_name])
        for gname, xform, out_shape, qt in outputs:
            if xform == "patch_conv_t0":
                sub = t[:, :, 0, :, :]
            elif xform == "patch_conv_t1":
                sub = t[:, :, 1, :, :]
            else:
                sub = t
            if tuple(sub.shape) != out_shape:
                raise ValueError(f"Shape mismatch for {gname}: expected {out_shape}, got {tuple(sub.shape)}")
            if qt == GGMLQuantizationType.BF16:
                arr = np.ascontiguousarray(sub.detach().cpu().to(torch.bfloat16).view(torch.uint16).numpy())
                writer.add_tensor(gname, arr, raw_dtype=GGMLQuantizationType.BF16)
            elif qt == GGMLQuantizationType.F32:
                arr = np.ascontiguousarray(sub.detach().cpu().float().numpy(), dtype=np.float32)
                writer.add_tensor(gname, arr, raw_dtype=GGMLQuantizationType.F32)
            else:
                raise ValueError(f"Unsupported mmproj qtype: {qt}")
        if (idx + 1) % 100 == 0 or (idx + 1) == len(plan):
            print(f"[export] Decoded vision mmproj tensors: {idx + 1}/{len(plan)}")

    print(f"[export] Writing {out_path} ...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    summary["actual_bytes"] = out_path.stat().st_size
    return summary


# ---------------------------------------------------------------------------
# Expected tensor completeness check against qwen35.cpp
# ---------------------------------------------------------------------------

def expected_qwen35_tensors(text_cfg: Mapping[str, Any], include_mtp: bool) -> set[str]:
    n_layer = int(text_cfg["num_hidden_layers"])
    n_mtp = int(text_cfg.get("mtp_num_hidden_layers", 0)) if include_mtp else 0
    layer_types = text_cfg.get("layer_types")
    full_interval = int(text_cfg.get("full_attention_interval", 4))

    exp: set[str] = {"token_embd.weight", "output_norm.weight", "output.weight"}
    for il in range(n_layer):
        is_recr = (
            layer_types[il] == "linear_attention"
            if isinstance(layer_types, list) and len(layer_types) == n_layer
            else ((il + 1) % full_interval != 0)
        )
        exp.add(f"blk.{il}.attn_norm.weight")
        exp.add(f"blk.{il}.post_attention_norm.weight")
        exp.add(f"blk.{il}.ffn_gate.weight")
        exp.add(f"blk.{il}.ffn_up.weight")
        exp.add(f"blk.{il}.ffn_down.weight")
        if is_recr:
            exp.update({
                f"blk.{il}.attn_qkv.weight",
                f"blk.{il}.attn_gate.weight",
                f"blk.{il}.ssm_conv1d.weight",
                f"blk.{il}.ssm_dt.bias",
                f"blk.{il}.ssm_a",
                f"blk.{il}.ssm_beta.weight",
                f"blk.{il}.ssm_alpha.weight",
                f"blk.{il}.ssm_norm.weight",
                f"blk.{il}.ssm_out.weight",
            })
        else:
            exp.update({
                f"blk.{il}.attn_q.weight",
                f"blk.{il}.attn_k.weight",
                f"blk.{il}.attn_v.weight",
                f"blk.{il}.attn_output.weight",
                f"blk.{il}.attn_q_norm.weight",
                f"blk.{il}.attn_k_norm.weight",
            })
    for m_idx in range(n_mtp):
        il = n_layer + m_idx
        exp.update({
            f"blk.{il}.attn_norm.weight",
            f"blk.{il}.post_attention_norm.weight",
            f"blk.{il}.attn_q.weight",
            f"blk.{il}.attn_k.weight",
            f"blk.{il}.attn_v.weight",
            f"blk.{il}.attn_output.weight",
            f"blk.{il}.attn_q_norm.weight",
            f"blk.{il}.attn_k_norm.weight",
            f"blk.{il}.ffn_gate.weight",
            f"blk.{il}.ffn_up.weight",
            f"blk.{il}.ffn_down.weight",
            f"blk.{il}.nextn.eh_proj.weight",
            f"blk.{il}.nextn.enorm.weight",
            f"blk.{il}.nextn.hnorm.weight",
            f"blk.{il}.nextn.shared_head_norm.weight",
        })
    return exp


# ---------------------------------------------------------------------------
# Main export orchestration
# ---------------------------------------------------------------------------

def parse_qtype(name: str) -> GGMLQuantizationType:
    mapping = {
        "q4_k": GGMLQuantizationType.Q4_K,
        "q8_0": GGMLQuantizationType.Q8_0,
        "q4_0": GGMLQuantizationType.Q4_0,
        "f16":  GGMLQuantizationType.F16,
        "f32":  GGMLQuantizationType.F32,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise argparse.ArgumentTypeError(f"Unsupported qtype {name!r}; expected one of {sorted(mapping)}")
    return mapping[key]


def export_model(args: argparse.Namespace) -> None:
    t0 = time.time()
    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    model_gguf = out_dir / args.model_filename
    lora_gguf = out_dir / args.lora_filename
    mmproj_gguf = out_dir / args.mmproj_filename
    do_mmproj = bool(args.export_mmproj or args.mmproj_only)

    with open(model_dir / "config.json", "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    text_cfg = cfg.get("text_config") or cfg
    n_layer = int(text_cfg["num_hidden_layers"])
    vocab_size = int(text_cfg["vocab_size"])
    num_k_heads = int(text_cfg["linear_num_key_heads"])
    num_v_heads = int(text_cfg["linear_num_value_heads"])
    head_k_dim = int(text_cfg["linear_key_head_dim"])
    head_v_dim = int(text_cfg["linear_value_head_dim"])

    vocab_qtype = parse_qtype(args.vocab_qtype)
    dense_proj_qtype = parse_qtype(args.dense_proj_qtype)
    include_mtp = not args.no_mtp

    decode_glcu = None if args.dry_run else _import_glcu_decoder(Path(args.georefine_repo) if args.georefine_repo else None)
    loader = LazyFocalSafetensors(model_dir, decode_glcu=decode_glcu, verify_sha256=args.verify_sha256)
    pt = loader.payload_tree

    e8_linears: dict[str, Any] = pt.get("e8_linears") or {}
    int8_tensors: dict[str, Any] = pt.get("int8_tensors") or {}
    hub_mixed_vocab: dict[str, Any] = pt.get("hub_mixed_vocab") or {}
    dense_small: dict[str, Any] = pt.get("dense_small") or {}
    lowrank_adapters: dict[str, Any] = pt.get("lowrank_adapters") or {}
    glc_uni1_tensors: dict[str, Any] = pt.get("glc_uni1_tensors") or {}

    if args.mmproj_only:
        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
        mmproj_info = export_mmproj_gguf(
            glc_uni1_tensors,
            loader,
            model_dir,
            mmproj_gguf,
            cfg=cfg,
            model_name=args.model_name,
            dry_run=args.dry_run,
        )
        print(f"[export] mmproj    : {mmproj_gguf} ({mmproj_info['source_count']} source -> "
              f"{mmproj_info['gguf_count']} GGUF tensors, {mmproj_info['est_bytes'] / (1024 ** 2):.2f} MiB, "
              f"dtypes={mmproj_info['counts_by_qtype']})")
        if args.dry_run:
            print(f"[export] Dry-run mmproj check PASSED in {time.time() - t0:.2f}s.")
        else:
            print(f"[export] DONE mmproj in {time.time() - t0:.1f}s -> {mmproj_gguf} "
                  f"({mmproj_info['actual_bytes'] / (1024 ** 2):.2f} MiB)")
        loader.close()
        return

    # 1. Plan all tensors & rotation lists (fail-closed validation before writing a single byte)
    hadamard_5120_names: list[str] = []
    kronecker_names: list[str] = []
    planned_gguf_names: set[str] = set()
    est_bytes_by_qtype: dict[str, int] = {}
    counts_by_qtype: dict[str, int] = {}

    def _record_plan(gname: str, qtype: GGMLQuantizationType, shape: tuple[int, ...]) -> None:
        if gname in planned_gguf_names:
            raise ValueError(f"Duplicate GGUF tensor name: {gname}")
        planned_gguf_names.add(gname)
        bs, ts = gguf.GGML_QUANT_SIZES[qtype]
        nbytes = (math.prod(shape) // bs) * ts
        est_bytes_by_qtype[qtype.name] = est_bytes_by_qtype.get(qtype.name, 0) + nbytes
        counts_by_qtype[qtype.name] = counts_by_qtype.get(qtype.name, 0) + 1

    # Vocab
    vocab_plan: list[tuple[str, str]] = []
    for src_name, gname in (
        ("model.language_model.embed_tokens.weight", "token_embd.weight"),
        ("lm_head.weight", "output.weight"),
    ):
        if src_name not in hub_mixed_vocab:
            raise ValueError(f"Missing expected hub_mixed_vocab entry: {src_name}")
        shape = tuple(int(d) for d in hub_mixed_vocab[src_name]["shape"])
        _record_plan(gname, vocab_qtype, shape)
        vocab_plan.append((src_name, gname))

    # E8 linears
    e8_plan: list[tuple[str, str, str]] = []
    for src_name in sorted(e8_linears.keys()):
        if not include_mtp and is_mtp_key(src_name):
            continue
        entry = e8_linears[src_name]
        gname, _, kind = map_e8_name_to_gguf(src_name, n_layer)
        M, N = int(entry["shape"][0]), int(entry["shape"][1])
        bits = int(entry["bits"])
        is_2s = bool(entry.get("two_stage", False)) or ("packed_tiles_res" in entry)
        if is_2s:
            qt = GGMLQuantizationType.GEOREFINE_E8_12B_2S
        elif bits == 13:
            qt = GGMLQuantizationType.GEOREFINE_E8_13B
        elif bits == 14:
            qt = GGMLQuantizationType.GEOREFINE_E8_14B
        else:
            raise ValueError(f"Unsupported E8 config for {src_name}: bits={bits}, two_stage={is_2s}")
        _record_plan(gname, qt, (M, N))
        e8_plan.append((src_name, gname, kind))

        rotated = bool(entry.get("rotated", not is_mtp_key(src_name)))
        if rotated:
            if N == 5120:
                hadamard_5120_names.append(gname)
            elif N in (6144, 17408):
                kronecker_names.append(gname)
            else:
                raise ValueError(f"Unsupported rotated in_dim={N} for {src_name} -> {gname}")

    # INT8 tensors -> Q8_0
    int8_plan: list[tuple[str, str]] = []
    for src_name in sorted(int8_tensors.keys()):
        if not include_mtp and is_mtp_key(src_name):
            continue
        gname, _ = map_int8_name_to_gguf(src_name, n_layer)
        shape = tuple(int(d) for d in int8_tensors[src_name]["shape"])
        _record_plan(gname, GGMLQuantizationType.Q8_0, shape)
        int8_plan.append((src_name, gname))

    # Dense small
    dense_plan: list[tuple[str, str, str]] = []
    for src_name in sorted(dense_small.keys()):
        if not include_mtp and is_mtp_key(src_name):
            continue
        gname, xform = map_dense_small_to_gguf(src_name, n_layer)
        node = dense_small[src_name]
        raw_shape = tuple(int(d) for d in node["shape"])
        out_shape = (raw_shape[0], raw_shape[2]) if xform == "ssm_conv1d" and len(raw_shape) == 3 else raw_shape
        qt = dense_proj_qtype if xform == "ssm_proj_v" else GGMLQuantizationType.F32
        _record_plan(gname, qt, out_shape)
        dense_plan.append((src_name, gname, xform))

    # Completeness verification against qwen35.cpp
    expected = expected_qwen35_tensors(text_cfg, include_mtp=include_mtp)
    missing = sorted(expected - planned_gguf_names)
    extra = sorted(planned_gguf_names - expected)
    if missing or extra:
        raise RuntimeError(
            f"GGUF tensor set mismatch vs qwen35.cpp! missing={missing[:10]} ({len(missing)}), "
            f"extra={extra[:10]} ({len(extra)})"
        )

    total_est_bytes = sum(est_bytes_by_qtype.values())
    print(f"[export] Model dir : {model_dir}")
    print(f"[export] Out model : {model_gguf} (include_mtp={include_mtp}, vocab={vocab_qtype.name}, ssm_ab={dense_proj_qtype.name})")
    print(f"[export] Tensors   : {len(planned_gguf_names)} verified against qwen35.cpp (0 missing, 0 extra)")
    for qn in sorted(counts_by_qtype):
        gb = est_bytes_by_qtype[qn] / (1024 ** 3)
        print(f"           {qn:22s}: {counts_by_qtype[qn]:4d} tensors  ({gb:6.3f} GiB)")
    print(f"           {'TOTAL DATA':22s}: {len(planned_gguf_names):4d} tensors  ({total_est_bytes / (1024 ** 3):6.3f} GiB)")
    print(f"[export] Rotations : prism.hadamard (5120) = {len(hadamard_5120_names)}, "
          f"georefine.focal.kronecker (6144/17408) = {len(kronecker_names)}, gdn_v_grouped = True")

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Precompute GDN V-head permutations BEFORE LoRA + main GGUF export so BOTH share exact 3:1 GDN coordinates!
    v_perm_full = gdn_v_row_permutation(num_k_heads, num_v_heads, head_v_dim)  # 6144
    v_perm_1d = gdn_v_row_permutation(num_k_heads, num_v_heads, 1)             # 48
    qk_dim = head_k_dim * num_k_heads * 2                                      # 4096
    qkv_perm = np.concatenate([np.arange(qk_dim, dtype=np.int64), qk_dim + v_perm_full])

    lora_info: dict[str, Any] = {"count": 0}
    if not args.no_lora and lowrank_adapters:
        lora_info = export_lora_gguf(
            lowrank_adapters,
            loader,
            lora_gguf,
            n_layer=n_layer,
            lora_outtype=args.lora_outtype,
            dry_run=args.dry_run,
            qkv_perm=qkv_perm,
            v_perm_full=v_perm_full,
        )
        print(f"[export] LoRA      : {lora_gguf} ({lora_info['count']} adapters, "
              f"alpha={lora_info.get('alpha')}, {lora_info['est_bytes'] / (1024 ** 2):.2f} MiB)")

    if do_mmproj:
        mmproj_info = export_mmproj_gguf(
            glc_uni1_tensors,
            loader,
            model_dir,
            mmproj_gguf,
            cfg=cfg,
            model_name=args.model_name,
            dry_run=args.dry_run,
        )
        print(f"[export] mmproj    : {mmproj_gguf} ({mmproj_info['source_count']} source -> "
              f"{mmproj_info['gguf_count']} GGUF tensors, {mmproj_info['est_bytes'] / (1024 ** 2):.2f} MiB, "
              f"dtypes={mmproj_info['counts_by_qtype']})")

    if args.dry_run:
        print(f"[export] Dry-run manifest check PASSED in {time.time() - t0:.2f}s.")
        loader.close()
        return

    # 2. Write main GGUF
    writer = GGUFWriter(path=model_gguf, arch="qwen35")
    write_qwen35_metadata(
        writer,
        text_cfg,
        model_name=args.model_name,
        include_mtp=include_mtp,
        hadamard_5120_names=hadamard_5120_names,
        kronecker_names=kronecker_names,
    )
    write_qwen35_vocab(writer, model_dir, vocab_size=vocab_size)

    # Add vocab tensors (quantized from hub_mixed_vocab)
    for src_name, gname in vocab_plan:
        print(f"[export] Packing {gname} ({vocab_qtype.name}) from hub_mixed_vocab...")
        w_f32 = unpack_hub_mixed_vocab(hub_mixed_vocab[src_name], loader)
        q_arr = quantize_2d_chunked(w_f32, vocab_qtype)
        writer.add_tensor(gname, q_arr, raw_dtype=vocab_qtype)
        del w_f32

    # Add E8 tensors (zero re-quantization direct block packing!)
    for idx, (src_name, gname, kind) in enumerate(e8_plan):
        entry = e8_linears[src_name]
        row_perm: np.ndarray | None = None
        if kind == "linear_attn.in_proj_qkv":
            row_perm = qkv_perm
        elif kind == "linear_attn.in_proj_z":
            row_perm = v_perm_full
        packed_bytes, qtype, logical_shape = pack_e8_blocks(entry, loader, row_perm=row_perm)
        writer.add_tensor(gname, packed_bytes, raw_dtype=qtype)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(e8_plan):
            print(f"[export] Packed E8 tensors: {idx + 1}/{len(e8_plan)}")

    # Add INT8 tensors -> Q8_0
    for src_name, gname in int8_plan:
        w_f32 = unpack_int8(int8_tensors[src_name], loader).numpy()
        q_arr = quantize_2d_chunked(w_f32, GGMLQuantizationType.Q8_0)
        writer.add_tensor(gname, q_arr, raw_dtype=GGMLQuantizationType.Q8_0)

    # Add dense_small tensors with exact Qwen3.5 transforms
    for src_name, gname, xform in dense_plan:
        t_f32 = loader.load_tensor(dense_small[src_name]).float().numpy()
        if xform == "rmsnorm_plus1":
            arr = np.ascontiguousarray(t_f32 + 1.0, dtype=np.float32)
            writer.add_tensor(gname, arr, raw_dtype=GGMLQuantizationType.F32)
        elif xform == "ssm_norm_raw":
            arr = np.ascontiguousarray(t_f32, dtype=np.float32)
            writer.add_tensor(gname, arr, raw_dtype=GGMLQuantizationType.F32)
        elif xform == "ssm_a_neg_exp":
            arr = np.ascontiguousarray(-np.exp(t_f32[v_perm_1d]), dtype=np.float32)
            writer.add_tensor(gname, arr, raw_dtype=GGMLQuantizationType.F32)
        elif xform == "ssm_dt_bias":
            arr = np.ascontiguousarray(t_f32[v_perm_1d], dtype=np.float32)
            writer.add_tensor(gname, arr, raw_dtype=GGMLQuantizationType.F32)
        elif xform == "ssm_conv1d":
            squeezed = np.squeeze(t_f32)
            arr = np.ascontiguousarray(squeezed[qkv_perm], dtype=np.float32)
            writer.add_tensor(gname, arr, raw_dtype=GGMLQuantizationType.F32)
        elif xform == "ssm_proj_v":
            reordered = np.ascontiguousarray(t_f32[v_perm_1d], dtype=np.float32)
            q_arr = quantize_2d_chunked(reordered, dense_proj_qtype)
            writer.add_tensor(gname, q_arr, raw_dtype=dense_proj_qtype)
        else:
            raise ValueError(f"Unhandled dense_small transform: {xform}")

    print(f"[export] Writing {model_gguf} ...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    loader.close()

    actual_gb = model_gguf.stat().st_size / (1024 ** 3)
    print(f"[export] DONE in {time.time() - t0:.1f}s -> {model_gguf} ({actual_gb:.3f} GiB)")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export staged GeoRefine Selenite-Qwen3.8-27B-Focal safetensors directly to GGUF + LoRA GGUF."
    )
    p.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Path to staged Focal-E8 safetensors release directory.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for GGUF files.",
    )
    p.add_argument(
        "--model-filename",
        type=str,
        default="Selenite-Qwen3.8-27B-Focal.gguf",
        help="Output filename for the main model GGUF.",
    )
    p.add_argument(
        "--lora-filename",
        type=str,
        default="selenite-focal-lora.gguf",
        help="Output filename for the LoRA adapter GGUF.",
    )
    p.add_argument(
        "--export-mmproj",
        action="store_true",
        help="Export lossless BF16 Qwen3.5 vision mmproj GGUF from glc_uni1_tensors.",
    )
    p.add_argument(
        "--mmproj-only",
        action="store_true",
        help="Export only the vision mmproj GGUF (implies --export-mmproj, skips text model and LoRA).",
    )
    p.add_argument(
        "--mmproj-filename",
        type=str,
        default="mmproj-Selenite-Qwen3.8-27B-Focal-BF16.gguf",
        help="Output filename for the vision mmproj GGUF.",
    )
    p.add_argument(
        "--model-name",
        type=str,
        default="Selenite-Qwen3.8-27B-Focal",
        help="GGUF general.name metadata value.",
    )
    p.add_argument(
        "--vocab-qtype",
        type=str,
        default="q4_k",
        choices=["q4_k", "q8_0", "q4_0", "f16", "f32"],
        help="Quantization type for token_embd.weight and output.weight (default: q4_k).",
    )
    p.add_argument(
        "--dense-proj-qtype",
        type=str,
        default="f16",
        choices=["f16", "q8_0", "f32"],
        help="Storage type for GDN in_proj_a/in_proj_b (ssm_alpha/ssm_beta) (default: f16).",
    )
    p.add_argument(
        "--lora-outtype",
        type=str,
        default="f16",
        choices=["f16", "f32"],
        help="Storage dtype for LoRA adapter tensors (default: f16).",
    )
    p.add_argument(
        "--no-mtp",
        action="store_true",
        help="Exclude MTP/NextN draft head (block 64) from the exported GGUF.",
    )
    p.add_argument(
        "--no-lora",
        action="store_true",
        help="Skip exporting selenite-focal-lora.gguf.",
    )
    p.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify SHA-256 of every safetensors shard before exporting.",
    )
    p.add_argument(
        "--georefine-repo",
        type=str,
        default=None,
        help="Optional path to attention repo containing experiments/georefine/_glc_universal.py.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, tensor mappings, and rotation metadata without writing GGUF files.",
    )
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    export_model(args)


if __name__ == "__main__":
    main()
