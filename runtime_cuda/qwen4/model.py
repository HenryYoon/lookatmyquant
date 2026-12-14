"""High-efficiency PyTorch / NVIDIA CUDA inference engine for LookAtMyQuant `qwen4-packed-1`
and `qwen4-packed-1-split` models.

Performance architecture (zero accuracy compromise, bit-exact CPU fallback for tests):
  - Warp-shuffle CUDA Stockham FWHT (`runtime_cuda.inkling.rht.rht`) instead of slow Kronecker PyTorch RHT
  - Fused Split-K `DenseStageGEMV` across `QKV+Z`, `Q+K+V`, `shared gate+up`, `PLE key+value`, `hc_dn/up`,
    and the 248K-row bucketed `lm_head`
  - Zero-sync single-launch `MoESideGEMV` + batched warp-shuffle FWHT for all 8 active experts on whole-RAM builds
    (eliminating 40 GPU-CPU router syncs and 640 Python expert loops per token)
  - 3-kernel fused Triton GatedDeltaNet single-token decode (`output_gate_type="sigmoid"`)
  - Static pre-allocated KV + QSA compressed-group + GDN + PLE caches (zero `torch.cat` decode allocs)
  - Full-step `torch.cuda.CUDAGraph` single-stream decode and speculative verify
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import weakref
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_pt

from .. import open_model as open_model
from ..format_metadata import CUSTOM_RTR_FORMATS
from ..inkling.formats import (
    decode_lm,
    decode_nvfp4,
    decode_trellis,
    rht_in as _ref_rht_in,
    rht_out as _ref_rht_out,
)
from .codec import (
    ColdExpertBlobStore,
    GpuPromoteBudget,
    ID_TO_FMT,
    PLETableReader,
    Qwen4Config,
    SplitRouters,
    compute_qwen4_ngram_ids_np,
    expert_lut_overrides,
    expert_slab_formats,
    h16_matrix_np,
    is_rtr_fmt,
    normalize_qwen4_kv,
    qwen4_drafter_format,
    resolve_ple_table_dir,
    rtr_wpr,
    unpack_signs_np,
)
from .embedding import StreamingEmbedding
from runtime_mlx.vision_common import IMAGE_TOKEN_ID
from .triton_kernels import (
    HAS_TRITON,
    HOST_Q8_RING_CAP,
    HOST_Q8_RING_MARGIN,
    fused_hc_combine,
    fused_hc_mix_and_inj,
    fused_qwen4_deltanet_decode_bt1,
    fused_qwen4_deltanet_prefill,
    fused_qwen4_deltanet_verify_tk,
    fused_qwen4_rms_norm,
    fused_silu_div,
    fused_swiglu_split,
    int8_row_gemv,
    probe_cuda_uva,
    write_kv_q8_uva,
)

if TYPE_CHECKING:
    from .mtp import Qwen4NativeMTPCacheCUDA, Qwen4NativeMTPCUDA


def _fast_rht_in(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Warp-shuffle CUDA FWHT on GPU; bit-exact PyTorch fallback on CPU (supports `[T, n]` and `[S, T, n]`)."""
    if x.is_cuda:
        from ..inkling.rht import rht as _cuda_rht
        return _cuda_rht(x, signs, False)
    if x.ndim == 3 and signs.ndim == 2 and signs.shape[0] == x.shape[0]:
        return torch.stack([_ref_rht_in(x[i], signs[i]) for i in range(x.shape[0])], dim=0)
    return _ref_rht_in(x, signs)


def _fast_rht_out(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Warp-shuffle CUDA FWHT on GPU; bit-exact PyTorch fallback on CPU (supports `[T, n]` and `[S, T, n]`)."""
    if x.is_cuda:
        from ..inkling.rht import rht as _cuda_rht
        return _cuda_rht(x, signs, True)
    if x.ndim == 3 and signs.ndim == 2 and signs.shape[0] == x.shape[0]:
        return torch.stack([_ref_rht_out(x[i], signs[i]) for i in range(x.shape[0])], dim=0)
    return _ref_rht_out(x, signs)


def _can_use_dense_stage(fmt: str, n: int, device: torch.device) -> bool:
    if device.type != "cuda" or fmt in ("fp16", "nvfp4r", "int8"):
        return False
    if is_rtr_fmt(fmt):
        try:
            return rtr_wpr(n, fmt) > 0
        except ValueError:
            return False
    from ..inkling.gemv import _chunk
    k, _, _, _, ch = _chunk(fmt)
    return (n * k) % 32 == 0 and (n % ch) == 0


def qwen4_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, group_size: int | None = None) -> torch.Tensor:
    if torch.is_grad_enabled() and x.requires_grad:
        groups = x.float().reshape(*x.shape[:-1], -1, group_size or x.shape[-1])
        norm = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + eps)
        return (norm.reshape_as(x) * (1.0 + weight.float())).to(x.dtype)
    return fused_qwen4_rms_norm(x, weight, eps=eps, group_size=group_size)


def qwen4_rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, activation: str = "sigmoid") -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(dt) * weight
    g = torch.sigmoid(gate.float()) if activation == "sigmoid" else F.silu(gate.float())
    return (out.float() * g).to(dt)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_partial_rope(q: torch.Tensor, k: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    rd = c.shape[-1]
    qr, qn = q[..., :rd], q[..., rd:]
    q_out = torch.cat(((qr * c) + (_rotate_half(qr) * s), qn), dim=-1)
    if k is None:
        return q_out
    kr, kn = k[..., :rd], k[..., rd:]
    k_out = torch.cat(((kr * c) + (_rotate_half(kr) * s), kn), dim=-1)
    return q_out, k_out


_H16_CACHE: dict[str, torch.Tensor] = {}


def _h16_dev(device: torch.device) -> torch.Tensor:
    k = str(device)
    t = _H16_CACHE.get(k)
    if t is None:
        t = torch.from_numpy(h16_matrix_np()).to(device)
        _H16_CACHE[k] = t
    return t


def _block16_rht_in(x: torch.Tensor, s_blk: torch.Tensor) -> torch.Tensor:
    """Apply 16-element block Hadamard `x_blk @ R_blk.T` where `R_blk = H_16 @ diag(s_blk) / 4`."""
    orig = x.shape
    H16 = _h16_dev(x.device)
    if s_blk.ndim == 2:
        # Batched per-row s_blk: x [S, n], s_blk [S, 16]
        xb = x.float().reshape(orig[0], orig[-1] // 16, 16) * s_blk.float()[:, None, :]
    else:
        xb = x.float().reshape(-1, orig[-1] // 16, 16) * s_blk.float()[None, None, :]
    return torch.matmul(xb, H16.T).reshape(orig)


def _dense_rows(x, weight):
    # CPU BLAS uses different reduction trees for GEMV and GEMM. A verify
    # block must round each packed projection just as single-token decode does.
    if x.device.type == "cpu" and 2 <= x.shape[0] <= 6:
        return torch.cat([F.linear(row, weight) for row in x.split(1)])
    return F.linear(x, weight)


def _packed_grad_input(grad, dtype, fmt, m, n, codes, scales, lut, s_in=None, s_out=None,
                       block_scales=None, outer=None, s_blk=None):
    """Transpose a frozen projection. Only the current matrix is decoded, in its stored basis."""
    dy = grad.reshape(-1, m).float()
    if fmt == "fp16":
        dx = dy @ codes.to(dtype).float()
    elif fmt == "int8":
        dx = dy @ (codes.float() * scales.float()[:, None])
    elif fmt == "nvfp4r":
        dx = dy @ decode_nvfp4(codes, block_scales, outer)
        dx = (dx.reshape(-1, n // 16, 16) @ _h16_dev(dx.device)) * s_blk.reshape(-1, 1, 16)
    else:
        if s_out is not None:
            dy = _fast_rht_in(dy, s_out)
        if is_rtr_fmt(fmt):
            dx = dy @ decode_trellis(codes, scales, lut, n, fmt)
        else:
            dx = dy @ decode_lm(codes, scales, lut, m, n, int(fmt[2:]))
        if s_in is not None:
            dx = _fast_rht_out(dx, s_in)
    return dx.reshape(*grad.shape[:-1], n)


class _PackedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fmt, codes, scales, lut, m, n, s_in, s_out, block_scales, outer, s_blk, stage, pre_rotated):
        ctx.meta = (x.dtype, fmt, m, n)
        ctx.save_for_backward(codes, scales, lut, None if pre_rotated else s_in, s_out, block_scales, outer, s_blk)
        # Function.forward runs without grad, so the regular fast path does not retain its decode.
        return _packed_matvec_or_matmul(
            x, fmt, codes, scales, lut, m, n, s_in, s_out, block_scales, outer, s_blk, stage, pre_rotated,
        )

    @staticmethod
    def backward(ctx, grad):
        dx = _packed_grad_input(grad, *ctx.meta, *ctx.saved_tensors)
        return (dx.to(ctx.meta[0]),) + (None,) * (len(ctx.needs_input_grad) - 1)


def _packed_matvec_or_matmul(
    x: torch.Tensor,
    fmt: str,
    codes: torch.Tensor,
    scales: torch.Tensor | None,
    lut: torch.Tensor | None,
    m: int,
    n: int,
    s_in: torch.Tensor | None = None,
    s_out: torch.Tensor | None = None,
    block_scales: torch.Tensor | None = None,
    outer: torch.Tensor | None = None,
    s_blk: torch.Tensor | None = None,
    dense_stage: Any = None,
    pre_rotated: bool = False,
) -> torch.Tensor:
    """Compute `x @ W.T` for a single packed matrix (`x`: `[..., n]`), using Split-K DenseStageGEMV on CUDA decode."""
    if torch.is_grad_enabled() and x.requires_grad:
        return _PackedMatmul.apply(
            x, fmt, codes, scales, lut, m, n, s_in, s_out, block_scales, outer, s_blk, dense_stage, pre_rotated,
        )
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, n)
    T = x2.shape[0]
    out_dtype = x.dtype

    if fmt == "fp16":
        return _dense_rows(x2, codes.to(x2.dtype)).reshape(*orig_shape, m)

    if fmt == "int8":
        return int8_row_gemv(x, codes, scales)

    if fmt == "nvfp4r":
        xr = _block16_rht_in(x2, s_blk)
        if x.is_cuda and T <= 6:
            from ..inkling.gemv import nvfp4_gemv
            eids = torch.zeros(T, dtype=torch.int32, device=x.device)
            y = nvfp4_gemv(xr, codes.unsqueeze(0), block_scales.unsqueeze(0), outer.reshape(1), m, n, eids)
            return y.to(out_dtype).reshape(*orig_shape, m)
        W = decode_nvfp4(codes, block_scales, outer)
        return _dense_rows(xr, W).to(out_dtype).reshape(*orig_shape, m)

    xr = x2 if pre_rotated else _fast_rht_in(x2, s_in)
    if x.is_cuda and T <= 6:
        if dense_stage is not None:
            if T == 1:
                y = dense_stage(xr).unsqueeze(0)
            else:
                y = dense_stage(xr.unsqueeze(0))
        else:
            from ..inkling.gemv import packed_gemv
            y = packed_gemv(xr, codes, scales, fmt, m, n, lut)
    elif x.is_cuda and fmt in CUSTOM_RTR_FORMATS:
        # Prefill decodes straight into tensor-core tiles, including large vocabulary buckets.
        from ..inkling.triton_kernels import packed_matmul
        y = packed_matmul(xr, codes, scales, fmt, m, n, lut=lut)
    else:
        if is_rtr_fmt(fmt):
            W = decode_trellis(codes, scales, lut, n, fmt)
        else:
            W = decode_lm(codes, scales, lut, m, n, int(fmt[2:]))
        y = _dense_rows(xr.float(), W)

    if s_out is not None:
        y = _fast_rht_out(y, s_out)
    return y.to(out_dtype).reshape(*orig_shape, m)


class PackedQwen4Linear:
    """One quantized dense linear projection with automatic Split-K `DenseStageGEMV` + Stage 4 LoRA/row_scale."""

    def __init__(
        self,
        fmt: str,
        shape: tuple[int, int],
        tensors: dict[str, torch.Tensor],
        luts: dict[str, torch.Tensor],
        device: torch.device,
        lora_A: torch.Tensor | None = None,
        lora_B: torch.Tensor | None = None,
        row_scale: torch.Tensor | None = None,
    ):
        self.fmt = fmt
        self.m, self.n = int(shape[0]), int(shape[1])
        self.lut = tensors["lut"].to(device).contiguous() if "lut" in tensors else luts.get(fmt)
        self.codes = tensors["dense" if fmt == "fp16" else "codes"].to(device).contiguous()
        self.device = self.codes.device
        self.trainable: Callable[[torch.Tensor], torch.Tensor] | None = None
        self.user_loras: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.scales = tensors["scales"].to(device).contiguous() if "scales" in tensors else None
        self.s_in = tensors["s_in"].to(device=device, dtype=torch.float32).contiguous() if "s_in" in tensors else None
        self.s_out = tensors["s_out"].to(device=device, dtype=torch.float32).contiguous() if "s_out" in tensors else None
        self.block_scales = tensors["block_scales"].to(device).contiguous() if "block_scales" in tensors else None
        self.outer = tensors["outer"].to(device).contiguous() if "outer" in tensors else None
        self.s_blk = tensors["s_blk"].to(device=device, dtype=torch.float32).contiguous() if "s_blk" in tensors else None
        self.lora_A = lora_A.to(device=device, dtype=torch.float32).contiguous() if lora_A is not None else None
        self.lora_B = lora_B.to(device=device, dtype=torch.float32).contiguous() if lora_B is not None else None
        self.row_scale = row_scale.to(device=device, dtype=torch.float32).contiguous() if row_scale is not None else None

        self._stage = None
        if _can_use_dense_stage(fmt, self.n, device):
            from ..inkling.gemv import DenseStageGEMV
            self._stage = DenseStageGEMV([(fmt, self.m, self.codes, self.scales, self.lut)], self.n, [0])

    def _post(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.row_scale is not None:
            y = (y.float() * self.row_scale).to(x.dtype)
        if self.lora_A is not None and self.lora_B is not None:
            dx = F.linear(x.float(), self.lora_A)
            y = y + F.linear(dx, self.lora_B).to(x.dtype)
        for a, b in self.user_loras:
            y = y + F.linear(F.linear(x.float(), a), b).to(x.dtype)
        return y

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.trainable(x) if self.trainable is not None else self.base_forward(x)

    def base_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the base, steering and inference adapters without re-entering a training wrapper."""
        y = _packed_matvec_or_matmul(
            x, self.fmt, self.codes, self.scales, self.lut, self.m, self.n,
            s_in=self.s_in, s_out=self.s_out,
            block_scales=self.block_scales, outer=self.outer, s_blk=self.s_blk,
            dense_stage=self._stage,
        )
        return self._post(y, x)


class FusedPackedStage:
    """Fuses 2..8 `PackedQwen4Linear` modules sharing identical input width `n` into ONE CUDA `DenseStageGEMV` launch."""

    def __init__(self, linears: list[PackedQwen4Linear], device: torch.device):
        self.linears = linears
        self.n = linears[0].n
        self.can_fuse = (
            device.type == "cuda"
            and 2 <= len(linears) <= 8
            and all(_can_use_dense_stage(L.fmt, L.n, device) and L.n == self.n for L in linears)
        )
        if self.can_fuse:
            from ..inkling.gemv import DenseStageGEMV
            mats = [(L.fmt, L.m, L.codes, L.scales, L.lut) for L in linears]
            self.stage = DenseStageGEMV(mats, self.n, list(range(len(linears))))
            self.s_in_stack = torch.stack([L.s_in for L in linears], dim=0).contiguous()
            self.all_same_m_rot = (
                len({L.m for L in linears}) == 1
                and all(L.s_out is not None for L in linears)
            )
            self.s_out_stack = torch.stack([L.s_out for L in linears], dim=0).contiguous() if self.all_same_m_rot else None
        else:
            self.stage = None
            self.s_in_stack = None
            self.all_same_m_rot = False
            self.s_out_stack = None

    def __call__(self, x: torch.Tensor) -> list[torch.Tensor]:
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.n)
        T = int(x2.shape[0])
        if (not self.can_fuse or not x.is_cuda or T > 6
                or (torch.is_grad_enabled() and x.requires_grad)
                or any(linear.trainable is not None for linear in self.linears)):
            return [L(x) for L in self.linears]

        n_mats = len(self.linears)
        x_exp = x2.unsqueeze(0).expand(n_mats, T, self.n)
        xr = _fast_rht_in(x_exp, self.s_in_stack)  # [n_mats, T, n]
        y_all = self.stage(xr[:, 0, :] if T == 1 else xr)  # [total] or [T, total]
        if self.all_same_m_rot:
            m0 = self.linears[0].m
            yr = y_all.view(n_mats, 1, m0) if T == 1 else y_all.view(T, n_mats, m0).transpose(0, 1)
            yr = _fast_rht_out(yr, self.s_out_stack)  # [n_mats, T, m0]
            outs = []
            for idx, L in enumerate(self.linears):
                yi = yr[idx].to(x.dtype).reshape(*orig, L.m)
                outs.append(L._post(yi, x))
            return outs

        parts = self.stage.split(y_all)
        outs = []
        for p, L in zip(parts, self.linears):
            p2 = p.unsqueeze(0) if T == 1 else p
            if L.s_out is not None:
                p2 = _fast_rht_out(p2, L.s_out)
            yi = p2.to(x.dtype).reshape(*orig, L.m)
            outs.append(L._post(yi, x))
        return outs


class PackedQwen4Embed:
    """Stream untouched 16-bit embeddings, keeping quantized buckets on the CPU."""

    def __init__(self, packed_dir: Path, luts: dict[str, torch.Tensor], device: torch.device):
        self.meta = json.loads((packed_dir / "embed_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts = luts
        self.device = device
        self._dev_row_cache: dict[int, torch.Tensor] = {}
        path = packed_dir / "embed_packed.safetensors"
        self._stream = StreamingEmbedding.open_if_dense(path, self.meta)
        if self._stream is not None:
            return
        st = st_load_pt(str(path))
        self.row_to_bucket = st["row_to_bucket"].numpy().copy()
        self.row_to_local = st["row_to_local"].numpy().copy()
        self.luts_cpu = {k: v.cpu().clone() for k, v in luts.items()}
        self.buckets: list[dict[str, Any]] = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            d: dict[str, Any] = {"fmt": fmt}
            # Eagerly copy out of safetensors mmap into RAM (~180 MB) to eliminate lazy page-fault stalls during decode/draft
            if fmt == "fp16":
                d["dense"] = st[f"b{kb}.dense"].clone()
            else:
                d["codes"] = st[f"b{kb}.codes"].clone()
                d["scales"] = st[f"b{kb}.scales"].clone()
                d["s_in"] = st[f"b{kb}.s_in"].clone()
                key = f"b{kb}.lut"
                d["lut"] = st[key].clone() if key in st else self.luts_cpu[fmt]
            self.buckets.append(d)

    def close(self) -> None:
        self._dev_row_cache.clear()
        if self._stream is not None:
            self._stream.close()

    def lookup_token_dev(self, token_id: int) -> torch.Tensor:
        """Return cached `[1, 1, D]` bfloat16 embedding on `self.device` (LRU cap 4096 rows <= 16 MB)."""
        tid = int(token_id)
        hit = self._dev_row_cache.get(tid)
        if hit is not None:
            return hit
        row = self.lookup_cpu(np.array([[tid]], dtype=np.int64)).to(self.device)
        if len(self._dev_row_cache) >= 4096:
            self._dev_row_cache.clear()
        self._dev_row_cache[tid] = row
        return row

    def lookup(self, ids_np: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Decode rows on the CPU, preserving the stored precision of dense 16-bit embeddings."""
        ids_np = ids_np.detach().cpu().numpy() if isinstance(ids_np, torch.Tensor) else np.asarray(ids_np)
        if self._stream is not None:
            return torch.from_numpy(self._stream.lookup(ids_np))
        flat = ids_np.reshape(-1)
        out = torch.empty((len(flat), self.D), dtype=torch.bfloat16)
        b_ids = self.row_to_bucket[flat]
        locs = self.row_to_local[flat]
        for kb in np.unique(b_ids):
            mask = b_ids == kb
            pos = np.flatnonzero(mask)
            loc_t = torch.from_numpy(locs[mask].astype(np.int64))
            bk = self.buckets[int(kb)]
            fmt = bk["fmt"]
            if fmt == "fp16":
                out[pos] = bk["dense"][loc_t].to(torch.bfloat16)
            else:
                c = bk["codes"][loc_t]
                s = bk["scales"][loc_t]
                if is_rtr_fmt(fmt):
                    Q = decode_trellis(c, s, bk["lut"], self.D, fmt)
                else:
                    Q = decode_lm(c, s, bk["lut"], len(pos), self.D, int(fmt[2:]))
                W = _ref_rht_out(Q, bk["s_in"])
                out[pos] = W.to(torch.bfloat16)
        return out.reshape(*ids_np.shape, self.D)

    def lookup_cpu(self, ids_np: np.ndarray) -> torch.Tensor:
        """Return BF16 model activations without touching CUDA."""
        return self.lookup(ids_np).to(torch.bfloat16)

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_np = input_ids.detach().cpu().numpy().astype(np.int64)
        return self.lookup_cpu(ids_np).to(self.device)


class _PackedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, head):
        ctx.head, ctx.dtype = head, x.dtype
        return head(x)

    @staticmethod
    def backward(ctx, grad):
        head = ctx.head
        dx = grad.new_zeros((*grad.shape[:-1], head.D), dtype=torch.float32)
        for rows, fmt, codes, scales, lut, signs in head._row_blocks():
            dy = grad.index_select(-1, rows)
            dx.add_(_packed_grad_input(dy, ctx.dtype, fmt, rows.numel(), head.D, codes, scales, lut, signs))
        return dx.to(ctx.dtype), None


class PackedQwen4LMHead:
    """Bucketed quantized output head (`head_packed.safetensors`) fused into <=2 CUDA `DenseStageGEMV` launches."""

    def __init__(self, packed_dir: Path, luts: dict[str, torch.Tensor], device: torch.device):
        self.meta = json.loads((packed_dir / "head_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts = luts
        self.device = device
        st = st_load_pt(str(packed_dir / "head_packed.safetensors"))
        self.buckets: list[dict[str, Any]] = []
        order_parts = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            rows_t = st[f"b{kb}.rows"].to(device=device, dtype=torch.long)
            order_parts.append(st[f"b{kb}.rows"].numpy().astype(np.int64))
            d: dict[str, Any] = {"fmt": fmt, "rows": rows_t, "m": int(bm["rows"])}
            if fmt == "fp16":
                d["dense"] = st[f"b{kb}.dense"].to(device).contiguous()
            else:
                d["codes"] = st[f"b{kb}.codes"].to(device).contiguous()
                d["scales"] = st[f"b{kb}.scales"].to(device).contiguous()
                d["s_in"] = st[f"b{kb}.s_in"].to(device=device, dtype=torch.float32).contiguous()
                key = f"b{kb}.lut"
                d["lut"] = st[key].to(device).contiguous() if key in st else luts[fmt]
            self.buckets.append(d)

        # Precompute contiguous inverse gather permutation for CUDA-Graph-safe vocab assembly
        full_order = np.concatenate(order_parts, axis=0)
        inv = np.empty(self.V, dtype=np.int64)
        inv[full_order] = np.arange(self.V, dtype=np.int64)
        self.inv_perm = torch.from_numpy(inv).to(device)

        # Group consecutive eligible quantized buckets into chunks of <=8 for fused DenseStageGEMV
        self._fast_groups: list[dict[str, Any]] = []
        if device.type == "cuda":
            from ..inkling.gemv import DenseStageGEMV
            cur_q: list[dict[str, Any]] = []

            def _flush() -> None:
                if not cur_q:
                    return
                mats = [(b["fmt"], b["m"], b["codes"], b["scales"], b["lut"]) for b in cur_q]
                st_g = DenseStageGEMV(mats, self.D, list(range(len(cur_q))))
                s_in_g = torch.stack([b["s_in"] for b in cur_q], dim=0).contiguous()
                self._fast_groups.append({"kind": "stage", "stage": st_g, "s_in": s_in_g, "n_mats": len(cur_q)})
                cur_q.clear()

            for b in self.buckets:
                if _can_use_dense_stage(b["fmt"], self.D, device):
                    cur_q.append(b)
                    if len(cur_q) == 8:
                        _flush()
                else:
                    _flush()
                    self._fast_groups.append({"kind": "single", "bucket": b})
            _flush()
        self._cg_argmax_t1: tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor] | None = None

    def _forward_fast_t14(self, x2: torch.Tensor, T: int) -> torch.Tensor:
        parts = []
        for g in self._fast_groups:
            if g["kind"] == "stage":
                nm = g["n_mats"]
                xr = _fast_rht_in(x2.unsqueeze(0).expand(nm, T, self.D), g["s_in"])
                y = g["stage"](xr[:, 0, :] if T == 1 else xr)
                parts.append(y.unsqueeze(0) if T == 1 else y)
            else:
                bk = g["bucket"]
                fmt = bk["fmt"]
                y_b = _packed_matvec_or_matmul(
                    x2, fmt,
                    bk["dense"] if fmt == "fp16" else bk["codes"],
                    bk.get("scales"),
                    bk.get("lut"),
                    bk["m"], self.D,
                    s_in=bk.get("s_in"),
                ).float()
                parts.append(y_b)
        return torch.cat(parts, dim=-1).index_select(-1, self.inv_perm)

    @torch.no_grad()
    def argmax_t1(self, x: torch.Tensor) -> int:
        """CUDA-graphed `T=1` `lm_head(x).argmax()` for fast speculative drafting (~0.55 ms vs 1.1 ms eager)."""
        x2 = x.reshape(1, self.D)
        if self._fast_groups and x.is_cuda and not torch.cuda.is_current_stream_capturing():
            if self._cg_argmax_t1 is None:
                x_in = torch.empty((1, self.D), dtype=x2.dtype, device=x.device)
                x_in.copy_(x2)
                s_cap = torch.cuda.Stream(device=x.device)
                s_cap.wait_stream(torch.cuda.current_stream(x.device))
                with torch.cuda.stream(s_cap):
                    for _ in range(2):
                        _ = self._forward_fast_t14(x_in, 1).argmax(dim=-1)
                torch.cuda.current_stream(x.device).wait_stream(s_cap)
                torch.cuda.synchronize(x.device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s_cap):
                    arg_out = self._forward_fast_t14(x_in, 1).argmax(dim=-1)
                self._cg_argmax_t1 = (g, x_in, arg_out)
            g, x_in, arg_out = self._cg_argmax_t1
            x_in.copy_(x2, non_blocking=True)
            g.replay()
            return int(arg_out[0].item())
        return int(self(x).reshape(-1).argmax().item())

    def _row_blocks(self, *, prefill=False):
        # A single vocabulary bucket can have >100k rows. Bound temporary decode
        # indices as well as weights, unless the CUDA kernel already tiles them.
        for bk in self.buckets:
            fmt, m = bk["fmt"], bk["m"]
            codes = bk["dense"] if fmt == "fp16" else bk["codes"]
            codes = codes.reshape(m, -1)
            scales = bk.get("scales")
            tiled = prefill and codes.is_cuda and (fmt in CUSTOM_RTR_FORMATS or fmt == "fp16")
            step = m if tiled else max(1, (1 << 22) // self.D)
            for i in range(0, m, step):
                sl = slice(i, i + step)
                yield (bk["rows"][sl], fmt, codes[sl], scales[sl] if scales is not None else None,
                       bk.get("lut"), bk.get("s_in"))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and x.requires_grad:
            return _PackedHead.apply(x, self)
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.D)
        T = int(x2.shape[0])
        if self._fast_groups and x.is_cuda and T <= 6:
            return self._forward_fast_t14(x2, T).reshape(*orig, self.V)

        logits = torch.empty((T, self.V), dtype=torch.float32, device=x.device)
        for rows, fmt, codes, scales, lut, signs in self._row_blocks(prefill=True):
            y_b = _packed_matvec_or_matmul(x2, fmt, codes, scales, lut, rows.numel(), self.D, s_in=signs)
            logits[:, rows] = y_b.float()
        return logits.reshape(*orig, self.V)


class _RoutedExperts(torch.autograd.Function):
    """Keep only the chosen routes and inputs. Recompute one active expert at a time."""

    @staticmethod
    def forward(ctx, x, indices, weights, moe):
        ctx.moe = moe
        ctx.save_for_backward(x, indices, weights)
        return moe._routed(x, indices, weights)

    @staticmethod
    def backward(ctx, grad):
        x, indices, weights = ctx.saved_tensors
        dx = torch.zeros_like(x, dtype=torch.float32)
        dw = torch.empty_like(weights)
        for expert, tokens, slots in ctx.moe._active_routes(indices):
            xe = x.index_select(0, tokens).requires_grad_()
            with torch.enable_grad():
                y = ctx.moe._run_one_expert(expert, xe)
            dy = grad.index_select(0, tokens)
            # Return d(weights) to autograd for both the top-k normalization and the router.
            dw[tokens, slots] = (dy.float() * y.detach().float()).sum(-1).to(dw.dtype)
            weighted = dy * weights[tokens, slots, None]
            (dxe,) = torch.autograd.grad(y, xe, weighted)
            dx.index_add_(0, tokens, dxe.float())
        return dx.to(x.dtype), None, dw, None


class PinnedArena:
    """Page-locked host memory handed out from fixed power-of-two chunks.

    PyTorch's pinned allocator rounds each request up to a power of two, so thousands of odd-sized slabs would
    waste up to half of what they reserve. Sub-allocating from exact power-of-two chunks avoids that."""

    ALIGN = 256

    def __init__(self, chunk_bytes: int = 256 << 20):
        assert chunk_bytes & (chunk_bytes - 1) == 0, "chunk size must be a power of two"
        self.chunk_bytes = int(chunk_bytes)
        self.chunks: list[torch.Tensor] = []
        self._cur: torch.Tensor | None = None
        self._used = 0
        self.allocated = 0

    def empty(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if nbytes > self.chunk_bytes // 4:
            buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            self.chunks.append(buf)
        else:
            start = -(-self._used // self.ALIGN) * self.ALIGN
            if self._cur is None or start + nbytes > self.chunk_bytes:
                self._cur = torch.empty(self.chunk_bytes, dtype=torch.uint8, pin_memory=True)
                self.chunks.append(self._cur)
                start = 0
            buf = self._cur[start:start + nbytes]
            self._used = start + nbytes
        self.allocated += nbytes
        return buf.view(dtype).view(shape)

    @property
    def reserved(self) -> int:
        return sum(c.numel() for c in self.chunks)


class _SplitMoESide:
    """One side (gate-up or down) of a split pack's MoE as two fused launches into one output: resident hot slabs,
    then cold slabs held in VRAM or mapped pinned host memory. Each launch skips experts it does not own."""

    def __init__(self, parts: list[Any], m: int):
        self.parts = parts
        self.m = m

    def __call__(self, x: torch.Tensor, eids: torch.Tensor, x_div: int, out: torch.Tensor | None = None,
                 x_raw: torch.Tensor | None = None) -> torch.Tensor:
        y = out if out is not None else torch.zeros(eids.numel(), self.m, dtype=torch.float32, device=x.device)
        for part in self.parts:
            part(x, eids, x_div, out=y, x_raw=x_raw)
        return y


class PackedQwen4MoE:
    """256-expert MoE + gated shared expert with zero-sync fused `MoESideGEMV` on whole-RAM CUDA builds."""

    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, torch.Tensor],
        layer_meta: dict[str, Any],
        steering: dict[str, torch.Tensor],
        luts: dict[str, torch.Tensor],
        cfg: Qwen4Config,
        device: torch.device,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        prefix: str | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.device = device
        self.luts = luts
        self.cold_store = cold_store
        self._promoted: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        self.is_split = bool(layer_meta.get("is_split", False))
        pref = prefix or f"model.language_model.layers.{layer_idx}"

        self.router_w = steering[f"{pref}.mlp.gate.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.shared_gate_w = steering[f"{pref}.mlp.shared_expert_gate.weight"].to(device=device, dtype=torch.float32).contiguous()

        def _mk_lin(sub: str) -> PackedQwen4Linear:
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4Linear(
                info["fmt"], tuple(info["shape"]), td, luts, device,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.shared_gate = _mk_lin("mlp.shared_expert.gate_proj")
        self.shared_up = _mk_lin("mlp.shared_expert.up_proj")
        self.shared_down = _mk_lin("mlp.shared_expert.down_proj")
        self.shared_gu_fused = FusedPackedStage([self.shared_gate, self.shared_up], device)

        self.gu_s_in = layer_tensors["exp.gu.s_in"].to(device=device, dtype=torch.float32).contiguous()
        self.gu_fmt = layer_tensors["exp.gu.fmt"].numpy()
        self.dn_fmt = layer_tensors["exp.dn.fmt"].numpy()
        self.gu_slot = layer_tensors["exp.gu.hot_slot" if self.is_split else "exp.gu.slot"].numpy()
        self.dn_slot = layer_tensors["exp.dn.hot_slot" if self.is_split else "exp.dn.slot"].numpy()

        em = layer_meta["experts"]

        def _side_luts(side, format_ids):
            overrides = expert_lut_overrides(side, em[f"{side}_formats"], format_ids, layer_tensors, luts)
            overrides = {k: v.to(device).contiguous() for k, v in overrides.items()}
            return luts | overrides if overrides else luts

        self.gu_luts = _side_luts("gu", self.gu_fmt)
        self.dn_luts = _side_luts("dn", self.dn_fmt)

        self.gu_slabs: dict[str, dict[str, torch.Tensor]] = {}
        self.dn_slabs: dict[str, dict[str, torch.Tensor]] = {}
        self._disabled_out_rot: dict[str, set[str]] = {}
        self.H = int(em["hidden_size"])
        self.I = int(em["intermediate_size"])
        self.E = int(len(self.gu_fmt))

        for side, slabs, fmt_ids, slots, width in (
            ("gu", self.gu_slabs, self.gu_fmt, self.gu_slot, 2 * self.I),
            ("dn", self.dn_slabs, self.dn_fmt, self.dn_slot, self.H),
        ):
            formats, self._disabled_out_rot[side] = expert_slab_formats(
                em[f"{side}_formats"], fmt_ids, slots, split=self.is_split,
            )
            for fmt in formats:
                prefix = f"exp.{side}.{fmt}."
                d = {"codes": layer_tensors[prefix + "codes"].to(device).contiguous()}
                if fmt == "nvfp4r":
                    d["block_scales"] = layer_tensors[prefix + "block_scales"].to(device).contiguous()
                    d["outer"] = layer_tensors[prefix + "outer"].to(device).contiguous()
                    d["s_blk"] = layer_tensors[prefix + "s_blk"].to(device=device, dtype=torch.float32).contiguous()
                else:
                    d["scales"] = layer_tensors[prefix + "scales"].to(device).contiguous()
                    if side == "dn":
                        bits = layer_tensors[prefix + "s_in_bits"]
                        d["s_in"] = torch.from_numpy(unpack_signs_np(bits, self.I)).to(device=device, dtype=torch.float32).contiguous()
                    signs = self._output_signs(side, fmt, layer_tensors.get(prefix + "s_out_bits"), width)
                    if signs is not None:
                        d["s_out"] = signs
                slabs[fmt] = d

        # Build zero-sync single-launch MoESideGEMV for whole-RAM CUDA decode
        self._fast_moe = False
        if device.type == "cuda" and not self.is_split:
            self._init_fast_cuda_moe(em, device)

    def _output_signs(self, side: str, fmt: str, bits: torch.Tensor | np.ndarray | None, width: int) -> torch.Tensor | None:
        # Cold-only formats can be absent from split metadata. Their payload decides the default.
        if bits is None or fmt in self._disabled_out_rot[side]:
            return None
        return torch.from_numpy(unpack_signs_np(bits, width)).to(device=self.device, dtype=torch.float32).contiguous()

    def _init_fast_cuda_moe(self, em: dict[str, Any], device: torch.device) -> None:
        from ..inkling.gemv import MoESideGEMV

        gu_non_nv = [f for f in em["gu_formats"] if f != "nvfp4r"]
        dn_non_nv = [f for f in em["dn_formats"] if f != "nvfp4r"]
        if max(len(gu_non_nv), len(dn_non_nv)) > MoESideGEMV.NV_SLAB:
            return
        if not all(_can_use_dense_stage(f, self.H, device) for f in gu_non_nv):
            return
        if not all(_can_use_dense_stage(f, self.I, device) for f in dn_non_nv):
            return

        def _build_side(slabs_dict, luts, non_nv_fmts, fmt_arr, slot_arr, m_dim, n_dim, has_s_in: bool):
            fmt_to_slab = {f: idx for idx, f in enumerate(non_nv_fmts)}
            slabs_list = []
            for f in non_nv_fmts:
                sd = slabs_dict[f]
                cw = sd["codes"].view(torch.int32) if sd["codes"].dtype == torch.uint8 else sd["codes"]
                slabs_list.append((f, cw, sd["scales"], luts[f]))
            nv_tup = None
            has_nv = "nvfp4r" in slabs_dict
            if has_nv:
                nv_d = slabs_dict["nvfp4r"]
                nv_tup = (nv_d["codes"], nv_d["block_scales"], nv_d["outer"])

            slab_of = np.zeros(self.E, dtype=np.int32)
            loc_of = np.zeros(self.E, dtype=np.int32)
            rotated = np.array(["s_out" in slabs_dict[ID_TO_FMT[int(fid)]] for fid in fmt_arr], dtype=bool)
            s_out_all = torch.ones((self.E, m_dim), dtype=torch.float32, device=device) if rotated.any() else None
            out_mask = torch.from_numpy(rotated).to(device) if s_out_all is not None and not rotated.all() else None
            s_in_all = torch.ones((self.E, n_dim), dtype=torch.float32, device=device) if has_s_in else None
            s_blk_all = torch.ones((self.E, 16), dtype=torch.float32, device=device) if has_nv else None

            for e in range(self.E):
                f = ID_TO_FMT[int(fmt_arr[e])]
                loc = int(slot_arr[e])
                loc_of[e] = loc
                if f == "nvfp4r":
                    slab_of[e] = MoESideGEMV.NV_SLAB
                    s_blk_all[e] = slabs_dict["nvfp4r"]["s_blk"][loc]
                else:
                    slab_of[e] = fmt_to_slab[f]
                    if rotated[e]:
                        s_out_all[e] = slabs_dict[f]["s_out"][loc]
                    if has_s_in:
                        s_in_all[e] = slabs_dict[f]["s_in"][loc]

            side = MoESideGEMV(
                slabs_list,
                torch.from_numpy(slab_of).to(device),
                torch.from_numpy(loc_of).to(device),
                m_dim, n_dim,
                nvfp4=nv_tup,
            )
            return side, s_out_all, s_in_all, s_blk_all, out_mask, has_nv

        (
            self._gu_side, self._gu_s_out_all, _, self._gu_s_blk_all, self._gu_out_mask, self._gu_has_nv,
        ) = _build_side(self.gu_slabs, self.gu_luts, gu_non_nv, self.gu_fmt, self.gu_slot, 2 * self.I, self.H, has_s_in=False)
        (
            self._dn_side, self._dn_s_out_all, self._dn_s_in_all, self._dn_s_blk_all, self._dn_out_mask, self._dn_has_nv,
        ) = _build_side(self.dn_slabs, self.dn_luts, dn_non_nv, self.dn_fmt, self.dn_slot, self.H, self.I, has_s_in=True)
        self._fast_moe = True

    def cold_resident_supported(self, cold: dict[int, dict[str, Any]]) -> bool:
        """Whether the fused split path can serve this layer: trellis formats only, at most eight per launch."""
        from ..inkling.gemv import MoESideGEMV

        if self.device.type != "cuda" or not self.is_split:
            return False
        for side, width in (("gu", self.H), ("dn", self.I)):
            hot = list(self.gu_slabs if side == "gu" else self.dn_slabs)
            cold_fmts = {rec[f"{side}_fmt"] for rec in cold.values()}
            if len(hot) > MoESideGEMV.MAX_SLABS or len(cold_fmts) > MoESideGEMV.MAX_SLABS:
                return False
            if not all(_can_use_dense_stage(f, width, self.device) for f in [*hot, *cold_fmts]):
                return False
        return True

    def make_cold_resident(self, cold: dict[int, dict[str, Any]], arena: PinnedArena | None) -> int:
        """Hold every cold expert of this split layer in VRAM (`arena` None) or mapped pinned host memory, and serve
        the layer with the zero-sync fused MoE. Returns the bytes placed."""
        from ..inkling.gemv import MoESideGEMV

        dev = self.device
        placed = 0

        def _store(arrays: list[np.ndarray]) -> torch.Tensor:
            nonlocal placed
            shape = (len(arrays), *arrays[0].shape)
            dtype = torch.from_numpy(arrays[0][:0].copy()).dtype
            if arena is None:
                t = torch.from_numpy(np.stack(arrays)).to(dev)
            else:
                t = arena.empty(shape, dtype)
                for i, a in enumerate(arrays):
                    t[i].copy_(torch.from_numpy(a))
            placed += t.numel() * t.element_size()
            return t

        def _codes(t: torch.Tensor) -> torch.Tensor:
            return t.view(torch.int32) if t.dtype == torch.uint8 else t

        def _build(side: str, slabs: dict[str, dict[str, torch.Tensor]], luts, fmt_arr, slot_arr, m: int, n: int):
            E = self.E
            hot_fmts = list(slabs)
            cold_groups: dict[str, list[int]] = {}
            for e in sorted(cold):
                cold_groups.setdefault(cold[e][f"{side}_fmt"], []).append(e)
            hot_of, hot_loc = np.full(E, -1, np.int32), np.zeros(E, np.int32)
            cold_of, cold_loc = np.full(E, -1, np.int32), np.zeros(E, np.int32)
            s_out_rows: dict[int, torch.Tensor] = {}
            s_in_all = torch.ones((E, n), dtype=torch.float32, device=dev) if side == "dn" else None

            for e in range(E):
                if int(slot_arr[e]) < 0:
                    continue
                f = ID_TO_FMT[int(fmt_arr[e])]
                hot_of[e], hot_loc[e] = hot_fmts.index(f), int(slot_arr[e])
                if "s_out" in slabs[f]:
                    s_out_rows[e] = slabs[f]["s_out"][int(slot_arr[e])]
                if s_in_all is not None:
                    s_in_all[e] = slabs[f]["s_in"][int(slot_arr[e])]

            cold_slabs = []
            for j, (f, eids) in enumerate(cold_groups.items()):
                recs = [cold[e][side] for e in eids]
                codes = _store([r["codes"] for r in recs])
                scales = _store([r["scales"] for r in recs])
                cold_slabs.append((f, _codes(codes), scales, luts[f]))
                for i, e in enumerate(eids):
                    cold_of[e], cold_loc[e] = j, i
                    signs = self._output_signs(side, f, recs[i].get("s_out_bits"), m)
                    if signs is not None:
                        s_out_rows[e] = signs
                    if s_in_all is not None:
                        s_in_all[e] = torch.from_numpy(unpack_signs_np(recs[i]["s_in_bits"], n)).to(dev)

            parts = []
            for group, of, loc in (
                ([(f, _codes(slabs[f]["codes"]), slabs[f]["scales"], luts[f]) for f in hot_fmts], hot_of, hot_loc),
                (cold_slabs, cold_of, cold_loc),
            ):
                if group:
                    parts.append(MoESideGEMV(group, torch.from_numpy(of).to(dev), torch.from_numpy(loc).to(dev), m, n))
            s_out_all = out_mask = None
            if s_out_rows:
                s_out_all = torch.ones((E, m), dtype=torch.float32, device=dev)
                for e, row in s_out_rows.items():
                    s_out_all[e] = row
                if len(s_out_rows) < E:
                    rotated = np.zeros(E, dtype=bool)
                    rotated[list(s_out_rows)] = True
                    out_mask = torch.from_numpy(rotated).to(dev)
            return _SplitMoESide(parts, m), s_out_all, s_in_all, out_mask

        self._gu_side, self._gu_s_out_all, _, self._gu_out_mask = _build(
            "gu", self.gu_slabs, self.gu_luts, self.gu_fmt, self.gu_slot, 2 * self.I, self.H)
        self._dn_side, self._dn_s_out_all, self._dn_s_in_all, self._dn_out_mask = _build(
            "dn", self.dn_slabs, self.dn_luts, self.dn_fmt, self.dn_slot, self.H, self.I)
        self._gu_has_nv = self._dn_has_nv = False
        self._gu_s_blk_all = self._dn_s_blk_all = None
        self._promoted.clear()
        self._fast_moe = True
        return placed

    @staticmethod
    def _rotate_expert_output(y: torch.Tensor, eids: torch.Tensor, signs: torch.Tensor | None,
                              mask: torch.Tensor | None) -> torch.Tensor:
        if signs is None:
            return y
        signs = signs.index_select(0, eids)
        if mask is None:
            return _fast_rht_out(y.unsqueeze(1), signs).squeeze(1)
        from ..inkling.rht import rht
        return rht(y.unsqueeze(1), signs, out=True, mask=mask.index_select(0, eids)).squeeze(1)

    def _run_one_expert(self, e: int, x_e: torch.Tensor, xr_gu: torch.Tensor | None = None) -> torch.Tensor:
        gf = ID_TO_FMT[int(self.gu_fmt[e])]
        df = ID_TO_FMT[int(self.dn_fmt[e])]
        g_sl = int(self.gu_slot[e])
        d_sl = int(self.dn_slot[e])

        if g_sl >= 0:
            gs = self.gu_slabs[gf]
            ds = self.dn_slabs[df]
            if gf == "nvfp4r":
                gu_out = _packed_matvec_or_matmul(
                    x_e, "nvfp4r", gs["codes"][g_sl], None, None, 2 * self.I, self.H,
                    block_scales=gs["block_scales"][g_sl], outer=gs["outer"][g_sl : g_sl + 1], s_blk=gs["s_blk"][g_sl],
                )
            else:
                gu_out = _packed_matvec_or_matmul(
                    x_e if xr_gu is None else xr_gu, gf, gs["codes"][g_sl], gs["scales"][g_sl],
                    self.gu_luts[gf], 2 * self.I, self.H, s_in=self.gu_s_in,
                    s_out=gs["s_out"][g_sl] if "s_out" in gs else None, pre_rotated=xr_gu is not None,
                ).to(x_e.dtype)
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            if df == "nvfp4r":
                return _packed_matvec_or_matmul(
                    mid, "nvfp4r", ds["codes"][d_sl], None, None, self.H, self.I,
                    block_scales=ds["block_scales"][d_sl], outer=ds["outer"][d_sl : d_sl + 1], s_blk=ds["s_blk"][d_sl],
                )
            return _packed_matvec_or_matmul(
                mid, df, ds["codes"][d_sl], ds["scales"][d_sl], self.dn_luts[df], self.H, self.I,
                s_in=ds["s_in"][d_sl], s_out=ds["s_out"][d_sl] if "s_out" in ds else None,
            )

        gu_d, dn_d = self._cold_expert_device(e, gf, df)
        if gf == "nvfp4r":
            gu_out = _packed_matvec_or_matmul(
                x_e, "nvfp4r", gu_d["codes"], None, None, 2 * self.I, self.H,
                block_scales=gu_d["block_scales"], outer=gu_d["outer"], s_blk=gu_d["s_blk"],
            )
        else:
            gu_out = _packed_matvec_or_matmul(
                x_e if xr_gu is None else xr_gu, gf, gu_d["codes"], gu_d["scales"], self.gu_luts[gf], 2 * self.I, self.H,
                s_in=self.gu_s_in, s_out=gu_d["s_out"], pre_rotated=xr_gu is not None,
            ).to(x_e.dtype)
        gate, up = gu_out.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        if df == "nvfp4r":
            return _packed_matvec_or_matmul(
                mid, "nvfp4r", dn_d["codes"], None, None, self.H, self.I,
                block_scales=dn_d["block_scales"], outer=dn_d["outer"], s_blk=dn_d["s_blk"],
            )
        return _packed_matvec_or_matmul(
            mid, df, dn_d["codes"], dn_d["scales"], self.dn_luts[df], self.H, self.I,
            s_in=dn_d["s_in"], s_out=dn_d["s_out"],
        )

    def _cold_expert_device(self, e: int, gf: str, df: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Device tensors for a cold flash expert. Kept on the GPU while the shared promotion budget lasts."""
        promoted = self._promoted.get(e)
        if promoted is not None:
            return promoted
        assert self.cold_store is not None
        raw = self.cold_store.get_expert_raw(self.layer_idx, e)
        dev = self.device

        def _side(d: dict[str, Any], fmt: str, side: str, width: int) -> dict[str, Any]:
            out: dict[str, Any] = {"codes": torch.from_numpy(d["codes"]).to(dev)}
            if fmt == "nvfp4r":
                out["block_scales"] = torch.from_numpy(d["block_scales"]).to(dev)
                out["outer"] = torch.from_numpy(d["outer"]).to(dev)
                out["s_blk"] = torch.from_numpy(d["s_blk"]).to(dev)
                return out
            out["scales"] = torch.from_numpy(d["scales"]).to(dev)
            out["s_out"] = self._output_signs(side, fmt, d.get("s_out_bits"), width)
            if side == "dn":
                out["s_in"] = torch.from_numpy(unpack_signs_np(d["s_in_bits"], self.I)).to(device=dev, dtype=torch.float32)
            return out

        pair = (_side(raw["gu"], gf, "gu", 2 * self.I), _side(raw["dn"], df, "dn", self.H))
        budget = self.cold_store.gpu_promote
        if budget is not None:
            nbytes = sum(t.numel() * t.element_size() for d in pair for t in d.values() if isinstance(t, torch.Tensor))
            if budget.take(nbytes):
                self._promoted[e] = pair
        return pair

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)

        # Shared expert (fused gate+up stage on CUDA decode)
        sh_g, sh_u = self.shared_gu_fused(x)
        sh = self.shared_down(F.silu(sh_g) * sh_u)
        sh = torch.sigmoid(F.linear(x.float(), self.shared_gate_w)).to(x.dtype) * sh

        # Top-K router (FP32 to avoid BF16 T=4 vs T=1 GEMM/GEMV tie flips on 256-expert boundaries)
        logits = F.linear(x.float(), self.router_w)
        probs = F.softmax(logits, dim=-1)
        K = self.cfg.num_experts_per_tok
        topk_w, topk_idx = torch.topk(probs, K, dim=-1)
        if self.cfg.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w.to(x.dtype)

        if torch.is_grad_enabled() and x.requires_grad:
            out = _RoutedExperts.apply(x, topk_idx, topk_w, self)
        else:
            out = self._routed(x, topk_idx, topk_w)
        return (out + sh).reshape(B, T, H)

    @staticmethod
    def _active_routes(indices: torch.Tensor):
        idx_cpu = indices.detach().cpu().numpy()
        for e in np.unique(idx_cpu).tolist():
            tok_pos, k_pos = np.where(idx_cpu == e)
            yield e, torch.from_numpy(tok_pos).to(indices.device), torch.from_numpy(k_pos).to(indices.device)

    def _routed(self, x, topk_idx, topk_w):
        N, H = x.shape
        K = topk_idx.shape[1]
        # Shared input RHT computed ONCE for all K active experts
        xr_all = _fast_rht_in(x, self.gu_s_in)

        # Zero-sync fused CUDA MoESideGEMV path (CUDA-Graph safe for T<=4; micro-sliced at 64 tokens for fast low-VRAM prefill!)
        if self._fast_moe and x.is_cuda:
            def _fast_moe_slice(x_s: torch.Tensor, xr_s: torch.Tensor, idx_s: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
                n_s = int(x_s.shape[0])
                eids = idx_s.reshape(-1).to(torch.int32)  # [n_s*K]
                eids_l = eids.long()
                if self._gu_has_nv:
                    x_rep = x_s.repeat_interleave(K, dim=0)
                    xr_rep = xr_s.repeat_interleave(K, dim=0)
                    x_nv = _block16_rht_in(x_rep, self._gu_s_blk_all.index_select(0, eids_l))
                    gu_y = self._gu_side(xr_rep, eids, x_div=1, x_raw=x_nv)
                else:
                    gu_y = self._gu_side(xr_s, eids, x_div=K)
                gu_out = self._rotate_expert_output(gu_y, eids_l, self._gu_s_out_all, self._gu_out_mask).to(x_s.dtype)

                mid = fused_swiglu_split(gu_out)  # [n_s*K, I]
                xr_dn = _fast_rht_in(mid.unsqueeze(1), self._dn_s_in_all.index_select(0, eids_l)).squeeze(1)
                if self._dn_has_nv:
                    mid_nv = _block16_rht_in(mid, self._dn_s_blk_all.index_select(0, eids_l))
                    dn_y = self._dn_side(xr_dn, eids, x_div=1, x_raw=mid_nv)
                else:
                    dn_y = self._dn_side(xr_dn, eids, x_div=1)
                dn_out = self._rotate_expert_output(dn_y, eids_l, self._dn_s_out_all, self._dn_out_mask).to(x_s.dtype)

                return (dn_out.view(n_s, K, H).float() * w_s.float().unsqueeze(-1)).sum(dim=1).to(x_s.dtype)

            if N <= 64:
                out = _fast_moe_slice(x, xr_all, topk_idx, topk_w)
            else:
                out = torch.empty_like(x)
                for s0 in range(0, N, 64):
                    s1 = min(N, s0 + 64)
                    out[s0:s1] = _fast_moe_slice(x[s0:s1], xr_all[s0:s1], topk_idx[s0:s1], topk_w[s0:s1])
            return out

        # Prefill / split-Flash / CPU reference path
        out = torch.zeros_like(x)
        for e, tok_t, k_t in self._active_routes(topk_idx):
            y_e = self._run_one_expert(e, x[tok_t], xr_all[tok_t])
            w_e = topk_w[tok_t, k_t].unsqueeze(-1)
            out.index_add_(0, tok_t, (y_e * w_e).to(out.dtype))
        return out


def _repack_packed_linear_to_int8_cuda(
    lin: PackedQwen4Linear, extra_rows: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode an `lm5`/`lm6`/`lm8` rotated linear once at load time and repack to per-row symmetric INT8."""
    W = decode_lm(lin.codes, lin.scales, lin.lut, lin.m, lin.n, int(lin.fmt[2:])).float()
    if lin.s_in is not None:
        W = _fast_rht_out(W, lin.s_in)
    if lin.s_out is not None:
        W = _fast_rht_out(W.T.contiguous(), lin.s_out).T.contiguous()
    if lin.row_scale is not None:
        W = W * lin.row_scale[:, None]
    if extra_rows is not None:
        W = torch.cat([W, extra_rows.float()], dim=0)
    amax = W.abs().amax(dim=-1).clamp_min(1e-8)
    sc = (amax / 127.0).to(torch.float16).contiguous()
    w_i8 = torch.round(W / sc.float()[:, None]).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, sc


class Qwen4GatedResidual:
    def __init__(self, prefix: str, layer_idx: int | None, layer_tensors, layer_meta, steering, luts, cfg: Qwen4Config, device: torch.device, use_combine: bool = True, *, exact: bool = False):
        self.hc_count = cfg.hc_count
        self.inv_hc = 1.0 / float(cfg.hc_count)
        self.hidden_size = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.hc_norm = steering[f"{prefix}.hc_norm.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
        self.use_combine = use_combine
        self.exact = exact
        inject = steering[f"{prefix}.block_inject_weight.weight"].to(dtype=torch.bfloat16) if use_combine else None
        self.block_inject = (PackedQwen4Linear("fp16", inject.shape, {"dense": inject}, luts, device)
                             if inject is not None else None)
        self._fast_i8 = False
        self._down_m = 0
        self._dn_i8: torch.Tensor | None = None
        self._dn_sc: torch.Tensor | None = None

        if layer_idx is None:
            self._down_w = steering[f"{prefix}.input_mix_weight_down.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self._up_w = steering[f"{prefix}.input_mix_weight_up.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.down = lambda x: F.linear(x, self._down_w)
            self.up = lambda x: F.linear(x, self._up_w)
        else:
            sub_base = prefix.split(f"layers.{layer_idx}.")[-1]
            def _mk(s: str):
                sub = f"{sub_base}.{s}"
                info = layer_meta["linears"][sub]
                td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
                return PackedQwen4Linear(
                    info["fmt"], tuple(info["shape"]), td, luts, device,
                    lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                    lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                    row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
                )
            dn = _mk("input_mix_weight_down")
            up = _mk("input_mix_weight_up")
            # Repack real-size (>=256) lm5/lm6/lm8 HC down+inject & up to Split-K per-row INT8 on CUDA (0 FWHTs, -7 MB VRAM!)
            if (
                not exact and device.type == "cuda"
                and dn.fmt in ("lm5", "lm6", "lm8") and up.fmt in ("lm5", "lm6", "lm8")
                and dn.m >= 256 and dn.n >= 256
                and up.m >= 256 and up.n >= 256
                and dn.lora_A is None and up.lora_A is None
            ):
                self._down_m = dn.m
                extra = self.block_inject.codes if use_combine else None
                self._dn_i8, self._dn_sc = _repack_packed_linear_to_int8_cuda(dn, extra_rows=extra)
                up_i8, up_sc = _repack_packed_linear_to_int8_cuda(up)
                self._fast_i8 = True
                # Views into the repack keep all three targets addressable without a second weight copy.
                def _int8(codes, scales):
                    return PackedQwen4Linear("int8", codes.shape, {"codes": codes, "scales": scales}, luts, device)

                self.down = _int8(self._dn_i8[:dn.m], self._dn_sc[:dn.m])
                self.up = _int8(up_i8, up_sc)
                if use_combine:
                    self.block_inject = _int8(self._dn_i8[dn.m:], self._dn_sc[dn.m:])
            else:
                self.down = dn
                self.up = up

    def __call__(self, hyper_input: torch.Tensor):
        h_norm = qwen4_rms_norm(hyper_input, self.hc_norm, self.eps, group_size=self.hidden_size)
        if self.exact or torch.is_grad_enabled():
            low = self.down(h_norm) / self.hc_count
            gates = self.up(F.silu(low)).sigmoid()
            grouped = h_norm.unflatten(-1, (self.hc_count, self.hidden_size))
            mixed = (grouped * gates.reshape_as(grouped)).mean(-2)
            if not self.use_combine:
                return mixed
            inject = 2 * (self.block_inject(h_norm) / self.hc_count).sigmoid()
            return mixed, hyper_input, inject
        if (self._fast_i8 and self.down.trainable is None
                and (not self.use_combine or self.block_inject.trainable is None)):
            dn_all = int8_row_gemv(h_norm, self._dn_i8, self._dn_sc)
            down = self.down._post(dn_all[..., : self._down_m], h_norm)
            inj_raw = self.block_inject._post(dn_all[..., self._down_m :], h_norm) if self.use_combine else None
        else:
            down = self.down(h_norm)
            inj_raw = self.block_inject(h_norm) if self.use_combine else None
        mix_w = fused_silu_div(down, self.inv_hc)
        up_out = self.up(mix_w)
        mixed, inj = fused_hc_mix_and_inj(h_norm, up_out, inj_raw, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        return mixed, hyper_input, inj


class Qwen4Cache:
    """Preallocated per-layer state. Device KV addresses stay fixed until capacity grows."""

    def __init__(
        self,
        cfg: Qwen4Config,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        max_seq: int = 2048,
        *,
        kv_mode: str = "bf16",
    ):
        from .attention import HostKVStaging, KV_MODES

        self.cfg = cfg
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.seen_tokens = 0
        self.rope_delta = 0
        self.qsa_mrope = False
        gs = cfg.indexer_compress_ratio
        self.cap = ((max(64, int(max_seq)) + gs - 1) // gs) * gs
        self.raw_ring = max(8, 2 * gs)
        if kv_mode not in KV_MODES:
            raise ValueError(f"expected a resolved Qwen4 KV mode ({', '.join(KV_MODES)}), got {kv_mode!r}")
        if kv_mode != "bf16" and cfg.head_dim % 32:
            raise ValueError("quantized Qwen4 KV requires head_dim divisible by 32")
        self.kv_mode = kv_mode
        self.kv_mode_id = 1 if kv_mode == "host_q8" else KV_MODES.index(kv_mode)
        host_kv = kv_mode == "host_q8"
        self.uses_uva_host: bool = host_kv and probe_cuda_uva(self.device)
        if self.uses_uva_host:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            # Raw Triton launches don't register their stream with PyTorch's pinned allocator.
            # Finish any outstanding accesses before it can recycle this cache's host memory.
            weakref.finalize(self, torch.cuda.synchronize, self.device)
        self.host_staging = HostKVStaging(self.device) if host_kv and not self.uses_uva_host else None
        self.ring_cap = HOST_Q8_RING_CAP if self.uses_uva_host else 0
        self._ring_evicted_before = 0
        kv_options = dict(device="cpu", pin_memory=self.device.type == "cuda") if host_kv else dict(device=self.device)
        kv_dtype = (torch.bfloat16, torch.int8, torch.uint8)[self.kv_mode_id]
        kv_shape = (self.batch_size, cfg.num_key_value_heads, self.cap,
                    cfg.head_dim // 2 if self.kv_mode_id == 2 else cfg.head_dim)
        scale_shape = (*kv_shape[:-1], cfg.head_dim // 32)
        n_grp = self.cap // gs
        qkv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim

        # GatedDeltaNet static buffers ([B, 3, D] matches Triton kernel natively!)
        self.gdn_conv: dict[int, torch.Tensor] = {}
        self.gdn_rec: dict[int, torch.Tensor] = {}
        # FullAttn KV & QSA static buffers
        self.k_cache: dict[int, torch.Tensor] = {}
        self.v_cache: dict[int, torch.Tensor] = {}
        self.k_scale: dict[int, torch.Tensor] = {}
        self.v_scale: dict[int, torch.Tensor] = {}
        self.k_ring: dict[int, torch.Tensor] = {}
        self.v_ring: dict[int, torch.Tensor] = {}
        self.k_ring_scale: dict[int, torch.Tensor] = {}
        self.v_ring_scale: dict[int, torch.Tensor] = {}
        self.qsa_k_raw: dict[int, torch.Tensor] = {}
        self.qsa_k_cmp: dict[int, torch.Tensor] = {}
        # PLE layer states
        self.ple_ctx: dict[int, np.ndarray] = {}
        self.ple_conv: dict[int, torch.Tensor] = {}

        for li in range(cfg.num_hidden_layers):
            if (li + 1) in cfg.ple_layer_ids:
                self.ple_ctx[li] = np.full((self.batch_size, cfg.ngram_size - 1), cfg.eos_token_id, dtype=np.int64)
                st_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
                self.ple_conv[li] = torch.zeros((self.batch_size, st_len, cfg.hc_count * cfg.hidden_size), dtype=torch.bfloat16, device=self.device)
            if cfg.layer_types[li] == "linear_attention":
                self.gdn_conv[li] = torch.zeros((self.batch_size, cfg.linear_conv_kernel_dim - 1, qkv_dim), dtype=torch.bfloat16, device=self.device)
                self.gdn_rec[li] = torch.zeros((self.batch_size, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim), dtype=torch.float32, device=self.device)
            else:
                self.k_cache[li] = torch.zeros(kv_shape, dtype=kv_dtype, **kv_options)
                self.v_cache[li] = torch.zeros(kv_shape, dtype=kv_dtype, **kv_options)
                if self.kv_mode_id:
                    self.k_scale[li] = torch.zeros(scale_shape, dtype=torch.float16, **kv_options)
                    self.v_scale[li] = torch.zeros(scale_shape, dtype=torch.float16, **kv_options)
                if self.uses_uva_host:
                    ring_shape = (*kv_shape[:2], self.ring_cap, cfg.head_dim)
                    self.k_ring[li] = torch.empty(ring_shape, dtype=torch.int8, device=self.device)
                    self.v_ring[li] = torch.empty_like(self.k_ring[li])
                    self.k_ring_scale[li] = torch.empty((*ring_shape[:3], cfg.head_dim // 32), dtype=torch.float16, device=self.device)
                    self.v_ring_scale[li] = torch.empty_like(self.k_ring_scale[li])
                self.qsa_k_raw[li] = torch.zeros((self.batch_size, self.raw_ring, cfg.indexer_head_dim), dtype=torch.bfloat16, device=self.device)
                self.qsa_k_cmp[li] = torch.zeros((self.batch_size, n_grp, cfg.indexer_head_dim), dtype=torch.bfloat16, device=self.device)

        # Captures share the static KV and recurrent buffers.
        self._cg_map: dict[tuple, tuple[Any, dict[str, torch.Tensor]]] = {}
        # Per-step speculative verify history buffers (allocated lazily by ensure_verify_buffers)
        self.verify_hist_cap: int = 0
        self.gdn_conv_hist: dict[int, torch.Tensor] = {}
        self.gdn_rec_hist: dict[int, torch.Tensor] = {}
        self.ple_conv_hist: dict[int, torch.Tensor] = {}
        self.qsa_verify_raw: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _raw_key_width(self, with_rope):
        rot_dim = int(self.cfg.head_dim * self.cfg.partial_rotary_factor)
        return self.cfg.indexer_head_dim + (2 * rot_dim if with_rope else 0)

    def _set_qsa_mrope(self, enabled: bool, tables=None) -> None:
        """Only image prompts carry group-start cos/sin alongside uncompressed keys."""
        if self.qsa_mrope == enabled:
            return
        key_dim = self.cfg.indexer_head_dim
        width = self._raw_key_width(enabled)
        phases = None
        if enabled and tables is not None and self.seen_tokens:
            # A text prefix can end in the middle of the first multimodal group.
            pos = torch.arange(max(0, self.seen_tokens - self.raw_ring), self.seen_tokens, device=self.device)
            slots = pos % self.raw_ring
            phases = torch.cat([table.index_select(0, pos) for table in tables], dim=-1).expand(self.batch_size, -1, -1)
        for li, old in self.qsa_k_raw.items():
            ring = old.new_zeros((*old.shape[:2], width))
            ring[..., :key_dim].copy_(old[..., :key_dim])
            if phases is not None:
                ring[..., key_dim:].index_copy_(1, slots, phases)
            self.qsa_k_raw[li] = ring
            if self.verify_hist_cap:
                self.qsa_verify_raw[li] = (torch.empty_like(ring), ring.new_empty((self.batch_size, self.verify_hist_cap, width)))
        self.qsa_mrope = enabled
        self._cg_map.clear()  # captured kernels reference the old raw-key allocations

    def clear(self) -> None:
        self._cg_map.clear()
        self._set_qsa_mrope(False)
        self.rope_delta = self.seen_tokens = self._ring_evicted_before = 0
        for states in (self.gdn_conv, self.gdn_rec, self.ple_conv, self.qsa_k_raw):
            for value in states.values():
                value.zero_()
        for ctx in self.ple_ctx.values():
            ctx.fill(self.cfg.eos_token_id)

    def ensure_verify_buffers(self, max_t: int = 6) -> None:
        if self.verify_hist_cap >= max_t:
            return
        self.verify_hist_cap = max(int(max_t), 6)
        for li, v in self.gdn_conv.items():
            self.gdn_conv_hist[li] = torch.zeros((self.verify_hist_cap, v.shape[1], v.shape[2]), dtype=v.dtype, device=v.device)
        for li, v in self.gdn_rec.items():
            self.gdn_rec_hist[li] = torch.zeros((self.verify_hist_cap, v.shape[1], v.shape[2], v.shape[3]), dtype=v.dtype, device=v.device)
        for li, v in self.ple_conv.items():
            self.ple_conv_hist[li] = torch.zeros((self.verify_hist_cap, v.shape[1], v.shape[2]), dtype=v.dtype, device=v.device)
        for li, ring in self.qsa_k_raw.items():
            self.qsa_verify_raw[li] = (torch.empty_like(ring), ring.new_empty((self.batch_size, self.verify_hist_cap, ring.shape[-1])))
        self._cg_map.clear()

    def rollback_verify(
        self,
        n_keep: int,
        start_pos: int,
        prev_ple_ctx: dict[int, np.ndarray] | None = None,
        kept_ids: list[int] | None = None,
    ) -> None:
        """Restore the state immediately after the last kept verification token."""
        if not 1 <= n_keep <= min(self.verify_hist_cap, self.seen_tokens - start_pos):
            raise ValueError("the retained token count must fit the recorded verify block")
        if start_pos + n_keep == self.seen_tokens:
            return
        idx = n_keep - 1
        for li, hbuf in self.gdn_conv_hist.items():
            self.gdn_conv[li][0].copy_(hbuf[idx])
        for li, hbuf in self.gdn_rec_hist.items():
            self.gdn_rec[li][0].copy_(hbuf[idx])
        for li, hbuf in self.ple_conv_hist.items():
            self.ple_conv[li][0].copy_(hbuf[idx])
        for li, (before, incoming) in self.qsa_verify_raw.items():
            ring = self.qsa_k_raw[li]
            ring.copy_(before)
            keep_from = max(0, n_keep - ring.shape[1])
            slots = torch.arange(start_pos + keep_from, start_pos + n_keep, device=self.device) % ring.shape[1]
            ring.index_copy_(1, slots, incoming[:, keep_from:n_keep])
        if prev_ple_ctx is not None and kept_ids is not None:
            ctx_len = self.cfg.ngram_size - 1
            for li, prev in prev_ple_ctx.items():
                seq = np.concatenate([prev[0], np.asarray(kept_ids, dtype=np.int64)])
                self.ple_ctx[li] = seq[-ctx_len:].reshape(1, ctx_len).copy()
        self._rewind_ring(start_pos + n_keep)
        self.seen_tokens = start_pos + n_keep

    def ensure_capacity(self, needed: int) -> None:
        if needed <= self.cap:
            return
        gs = self.cfg.indexer_compress_ratio
        new_cap = max(needed, self.cap + min(self.cap, 4096))
        new_cap = ((new_cap + gs - 1) // gs) * gs
        if self.uses_uva_host:
            # Triton may still be writing the pinned allocations that grow() reads and replaces.
            torch.cuda.current_stream(self.device).synchronize()
        self._cg_map.clear()

        def grow(buffers, axis, size):
            for li, old in buffers.items():
                if old.shape[axis] >= size:
                    continue
                shape = list(old.shape)
                shape[axis] = size
                options = {"pin_memory": old.is_pinned()} if old.device.type == "cpu" else {}
                new = torch.zeros(shape, dtype=old.dtype, device=old.device, **options)
                new.narrow(axis, 0, old.shape[axis]).copy_(old)
                buffers[li] = new

        for buffers in (self.k_cache, self.v_cache, self.k_scale, self.v_scale):
            grow(buffers, 2, new_cap)
        grow(self.qsa_k_cmp, 1, new_cap // gs)

        self.cap = new_cap

    def _kv_buffers(self, li):
        return self.k_cache[li], self.v_cache[li], self.k_scale.get(li), self.v_scale.get(li)

    def _ring_buffers(self, li):
        return self.k_ring[li], self.v_ring[li], self.k_ring_scale[li], self.v_ring_scale[li]

    def _ring_min_pos(self, end, dynamic):
        """A wrapped graph derives its lower bound from the replay's device positions."""
        if dynamic and end > self.ring_cap:
            return None
        return max(self._ring_evicted_before, end - self.ring_cap)

    def _fill_ring(self, start, end):
        """Restore at most one window from pinned storage in at most two contiguous spans."""
        while start < end:
            slot = start % self.ring_cap
            count = min(end - start, self.ring_cap - slot)
            for li in self.k_ring:
                for host, ring in zip(self._kv_buffers(li), self._ring_buffers(li)):
                    # Per-head spans transfer directly on the stream, even when the full
                    # [B,H] slice is strided. A CPU contiguous() could race a pending write.
                    for src, dst in zip(host.flatten(0, 1), ring.flatten(0, 1)):
                        dst[slot:slot + count].copy_(src[start:start + count], non_blocking=True)
            start += count

    def _rewind_ring(self, end):
        if not self.uses_uva_host or self.seen_tokens <= end:
            return
        # A rejected proposal already reused its slot. Eager attention must read the evicted
        # prefix from the host. Graphs leave an eight-token margin for normal verify widths.
        self._ring_evicted_before = max(self._ring_evicted_before, self.seen_tokens - self.ring_cap)
        first = max(0, end - self.ring_cap)
        # Rewinds into the first window must also make its oldest rows resident again.
        # Beyond that window, only a longer rewind can exceed the graph's margin.
        if self._ring_evicted_before > (0 if end <= self.ring_cap else first + HOST_Q8_RING_MARGIN):
            self._fill_ring(first, min(end, self._ring_evicted_before))
            self._ring_evicted_before = first

    def write_kv(self, li, k, v, start, pos_t):
        from .attention import quantize_kv

        buffers = self._kv_buffers(li)
        if self.uses_uva_host:
            write_kv_q8_uva(k, v, start if pos_t is None else pos_t,
                            *buffers, *self._ring_buffers(li), ring_cap=self.ring_cap)
            return buffers
        if self.kv_mode_id:
            k, ks = quantize_kv(k, self.kv_mode)
            v, vs = quantize_kv(v, self.kv_mode)
            values = (k, v, ks, vs)
        else:
            values = (k, v)
        to_host = self.host_staging is not None and self.device.type == "cuda"
        for dest, value in zip(buffers, values):
            if to_host:
                # A slice across KV heads has a gap of up to a full context between rows.
                # Copy individual contiguous spans directly into the pinned cache.
                value = value.contiguous()
                for b in range(value.shape[0]):
                    for h in range(value.shape[1]):
                        dest[b, h, start:start + value.shape[2]].copy_(value[b, h], non_blocking=True)
            elif pos_t is None:
                dest[:, :, start:start + value.shape[2]].copy_(value)
            else:
                dest.index_copy_(2, pos_t, value.to(dest.dtype))
        if to_host:
            # All four pinned D2H copies must finish before a CPU group gather or snapshot.
            torch.cuda.current_stream(self.device).synchronize()
        return buffers

    def snapshot_len(self) -> int:
        return self.seen_tokens

    def clone_state(self) -> dict[str, Any]:
        """Lightweight snapshot for speculative rollback."""
        return {
            "seen": self.seen_tokens,
            "rope_delta": self.rope_delta,
            "qsa_mrope": self.qsa_mrope,
            "qsa_k_raw": {k: v.clone() for k, v in self.qsa_k_raw.items()},
            "gdn_conv": {k: v.clone() for k, v in self.gdn_conv.items()},
            "gdn_rec": {k: v.clone() for k, v in self.gdn_rec.items()},
            "ple_ctx": {k: v.copy() for k, v in self.ple_ctx.items()},
            "ple_conv": {k: v.clone() for k, v in self.ple_conv.items()},
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self._rewind_ring(snap["seen"])
        self._set_qsa_mrope(snap.get("qsa_mrope", False))
        self.rope_delta = snap.get("rope_delta", 0)
        self.seen_tokens = snap["seen"]
        for k, v in snap["qsa_k_raw"].items():
            self.qsa_k_raw[k].copy_(v)
        for k, v in snap["gdn_conv"].items():
            self.gdn_conv[k].copy_(v)
        for k, v in snap["gdn_rec"].items():
            self.gdn_rec[k].copy_(v)
        for k, v in snap["ple_ctx"].items():
            self.ple_ctx[k] = v.copy()
        for k, v in snap["ple_conv"].items():
            self.ple_conv[k].copy_(v)

    def _snapshot_views(self, n):
        for name in ("k_cache", "v_cache", "k_scale", "v_scale"):
            for li, buf in getattr(self, name).items():
                yield f"{name}.{li}", buf[:, :, :n]
        for li, buf in self.qsa_k_cmp.items():
            yield f"qsa_k_cmp.{li}", buf[:, :n // self.cfg.indexer_compress_ratio]
        for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
            for li, buf in getattr(self, name).items():
                yield f"{name}.{li}", buf
        for li, ctx in self.ple_ctx.items():
            yield f"ple_ctx.{li}", torch.from_numpy(ctx)

    def snapshot_cpu(self, n_tokens: int | None = None) -> dict[str, torch.Tensor]:
        """Save independent contiguous CPU tensors at the current recurrent-state boundary."""
        from .attention import KV_MODES

        n = self.seen_tokens
        if n_tokens is not None and n_tokens != n:
            raise ValueError(f"recurrent state is at {n} tokens; snapshot at the desired prefix boundary")
        if self.uses_uva_host:
            torch.cuda.current_stream(self.device).synchronize()
        snap = {key: buf.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
                for key, buf in self._snapshot_views(n)}
        snap["seen_tokens"] = torch.tensor([n], dtype=torch.int64)
        if self.qsa_mrope:
            snap["rope_delta"] = torch.tensor([self.rope_delta], dtype=torch.int64)
        snap["kv_mode"] = torch.tensor([KV_MODES.index(self.kv_mode)], dtype=torch.int64)
        return snap

    def restore_from_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        from .attention import KV_MODES

        n = int(snap["seen_tokens"].item())
        if n < 0 or int(snap["kv_mode"].item()) != KV_MODES.index(self.kv_mode):
            raise ValueError("incompatible Qwen4 snapshot length or KV mode")
        if self.uses_uva_host and n <= self.cap:
            # Reusing a live cache can race pending UVA reads/writes. Growth already waits.
            torch.cuda.current_stream(self.device).synchronize()
        self.ensure_capacity(n)
        # Older text-only snapshots have the original key-only ring and no offset.
        has_rope = "rope_delta" in snap
        delta = int(snap["rope_delta"].item()) if has_rope else 0
        for key, dest in self._snapshot_views(n):
            shape = (*dest.shape[:2], self._raw_key_width(has_rope)) if key.startswith("qsa_k_raw.") else dest.shape
            if key not in snap or snap[key].shape != shape or snap[key].dtype != dest.dtype:
                raise ValueError(f"incompatible Qwen4 snapshot tensor {key!r}")
        self._set_qsa_mrope(has_rope)
        for key, dest in self._snapshot_views(n):
            dest.copy_(snap[key])
        if self.uses_uva_host:
            self._ring_evicted_before = max(0, n - self.ring_cap)
            self._fill_ring(self._ring_evicted_before, n)
        self.seen_tokens = n
        self.rope_delta = delta


class Qwen4DecoderLayer:
    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, torch.Tensor],
        layer_meta: dict[str, Any],
        steering: dict[str, torch.Tensor],
        luts: dict[str, torch.Tensor],
        cfg: Qwen4Config,
        device: torch.device,
        ple_reader: PLETableReader | None = None,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        native_mtp: bool = False,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.device = device
        self.layer_type = cfg.layer_types[layer_idx]
        self.native_mtp = native_mtp
        pref = "mtp.layers.0" if native_mtp else f"model.language_model.layers.{layer_idx}"

        def _mk_lin(sub: str) -> PackedQwen4Linear:
            if sub in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
                weight = steering[f"{pref}.{sub}.weight"].float()
                return PackedQwen4Linear("fp16", tuple(weight.shape), {"dense": weight}, luts, device)
            if native_mtp and sub in ("self_attn.k_proj", "self_attn.v_proj"):
                weight = steering[f"{pref}.{sub}.weight"]
                return PackedQwen4Linear("fp16", tuple(weight.shape), {"dense": weight}, luts, device)
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4Linear(
                info["fmt"], tuple(info["shape"]), td, luts, device,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.attn_hc = Qwen4GatedResidual(f"{pref}.attn_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, cfg, device, use_combine=True, exact=native_mtp)
        self.mlp_hc = Qwen4GatedResidual(f"{pref}.mlp_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, cfg, device, use_combine=True, exact=native_mtp)
        self.mlp = PackedQwen4MoE(layer_idx, layer_tensors, layer_meta, steering, luts, cfg, device, cold_store=cold_store, prefix=pref)

        self.has_ple = (layer_idx + 1) in cfg.ple_layer_ids
        if self.has_ple:
            assert ple_reader is not None
            self.ple_reader = ple_reader
            self.ple_key_proj = _mk_lin("ple.key_proj")
            self.ple_value_proj = _mk_lin("ple.value_proj")
            self.ple_kv_fused = FusedPackedStage([self.ple_key_proj, self.ple_value_proj], device)
            self.ple_norm_key = steering[f"{pref}.ple.norm_key.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.ple_norm_query = steering[f"{pref}.ple.norm_query.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.ple_norm_conv = steering[f"{pref}.ple.norm_conv.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.ple_conv_w = steering[f"{pref}.ple.conv1d.weight"].to(device=device, dtype=torch.bfloat16).contiguous()  # [8192, 1, 4]
            self.ple_conv_w_t = self.ple_conv_w.squeeze(1).transpose(0, 1).contiguous()  # [4, 8192]
            self.ple_mult = steering[f"{pref}.ple.ple_embedding.layer_multipliers"].cpu().numpy()
            self.ple_vsizes = steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"].cpu().numpy()
            self.ple_offsets = steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"].cpu().numpy()
            self.ple_dilation = cfg.ngram_size
            self.ple_state_len = (cfg.ple_conv_kernel_size - 1) * self.ple_dilation

        if self.layer_type == "linear_attention":
            self.in_proj_qkv = _mk_lin("linear_attn.in_proj_qkv")
            self.in_proj_z = _mk_lin("linear_attn.in_proj_z")
            self.qkvz_fused = FusedPackedStage([self.in_proj_qkv, self.in_proj_z], device)
            self.out_proj = _mk_lin("linear_attn.out_proj")
            self.in_proj_a = _mk_lin("linear_attn.in_proj_a")
            self.in_proj_b = _mk_lin("linear_attn.in_proj_b")
            self.conv_w = steering[f"{pref}.linear_attn.conv1d.weight"].to(device=device, dtype=torch.bfloat16).contiguous()  # [C, 1, 4]
            self.conv_w_t = self.conv_w.squeeze(1).transpose(0, 1).contiguous()  # [4, C]
            self.A_log = steering[f"{pref}.linear_attn.A_log"].to(device=device, dtype=torch.float32).contiguous()
            self.A_exp_neg = (-self.A_log.exp()).contiguous()
            self.dt_bias = steering[f"{pref}.linear_attn.dt_bias"].to(device=device, dtype=torch.float32).contiguous()
            self.gdn_norm_w = steering[f"{pref}.linear_attn.norm.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.gdn_norm_w_f32 = self.gdn_norm_w.float().contiguous()
            self.key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            self.val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        else:
            self.q_proj = _mk_lin("self_attn.q_proj")
            self.k_proj = _mk_lin("self_attn.k_proj")
            self.v_proj = _mk_lin("self_attn.v_proj")
            self.qkv_fused = FusedPackedStage([self.q_proj, self.k_proj, self.v_proj], device)
            self.o_proj = _mk_lin("self_attn.o_proj")
            self.q_norm = steering[f"{pref}.self_attn.q_norm.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.k_norm = steering[f"{pref}.self_attn.k_norm.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.idx_qk_w = steering[f"{pref}.self_attn.indexer.index_qk_proj.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.idx_q_norm = steering[f"{pref}.self_attn.indexer.q_layernorm.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.idx_k_norm = steering[f"{pref}.self_attn.indexer.k_layernorm.weight"].to(device=device, dtype=torch.bfloat16).contiguous()

    def named_lora_targets(self) -> Iterator[tuple[str, PackedQwen4Linear]]:
        prefix = f"layers.{self.layer_idx}."
        if self.layer_type == "linear_attention":
            for name in ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b"):
                yield prefix + "linear_attn." + name, getattr(self, name)
        else:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                yield prefix + "self_attn." + name, getattr(self, name)
        for name in ("gate", "up", "down"):
            yield f"{prefix}mlp.shared_expert.{name}_proj", getattr(self.mlp, f"shared_{name}")
        if self.has_ple:
            yield prefix + "ple.key_proj", self.ple_key_proj
            yield prefix + "ple.value_proj", self.ple_value_proj
        for name, hc in (("attn", self.attn_hc), ("mlp", self.mlp_hc)):
            base = f"{prefix}{name}_hyper_connection."
            yield base + "input_mix_weight_down", hc.down
            yield base + "input_mix_weight_up", hc.up
            yield base + "block_inject_weight", hc.block_inject

    def lookup_ple_cpu(self, input_ids_np: np.ndarray, cache: Qwen4Cache | None) -> torch.Tensor:
        """Compute CPU PLE embedding `[B, T, ple_embed_dim]` and advance n-gram context (pre-CUDA-Graph!)."""
        B, T = input_ids_np.shape
        ctx_len = self.cfg.ngram_size - 1
        prev_ctx = cache.ple_ctx.get(self.layer_idx) if cache is not None else None
        if prev_ctx is None:
            prev_ctx = np.full((B, ctx_len), self.cfg.eos_token_id, dtype=np.int64)
        ng_ids, new_ctx = compute_qwen4_ngram_ids_np(
            input_ids_np, prev_ctx, self.ple_mult, self.ple_vsizes, self.ple_offsets,
            eos_token_id=self.cfg.eos_token_id, ngram_size=self.cfg.ngram_size, heads_per_ngram=self.cfg.heads_per_ngram,
        )
        if cache is not None:
            cache.ple_ctx[self.layer_idx] = new_ctx
        emb_np = self.ple_reader.lookup_rows(ng_ids).reshape(B, T, self.cfg.ple_embed_dim)
        return torch.from_numpy(emb_np).to(torch.bfloat16)

    def _run_ple_from_emb(
        self, hidden_states: torch.Tensor, emb: torch.Tensor, cache: Qwen4Cache | None, *, record_hist: bool = False
    ) -> torch.Tensor:
        B, T, _ = hidden_states.shape
        k_raw, val = self.ple_kv_fused(emb)
        key_n = qwen4_rms_norm(k_raw, self.ple_norm_key, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        key_n = key_n.unflatten(-1, (self.cfg.hc_count, self.cfg.hidden_size))
        q_n = qwen4_rms_norm(hidden_states, self.ple_norm_query, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        q_n = q_n.unflatten(-1, (self.cfg.hc_count, self.cfg.hidden_size))
        gate = (key_n.float() * q_n.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.cfg.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.float().unsqueeze(-2)).to(hidden_states.dtype).flatten(-2)
        gv_norm = qwen4_rms_norm(gv, self.ple_norm_conv, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)

        if 1 <= T <= 6 and B == 1 and cache is not None:
            # Short verification blocks use the same convolution order as single-token decode.
            cbuf = cache.ple_conv[self.layer_idx]  # [1, st_len, C]
            hbuf = cache.ple_conv_hist.get(self.layer_idx) if record_hist else None
            k_c = self.cfg.ple_conv_kernel_size
            dil = self.ple_dilation
            outs = []
            for t in range(T):
                x_new = gv_norm[:, t, :]  # [1, C]
                acc = x_new.float() * self.ple_conv_w_t[k_c - 1].float().unsqueeze(0)
                for ti in range(k_c - 1):
                    acc = acc + cbuf[:, ti * dil, :].float() * self.ple_conv_w_t[ti].float().unsqueeze(0)
                if self.ple_state_len > 1:
                    cbuf[:, :-1, :].copy_(cbuf[:, 1:, :].clone())
                cbuf[:, -1, :].copy_(x_new)
                if hbuf is not None:
                    hbuf[t].copy_(cbuf[0])
                # Match the convolution output dtype used by the batched prefill path.
                outs.append(F.silu(acc.to(self.ple_conv_w.dtype).float()).to(hidden_states.dtype))
            conv_out = torch.stack(outs, dim=1) if T > 1 else outs[0].unsqueeze(1)
            return gv + conv_out

        x_c = gv_norm.transpose(1, 2)  # [B, C, T]
        st = cache.ple_conv[self.layer_idx].transpose(1, 2) if cache is not None else torch.zeros((B, x_c.shape[1], self.ple_state_len), device=x_c.device, dtype=x_c.dtype)
        x_cat = torch.cat([st, x_c], dim=-1)
        if cache is not None:
            if record_hist and B == 1:
                states = x_cat[0].unfold(-1, self.ple_state_len, 1)
                cache.ple_conv_hist[self.layer_idx][:T].copy_(states[:, 1:T + 1].permute(1, 2, 0))
            cache.ple_conv[self.layer_idx].copy_(x_cat[:, :, -self.ple_state_len:].transpose(1, 2))
        conv_out = F.conv1d(x_cat.to(self.ple_conv_w.dtype), self.ple_conv_w, bias=None, padding=0, dilation=self.ple_dilation, groups=x_c.shape[1])
        conv_out = F.silu(conv_out[:, :, -T:].float()).to(hidden_states.dtype).transpose(1, 2)
        return gv + conv_out

    def _run_gdn(self, x: torch.Tensor, cache: Qwen4Cache | None, *, record_hist: bool = False) -> torch.Tensor:
        B, T, _ = x.shape
        mixed_qkv, z_raw = self.qkvz_fused(x)
        b_p = self.in_proj_b(x.float()).to(x.dtype)
        a_p = self.in_proj_a(x.float()).to(x.dtype)

        # Fused Triton decode and verification use the same recurrent update.
        if (
            cache is not None
            and not torch.is_grad_enabled()
            and HAS_TRITON
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and self.cfg.linear_conv_kernel_dim == 4
            and self.cfg.linear_key_head_dim == self.cfg.linear_value_head_dim
        ):
            if T == 1:
                core = fused_qwen4_deltanet_decode_bt1(
                    cache.gdn_conv[self.layer_idx],
                    mixed_qkv[:, 0, :],
                    self.conv_w_t,
                    z_raw[:, 0, :],
                    b_p[:, 0, :],
                    a_p[:, 0, :],
                    self.A_exp_neg,
                    self.dt_bias,
                    self.gdn_norm_w_f32,
                    self.cfg.rms_norm_eps,
                    cache.gdn_rec[self.layer_idx],
                    n_k_heads=self.cfg.linear_num_key_heads,
                    n_v_heads=self.cfg.linear_num_value_heads,
                    head_dim=self.cfg.linear_key_head_dim,
                    gate_sigmoid=(self.cfg.output_gate_type == "sigmoid"),
                )
                return self.out_proj(core)
            if B == 1 and 2 <= T <= 6:
                core = fused_qwen4_deltanet_verify_tk(
                    cache.gdn_conv[self.layer_idx],
                    cache.gdn_conv_hist.get(self.layer_idx) if record_hist else None,
                    mixed_qkv,
                    self.conv_w_t,
                    z_raw,
                    b_p,
                    a_p,
                    self.A_exp_neg,
                    self.dt_bias,
                    self.gdn_norm_w_f32,
                    self.cfg.rms_norm_eps,
                    cache.gdn_rec[self.layer_idx],
                    cache.gdn_rec_hist.get(self.layer_idx) if record_hist else None,
                    n_k_heads=self.cfg.linear_num_key_heads,
                    n_v_heads=self.cfg.linear_num_value_heads,
                    head_dim=self.cfg.linear_key_head_dim,
                    gate_sigmoid=(self.cfg.output_gate_type == "sigmoid"),
                )
                return self.out_proj(core)

        z = z_raw.reshape(B, T, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim)
        st_len = self.cfg.linear_conv_kernel_dim - 1
        c_st = cache.gdn_conv[self.layer_idx].transpose(1, 2) if cache is not None else torch.zeros((B, mixed_qkv.shape[-1], st_len), device=x.device, dtype=mixed_qkv.dtype)
        c_cat = torch.cat([c_st, mixed_qkv.transpose(1, 2)], dim=-1)
        if cache is not None:
            if record_hist and B == 1 and self.layer_idx in cache.gdn_conv_hist:
                ch = cache.gdn_conv_hist[self.layer_idx]
                for t in range(T):
                    ch[t].copy_(c_cat[0, :, t + 1 : t + 1 + st_len].transpose(0, 1))
            cache.gdn_conv[self.layer_idx].copy_(c_cat[:, :, -st_len:].transpose(1, 2))
        conv_y = F.conv1d(c_cat.to(self.conv_w.dtype), self.conv_w, bias=None, padding=0, groups=mixed_qkv.shape[-1])
        conv_y = F.silu(conv_y[:, :, -T:].float()).to(x.dtype).transpose(1, 2)

        q, k, v = torch.split(conv_y, [self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q = q.reshape(B, T, self.cfg.linear_num_key_heads, self.cfg.linear_key_head_dim)
        k = k.reshape(B, T, self.cfg.linear_num_key_heads, self.cfg.linear_key_head_dim)
        v = v.reshape(B, T, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim)

        # Normalizing per key head before sharing it across value heads gives the same values as repeating first.
        # Convolution returns [B,C,T]. Use contiguous head rows so the norm's
        # FP32 reduction order matches one-token decode at every verify width.
        layout = torch.contiguous_format if record_hist else torch.preserve_format
        qf = q.float(memory_format=layout)
        kf = k.float(memory_format=layout)
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (self.cfg.linear_key_head_dim ** -0.5)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)

        gate_in = a_p.float() + self.dt_bias
        if x.device.type == "cpu" and record_hist and 2 <= T <= 6:
            # CPU vectorized softplus and sigmoid can round differently when
            # several tokens share a call. Match the single-token gate shape.
            gate = torch.cat([F.softplus(row) for row in gate_in.split(1, dim=1)], dim=1)
            beta = torch.cat([row.float().sigmoid() for row in b_p.split(1, dim=1)], dim=1)
        else:
            gate = F.softplus(gate_in)
            beta = b_p.float().sigmoid()
        g = self.A_exp_neg * gate
        S = cache.gdn_rec[self.layer_idx] if cache is not None else torch.zeros((B, self.cfg.linear_num_value_heads, self.cfg.linear_key_head_dim, self.cfg.linear_value_head_dim), device=x.device, dtype=torch.float32)
        s_hist = cache.gdn_rec_hist.get(self.layer_idx) if (cache is not None and record_hist and B == 1) else None

        if HAS_TRITON and x.is_cuda and T > 1 and not record_hist and not torch.is_grad_enabled():
            # Prefill: one launch runs all T steps and updates the state in place.
            core = fused_qwen4_deltanet_prefill(qf, kf, v, beta, g.exp(), S).to(x.dtype)
        else:
            rep = self.cfg.linear_num_value_heads // self.cfg.linear_num_key_heads
            if rep > 1:
                qf = qf.repeat_interleave(rep, dim=2)
                kf = kf.repeat_interleave(rep, dim=2)
            vf = v.float()
            outs = []
            for t in range(T):
                qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
                bt, gt = beta[:, t], g[:, t].exp()
                S = S * gt[:, :, None, None]
                v_pred = (S * kt[:, :, :, None]).sum(dim=-2)
                delta = (vt - v_pred) * bt[:, :, None]
                S = S + kt[:, :, :, None] * delta[:, :, None, :]
                if s_hist is not None:
                    s_hist[t].copy_(S[0])
                outs.append((S * qt[:, :, :, None]).sum(dim=-2))
            if cache is not None:
                cache.gdn_rec[self.layer_idx].copy_(S)
            core = torch.stack(outs, dim=1).to(x.dtype)
        core = qwen4_rms_norm_gated(
            core.reshape(-1, self.cfg.linear_value_head_dim),
            z.reshape(-1, self.cfg.linear_value_head_dim),
            self.gdn_norm_w,
            eps=self.cfg.rms_norm_eps,
            activation=self.cfg.output_gate_type,
        ).reshape(B, T, -1)
        return self.out_proj(core)

    def _run_full_attn_common(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_table: torch.Tensor | None,
        sin_table: torch.Tensor | None,
        *,
        cache: Qwen4Cache | None,
        start_pos: int,
        pos_t: torch.Tensor | None = None,
        use_qsa_sparse: bool = False,
        record_hist: bool = False,
    ) -> torch.Tensor:
        """QSA attention over completed groups and each query's remaining causal tail."""
        from .attention import attend

        B, T, _ = x.shape
        q_raw, k_raw, v_raw = self.qkv_fused(x)

        q_raw = q_raw.view(B, T, self.cfg.num_attention_heads, self.cfg.head_dim * 2)
        q, gate = torch.chunk(q_raw, 2, dim=-1)
        gate = gate.reshape(B, T, -1)

        q = qwen4_rms_norm(q, self.q_norm, self.cfg.rms_norm_eps).transpose(1, 2)  # [B, n_q, T, hd]
        k_new = qwen4_rms_norm(k_raw.view(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim), self.k_norm, self.cfg.rms_norm_eps).transpose(1, 2)
        v_new = v_raw.view(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim).transpose(1, 2)
        q, k_new = _apply_partial_rope(q, k_new, cos, sin, unsqueeze_dim=1)

        gs = self.cfg.indexer_compress_ratio
        iqk = F.linear(x, self.idx_qk_w.to(x.dtype))
        iq, ik = torch.split(iqk, [self.cfg.indexer_n_heads * self.cfg.indexer_head_dim, self.cfg.indexer_kv_heads * self.cfg.indexer_head_dim], dim=-1)
        iq = qwen4_rms_norm(iq.view(B, T, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim), self.idx_q_norm, self.cfg.rms_norm_eps)
        iq = _apply_partial_rope(iq, None, cos, sin, unsqueeze_dim=2)  # [B, T, H_idx, D_idx]
        ik = ik.view(B, T, self.cfg.indexer_head_dim)
        if cos_table is None:
            # Upstream pools keys first, then rotates at the group's *first* token.
            # Keep its phases with the key even when the group spans prefill and decode.
            ik = torch.cat((ik, cos.expand(B, -1, -1), sin.expand(B, -1, -1)), dim=-1)

        dynamic = pos_t is not None
        pos = (torch.arange(start_pos, start_pos + T, device=x.device) if pos_t is None
               else pos_t.long())
        end = start_pos + T
        ring = None
        ring_min_pos = None
        if cache is None:
            buffers = (k_new, v_new, None, None)
            raw = cmp = None
        else:
            buffers = cache.write_kv(self.layer_idx, k_new, v_new, start_pos, pos if dynamic else None)
            if cache.uses_uva_host:
                ring = cache._ring_buffers(self.layer_idx)
                ring_min_pos = cache._ring_min_pos(end, dynamic)
            raw = cache.qsa_k_raw[self.layer_idx]
            cmp = cache.qsa_k_cmp[self.layer_idx]
            ik = ik.to(raw.dtype)
            if self.native_mtp:
                cache.raw_history.index_copy_(1, pos, ik)
            if record_hist:
                before, incoming = cache.qsa_verify_raw[self.layer_idx]
                before.copy_(raw)
                incoming[:, :T].copy_(ik)

        def compress(keys, group_starts):
            if cos_table is None:
                keys, gc, gsine = keys.split((self.cfg.indexer_head_dim, cos.shape[-1], sin.shape[-1]), dim=-1)
                gcos, gsin = gc[:, :, 0], gsine[:, :, 0]
            else:
                gcos = cos_table.index_select(0, group_starts).unsqueeze(0)
                gsin = sin_table.index_select(0, group_starts).unsqueeze(0)
            means = keys.float().mean(dim=2).to(ik.dtype)
            means = qwen4_rms_norm(means, self.idx_k_norm, self.cfg.rms_norm_eps)
            return _apply_partial_rope(means.unsqueeze(2), None, gcos, gsin, unsqueeze_dim=2).squeeze(2)

        if dynamic:
            # Positions change on graph replay. Every index and conditional write stays on device.
            gids = pos[0] // gs + torch.arange((T + gs - 1) // gs, device=x.device)
            starts = gids * gs
            members = starts[:, None] + torch.arange(gs, device=x.device)
            slots = members.flatten() % raw.shape[1]
            if T + gs - 1 > raw.shape[1]:
                # The last proposal can overwrite the first group's oldest member.
                # Assemble groups from the prefix and new keys before reusing its slot.
                offset = members.flatten() - pos[0]
                keys = torch.where(
                    (offset >= 0)[None, :, None], ik.index_select(1, offset.clamp(0, T - 1)),
                    raw.index_select(1, slots),
                )
                raw.index_copy_(1, pos % raw.shape[1], ik)
            else:
                raw.index_copy_(1, pos % raw.shape[1], ik)
                keys = raw.index_select(1, slots)
            keys = keys.view(B, -1, gs, ik.shape[-1])
            updated = compress(keys, starts)
            complete = starts + gs <= pos[-1] + 1
            cmp.index_copy_(1, gids, torch.where(complete[None, :, None], updated, cmp.index_select(1, gids)))
            compressed = cmp
        else:
            rem = start_pos % gs
            aligned = start_pos - rem
            if rem:
                slots = torch.arange(aligned, start_pos, device=x.device) % raw.shape[1]
                extended = torch.cat((raw.index_select(1, slots), ik), dim=1)
            else:
                extended = ik
            count = extended.shape[1] // gs
            compressed = None
            if count:
                keys = extended[:, :count * gs].reshape(B, count, gs, ik.shape[-1])
                starts = torch.arange(aligned, aligned + count * gs, gs, device=x.device)
                compressed = compress(keys, starts)
                if cmp is not None:
                    cmp[:, aligned // gs:end // gs].copy_(compressed)
            if raw is not None:
                n = min(T, raw.shape[1])
                raw.index_copy_(1, pos[-n:] % raw.shape[1], ik[:, -n:])
                compressed = cmp[:, :end // gs]

        if cache is None and torch.is_grad_enabled():
            from .attention import qsa_attention_torch, select_qsa_groups

            budget = self.cfg.indexer_budget
            dense = min(T, budget)
            parts = []
            if dense:
                prefix = [v[:, :, :dense] for v in (q, k_new, v_new)]
                if not q.is_cuda:
                    prefix = [v.float() for v in prefix]
                parts.append(F.scaled_dot_product_attention(
                    *prefix, is_causal=True, enable_gqa=q.shape[1] != k_new.shape[1],
                ).to(q.dtype))
            if dense < T:
                # Group IDs are discrete. Only the selected queries, keys and values need gradients.
                with torch.no_grad():
                    groups = select_qsa_groups(iq[:, dense:], compressed, pos[dense:], budget, gs)
                parts.append(qsa_attention_torch(
                    q[:, :, dense:], *buffers, groups, pos[dense:], q.shape[-1] ** -0.5, gs, 0,
                ))
            attn_out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
        else:
            attn_out = attend(
                q, iq, compressed, buffers, pos.int(), self.cfg.indexer_budget, gs,
                cache.kv_mode_id if cache is not None else 0,
                cache.host_staging if cache is not None else None,
                end=end, dynamic=dynamic, sparse=use_qsa_sparse, ring=ring, ring_min_pos=ring_min_pos,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, T, -1)
        attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out)

    def forward_pass1(
        self,
        hidden_states: torch.Tensor,
        ple_emb: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_table: torch.Tensor | None,
        sin_table: torch.Tensor | None,
        cache: Qwen4Cache | None,
        *,
        start_pos: int,
        pos_t: torch.Tensor | None = None,
        use_qsa_sparse: bool = False,
        record_hist: bool = False,
    ) -> torch.Tensor:
        if self.has_ple:
            assert ple_emb is not None
            hidden_states = hidden_states + self._run_ple_from_emb(hidden_states, ple_emb, cache, record_hist=record_hist)

        h_in, hyper_in, inj = self.attn_hc(hidden_states)
        if self.layer_type == "linear_attention":
            a_out = self._run_gdn(h_in, cache, record_hist=record_hist)
        else:
            a_out = self._run_full_attn_common(
                h_in, cos, sin, cos_table, sin_table,
                cache=cache,
                start_pos=start_pos, pos_t=pos_t, use_qsa_sparse=use_qsa_sparse,
                record_hist=record_hist,
            )
        combine = self._combine_native if self.native_mtp or torch.is_grad_enabled() else fused_hc_combine
        hidden_states = combine(hyper_in, a_out, inj)

        h_in, hyper_in, inj = self.mlp_hc(hidden_states)
        m_out = self.mlp(h_in)
        return combine(hyper_in, m_out, inj)

    @staticmethod
    def _combine_native(h, delta, inject):
        return h + (delta.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


class Qwen4CUDAModel:
    """Complete `qwen4-packed-1` and `qwen4-packed-1-split` CUDA engine."""

    def __init__(
        self,
        packed_dir: str | Path,
        device: str | torch.device = "cuda",
        router_mode: str | None = None,
        cold_cache_mb: int = 256,
        gpu_expert_mb: int | str | None = None,
        cold_experts: str | None = None,
        ple_ram_mb: float = 0.0,
        kv_mode: str | None = None,
        ple_table: str | Path | None = None,
    ):
        self.packed_dir = Path(packed_dir)
        self.device = torch.device(device)
        self.gradient_checkpointing = False
        self._caches: weakref.WeakSet[Qwen4Cache] = weakref.WeakSet()
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=True)
        self.manifest = json.loads((self.packed_dir / "manifest.json").read_text())
        cfg = json.loads((self.packed_dir / "config.json").read_text())
        self.config = Qwen4Config.from_dict(cfg)
        self.is_split = str(self.manifest.get("format", "")).endswith("-split")
        if not self.is_split and router_mode is not None:
            self.set_router_mode(router_mode)

        luts_raw = st_load_pt(str(self.packed_dir / "luts.safetensors"))
        self.luts = {k: v.to(self.device) for k, v in luts_raw.items()}
        luts_np = {k: v.cpu().numpy() for k, v in luts_raw.items()}

        self.steering = st_load_pt(str(self.packed_dir / "steering.safetensors"))
        self._split_routers = SplitRouters(self.steering, self.manifest, self.config.num_hidden_layers)
        self.router_modes = self.available_router_modes = self._split_routers.modes
        self.active_router_mode = self.manifest.get("default_router_mode")
        if self.is_split and router_mode is not None:
            self.active_router_mode = router_mode
        if self.is_split and self.active_router_mode is not None:
            for i, weight in enumerate(self._split_routers.for_mode(self.active_router_mode)):
                self.steering[f"model.language_model.layers.{i}.mlp.gate.weight"] = weight
        ple_dir = resolve_ple_table_dir(self.packed_dir, self.manifest, ple_table)
        if ple_dir is None and any(1 <= i <= self.config.num_hidden_layers for i in self.config.ple_layer_ids):
            raise FileNotFoundError(f"Missing Qwen4 n-gram table for {self.packed_dir}. Set ple_table or --ple-table.")

        with ExitStack() as opened:
            self.embed = PackedQwen4Embed(self.packed_dir, self.luts, self.device)
            opened.callback(self.embed.close)
            self.lm_head = PackedQwen4LMHead(self.packed_dir, self.luts, self.device)
            self.ple_reader = PLETableReader(ple_dir, luts_np, ple_ram_mb) if ple_dir is not None else None
            if self.ple_reader is not None:
                opened.callback(self.ple_reader.close)

            layer_metas = [json.loads((self.packed_dir / f"layer_{i:02d}_meta.json").read_text()) for i in range(self.config.num_hidden_layers)]
            self.cold_store = ColdExpertBlobStore(self.packed_dir, layer_metas, max_cache_bytes=cold_cache_mb * 1024 * 1024) if self.is_split else None
            if self.cold_store is not None:
                opened.callback(self.cold_store.close)

            self.layers: list[Qwen4DecoderLayer] = []
            for i in range(self.config.num_hidden_layers):
                lt = st_load_pt(str(self.packed_dir / f"layer_{i:02d}_packed.safetensors"))
                self.layers.append(Qwen4DecoderLayer(
                    i, lt, layer_metas[i], self.steering, self.luts, self.config, self.device,
                    ple_reader=self.ple_reader, cold_store=self.cold_store,
                ))
                del lt
            self.cold_pinned: PinnedArena | None = None
            if self.cold_store is not None:
                budget = self._gpu_promote_budget(gpu_expert_mb)
                if self._cold_experts_mode(cold_experts) == "resident":
                    self._load_cold_resident(budget)
                else:
                    self.cold_store.gpu_promote = budget
            # Unsupported expert layouts select routes on the CPU, including in whole-RAM packs.
            self._graph_safe_experts = all(layer.mlp._fast_moe for layer in self.layers)

            self.final_mixer = Qwen4GatedResidual(
                "model.language_model.hyper_connection_mixer", None, None, None, self.steering, self.luts, self.config, self.device, use_combine=False
            )

            # Precompute RoPE cos/sin table (grows dynamically if seq_len > table_len)
            rot_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
            self.inv_freq = (1.0 / (self.config.rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))).to(self.device)
            self._rope_len = 0
            self.cos_table: torch.Tensor = torch.empty(0, device=self.device)
            self.sin_table: torch.Tensor = torch.empty(0, device=self.device)
            self._ensure_rope(max(8192, min(self.config.max_position_embeddings, 32768)))

            self._close_files = weakref.finalize(self, opened.pop_all().close)

    def _cold_experts_mode(self, cold_experts: str | None) -> str:
        mode = (cold_experts or os.environ.get("LAMQ_QWEN4_COLD_EXPERTS", "disk")).strip().lower()
        if mode not in ("disk", "resident"):
            raise ValueError(f"cold_experts must be 'disk' or 'resident', not {mode!r}")
        return mode

    def _load_cold_resident(self, budget: GpuPromoteBudget | None) -> None:
        """Read every cold expert once at load time. Whole layers go to VRAM while the budget lasts and the rest to
        mapped pinned host memory, so split decode runs the fused MoE and CUDA graphs with no reads from disk."""
        assert self.cold_store is not None
        host_ok = probe_cuda_uva(self.device)
        arena = PinnedArena() if host_ok else None
        gpu_bytes = host_bytes = 0
        t0 = time.perf_counter()
        for layer in self.layers:
            mlp = layer.mlp
            cold = self.cold_store.read_layer(layer.layer_idx)
            if not mlp.cold_resident_supported(cold):
                print(f"[qwen4] layer {layer.layer_idx}: cold experts stay on disk (unsupported expert format)",
                      file=sys.stderr)
                continue
            need = sum(a.nbytes for rec in cold.values() for side in ("gu", "dn")
                       for k, a in rec[side].items() if k in ("codes", "scales"))
            if budget is not None and budget.take(need):
                gpu_bytes += mlp.make_cold_resident(cold, None)
            elif arena is not None:
                host_bytes += mlp.make_cold_resident(cold, arena)
            else:
                print(f"[qwen4] layer {layer.layer_idx}: cold experts stay on disk (no VRAM budget left and this "
                      "device cannot map pinned host memory)", file=sys.stderr)
            del cold
        self.cold_pinned = arena
        print(f"[qwen4] resident cold experts: {gpu_bytes / 2**30:.2f} GiB VRAM, {host_bytes / 2**30:.2f} GiB pinned "
              f"host ({(arena.reserved if arena else 0) / 2**30:.2f} GiB reserved) in {time.perf_counter() - t0:.1f}s",
              file=sys.stderr)

    def _gpu_promote_budget(self, gpu_expert_mb: int | str | None) -> GpuPromoteBudget | None:
        """Split packs only: VRAM kept for cold experts after first use. uto leaves 2 GiB free."""
        value = gpu_expert_mb if gpu_expert_mb is not None else os.environ.get("LAMQ_QWEN4_GPU_EXPERT_MB", "0")
        if self.device.type != "cuda":
            return None
        if str(value).strip().lower() == "auto":
            free, _ = torch.cuda.mem_get_info(self.device)
            nbytes = free - 2 * 1024 ** 3
        else:
            nbytes = int(float(value) * 1024 * 1024)
        return GpuPromoteBudget(nbytes) if nbytes > 0 else None

    def _ensure_rope(self, needed: int) -> None:
        if needed <= self._rope_len:
            return
        new_len = max(needed, self._rope_len * 2, 8192)
        pos = torch.arange(0, new_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_table = emb.cos().to(torch.bfloat16).contiguous()
        self.sin_table = emb.sin().to(torch.bfloat16).contiguous()
        self._rope_len = new_len

    def _interleaved_rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions[0, :, None].float() * self.inv_freq
        for axis in (1, 2):
            section = slice(axis, self.config.mrope_section[axis] * 3, 3)
            freqs[:, section] = positions[axis, :, None].float() * self.inv_freq[section]
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(0)
        return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)

    @staticmethod
    def _positions_3d(positions, length):
        indices = torch.as_tensor(positions)
        if (indices.shape != (3, length) or indices.is_floating_point()
                or indices.is_complex() or indices.dtype == torch.bool):
            raise ValueError(f"position_ids_3d must contain integers of shape (3, {length})")
        indices = indices.long()
        if (indices < 0).any():
            raise ValueError("position_ids_3d must be nonnegative")
        return indices

    def _image_rows(self, ids_np, image_embeds, image_token_id):
        rows = np.flatnonzero(ids_np.reshape(-1) == image_token_id)
        images = torch.as_tensor(image_embeds, device=self.device, dtype=torch.bfloat16)
        if images.shape != (len(rows), self.config.hidden_size):
            raise ValueError(f"expected image_embeds of shape ({len(rows)}, {self.config.hidden_size}) for the image placeholders")
        return rows, images

    def _scatter_image_rows(self, ids_np, rows, images):
        embeds = self.embed.lookup_cpu(ids_np).to(self.device)
        embeds.view(-1, embeds.shape[-1]).index_copy_(0, torch.as_tensor(rows, device=self.device), images)
        return embeds

    def named_lora_targets(self) -> Iterator[tuple[str, PackedQwen4Linear]]:
        for layer in self.layers:
            yield from layer.named_lora_targets()

    def attach_adapter(self, loaded_adapters) -> int:
        """Validate the entire replacement before disturbing any live adapter or graph."""
        from ..lora import _adapter_pairs

        pairs = list(_adapter_pairs(loaded_adapters, dict(self.named_lora_targets())))
        self.clear_adapters()
        for _, target, a, b in pairs:
            target.user_loras.append((a, b))
        return len(pairs)

    def clear_adapters(self) -> None:
        for cache in self._caches:
            cache._cg_map.clear()
        self.lm_head._cg_argmax_t1 = None
        for _, linear in self.named_lora_targets():
            linear.user_loras.clear()

    def set_router_mode(self, mode: str) -> None:
        if not self.is_split:
            if mode != "stock":
                raise ValueError(f"Unknown router mode {mode!r} for a whole Qwen4 pack. Available mode: stock")
            return
        for layer, weight in zip(self.layers, self._split_routers.for_mode(mode)):
            # In place: captured CUDA graphs keep reading this tensor.
            layer.mlp.router_w.copy_(weight.to(device=self.device, dtype=torch.float32))
        self.active_router_mode = mode

    def close(self) -> None:
        self._close_files()

    def resolve_kv_mode(self, max_seq: int, *, batch_size: int = 1) -> str:
        if self.kv_mode != "auto":
            return self.kv_mode
        if self.device.type != "cuda":
            return "bf16"
        free, _ = torch.cuda.mem_get_info(self.device)
        available = free + torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        cfg = self.config
        layers = cfg.layer_types.count("full_attention") * batch_size
        groups = (max_seq + cfg.indexer_compress_ratio - 1) // cfg.indexer_compress_ratio
        rows = groups * cfg.indexer_compress_ratio * layers * 2 * cfg.num_key_value_heads
        index_bytes = groups * layers * cfg.indexer_head_dim * 2
        gib = 1 << 30
        if rows * (2 * cfg.head_dim) + index_bytes + gib <= available:
            return "bf16"
        q8_bytes = rows * (cfg.head_dim + 2 * (cfg.head_dim // 32)) + index_bytes
        q4_bytes = rows * (cfg.head_dim // 2 + 2 * (cfg.head_dim // 32)) + index_bytes
        reserve = 3 * gib // 4
        if q8_bytes + reserve <= available:
            mode = "q8_0"
        elif q4_bytes + reserve <= available:
            mode = "q4_0"
        else:
            mode = "host_q8"
        print(f"[qwen4] auto global_kv -> {mode} (free VRAM {available / gib:.2f} GiB for {max_seq} ctx)", file=sys.stderr)
        return mode

    def make_cache(
        self,
        batch_size: int = 1,
        max_seq: int = 2048,
        *,
        max_needed: int | None = None,
    ) -> Qwen4Cache:
        cache = Qwen4Cache(
            self.config,
            batch_size=batch_size,
            device=self.device,
            max_seq=max_seq,
            kv_mode=self.resolve_kv_mode(max_seq if max_needed is None else max_needed, batch_size=batch_size),
        )
        self._caches.add(cache)
        return cache

    def _run_core_body(
        self,
        x_emb: torch.Tensor,       # [B, T, H] bf16
        ple_embs: dict[int, torch.Tensor],
        cache: Qwen4Cache | None,
        *,
        start_pos: int,
        pos_t: torch.Tensor | None,
        use_qsa_sparse: bool,
        record_hist: bool = False,
        logits_mode: str = "all",
        return_wide_hidden: bool = False,
        position_ids_3d: torch.Tensor | None = None,
        rope_delta: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run the device body, returning the pre-mixer residual only for a native drafter."""
        if position_ids_3d is not None:
            cos, sin = self._interleaved_rope(position_ids_3d)
        elif pos_t is not None:
            rope_pos = pos_t + rope_delta if rope_delta else pos_t
            cos = self.cos_table.index_select(0, rope_pos).unsqueeze(0)
            sin = self.sin_table.index_select(0, rope_pos).unsqueeze(0)
        else:
            T = x_emb.shape[1]
            rope_start = start_pos + rope_delta
            cos = self.cos_table[rope_start : rope_start + T].unsqueeze(0)
            sin = self.sin_table[rope_start : rope_start + T].unsqueeze(0)

        group_cos, group_sin = self.cos_table, self.sin_table
        if position_ids_3d is not None or rope_delta or (cache is not None and cache.qsa_mrope):
            group_cos = group_sin = None
        # A mutable cache belongs to inference. Checkpoint only pure, cache-free layer calls.
        with torch.set_grad_enabled(cache is None and torch.is_grad_enabled()):
            checkpoint_layers = self.gradient_checkpointing and torch.is_grad_enabled()
            if checkpoint_layers:
                from torch.utils.checkpoint import checkpoint

            h = x_emb.repeat(1, 1, self.config.hc_count)  # [B, T, 4*H]
            for layer in self.layers:
                run_layer = layer.forward_pass1
                if checkpoint_layers:
                    run_layer = partial(checkpoint, run_layer, use_reentrant=False)
                h = run_layer(
                    h, ple_embs.get(layer.layer_idx), cos, sin, group_cos, group_sin, cache,
                    start_pos=start_pos, pos_t=pos_t, use_qsa_sparse=use_qsa_sparse,
                    record_hist=record_hist,
                )
            if return_wide_hidden and logits_mode == "none":
                return None, h
            h_final = self.final_mixer(h)
            hidden = h if return_wide_hidden else h_final
            if logits_mode == "none":
                return None, h_final
            return self.lm_head(h_final[:, -1:, :] if logits_mode == "last" else h_final), hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Qwen4Cache | None = None,
        return_hidden: bool = False,
        *,
        return_wide_hidden: bool = False,
        use_cuda_graph: bool = True,
        record_hist: bool = False,
        logits_mode: str = "all",
        inputs_embeds: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        image_token_id: int = IMAGE_TOKEN_ID,
        position_ids_3d: torch.Tensor | np.ndarray | None = None,
        rope_delta: int = 0,
    ):
        """Return logits, optionally paired with the wide (pre-mixer) or ordinary hidden state."""
        if logits_mode not in ("all", "last", "none"):
            raise ValueError("logits_mode must be 'all', 'last' or 'none'")
        B, T = input_ids.shape
        ids_np = input_ids.detach().cpu().numpy().astype(np.int64)
        start_pos = cache.seen_tokens if cache is not None else 0
        end_pos = start_pos + T
        if image_embeds is not None:
            if inputs_embeds is not None:
                raise ValueError("supply either image_embeds or inputs_embeds")
            rows, images = self._image_rows(ids_np, image_embeds, image_token_id)
            inputs_embeds = self._scatter_image_rows(ids_np, rows, images)
        if inputs_embeds is not None:
            inputs_embeds = torch.as_tensor(inputs_embeds, device=self.device, dtype=torch.bfloat16)
            if inputs_embeds.shape != (B, T, self.config.hidden_size):
                raise ValueError(f"inputs_embeds must have shape ({B}, {T}, {self.config.hidden_size})")
        if position_ids_3d is not None:
            position_ids_3d = self._positions_3d(position_ids_3d, T).to(self.device)
        if cache is not None and position_ids_3d is None and not rope_delta:
            rope_delta = cache.rope_delta
        if position_ids_3d is None and start_pos + rope_delta < 0:
            raise ValueError("rope_delta places the continuation before rotary position zero")
        self._ensure_rope(end_pos + max(rope_delta, 0) + self.config.indexer_compress_ratio + 16)
        if cache is not None:
            if position_ids_3d is not None or rope_delta:
                cache._set_qsa_mrope(True, (self.cos_table, self.sin_table))
                cache.rope_delta = int(rope_delta)
            cache.ensure_capacity(end_pos + self.config.indexer_compress_ratio)
            if record_hist:
                cache.ensure_verify_buffers(max_t=max(6, T))

        # Pre-compute CPU embed + Layer-1 PLE outside CUDA Graph (<0.15 ms)
        x_emb = self.embed.lookup_cpu(ids_np) if inputs_embeds is None else inputs_embeds
        if cache is not None and x_emb.requires_grad:
            x_emb = x_emb.detach()
        ple_cpu: dict[int, torch.Tensor] = {}
        for L in self.layers:
            if L.has_ple:
                ple_cpu[L.layer_idx] = L.lookup_ple_cpu(ids_np, cache)

        # Full-step CUDA Graph for single-token decode and up to five proposals.
        can_graph = (
            use_cuda_graph
            and self.device.type == "cuda"
            and self._graph_safe_experts
            and cache is not None
            and (cache.kv_mode != "host_q8" or cache.uses_uva_host)
            and logits_mode != "none"
            and B == 1
            and 1 <= T <= 6
        )
        if can_graph:
            assert cache is not None
            use_qsa_sparse = end_pos > self.config.indexer_budget
            cg_key = (T, use_qsa_sparse, cache.cap, bool(record_hist), self._rope_len, return_wide_hidden)
            if start_pos < self.config.indexer_budget < end_pos:
                cg_key += ("cross_budget", self.config.indexer_budget - start_pos)
            if cache.qsa_mrope:
                cg_key += (rope_delta, position_ids_3d is not None)
            if cache.uses_uva_host:
                # Before the first wrap even the oldest rows are resident. After it,
                # replays use device positions and reserve space for rejected proposals.
                cg_key += (cache._ring_min_pos(end_pos, dynamic=True),)
            ent = cache._cg_map.get(cg_key)
            pos_vec = torch.arange(start_pos, start_pos + T, dtype=torch.long, device=self.device)
            if ent is None:
                self._caches.add(cache)  # Also cover caches constructed outside make_cache().
                io: dict[str, torch.Tensor] = {}
                io["x_emb"] = torch.empty((1, T, self.config.hidden_size), dtype=torch.bfloat16, device=self.device)
                io["pos_t"] = torch.zeros((T,), dtype=torch.long, device=self.device)
                for li, pe in ple_cpu.items():
                    io[f"ple_{li}"] = torch.empty_like(pe, device=self.device)

                # Snapshot mutable cache state before warmup + graph capture so real step executes cleanly once!
                snap = cache.clone_state()
                io["x_emb"].copy_(x_emb)
                io["pos_t"].copy_(pos_vec)
                if position_ids_3d is not None:
                    io["position_ids_3d"] = position_ids_3d.contiguous().clone()
                for li, pe in ple_cpu.items():
                    io[f"ple_{li}"].copy_(pe)
                ple_in = {li: io[f"ple_{li}"] for li in ple_cpu}

                # Warmup 2x on a side stream (ensures Triton kernels & cuBLAS handles are initialized)
                s_cap = torch.cuda.Stream(device=self.device)
                s_cap.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s_cap):
                    for _ in range(2):
                        self._run_core_body(
                            io["x_emb"], ple_in, cache,
                            start_pos=start_pos, pos_t=io["pos_t"],
                            position_ids_3d=io.get("position_ids_3d"), rope_delta=rope_delta,
                            use_qsa_sparse=use_qsa_sparse,
                            record_hist=record_hist,
                            return_wide_hidden=return_wide_hidden,
                        )
                torch.cuda.current_stream(self.device).wait_stream(s_cap)
                torch.cuda.synchronize(self.device)
                cache.restore_state(snap)

                g = torch.cuda.CUDAGraph()
                s_cap.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.graph(g, stream=s_cap):
                    lg_out, hf_out = self._run_core_body(
                        io["x_emb"], ple_in, cache,
                        start_pos=start_pos, pos_t=io["pos_t"],
                        position_ids_3d=io.get("position_ids_3d"), rope_delta=rope_delta,
                        use_qsa_sparse=use_qsa_sparse,
                        record_hist=record_hist,
                        return_wide_hidden=return_wide_hidden,
                    )
                io["logits"] = lg_out
                io["hidden"] = hf_out
                cache._cg_map[cg_key] = (g, io)
                ent = (g, io)
                # Graph capture ran on a clean snapshot -> restore & replay once for the actual tokens!
                cache.restore_state(snap)

            g, io = ent
            io["x_emb"].copy_(x_emb, non_blocking=True)
            io["pos_t"].copy_(pos_vec, non_blocking=True)
            if position_ids_3d is not None:
                io["position_ids_3d"].copy_(position_ids_3d, non_blocking=True)
            for li, pe in ple_cpu.items():
                io[f"ple_{li}"].copy_(pe, non_blocking=True)
            g.replay()
            cache.seen_tokens += T
            logits = io["logits"][:, -1:, :] if logits_mode == "last" else io["logits"]
            return (logits, io["hidden"]) if return_hidden or return_wide_hidden else logits

        # Eager / prefill / split / CPU path
        x_emb = x_emb.to(self.device)
        ple_dev = {li: pe.to(self.device) for li, pe in ple_cpu.items()}
        logits, h_final = self._run_core_body(
            x_emb, ple_dev, cache,
            start_pos=start_pos, pos_t=None,
            use_qsa_sparse=(end_pos > self.config.indexer_budget),
            record_hist=record_hist,
            logits_mode=logits_mode,
            return_wide_hidden=return_wide_hidden,
            position_ids_3d=position_ids_3d, rope_delta=rope_delta,
        )
        if cache is not None:
            cache.seen_tokens += T
        return (logits, h_final) if return_hidden or return_wide_hidden else logits

    @torch.no_grad()
    def prefill(
        self,
        prompt_ids: list[int] | torch.Tensor,
        cache: Qwen4Cache,
        *,
        chunk: int = 512,
        drafter: Qwen4DrafterCUDA | Qwen4NativeMTPCUDA | None = None,
        d_kv: Qwen4DrafterCacheCUDA | Qwen4NativeMTPCacheCUDA | None = None,
        previous_hidden: torch.Tensor | None = None,
        save_prefix: Callable[[torch.Tensor | None], None] | None = None,
        inputs_embeds: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        image_token_id: int = IMAGE_TOKEN_ID,
        position_ids_3d: torch.Tensor | np.ndarray | None = None,
        rope_delta: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume an uncached prompt suffix. Only its final token needs vocabulary logits."""
        ids = torch.as_tensor(prompt_ids, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("prefill requires one nonempty prompt")
        wide = getattr(drafter, "needs_wide_hidden", False)
        if wide and previous_hidden is None and d_kv is not None:
            previous_hidden = d_kv.last_hidden
        if drafter is not None and (d_kv is None or (cache.seen_tokens and previous_hidden is None)):
            raise ValueError("drafted prefill requires its cache and the last hidden state of any reused prefix")
        length = ids.shape[1]
        if inputs_embeds is not None:
            if image_embeds is not None:
                raise ValueError("supply either image_embeds or inputs_embeds")
            inputs_embeds = torch.as_tensor(inputs_embeds, device=self.device, dtype=torch.bfloat16)
            if inputs_embeds.shape != (1, length, self.config.hidden_size):
                raise ValueError(f"inputs_embeds must have shape (1, {length}, {self.config.hidden_size})")
        if position_ids_3d is not None:
            position_ids_3d = self._positions_3d(position_ids_3d, length)
        if image_embeds is not None:
            ids_np = ids.detach().cpu().numpy()
            rows, images = self._image_rows(ids_np, image_embeds, image_token_id)
        step = chunk if chunk and chunk > 0 else 512
        start = 0
        while start < length:
            end = min(start + step, length)
            if save_prefix is not None and start < length - 1:
                end = min(end, length - 1)
            final = end == length
            tokens = ids[:, start:end]
            chunk_embeds = None if inputs_embeds is None else inputs_embeds[:, start:end]
            if image_embeds is not None:
                first, last = rows.searchsorted((start, end))
                if last > first:
                    chunk_embeds = self._scatter_image_rows(
                        ids_np[:, start:end], rows[first:last] - start, images[first:last],
                    )
            chunk_positions = None if position_ids_3d is None else position_ids_3d[:, start:end]
            if drafter is not None and chunk_embeds is None:
                chunk_embeds = self.embed(tokens)
            if final or drafter is not None:
                logits, hidden = self.forward(
                    tokens, cache=cache, return_hidden=True, return_wide_hidden=wide, use_cuda_graph=False,
                    logits_mode="last" if final else "none",
                    inputs_embeds=chunk_embeds, position_ids_3d=chunk_positions, rope_delta=rope_delta,
                )
                if drafter is not None:
                    # Token i is paired with the target hidden state at i - 1, including across chunks.
                    if previous_hidden is None:
                        draft_ids, paired = tokens[:, 1:], hidden[:, :-1]
                    else:
                        draft_ids = tokens
                        paired = torch.cat((previous_hidden, hidden[:, :-1]), dim=1)
                    if draft_ids.shape[1]:
                        draft_embeds = chunk_embeds[:, -draft_ids.shape[1]:]
                        if wide:
                            positions = None if chunk_positions is None else chunk_positions[:, -draft_ids.shape[1]:]
                            drafter.step(draft_embeds, paired, kv_cache=d_kv, logits=False,
                                         position_ids_3d=positions, rope_delta=cache.rope_delta, use_cuda_graph=False)
                        else:
                            drafter.step(draft_embeds, paired, kv_cache=d_kv)
                    del paired
                previous_hidden = hidden[:, -1:, :].clone()
                if wide:
                    d_kv.rope_delta = cache.rope_delta
                    d_kv.last_hidden = previous_hidden
                del hidden
            else:
                self.forward(tokens, cache=cache, use_cuda_graph=False, logits_mode="none",
                             inputs_embeds=chunk_embeds, position_ids_3d=chunk_positions, rope_delta=rope_delta)
            if save_prefix is not None and end == length - 1:
                save_prefix(previous_hidden)
            if final:
                return logits, previous_hidden
            start = end


class Qwen4DrafterCacheCUDA:
    """Tiny pre-allocated 2-layer causal KV cache for `Qwen4DrafterCUDA` (~4 KB/token)."""

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, device: torch.device, max_seq: int = 2048):
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.cap = max(1, int(max_seq))
        self.seen = 0
        self.k = [torch.zeros((1, n_kv_heads, self.cap, head_dim), dtype=torch.bfloat16, device=device) for _ in range(n_layers)]
        self.v = [torch.zeros((1, n_kv_heads, self.cap, head_dim), dtype=torch.bfloat16, device=device) for _ in range(n_layers)]

    def ensure_capacity(self, needed: int) -> None:
        if needed <= self.cap:
            return
        new_cap = max(needed, min(self.cap * 2, self.cap + 4096))
        for buffers in (self.k, self.v):
            for li, old in enumerate(buffers):
                new = old.new_empty((1, self.n_kv_heads, new_cap, self.head_dim))
                new[:, :, :self.seen].copy_(old[:, :, :self.seen])
                buffers[li] = new
        self.cap = new_cap

    def snapshot_cpu(self) -> dict[str, torch.Tensor]:
        return {
            f"draft.{name}.{li}": value[:, :, :self.seen].to("cpu", copy=True).contiguous()
            for name, layers in (("k", self.k), ("v", self.v)) for li, value in enumerate(layers)
        }

    def truncate(self, pos: int) -> None:
        if not 0 <= pos <= self.seen:
            raise ValueError(f"cannot truncate drafter cache of length {self.seen} to {pos}")
        self.seen = pos

    def restore(self, tensors: dict[str, torch.Tensor], seen: int) -> None:
        self.ensure_capacity(seen)
        for name, layers in (("k", self.k), ("v", self.v)):
            for li, value in enumerate(layers):
                value[:, :, :seen].copy_(tensors[f"draft.{name}.{li}"])
        self.seen = seen


def _drafter_attention(q, k, v, start_pos: int):
    """Causal grouped-query attention. Keep decode eager and bound prefill scores in both axes."""
    b, heads, length, dim = q.shape
    kv_heads = k.shape[1]
    rep = heads // kv_heads
    scale = dim ** -0.5
    if length == 1:
        query = q.reshape(b, kv_heads, rep, dim).float()
        scores = (query @ k.float().transpose(-1, -2)) * scale
        return (scores.softmax(-1) @ v.float()).to(q.dtype).reshape_as(q)

    out = torch.empty_like(q)
    for lo in range(0, length, 16):
        hi = min(lo + 16, length)
        query = q[:, :, lo:hi].reshape(b, kv_heads, rep * (hi - lo), dim).float()
        pos = torch.arange(start_pos + lo, start_pos + hi, device=q.device)
        maximum = torch.full_like(query[..., :1], -torch.inf)
        total = torch.zeros_like(maximum)
        acc = torch.zeros_like(query)
        for left in range(0, start_pos + hi, 2048):
            right = min(left + 2048, start_pos + hi)
            scores = (query @ k[:, :, left:right].float().transpose(-1, -2)) * scale
            mask = torch.arange(left, right, device=q.device) > pos[:, None]
            scores.view(b, heads, hi - lo, -1).masked_fill_(mask, -torch.inf)
            new_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            rescale = (maximum - new_max).exp()
            weights = (scores - new_max).exp()
            total = rescale * total + weights.sum(-1, keepdim=True)
            acc = rescale * acc + weights @ v[:, :, left:right].float()
            maximum = new_max
        out[:, :, lo:hi] = (acc / total).reshape(b, heads, hi - lo, dim)
    return out


class Qwen4DrafterCUDA:
    """51.9 MB 4-bit `nvfp4r` 2-layer Eagle-3 speculative drafter reusing target embed & lm_head.

    On CUDA, decodes the 4-bit `nvfp4r` weights once at load time into fused BF16 projections (~184 MB VRAM,
    absorbing the block-16 Hadamard rotation) so 3-step drafting runs in <1 ms of pure cuBLAS GEMV + SDPA.
    """

    needs_wide_hidden = False
    default_draft_steps = 2

    def __init__(self, drafter_dir: str | Path, device: str | torch.device = "cuda"):
        p = Path(drafter_dir)
        self.packed_dir = p
        self._prefix_identity = str(p.resolve())
        self.device = torch.device(device)
        self.cfg = json.loads((p / "config.json").read_text())
        self.d_model = int(self.cfg["d_model"])
        self.n_heads = int(self.cfg["n_heads"])
        self.n_kv_heads = int(self.cfg["n_kv_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(self.cfg["n_layers"])
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        st = st_load_pt(str(p / "drafter_4bit.safetensors"))
        self._fused_bf16 = self.device.type == "cuda"

        if self._fused_bf16:
            H16 = _h16_dev(self.device)

            def _dec_w(nm: str) -> torch.Tensor:
                m, n = (int(v) for v in self.cfg["linears"][nm]["shape"])
                codes = st[f"{nm}.codes"].to(self.device)
                bscales = st[f"{nm}.block_scales"].to(self.device)
                outer = st[f"{nm}.outer"].to(self.device)
                s_blk = st[f"{nm}.s_blk"].to(device=self.device, dtype=torch.float32)
                W = decode_nvfp4(codes, bscales, outer).reshape(m, n // 16, 16)
                W_eff = torch.matmul(W, H16) * s_blk[None, None, :]
                return W_eff.reshape(m, n).to(torch.bfloat16).contiguous()

            self.fc_fuse_w = _dec_w("fc_fuse")
            self.norm_out = st["norm_out.weight"].to(device=self.device, dtype=torch.bfloat16).contiguous()
            self.blocks = []
            for i in range(self.n_layers):
                bp = f"blocks.{i}"
                qkv_w = torch.cat([_dec_w(f"{bp}.q_proj"), _dec_w(f"{bp}.k_proj"), _dec_w(f"{bp}.v_proj")], dim=0).contiguous()
                gu_w = torch.cat([_dec_w(f"{bp}.gate_proj"), _dec_w(f"{bp}.up_proj")], dim=0).contiguous()
                self.blocks.append({
                    "norm1": st[f"{bp}.norm1.weight"].to(device=self.device, dtype=torch.bfloat16).contiguous(),
                    "qkv_w": qkv_w,
                    "o_w": _dec_w(f"{bp}.o_proj"),
                    "norm2": st[f"{bp}.norm2.weight"].to(device=self.device, dtype=torch.bfloat16).contiguous(),
                    "gu_w": gu_w,
                    "down_w": _dec_w(f"{bp}.down_proj"),
                })
        else:
            def _mk(nm: str) -> PackedQwen4Linear:
                info = self.cfg["linears"][nm]
                td = {k[len(nm) + 1 :]: v for k, v in st.items() if k.startswith(nm + ".")}
                return PackedQwen4Linear("nvfp4r", tuple(info["shape"]), td, {}, self.device)

            self.fc_fuse = _mk("fc_fuse")
            self.norm_out = st["norm_out.weight"].to(device=self.device, dtype=torch.bfloat16)
            self.blocks = []
            for i in range(self.n_layers):
                bp = f"blocks.{i}"
                self.blocks.append({
                    "norm1": st[f"{bp}.norm1.weight"].to(device=self.device, dtype=torch.bfloat16),
                    "q_proj": _mk(f"{bp}.q_proj"),
                    "k_proj": _mk(f"{bp}.k_proj"),
                    "v_proj": _mk(f"{bp}.v_proj"),
                    "o_proj": _mk(f"{bp}.o_proj"),
                    "norm2": st[f"{bp}.norm2.weight"].to(device=self.device, dtype=torch.bfloat16),
                    "gate_proj": _mk(f"{bp}.gate_proj"),
                    "up_proj": _mk(f"{bp}.up_proj"),
                    "down_proj": _mk(f"{bp}.down_proj"),
                })

    def make_cache(self, max_seq: int = 2048) -> Qwen4DrafterCacheCUDA:
        return Qwen4DrafterCacheCUDA(self.n_layers, self.n_kv_heads, self.head_dim, self.device, max_seq=max_seq)

    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w

    @torch.no_grad()
    def step(
        self,
        tok_emb: torch.Tensor,
        h_prev: torch.Tensor,
        kv_cache: Qwen4DrafterCacheCUDA | None = None,
    ) -> torch.Tensor:
        inp = torch.cat([tok_emb, h_prev], dim=-1)
        x = F.linear(inp, self.fc_fuse_w) if self._fused_bf16 else self.fc_fuse(inp)
        B, T, D = x.shape
        pos = kv_cache.seen if kv_cache is not None else 0
        end = pos + T
        if kv_cache is not None:
            kv_cache.ensure_capacity(end)
        for bi, blk in enumerate(self.blocks):
            u = self._rms(x, blk["norm1"])
            if self._fused_bf16:
                qkv = F.linear(u, blk["qkv_w"])
                q_t, k_t, v_t = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
                q = q_t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                k = k_t.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
                v = v_t.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            else:
                q = blk["q_proj"](u).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                k = blk["k_proj"](u).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
                v = blk["v_proj"](u).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if kv_cache is not None:
                kv_cache.k[bi][:, :, pos:end, :].copy_(k)
                kv_cache.v[bi][:, :, pos:end, :].copy_(v)
                k, v = kv_cache.k[bi][:, :, :end], kv_cache.v[bi][:, :, :end]
            att = _drafter_attention(q, k, v, pos)
            att = att.transpose(1, 2).contiguous().view(B, T, D)
            if self._fused_bf16:
                x = x + F.linear(att, blk["o_w"])
                m = self._rms(x, blk["norm2"])
                mid = fused_swiglu_split(F.linear(m, blk["gu_w"]))
                x = x + F.linear(mid, blk["down_w"])
            else:
                x = x + blk["o_proj"](att)
                m = self._rms(x, blk["norm2"])
                x = x + blk["down_proj"](F.silu(blk["gate_proj"](m)) * blk["up_proj"](m))
        if kv_cache is not None:
            kv_cache.seen = end
        return self._rms(x, self.norm_out)


def _sampling_probs(logits: torch.Tensor, temp: float, top_p: float, top_k: int) -> torch.Tensor:
    """Convert each vocabulary row to the distribution used to draw its token."""
    lg = logits.float()
    if temp <= 0.0:
        return torch.zeros_like(lg).scatter_(-1, lg.argmax(dim=-1, keepdim=True), 1.0)
    if not torch.finfo(lg.dtype).tiny <= temp <= torch.finfo(lg.dtype).max:
        # A positive Python temperature can round to zero when dividing in float32.
        lg = lg.double()
        temp = max(temp, torch.finfo(lg.dtype).tiny)
    if 0 < top_k < lg.shape[-1]:
        kth = lg.topk(top_k, dim=-1).values[..., -1:]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    lg = lg - lg.amax(dim=-1, keepdim=True)
    probs = F.softmax(lg / temp, dim=-1, dtype=torch.float32)
    if 0.0 < top_p < 1.0:
        ranked, indices = probs.sort(dim=-1, descending=True, stable=True)
        ranked.masked_fill_(ranked.cumsum(dim=-1) - ranked > top_p, 0.0)
        ranked.div_(ranked.sum(dim=-1, keepdim=True))
        probs.scatter_(-1, indices, ranked)
    return probs


def _sample_next(
    logits: torch.Tensor, temp: float = 0.0, top_p: float = 1.0, top_k: int = 0,
    *, generator: torch.Generator | None = None,
) -> int:
    if temp <= 0.0:
        return int(logits.float().argmax().item())
    probs = _sampling_probs(logits, temp, top_p, top_k)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def _verify_sampled(
    proposals: torch.Tensor, draft_probs: torch.Tensor, target_probs: torch.Tensor,
    *, generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """Commit a proposal prefix and one correction or bonus from [K,V] and [K+1,V] rows."""
    k = proposals.numel()
    ids = proposals.long().reshape(k, 1)
    q = draft_probs.gather(1, ids)
    p = target_probs[:-1].gather(1, ids)
    uniforms = torch.rand(q.shape, dtype=q.dtype, device=q.device, generator=generator)
    # Each proposed token was drawn from q, so its q probability is positive.
    n_match = (uniforms < p / q).cumprod(dim=0).sum().reshape(1)
    weights = target_probs.index_select(0, n_match)
    if k:
        draft_row = draft_probs.index_select(0, n_match.clamp_max(k - 1))
        # multinomial accepts unnormalized weights. Only the first rejection needs a residual.
        residual = (weights - draft_row).clamp_min_(0)
        peak = residual.amax()
        # Near-identical FP32 rows can differ only by normalization roundoff.
        # Scale a small positive residual before the multinomial draw.
        weights = torch.where((n_match == k) | (peak == 0), weights,
                              residual / torch.where(peak > 0, peak, 1.0))
    final = torch.multinomial(weights[0], 1, generator=generator)
    # One small host transfer for the entire check, independent of vocabulary size.
    final_id, matches, *draft_ids = torch.cat((final, n_match, ids.view(-1))).tolist()
    return draft_ids[:matches] + [final_id], matches


Qwen4PackedModel = Qwen4CUDAModel


def load_qwen4_cuda(
    path_or_dir: str | Path,
    device: str = "cuda",
    router_mode: str | None = None,
    ple_ram_mb: float = 0.0,
    kv_mode: str | None = None,
    ple_table: str | Path | None = None,
):
    from transformers import AutoTokenizer

    p = Path(path_or_dir)
    model = Qwen4CUDAModel(
        p,
        device=device,
        router_mode=router_mode,
        ple_ram_mb=ple_ram_mb,
        kv_mode=kv_mode,
        ple_table=ple_table,
    )
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    return model, tok


def load_qwen4_drafter_cuda(directory, target):
    fmt = qwen4_drafter_format(directory)
    if fmt == "qwen4-mtp-1":
        from .mtp import Qwen4NativeMTPCUDA

        return Qwen4NativeMTPCUDA(directory, target)
    if fmt == "qwen4-drafter-nvfp4r-1":
        return Qwen4DrafterCUDA(directory, device=target.device)
    raise ValueError(f"unsupported Qwen4 drafter format {fmt!r}")


def stream_qwen4_cuda(
    model: Qwen4CUDAModel,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    eos_ids: set[int] | None = None,
    drafter: Qwen4DrafterCUDA | Qwen4NativeMTPCUDA | None = None,
    draft_steps: int | None = None,
    use_cuda_graph: bool = True,
    stats_out: dict[str, Any] | None = None,
    prefill_chunk: int = 512,
    prompt_cache: Any = None,
    image_embeds: torch.Tensor | None = None,
    image_token_id: int = IMAGE_TOKEN_ID,
    position_ids_3d: torch.Tensor | np.ndarray | None = None,
    rope_delta: int = 0,
) -> Iterator[list[int]]:
    """Stream generated token IDs (plain CUDA-graphed or lossless speculative)."""
    eos = eos_ids or {model.config.eos_token_id}
    t0 = time.perf_counter()
    max_needed = len(prompt_ids) + max_tokens + 64
    init_cap = min(max_needed, max(2048, len(prompt_ids) + 1024))
    cache = model.make_cache(max_seq=init_cap, max_needed=max_needed)
    if draft_steps is None:
        draft_steps = getattr(drafter, "default_draft_steps", 2)
    sampled = temp > 0.0
    generator = torch.Generator(device=model.device).manual_seed(seed) if sampled and seed is not None else None
    active_drafter = drafter if draft_steps > 0 else None
    wide = getattr(active_drafter, "needs_wide_hidden", False)
    d_kv = active_drafter.make_cache(max_seq=init_cap) if active_drafter is not None else None
    reused = 0
    previous_hidden = None
    save_prefix = None
    if image_embeds is not None or position_ids_3d is not None or rope_delta:
        prompt_cache = None
    if prompt_cache is not None and len(prompt_ids) > 1:
        key = json.dumps((
            str(model.packed_dir.resolve()), model.active_router_mode, cache.kv_mode,
            model.ple_reader.cache_identity if model.ple_reader is not None else None,
            active_drafter._prefix_identity if active_drafter is not None else None,
        ))
        hit = prompt_cache.match(prompt_ids, model_key=key)
        if hit is not None:
            tokens, state = hit
            tensors = state["tensors"]
            cache.restore_from_snapshot({k: v for k, v in tensors.items() if not k.startswith("draft.")})
            reused = len(tokens)
            if d_kv is not None:
                d_kv.restore(tensors, reused - 1)
                previous_hidden = d_kv.last_hidden if wide else tensors["draft.last_hidden"].to(model.device)

        if reused < len(prompt_ids) - 1 and len(prompt_ids) - 1 >= getattr(prompt_cache, "min_tokens", 0):
            def save_prefix(hidden):
                tensors = cache.snapshot_cpu()
                if d_kv is not None:
                    tensors.update(d_kv.snapshot_cpu())
                    if not wide:
                        tensors["draft.last_hidden"] = hidden.to("cpu", copy=True).contiguous()
                prompt_cache.store(prompt_ids[:-1], {"tensors": tensors, "meta": {}}, model_key=key)

    logits, h_cur = model.prefill(
        prompt_ids[reused:], cache, chunk=prefill_chunk, drafter=active_drafter, d_kv=d_kv,
        previous_hidden=previous_hidden, save_prefix=save_prefix,
        image_embeds=image_embeds, image_token_id=image_token_id,
        position_ids_3d=position_ids_3d, rope_delta=rope_delta,
    )
    del image_embeds, position_ids_3d
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    prompt_s = time.perf_counter() - t0
    if stats_out is not None:
        stats_out.update(prompt_cached_tokens=reused, prompt_s=prompt_s)

    next_id = _sample_next(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, generator=generator)
    if d_kv is not None:
        cache.ensure_verify_buffers(max_t=max(6, draft_steps + 1))

    generated = 1
    yield [next_id]
    if next_id in eos or generated >= max_tokens:
        if stats_out is not None:
            stats_out.update({"prompt_s": prompt_s, "rounds_s": 0.0, "decode_tokens": 0})
        return

    t_dec = time.perf_counter()
    decode_tokens = 0
    verify_calls = 0

    while generated < max_tokens:
        # Always verify at fixed width T = draft_steps + 1 (avoids compiling T=2/T=3 Triton kernels for rare tail tokens!)
        k_d = draft_steps if active_drafter is not None and max_tokens - generated >= draft_steps else 0
        if k_d <= 0:
            step_in = torch.tensor([[next_id]], dtype=torch.long)
            use_cg_t1 = use_cuda_graph and (active_drafter is None)
            logits, h_last = model.forward(
                step_in, cache=cache, return_hidden=True,
                use_cuda_graph=use_cg_t1,
            )
            next_id = _sample_next(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, generator=generator)
            h_cur = h_last[:, -1:, :].clone()
            generated += 1
            decode_tokens += 1
            yield [next_id]
            if next_id in eos:
                break
        else:
            assert drafter is not None and d_kv is not None
            d_base = d_kv.seen
            draft_ids: list[int] = []
            draft_embs: list[torch.Tensor] = []
            draft_probs: list[torch.Tensor] = []
            h_d = h_cur
            t_d = next_id
            for _ in range(k_d):
                emb_d = model.embed.lookup_token_dev(t_d)
                draft_embs.append(emb_d)
                if wide:
                    mixed, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv, logits=None, use_cuda_graph=use_cuda_graph)
                else:
                    mixed = h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                if sampled:
                    # The next native graph replay can overwrite mixed. Keep only the new softmax row.
                    q = _sampling_probs(model.lm_head(mixed)[0, -1], temp, top_p, top_k)
                    draft_probs.append(q)
                    # The packed embedding and target n-gram lookup both consume host token IDs.
                    t_d = int(torch.multinomial(q, 1, generator=generator).item())
                else:
                    t_d = model.lm_head.argmax_t1(mixed)
                draft_ids.append(t_d)

            start_pos = cache.seen_tokens
            prev_ple_ctx = {li: ctx.copy() for li, ctx in cache.ple_ctx.items()} if cache.ple_ctx else None
            verify_ids = [next_id] + draft_ids
            v_in = torch.tensor([verify_ids], dtype=torch.long)
            # Use full-step CUDA Graph for full verify width (T = draft_steps + 1), eager for rare final tail
            use_cg_v = use_cuda_graph and (len(verify_ids) == draft_steps + 1)
            v_logits, v_h = model.forward(
                v_in, cache=cache, return_hidden=True,
                use_cuda_graph=use_cg_v, record_hist=True, return_wide_hidden=wide,
            )
            verify_calls += 1

            if sampled:
                target_probs = _sampling_probs(v_logits[0], temp, top_p, top_k)
                accepted, n_match = _verify_sampled(
                    v_in[0, 1:].to(model.device, non_blocking=True),
                    torch.stack(draft_probs), target_probs, generator=generator,
                )
            else:
                accepted = []
                n_match = 0
                for j in range(k_d):
                    tgt = int(v_logits[0, j].argmax().item())
                    if tgt == draft_ids[j]:
                        accepted.append(tgt)
                        n_match += 1
                    else:
                        accepted.append(tgt)
                        break
                else:
                    if generated + len(accepted) < max_tokens:
                        bonus = int(v_logits[0, k_d].argmax().item())
                        accepted.append(bonus)

            emit = []
            hit_eos = False
            for tid in accepted:
                emit.append(tid)
                generated += 1
                decode_tokens += 1
                next_id = tid
                if tid in eos or generated >= max_tokens:
                    hit_eos = True
                    break

            n_keep = n_match + 1
            if sampled:
                # The last emitted token is the pending input, even when EOS or the limit cuts a prefix.
                n_keep = min(n_keep, len(emit))
            if n_keep < len(verify_ids):
                # Zero-replay O(1) rollback from per-step verify history!
                cache.rollback_verify(n_keep, start_pos, prev_ple_ctx, verify_ids[:n_keep])
            h_cur = v_h[:, n_keep - 1 : n_keep, :].clone()

            # Sync drafter causal KV cache with accepted true target hidden states (slot d_base already exact!)
            d_kv.truncate(d_base + 1)
            if n_keep > 1:
                if n_keep <= len(draft_embs):
                    acc_emb = torch.cat(draft_embs[1:n_keep], dim=1)
                else:
                    tail_emb = model.embed(torch.tensor([verify_ids[len(draft_embs) : n_keep]], dtype=torch.long))
                    acc_emb = torch.cat(draft_embs[1:] + [tail_emb], dim=1)
                if wide:
                    drafter.step(acc_emb, v_h[:, : n_keep - 1, :], kv_cache=d_kv, logits=False,
                                 use_cuda_graph=use_cuda_graph)
                else:
                    drafter.step(acc_emb, v_h[:, : n_keep - 1, :], kv_cache=d_kv)
            if wide:
                d_kv.last_hidden = h_cur

            yield emit
            if hit_eos:
                break

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    rounds_s = time.perf_counter() - t_dec
    if stats_out is not None:
        stats_out.update({
            "prompt_s": prompt_s,
            "rounds_s": rounds_s,
            "decode_tokens": decode_tokens,
            "tokens_per_check": (decode_tokens / verify_calls) if verify_calls > 0 else 1.0,
        })
