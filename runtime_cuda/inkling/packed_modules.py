"""Packed attention linears and LM head for the standalone model (`model.py`): the codes stay on the GPU and run
through the decode GEMV (`gemv.py`, one or two token rows) or the fused decode + matmul (`triton_kernels.py`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..format_metadata import FMT_ID as FMT_ID
from ..lamq_torch import _PackedLinear, _PackedState
from .artifacts import open_packed, packed_path
from .formats import decode_lm, decode_trellis, rht_in, rht_out

GEMV_MAX_ROWS = 2  # token rows per matrix up to which the decode GEMV beats the tensor-core kernel

def _t(a, device) -> torch.Tensor:
    a = np.asarray(a)
    if a.dtype == np.uint32:
        a = a.view(np.int32)
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


def _signs(a, device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(a).astype(np.float32)).to(device)


class _Mat(_PackedState):
    """One packed matrix (or a stack of same-format experts) and how to run it."""

    def __init__(self, fmt, m, n, codes, scales, lut=None, levels=None):
        super().__init__()
        self.fmt, self.m, self.n = fmt, m, n
        for name, value in (("codes", codes), ("scales", scales), ("lut", lut), ("levels", levels)):
            self.register_buffer(name, value, persistent=False)

    def forward(self, x16, **kw):
        if not x16.is_cuda and not kw:
            return F.linear(x16.float(), self._decode())
        if "block_expert" not in kw and x16.shape[0] <= GEMV_MAX_ROWS:
            return self.gemv(x16, out=kw.get("out"))
        from .triton_kernels import packed_matmul

        return packed_matmul(x16, self.codes, self.scales, self.fmt, self.m, self.n, lut=self.lut, levels=self.levels, **kw)

    def gemv(self, x, expert_ids=None, x_div=1, out=None, zero_skipped=True):
        from .gemv import packed_gemv

        table = self.levels if self.fmt.startswith("lm") else self.lut
        return packed_gemv(x, self.codes, self.scales, self.fmt, self.m, self.n, table, expert_ids=expert_ids,
                           x_div=x_div, out=out, zero_skipped=zero_skipped)

    def _decode(self):
        """Decode one attention projection or vocabulary bucket in its rotated basis."""
        if self.fmt.startswith("lm"):
            return decode_lm(self.codes, self.scales[0], self.levels, self.m, self.n, int(self.fmt[2:]))
        return decode_trellis(self.codes[0], self.scales[0], self.lut, self.n, self.fmt)

    def project(self, x, signs_in, signs_out=None):
        if torch.is_grad_enabled() and x.requires_grad:
            return _PackedProjection.apply(x, self, signs_in, signs_out)
        return self._project(x, signs_in, signs_out)

    def _project(self, x, signs_in, signs_out):
        y = self(rht_in(x, signs_in))
        return rht_out(y, signs_out) if signs_out is not None else y


class _PackedProjection(torch.autograd.Function):
    """Keep only the compressed base for backward, including when CUDA kernels bypass autograd."""

    @staticmethod
    def forward(ctx, x, mat, signs_in, signs_out):
        ctx.mat, ctx.dtype = mat, x.dtype
        ctx.save_for_backward(signs_in, signs_out)
        return mat._project(x, signs_in, signs_out)

    @staticmethod
    def backward(ctx, grad):
        signs_in, signs_out = ctx.saved_tensors
        dy = rht_in(grad, signs_out) if signs_out is not None else grad.float()
        dx = rht_out(dy @ ctx.mat._decode(), signs_in)
        return dx.to(ctx.dtype), None, None, None


class FastPackedLinear(_PackedLinear):
    """Frozen packed projection with differentiable input and optional trainable (A, scaled B) pairs.

    In an nn.Module, the shared LoRA trainer can wrap this as an nn.Linear. The native
    inference model owns its own adapter lists instead. CPU decodes one matrix per call.
    CUDA uses the packed forward kernels and only decodes a matrix to compute input gradients.
    """

    def __init__(self, meta: dict, arrays, luts: dict[str, torch.Tensor], device):
        s, m, n, fmt = meta["safe"], int(meta["m"]), int(meta["n"]), meta["fmt"]
        super().__init__(m, n, dtype=torch.float32, device=device)
        codes = _t(arrays[f"lin_{s}_codes"], device)
        scales = _t(arrays[f"lin_{s}_scales"], device).reshape(1, m)
        if fmt.startswith("lm"):
            self.mat = _Mat(fmt, m, n, codes, scales, levels=_t(arrays[f"lin_{s}_levels"].astype(np.float32), device))
        else:
            self.mat = _Mat(fmt, m, n, codes.reshape(1, m, -1), scales, lut=luts[fmt])
        self.register_buffer("signs_in", _signs(arrays[f"lin_{s}_signs_in"], device), persistent=False)
        out_key = f"lin_{s}_signs_out"
        signs_out = _signs(arrays[out_key], device) if meta.get("out_rot", out_key in arrays) else None
        self.register_buffer("signs_out", signs_out, persistent=False)
        self.user_loras: list[tuple[torch.Tensor, torch.Tensor]] = []

    def apply_user_loras(self, x, y):
        """Both x and y must be in the original, unrotated basis."""
        for a, b in self.user_loras:
            y = y + F.linear(F.linear(x.float(), a), b).to(y.dtype)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        y = self.mat.project(x.reshape(-1, shape[-1]), self.signs_in, self.signs_out)
        return self.apply_user_loras(x, y.reshape(*shape[:-1], self.out_features).to(x.dtype))


class FastPackedLMHead(nn.Module):
    def __init__(
        self,
        packed_dir: Path,
        luts: dict[str, torch.Tensor],
        device,
        hidden: int = 2304,
        *,
        keep_mask: np.ndarray | None = None,
    ):
        super().__init__()
        meta = json.loads((packed_dir / "head_meta.json").read_text())
        with open_packed(packed_path(packed_dir, "head_packed")) as arrays:
            self._load_buckets(meta, arrays, luts, device, hidden, keep_mask)

    def _load_buckets(self, meta, arrays, luts, device, hidden, keep_mask):
        order_full = np.asarray(arrays["order"], dtype=np.int64)
        self.vocab_size = int(len(order_full))
        km = np.asarray(keep_mask, dtype=np.bool_) if keep_mask is not None else None
        order_kept = order_full[km] if km is not None else order_full
        self.active_vocab_size = int(len(order_kept))
        self.keep_mask_np = km

        self.mats, self.signs = [], []
        row_off = 0
        for bm in meta:
            kb, b_rows, fmt = bm["kb"], int(bm["rows"]), bm["opt"]
            raw_codes = arrays[f"b{kb}_codes"]
            raw_scales = arrays[f"b{kb}_scales"]
            if km is not None:
                km_b = km[row_off : row_off + b_rows]
                row_off += b_rows
                rows = int(km_b.sum())
                if rows == 0:
                    continue
                codes_np = np.ascontiguousarray(raw_codes.reshape(b_rows, -1)[km_b])
                if fmt.startswith("lm"):
                    codes_np = codes_np.reshape(-1)
                scales_np = np.ascontiguousarray(raw_scales.reshape(b_rows)[km_b])
            else:
                row_off += b_rows
                rows = b_rows
                codes_np = raw_codes
                scales_np = raw_scales
            codes = _t(codes_np, device)
            scales = _t(scales_np, device).reshape(1, rows)
            if fmt.startswith("lm"):
                mat = _Mat(fmt, rows, hidden, codes, scales, levels=_t(arrays[f"b{kb}_levels"].astype(np.float32), device))
            else:
                mat = _Mat(fmt, rows, hidden, codes.reshape(1, rows, -1), scales, lut=luts[fmt])
            self.mats.append(mat)
            self.signs.append(_signs(arrays[f"b{kb}_signs_in"], device))
        self.order = torch.from_numpy(order_kept).to(device)
        inv = np.full(self.vocab_size, self.active_vocab_size, dtype=np.int64)
        inv[order_kept] = np.arange(self.active_vocab_size, dtype=np.int64)
        self.inv_order = torch.from_numpy(inv).to(device)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h.reshape(-1, h.shape[-1])
        parts = [mat.project(x, s) for mat, s in zip(self.mats, self.signs)]
        return self.token_order(torch.cat(parts, dim=-1)).reshape(*h.shape[:-1], -1)

    def token_order(self, cat):
        """Gather bucket-order logits, filling excluded Latin codec tokens with -infinity."""
        if self.active_vocab_size < self.vocab_size:
            neg_inf = torch.full((cat.shape[0], 1), float("-inf"), dtype=cat.dtype, device=cat.device)
            cat = torch.cat([cat, neg_inf], dim=-1)
        return cat[:, self.inv_order]
