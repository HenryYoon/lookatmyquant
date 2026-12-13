"""Packed Inkling-2-Mini text inference. Only the tiny CPU reference needs no Triton."""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
import weakref
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from runtime_cuda.inkling.formats import (
    decode_lm,
    decode_trellis,
    rht_in_stack,
    rht_out,
)
from runtime_cuda.inkling.kv_policy import _default_global_kv_mode, resolve_inkling_cuda_kv_mode
from runtime_cuda.inkling.model import (
    Inkling2Cache,
    Inkling2Config,
    _eager,
    gate_mul,
    kv_post,
    message_gate_3,
    moe_combine,
    norm_f,
    q_post,
    rel_post,
    rel_state,
    rms_norm,
    swiglu_f,
)
from safetensors import safe_open
from safetensors.torch import load_file

from .cpu_experts import ColdJob, CPUExperts
from .prefill import GEMM_MIN_PAIRS, GEMM_MIN_TOKENS, PAIR_CHUNK, RESIDENT_CHUNK, expert_batches, prefill_size
from .rtr0p5_cuda import decode_rtr0p5_f16, decode_rtr2_f16, route_top8_cuda, stacked_moe_gemv
from .tiered_store import TieredExpertStore, Visit

if torch.cuda.is_available():
    from runtime_cuda.inkling.attention import decode_attention, prefill_attention_kv
    from runtime_cuda.inkling.conv import conv4_, dyn_conv4_, kv_conv_write_
    from runtime_cuda.inkling.fused import block_attn_res_fused, message_gates_fused
    from runtime_cuda.inkling.gemv import DenseStageGEMV, packed_gemv, rtr_multitable
    from runtime_cuda.inkling.rht import rht
    from runtime_cuda.inkling.triton_kernels import packed_matmul
    from runtime_cuda.inkling.tuning import tuning_for



def _config(raw):
    text = raw.get("text_config", raw)
    opts = dict(text)
    for old, new in (
        ("moe_intermediate_size", "intermediate_size"),
        ("num_experts", "n_routed_experts"),
        ("loop_layer_index_start", "loop_start"),
        ("loop_layer_index_end", "loop_end"),
        ("loop_num_passes", "loop_passes"),
    ):
        if old in text:
            opts[new] = text[old]
    for old, new in (
        ("core_start", "loop_start"),
        ("core_end", "loop_end"),
        ("num_passes", "loop_passes"),
        ("gate_rank", "loop_gate_rank"),
    ):
        if old in text.get("loop_config", {}):
            opts[new] = text["loop_config"][old]
    if "padded_vocab_size" in text:
        opts.setdefault("unpadded_vocab_size", text["vocab_size"])
        opts["vocab_size"] = text["padded_vocab_size"]
    opts.setdefault("unpadded_vocab_size", opts["vocab_size"])
    cfg = Inkling2Config(
        **{f.name: opts[f.name] for f in fields(Inkling2Config) if f.name in opts}
    )
    if (
        not 0 <= cfg.loop_start <= cfg.loop_end <= cfg.num_hidden_layers
        or cfg.loop_passes < 1
        or cfg.num_attention_heads % cfg.num_key_value_heads
    ):
        raise ValueError("invalid text configuration")
    return cfg


def _block(query, states, weight=None, eps=1e-6):
    q = query.reshape(-1, states[0].size(-1))
    if weight is not None:
        weight = weight.reshape_as(q)
    if q.is_cuda:
        return block_attn_res_fused(q, states, weight, eps)
    norm = rms_norm(torch.stack(states, 1), None, 1e-6)
    attn = ((norm @ q.T).transpose(1, 2) * q.size(1) ** -0.5).softmax(-1)
    y = (attn @ norm).transpose(0, 1)
    return rms_norm(y, weight[:, None], eps) if weight is not None else y


def _message_inputs(h, messages, gates, weight, eps):
    # Full attention has separate normalization weights for q, k and v.
    if weight.ndim == 2:
        weight = weight[:, None, :]
    if h.is_cuda:
        return norm_f(message_gates_fused(h, messages, *gates), weight, eps)
    return rms_norm(_eager(message_gate_3, h, messages, *gates), weight, eps)


def _decode(spec, n):
    fmt, m, codes, scales, table = spec
    if fmt.startswith("lm"):
        return decode_lm(codes, scales, table, m, n, int(fmt[2:]))
    return decode_trellis(codes, scales, table, n, fmt)


def _stage(specs, n, *, split_k=None):
    """Build a single-format decode stage or its CPU reference."""
    if specs[0][2].is_cuda:
        return DenseStageGEMV(specs, n, x_rows=list(range(len(specs))), split_k=split_k)

    def reference(xs):
        ys = []
        for x, (fmt, m, codes, scales, table) in zip(xs, specs, strict=True):
            parts = []
            for i in range(0, m, 256):
                sl = slice(i, i + 256)
                w = _decode((fmt, len(codes[sl]), codes[sl], scales[sl], table), n)
                parts.append(x @ w.T)
            ys.append(torch.cat(parts, -1))
        return torch.cat(ys, -1)

    return reference


def _linear(key, meta, arrays, luts, device):
    fmt = meta["fmt"]
    m, n = meta["shape"]
    if fmt == "fp16":
        return arrays.get_tensor(key + ".weight").to(device).float()
    codes = arrays.get_tensor(key + ".codes")
    if not fmt.startswith("lm"):
        codes = codes.view(torch.int32)
    scales = arrays.get_tensor(key + ".scales").reshape(-1)
    signs = arrays.get_tensor(key + ".signs_in").float()
    out = arrays.get_tensor(key + ".signs_out").float() if meta.get("out_rot") else None
    if (
        codes.shape != (m, n * int(fmt[-1]) // (8 if fmt.startswith("lm") else 32))
        or scales.numel() != m
        or signs.numel() != n
        or (out is not None and out.numel() != m)
    ):
        raise ValueError(f"invalid packed shape for {key}")
    spec = (fmt, m, codes.to(device), scales.half().to(device), luts[fmt])
    return spec, signs.to(device), out.to(device) if out is not None else None


class _Projection:
    def __init__(self, linears):
        self.plain = None
        if any(isinstance(item, torch.Tensor) for item in linears):
            if len(linears) != 1:
                raise ValueError("mixed FP16 and packed attention input stage")
            self.plain = linears[0]
            return
        specs, signs, outputs = zip(*linears)
        by_format = {}
        for i, spec in enumerate(specs):
            by_format.setdefault(spec[0], []).append(i)
        # Stack inputs and signs in the same order. Each stage then reads
        # contiguous rows without an extra GPU gather or layer-specific row IDs.
        self.order = [i for group in by_format.values() for i in group]
        self.signs = torch.stack([signs[i] for i in self.order])
        self.specs = [specs[i] for i in self.order]
        self.outputs = [(i, s) for i, s in enumerate(outputs) if s is not None]
        self.groups = []
        start = 0
        for group in by_format.values():
            rows = slice(start, start + len(group))
            mats = self.specs[rows]
            # Small groups would otherwise trigger split-K and round differently
            # from the original five-matrix stage. Leave standalone stages alone.
            stage = _stage(
                mats, self.signs.shape[1], split_k=1 if len(specs) > 1 else None
            )
            self.groups.append((rows, [s[1] for s in mats], stage))
            start += len(group)

    def __call__(self, *xs):
        if self.plain is not None:
            return [xs[0] @ self.plain.T]
        x = torch.stack([xs[i] for i in self.order]) if len(xs) > 1 else xs[0][None]
        rot = rht_in_stack(x, self.signs)
        t, n = xs[0].shape
        parts = [None] * len(xs)
        if rot.is_cuda and t > 2:
            for j, (fmt, m, codes, scales, table) in enumerate(self.specs):
                lm = fmt.startswith("lm")
                parts[self.order[j]] = packed_matmul(
                    rot[j], codes[None], scales[None], fmt, m, n,
                    levels=table if lm else None, lut=None if lm else table,
                )
        elif rot.is_cuda and t == 2:
            # T is a grid dimension here. packed_gemv expands the raw LUT itself.
            ids = torch.zeros(t, dtype=torch.int32, device=x.device)
            for j, (fmt, m, codes, scales, table) in enumerate(self.specs):
                parts[self.order[j]] = packed_gemv(
                    rot[j], codes, scales, fmt, m, n, table, expert_ids=ids, x_div=1
                )
        else:
            for rows, widths, stage in self.groups:
                y = stage(rot[rows, 0])[None] if t == 1 else stage(rot[rows])
                for i, part in zip(
                    self.order[rows], y.split(widths, dim=-1), strict=True
                ):
                    parts[i] = part
        for i, signs in self.outputs:
            parts[i] = rht_out(parts[i], signs)
        return parts


def _dense(item):
    if isinstance(item, torch.Tensor):
        return item
    spec, signs, out = item
    # Small message gates can be only 64 columns wide. Materialize these
    # once on the host, including both rotations, before packing the gates.
    q = _decode(spec, signs.numel())
    w = rht_out(q, signs)
    return rht_out(w.T, out).T.contiguous() if out is not None else w


def _load_file_rows(path, rows, width, store, stack, resident):
    fd = os.open(path, os.O_RDONLY)
    stack.callback(os.close, fd)
    if os.fstat(fd).st_size < rows * width:
        raise ValueError(f"truncated {path.name}")
    if not resident:
        return fd, None
    data = torch.empty((rows, width), dtype=torch.uint8, pin_memory=store.cuda)
    stride = (rows + 3) // 4
    store.read_many(
        [
            (fd, data.data_ptr() + i * width, min(stride, rows - i) * width, i * width)
            for i in range(0, rows, stride)
        ]
    )
    return fd, data


class _Embedding:
    def __init__(self, root, info, store, stack):
        self.store = store
        self.rows, self.dim = info["rows"], info["dim"]
        self.group = info["group_size"]
        self.offset = info["scales_offset"]
        self.stride, self.scale_bytes = self.dim // 2, 2 * (self.dim // self.group)
        if self.offset < self.rows * self.stride or self.dim % self.group:
            raise ValueError("invalid embedding layout")
        size = self.offset + self.rows * self.scale_bytes
        self.fd, self.data = _load_file_rows(
            root / info["file"], 1, size, store, stack, store.full_ram or store.resident
        )
        self._batch = torch.empty(
            (1, self.dim), pin_memory=store.cuda, dtype=torch.float32
        )
        self._copied = torch.cuda.Event() if store.cuda else None
        self.host_bytes = (size if self.data is not None else 0) + self._batch.nbytes

    def __call__(self, ids, out=None):
        idx = np.asarray(ids, dtype=np.int64)
        if idx.min() < 0 or idx.max() >= self.rows:
            raise ValueError("out-of-range token")
        if self.data is not None:
            a = self.data.numpy()
            packed = np.ndarray((self.rows, self.stride), "u1", a)[idx]
            scales = np.ndarray(
                (self.rows, self.scale_bytes // 2), "<f2", a, self.offset
            )[idx]
        else:
            packed = np.empty((len(idx), self.stride), "u1")
            scales = np.empty((len(idx), self.scale_bytes // 2), "<f2")
            self.store.read_demand(
                [
                    (self.fd, a.ctypes.data + j * size, size, off + int(i) * size)
                    for j, i in enumerate(idx)
                    for a, size, off in (
                        (packed, self.stride, 0),
                        (scales, self.scale_bytes, self.offset),
                    )
                ]
            )
        if self._copied is not None and not self._copied.query():
            # A caller can enqueue two steps without reading the first logits.
            self._copied.synchronize()
        if len(ids) > len(self._batch):
            self.host_bytes -= self._batch.nbytes
            self._batch = torch.empty((len(ids), self.dim), pin_memory=self.store.cuda, dtype=torch.float32)
            self.host_bytes += self._batch.nbytes
        x = self._batch[: len(ids)]
        a = x.numpy()
        a[:, ::2], a[:, 1::2] = packed & 15, packed >> 4
        a -= 8
        a.reshape(len(ids), -1, self.group)[:] *= scales[:, :, None]
        if not self.store.cuda:
            return x
        result = (
            out if out is not None else torch.empty_like(x, device=self.store.device)
        )
        result.copy_(x, non_blocking=True)
        self._copied.record(torch.cuda.current_stream(self.store.device))
        self.store.pcie_bytes_h2d += x.nbytes
        return result


class _Head:
    def __init__(self, root, info, luts, store, stack, cap, topk, budget):
        self.store, self.cap = store, cap
        device = store.device
        self.rows, self.dim = info["rows"], info["dim"]
        self.k = min(topk, self.rows)
        self.width, self.wpr = info["res_row_bytes"], info["res_wpr"]
        if (
            self.k < 1
            or self.wpr * 32 != 3 * self.dim
            or self.width < self.wpr * 4 + 2
            or self.width % 4
        ):
            raise ValueError("invalid head layout")
        base = load_file(root / info["base_file"])
        hot = load_file(root / info["hot_file"])
        self.signs = torch.stack((base["signs_in"], hot["signs_in"])).float().to(device)
        codes = base["codes"].view(torch.int32)
        if (
            codes.shape != (self.rows, self.dim // 32)
            or hot["codes"].shape != (hot["hot_ids"].numel(), self.wpr)
            or base["scales"].numel() != self.rows
            or self.signs.shape != (2, self.dim)
        ):
            raise ValueError("invalid head shapes")
        self.coarse = _stage(
            [
                (
                    "rtr1",
                    self.rows,
                    codes.to(device),
                    base["scales"].to(device),
                    luts["rtr1"],
                )
            ],
            self.dim,
        )
        self.codes = torch.empty((self.k, self.wpr), device=device, dtype=torch.int32)
        self.scales = torch.empty(self.k, device=device, dtype=torch.float16)
        self.refine = _stage(
            [("rtr3", self.k, self.codes, self.scales, luts["rtr3"])], self.dim
        )
        self.fd, self.bank = _load_file_rows(
            root / info["res_file"],
            self.rows,
            self.width,
            store,
            stack,
            store.resident or store.full_ram or budget >= 200_000_000,
        )
        self.host_bytes = 0
        if store.resident:
            self.bank = self.bank.to(device)
        else:
            self.stage = torch.empty(
                (self.k, self.width), dtype=torch.uint8, pin_memory=store.cuda
            )
            self._ids_host = torch.empty(
                self.k, dtype=torch.int64, pin_memory=store.cuda
            )
            self.host_bytes = self.stage.nbytes + self._ids_host.nbytes
            if self.bank is not None:
                self.host_bytes += self.bank.nbytes
            else:
                self.lookup = np.full(self.rows, -1, np.int32)
                self.lookup[hot["hot_ids"].numpy()] = np.arange(len(hot["hot_ids"]))
                self.hot = np.zeros((len(hot["hot_ids"]), self.width), "u1")
                self.hot[:, : 4 * self.wpr] = hot["codes"].view(torch.uint8).numpy()
                self.hot[:, 4 * self.wpr : 4 * self.wpr + 2] = (
                    hot["scales"].view(torch.uint8).reshape(-1, 2).numpy()
                )

    def _gather(self, ids, out=None):
        if self.store.resident:
            return self.bank.index_select(0, ids)
        # The shortlist fence also retires the previous DMA from self.stage.
        idx = self._ids_host.copy_(ids).numpy()
        dst = self.stage.numpy()
        if self.bank is not None:
            np.take(self.bank.numpy(), idx, out=dst, axis=0, mode="clip")
        else:
            loc = self.lookup[idx]
            hit = loc >= 0
            dst[hit] = self.hot[loc[hit]]
            self.store.read_demand(
                [
                    (
                        self.fd,
                        dst.ctypes.data + int(j) * self.width,
                        self.width,
                        int(idx[j]) * self.width,
                    )
                    for j in np.flatnonzero(~hit)
                ]
            )
        if not self.store.cuda:
            return self.stage
        records = (
            out
            if out is not None
            else torch.empty_like(self.stage, device=self.store.device)
        )
        records.copy_(self.stage, non_blocking=True)
        self.store.pcie_bytes_h2d += self.stage.nbytes
        return records

    def shortlist(self, x):
        rot = rht_in_stack(x.reshape(1, 1, -1).expand(2, -1, -1), self.signs)[:, 0]
        logits = self.coarse(rot[:1])
        ids = torch.topk(logits, self.k, sorted=False).indices
        return rot[1:], logits, ids

    def finish(self, rotated, logits, ids, rows):
        self.codes.copy_(rows.view(torch.int32)[:, : self.wpr])
        self.scales.copy_(rows.view(torch.float16)[:, 2 * self.wpr])
        logits.scatter_add_(0, ids, self.refine(rotated))
        return logits.div_(self.cap).tanh_().mul_(self.cap)

    def __call__(self, x):
        state = self.shortlist(x)
        return self.finish(*state, self._gather(state[-1]))


def _rotate(x, signs):
    xs = x[None].expand(2, -1, -1)
    return rht(xs, signs, False) if x.is_cuda else rht_in_stack(xs, signs)


def _activation(gu, gate, up):
    if gu.is_cuda:
        return swiglu_f(gu, gate, up)
    g, u = gu.chunk(2, -1)
    return torch.tanh(g / gate) * gate * g.sigmoid() * torch.tanh(u / up) * up


class _MoE:
    def __init__(self, i, cfg, store, st, luts, cpu_luts):
        self.layer, self.cfg, self.store = i, cfg, store
        self.k = cfg.num_experts_per_tok
        p = f"model.layers.{i}.mlp.gate."
        self.router, self.bias = st[p + "weight"], st[p + "e_score_correction_bias"]
        self.luts = (luts["rtr0p5"], luts["rtr2_g2"] if store.cuda else luts["rtr2"])
        self.lookahead = {}
        self.caps = cfg.mlp_gate_softcap, cfg.mlp_up_softcap

        def signs(side):
            parts = [st[f"experts_{kind}_{side}_signs_in"] for kind in ("base", "res")]
            return torch.stack([s[i] if s.ndim == 2 else s for s in parts])

        self.gu, self.dn = signs("gu"), signs("dn")
        self.params = None
        if not store.resident:
            self._routes_host = torch.empty(
                (2, 3 if store.cpu_cold_compute else 2, self.k),
                dtype=torch.float32 if store.cpu_cold_compute else torch.int32,
                pin_memory=store.cuda,
            )
            store.host_bytes += self._routes_host.nbytes
        if store.cpu_cold_compute and not store.resident:
            self._rot_host = torch.empty(
                (2, 1, cfg.hidden_size), dtype=torch.float32, pin_memory=store.cuda
            )
            self._wire_host = torch.empty(
                cfg.hidden_size, dtype=torch.float16, pin_memory=store.cuda
            )
            self._cpu_out = torch.empty(cfg.hidden_size, dtype=torch.float32)
            self._wire_dev = torch.empty_like(self._wire_host, device=store.device)
            store.host_bytes += self._rot_host.nbytes + self._wire_host.nbytes
            self.cpu = CPUExperts(
                *self.dn.cpu(),
                cpu_luts["rtr0p5"],
                cpu_luts["rtr2"],
                store.offsets,
                hidden=cfg.hidden_size,
            )

    def gate(self, kind, value):
        mode = {"threshold": 0, "energy": 1, "fixed": 2, "base_only": 2}[kind]
        params = [self.cfg.route_scale, mode, 0 if kind == "base_only" else value]
        if self.store.resident:
            params += [
                self.store.pin_stride // 4,
                self.store.sizes[1] // 4,
                self.layer * self.cfg.n_routed_experts,
            ]
        values = torch.tensor(params, dtype=torch.float32, device=self.store.device)
        if self.params is None:
            self.params = values
        else:
            self.params.copy_(values)  # Captured routers retain this address.

    def _project(self, rotated, visit, weights):
        s = self.store
        args = visit.pinned, visit.arena, visit.desc, *self.luts
        gu = stacked_moe_gemv(
            *rotated,
            *args,
            2 * self.cfg.intermediate_size,
            s.offsets["gu"],
            x_div=self.k if weights is not None else 1,
        )
        rot = _rotate(_activation(gu, *self.caps), self.dn)
        dn = stacked_moe_gemv(*rot, *args, self.cfg.hidden_size, s.offsets["dn"])
        if weights is None:
            return dn
        if dn.is_cuda:
            return moe_combine(dn, weights)
        return (dn.reshape(len(weights), self.k, -1) * weights[..., None]).sum(1)

    def route(self, h, slot, *, grouped=False):
        s = self.store
        target = self.lookahead.get(slot) if len(h) == 1 else None
        ahead = (h @ target[1].T, target[2]) if target else None
        ids, w, ex = route_top8_cuda(
            h @ self.router.T,
            self.bias,
            self.params,
            s.resident and not grouped,
            lookahead=ahead,
            k=self.k,
        )
        return ids, w, ex, _rotate(h, self.gu)

    def pack_routes(self, ids, weights, expand):
        if self.store.cpu_cold_compute:
            return torch.stack((ids.float(), expand.float(), weights), dim=1)
        return torch.stack((ids, expand.int()), dim=1)

    def prepare(self, routes, rotated, slot):
        # The single blocking route copy also retires the prior descriptor,
        # wire and arena reads. Submit both rotated vectors before this fence.
        if self.store.cpu_cold_compute:
            self._rot_host.copy_(rotated, non_blocking=True)
        rows = self._routes_host[: len(routes)].copy_(routes).tolist()
        visit = self.store.prepare(self.layer, *rows[0][:2])
        if len(rows) == 2:
            self.store.start_prefetch(self.lookahead[slot][0], *rows[1][:2])
        return visit, rows[0][-1]

    def combine_cold(self, visit, weights, gpu):
        jobs = [ColdJob(b, r, weights[j], *self.caps) for j, b, r in visit.cold]
        started = time.perf_counter()
        result = self.cpu(*self._rot_host, jobs, out=self._cpu_out)
        self.store.cpu_seconds += time.perf_counter() - started
        self.store.cpu_computed_experts += len(jobs)
        if self.store.cuda:
            self._wire_host.copy_(result)
            result = self._wire_dev.copy_(self._wire_host, non_blocking=True)
            self.store.pcie_bytes_h2d += self._wire_host.nbytes
        if len(jobs) == self.k:
            gpu.copy_(result)
        else:
            gpu.add_(result)

    def _matmul(self, rot, visit, record, expanded, scratch):
        """Each multiply consumes the previous decode before scratch is reused."""
        src, base, _, res = record
        buf = visit.arena if src else visit.pinned

        def project(side, x, m):
            n = x.size(-1)
            weights = scratch.view(-1)[:m * n].view(m, n)
            bc, bs, rc, rs = self.store.offsets[side]
            decode_rtr0p5_f16(buf, base, bc, bs, self.luts[0], m, n, out=weights)
            y = torch.mm(x[0].half(), weights.T, out_dtype=torch.float32)
            if expanded:
                decode_rtr2_f16(visit.arena, res, rc, rs, self.luts[1], m, n, out=weights)
                y[:expanded].add_(torch.mm(x[1, :expanded].half(), weights.T, out_dtype=torch.float32))
            return y

        gu = project("gu", rot, 2 * self.cfg.intermediate_size)
        mid = _rotate(_activation(gu, *self.caps), self.dn)
        return project("dn", mid, self.cfg.hidden_size)

    def _prefill(self, ids, weights, expand, rot, scratch):
        s = self.store
        # One blocking route copy retires the previous visit's readers.
        routes, masks = torch.stack((ids, expand.int())).cpu().numpy()
        out = rot.new_zeros((len(weights), self.cfg.hidden_size))
        s.token_visits += len(weights)
        units = 5 * self.cfg.n_routed_experts if s.resident else s.batch_units
        for batch, (eids, needs, pairs, rows) in enumerate(
            expert_batches(routes, masks, s.hot[self.layer], units)
        ):
            if batch and s.cuda:
                # CPU staging may be overwritten or compacted. With the entire
                # bank in RAM only the device arena needs an ordering fence.
                current = torch.cuda.current_stream(s.device)
                if s.full_ram:
                    s.copy_stream.wait_stream(current)
                else:
                    current.synchronize()
            visit = s.prepare(self.layer, eids, needs, batch=True)
            expanded = masks.ravel()[pairs].astype(bool)
            extra = int(expanded.sum()) - sum(needs)
            s.expanded += extra
            s.l1_hits += len(pairs) - len(eids) + (0 if s.resident else extra)
            if scratch is not None:
                counts = np.bincount(rows)
                starts = counts.cumsum() - counts
                n_exp = np.bincount(rows[expanded], minlength=len(eids))
                large = counts >= GEMM_MIN_PAIRS
                if large.any():
                    ix = torch.from_numpy(pairs).to(s.device, non_blocking=True)
                    tokens = ix // self.k
                    w = weights.flatten().index_select(0, ix)
                    for j in np.flatnonzero(large):
                        sl = slice(starts[j], starts[j] + counts[j])
                        tok = tokens[sl]
                        dn = self._matmul(rot.index_select(1, tok), visit, visit.records[j], n_exp[j], scratch)
                        out.index_add_(0, tok, dn * w[sl, None])
                tail = ~large[rows]
                if not tail.any():
                    continue
                pairs, rows = pairs[tail], rows[tail]
            # Group the vector tail by router rank. Within a rank every
            # destination is unique, so additions never race on the same row.
            order = np.argsort(pairs % self.k, kind="stable")
            pairs, rows = pairs[order], rows[order]
            # Rarely selected experts share a single vector launch per slice.
            ix, row = torch.from_numpy(np.stack((pairs, rows))).to(s.device, non_blocking=True)
            desc = visit.desc.index_select(0, row)
            desc[:, 2] = expand.flatten().index_select(0, ix)
            tokens = ix // self.k
            w = weights.flatten().index_select(0, ix)
            for start in range(0, len(pairs), PAIR_CHUNK):
                sl = slice(start, start + PAIR_CHUNK)
                tok = tokens[sl]
                sub = Visit(visit.pinned, visit.arena, desc[sl], [])
                dn = self._project(rot.index_select(1, tok), sub, None) * w[sl, None]
                if s.cuda:
                    offset = 0
                    for count in np.bincount(pairs[sl] % self.k):
                        if count:
                            rank = slice(offset, offset + count)
                            out.index_add_(0, tok[rank], dn[rank])
                            offset += count
                else:
                    out.index_add_(0, tok, dn)
        return out

    def __call__(self, h, slot, masks=None, scratch=None):
        s = self.store
        ids, w, ex, rot = self.route(h, slot, grouped=scratch is not None)
        if scratch is not None or (len(h) > 1 and not s.resident and not s.cpu_cold_compute):
            return self._prefill(ids, w, ex, rot, scratch)
        if s.resident:
            if masks is None:
                s.token_visits += len(h)
                s.l1_hits += ids.size(0)
                s._resident_masks.append(ex)
            else:
                masks.append(ex)
            if len(h) <= RESIDENT_CHUNK:
                return self._project(rot, Visit(s.pinned[self.layer], s.arena, ids, []), w)
            parts = []
            for start in range(0, len(h), RESIDENT_CHUNK):
                end = min(start + RESIDENT_CHUNK, len(h))
                visit = Visit(s.pinned[self.layer], s.arena, ids[start * self.k : end * self.k], [])
                parts.append(self._project(rot[:, start:end], visit, w[start:end]))
            return torch.cat(parts)

        routes = self.pack_routes(ids, w, ex)
        outputs = []
        for t in range(len(h)):
            rotated = rot[:, t : t + 1]
            # Prefill reuses the same pinned staging row for each token.
            visit, weights = self.prepare(
                routes if len(h) == 1 else routes[t : t + 1], rotated, slot
            )
            if len(visit.cold) == self.k:
                y = torch.empty_like(h[t : t + 1])
            else:
                y = self._project(rotated, visit, w[t : t + 1])
            if visit.cold:
                self.combine_cold(visit, weights, y)
            outputs.append(y)
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]


def _conv(prev, x, w, dyn=None):
    if x.is_cuda:
        return conv4_(prev, x, w) if dyn is None else dyn_conv4_(prev, x, dyn, *w)
    ctx = torch.cat((prev, x))
    windows = ctx.unfold(0, 4, 1)
    prev.copy_(ctx[-3:])
    if dyn is None:
        return (x + (windows * w.T).sum(-1)) / math.sqrt(5)
    static, proj = w
    taps = static[None] + (dyn @ proj.T).reshape(len(x), len(static), 1, 4)
    return (x + (windows.flip(-1) * taps.flatten(1, 2)).sum(-1)) / 3


def _clip(x, limit):
    return x * (limit / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp_max(1.0)


class _Layer:
    def __init__(self, i, cfg, moe, st, arrays, metas, luts, cpu_luts):
        self.cfg, self.moe = cfg, moe
        self.local = i in cfg.local_layer_ids
        self.boundary = i % cfg.n_layers_per_attn_res_block == 0
        device = moe.store.device
        p = f"model.layers.{i}."

        def matrix(name):
            return _linear(p + name, metas[p + name], arrays, luts, device)

        def dense(name):
            if p + name not in metas:
                return st[p + name + ".weight"]
            return _dense(
                _linear(p + name, metas[p + name], arrays, cpu_luts, "cpu")
            ).to(device)

        self.attn_q = st.get(p + "attention_input.query")
        self.mlp_q = st[p + "mlp_input.query"]
        self.ln = (
            st[p + "input_layernorm.weight"]
            if self.local
            else torch.stack([st[p + s + "_input_layernorm.weight"] for s in "qkv"])
        )
        self.post = st[p + "post_attention_layernorm.weight"]
        self.conv = [
            st[p + f"post_{s}_convolution.conv1d.weight"][:, 0].T.contiguous()
            for s in ("attention", "mlp")
        ]
        if cfg.loop_start <= i < cfg.loop_end and cfg.loop_passes > 1:

            def gates(parts):
                return tuple(
                    torch.stack(
                        [dense(f"{s}_message_gate.{name}").to(dtype) for s in parts]
                    )
                    for name, dtype in (
                        ("down_proj", torch.bfloat16),
                        ("forget_gate_proj", torch.float32),
                        ("message_gate_proj", torch.float32),
                    )
                )

            self.qkv_gate, self.mlp_gate = gates("qkv"), gates(["mlp"])
        p += "self_attn."
        self.inputs = _Projection(
            [
                matrix(name)
                for name in (
                    "q_proj.linear",
                    "k_proj.linear",
                    "v_proj.linear",
                    "relative_position_bias.linear",
                    "o_proj.gate_proj",
                )
            ]
        )
        self.o = _Projection([matrix("o_proj.linear")])
        self.q_scale, self.rel_scale = (
            st[p + "q_proj.norm.scale"],
            st[p + "relative_position_bias.norm.scale"],
        )
        self.proj, self.sink = (
            st[p + "relative_position_bias.proj"],
            st[p + "sink_proj.weight"],
        )
        self.kv = []
        for a in "kv":
            key = a + "_proj.sconv."
            if self.local:
                self.kv.append(st[p + key + "conv1d.weight"][:, 0].T.contiguous())
            else:
                static = st[p + key + "static_weight"].T.reshape(
                    cfg.num_key_value_heads, cfg.head_dim, 4
                )
                self.kv.append((static.contiguous(), dense(key + "weight_proj")))

    def approx_q(self, h, blocks, pos, messages=None):
        """Project just the first (query) matrix for global KV lookahead."""
        c = self.cfg
        if self.attn_q is None:
            qin = rms_norm(h, self.ln[0], c.rms_norm_eps)
        else:
            qin = _block(
                self.attn_q[:1], blocks + [h], self.ln[:1] if messages is None else None, c.rms_norm_eps,
            )[0]
        if messages is not None:
            gates = tuple(w[:1] for w in self.qkv_gate)
            qin = _message_inputs(qin[None], messages[:1], gates, self.ln[:1], c.rms_norm_eps)[0]
        stage = self.inputs
        j = stage.order.index(0)
        fmt, m, codes, scales, table = stage.specs[j]
        rot = rht_in_stack(qin[None], stage.signs[j : j + 1])[0]
        q = packed_gemv(rot, codes, scales, fmt, m, c.hidden_size, table)
        for idx, signs in stage.outputs:
            if idx == 0:
                q = rht_out(q, signs)
        return q_post(q, self.q_scale, pos, c.qk_l2_clip_threshold,
                      c.log_scaling_alpha, c.log_scaling_n_floor, True)[0]

    def _attention(self, qin, kin, vin, pos, cache, slot):
        c = self.cfg
        q, k, v, rel, gate = self.inputs(qin, kin, vin, qin, qin)
        pk, pv = cache.conv_state[slot][:2]
        kv = cache.kv[slot]
        t, nk = len(q), c.num_key_value_heads
        end = cache.seq_len + t
        window = c.sliding_window_size if self.local else 0
        args = (c.log_scaling_alpha, c.log_scaling_n_floor, not self.local)
        if q.is_cuda and cache.slot_family[slot] != "fp16":
            q = q_post(q, self.q_scale, pos, c.qk_l2_clip_threshold, *args)
            attn = cache.attend(
                slot, pos, t == 1, q, k, v, rel, qin, self.rel_scale, self.proj, self.sink,
                dyn=(kin, vin, *self.kv),
            )
        elif q.is_cuda and t == 1:
            q = q_post(q, self.q_scale, pos, c.qk_l2_clip_threshold, *args)
            ring = cache.slot_ring[slot]
            kw = (
                {"w_k": self.kv[0], "w_v": self.kv[1]}
                if self.local
                else {"dyn": (kin, vin, *self.kv)}
            )
            kv_conv_write_(
                k,
                v,
                pk,
                pv,
                kv,
                pos,
                c.qk_l2_clip_threshold,
                c.rms_norm_eps,
                nk,
                ring=ring,
                **kw,
            )
            state, sinks = rel_state(
                rel, self.rel_scale, qin, self.sink, pos, c.rel_l2_clip_threshold, *args
            )
            tn = tuning_for(q.device)
            attn = decode_attention(
                q[0],
                kv,
                state[0],
                sinks[0],
                pos,
                window,
                c.rel_extent,
                proj=self.proj,
                nsplit=tn.attn_nsplit,
                block_k=tn.attn_block_k,
                ring=ring,
            )[None]
        else:
            k = _conv(pk, k, self.kv[0], None if self.local else kin)
            v = _conv(pv, v, self.kv[1], None if self.local else vin)
            if q.is_cuda:
                q = q_post(q, self.q_scale, pos, c.qk_l2_clip_threshold, *args)
                k, v = kv_post(k, v, nk, c.qk_l2_clip_threshold, c.rms_norm_eps)
                ring = cache.slot_ring[slot]
                kv.index_copy_(
                    2, (pos % kv.size(2) if ring else pos).long(), torch.stack((k, v))
                )
                bias, sinks = rel_post(
                    rel,
                    self.rel_scale,
                    self.proj,
                    qin,
                    self.sink,
                    pos,
                    c.rel_l2_clip_threshold,
                    *args,
                )
                attn = prefill_attention_kv(
                    q, kv, bias, sinks, pos, end, window, c.rel_extent, ring=ring
                )
            else:
                q = _clip(
                    q.view(t, -1, c.head_dim) * self.q_scale, c.qk_l2_clip_threshold
                )
                rel = _clip(
                    rel.view(t, -1, c.d_rel) * self.rel_scale, c.rel_l2_clip_threshold
                )
                if not self.local:
                    factor = (
                        1
                        + c.log_scaling_alpha
                        * ((pos.float() + 1) / c.log_scaling_n_floor).clamp_min(1).log()
                    )
                    q, rel = q * factor[:, None, None], rel * factor[:, None, None]
                kv[0, :, end - t : end] = _clip(
                    k.view(t, nk, -1), c.qk_l2_clip_threshold
                ).transpose(0, 1)
                kv[1, :, end - t : end] = rms_norm(
                    v.view(t, nk, -1), None, c.rms_norm_eps
                ).transpose(0, 1)
                k, v = (
                    kv[:, :, :end]
                    .float()
                    .repeat_interleave(c.num_attention_heads // nk, 1)
                )
                dist = pos[:, None] - torch.arange(end)
                bias = (
                    (rel @ self.proj)
                    .permute(1, 0, 2)
                    .gather(
                        2,
                        dist.clamp(0, c.rel_extent - 1)[None].expand(
                            c.num_attention_heads, -1, -1
                        ),
                    )
                )
                scores = q.transpose(0, 1) @ k.transpose(1, 2) / math.sqrt(c.head_dim)
                scores += bias.masked_fill(dist >= c.rel_extent, 0.0)
                scores.masked_fill_((dist < 0) | (dist >= (window or end)), -torch.inf)
                scores = torch.cat((scores, (qin @ self.sink.T).T[..., None]), -1)
                attn = (scores.softmax(-1)[..., :-1] @ v).transpose(0, 1)
        gated = (
            gate_mul(attn, gate)
            if q.is_cuda
            else attn.reshape_as(gate) * gate.sigmoid()
        )
        return _conv(cache.conv_state[slot][2], self.o(gated)[0], self.conv[0])

    def before_moe(self, h, blocks, pos, cache, slot, messages=None):
        eps = self.cfg.rms_norm_eps
        if self.attn_q is None:
            inputs = rms_norm(h, self.ln, eps)[None]
        else:
            inputs = _block(
                self.attn_q, blocks + [h], self.ln if messages is None else None, eps
            )
        if self.local:
            inputs = inputs.expand(3, -1, -1)
        if messages is not None:
            inputs = _message_inputs(inputs, messages[:3], self.qkv_gate, self.ln, eps)
        attn = self._attention(*inputs, pos, cache, slot)
        if self.boundary:
            blocks = blocks + [h]
            h = attn
        else:
            h = h + attn
        x = _block(
            self.mlp_q, blocks + [h], self.post if messages is None else None, eps
        )
        if messages is not None:
            x = _message_inputs(x, messages[3:4], self.mlp_gate, self.post, eps)
        return h, blocks, x[0]

    def after_moe(self, h, moe, cache, slot):
        return h + _conv(cache.conv_state[slot][3], moe, self.conv[1])


class _Loop:
    """Keep loop-carried references identical in eager execution and capture."""

    def __init__(self, model, embedding, cache, pos):
        self.model, self.cache, self.pos = model, cache, pos
        self.h = rms_norm(embedding, model.embed_norm, model.cfg.rms_norm_eps)
        self.blocks = []

    def before(self, i, slot, repeat, ahead=None):
        start = self.model.cfg.loop_start
        if i == start:
            if not repeat:
                self.initial, self.saved = self.h, self.blocks
            else:
                self.previous = self.blocks[len(self.saved) + 1 :] + [self.h]
                self.h, self.blocks = self.initial, self.saved
        if ahead is not None:
            target, next_slot, next_pass = ahead
            # Pass restarts replace both residual and message sources.
            if next_pass == repeat and target == i + 2 and self.cache.k2v1_slots[next_slot] is not None:
                msgs = _block(self.model.messages[target - start], self.previous) if repeat else None
                self.cache.maybe_k2v1_prefetch(
                    self.model.layers[target], next_slot, self.h, self.blocks, self.pos, msgs,
                )
        msg = _block(self.model.messages[i - start], self.previous) if repeat else None
        self.h, self.blocks, x = self.model.layers[i].before_moe(
            self.h, self.blocks, self.pos, self.cache, slot, msg
        )
        return x

    def after(self, i, slot, moe):
        self.h = self.model.layers[i].after_moe(self.h, moe, self.cache, slot)

    def final(self):
        m = self.model
        return _block(m.final, self.blocks + [self.h], m.norm, m.cfg.rms_norm_eps)[
            0, -1
        ]


class _HybridGraph:
    """Capture up to each host-managed KV operation, then resume at a fixed address."""

    def __init__(self, pool, cache):
        self.pool = pool
        self.cache = weakref.proxy(cache)  # The cache owns the graph.
        self.steps = []

    def __getattr__(self, name):
        return getattr(self.cache, name)

    def capture_begin(self):
        self.segment = torch.cuda.CUDAGraph()
        self.segment.capture_begin(pool=self.pool)

    def capture_end(self):
        self.segment.capture_end()
        self.steps.append(self.segment.replay)

    def _eager(self, operation):
        self.capture_end()
        self.steps.append(operation)
        self.capture_begin()

    def maybe_k2v1_prefetch(self, layer, slot, *args):
        cache = self.cache
        if cache.capacity > cache.k2v1_slots[slot].lru_slots:
            self._eager(lambda: cache.maybe_k2v1_prefetch(layer, slot, *args))

    # Run the cache's normal static projections and quantization in the graph.
    # Dispatch only the part that needs the live cache to the host.
    attend = Inkling2Cache.attend

    def _decode_k2v1(self, slot, pos, q, *args):
        cache = self.cache
        result = torch.empty_like(q, dtype=torch.float32)
        self._eager(lambda: result.copy_(cache._decode_k2v1(slot, pos, q, *args)))
        return result

    def replay(self):
        for step in self.steps:
            step()


def _warmup_kv(scratch, cache):
    """Seed one private global slot. Repeated dummy visits can overwrite the same position."""
    from runtime_cuda.inkling.k2v1_cache import CudaK2V1Slot

    source = next(ks for ks in cache.k2v1_slots if ks is not None)
    # Match the exact and compressed split counts without cloning a long prompt.
    length = min(cache.seq_len, 32768)
    dummy = CudaK2V1Slot(
        n_kv=source.n_kv, head_dim=source.head_dim, capacity=max(64, length + 2), device=source.device,
        lru_slots=min(source.lru_slots, max(64, length + 2)), n_sinks=source.n_sinks,
        recent_protect=source.recent_protect, prefetch_topk=source.prefetch_topk,
    )
    dummy._ensure_capacity(length + 2)
    dummy.host_q8_kv[:length].zero_()
    dummy.host_q8_sc[:length].zero_()
    dummy.kv_len = scratch.seq_len = length
    dummy._rebuild_lru_from_host()
    scratch.k2v1_slots = [dummy if ks is not None else None for ks in cache.k2v1_slots]


class _DecodeGraph:
    """One cache owns either one graph or an ordered series sharing a single pool."""

    def __init__(self, model, cache):
        dev = model.device
        self.pool = None
        self.visits = []
        self.resident = model.store.resident
        self.stream = torch.cuda.Stream(device=dev)
        current = torch.cuda.current_stream(dev)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.input = torch.zeros((1, model.cfg.hidden_size), device=dev)
            if not self.resident:
                self.rows = torch.zeros_like(model.lm_head.stage, device=dev)
                model.store.desc_dev[:, 0].fill_(2)
            # Match the actual ring flags and capacity alignment while touching
            # only position zero. Never warm up against the prompt's cache.
            scratch = copy(cache)
            scratch.pos = torch.zeros_like(cache.pos)
            for name in ("kv", "scales", "k_buf", "k_sc", "v_buf", "v_sc"):
                dim = 2 if name in ("kv", "scales") else 1
                buffers = []
                for buf in getattr(cache, name):
                    if buf is None:
                        buffers.append(None)
                    else:
                        n = min(buf.size(dim), 16 + buf.size(dim) % 16)
                        buffers.append(torch.zeros_like(buf.narrow(dim, 0, n), memory_format=torch.contiguous_format))
                setattr(scratch, name, buffers)
            scratch.conv_state = [
                [torch.zeros_like(x) for x in slot] for slot in cache.conv_state
            ]
            scratch.seq_len = 0
            if cache.uses_two_tier_kv:
                _warmup_kv(scratch, cache)
            for _ in range(2):
                scratch.pos.zero_()
                self._build(model, scratch)
                scratch.seq_len += 1
            self.stream.synchronize()
            del scratch
            self.pool = torch.cuda.graph_pool_handle()
            self._build(model, cache)
        current.wait_stream(self.stream)

    @contextmanager
    def _capture(self, cache=None):
        if self.pool is None:
            yield None
            return
        # Capture on one already-warmed stream. torch.cuda.graph's context
        # manager synchronizes and empties the allocator at every entry.
        if cache is not None and cache.uses_two_tier_kv:
            graph = _HybridGraph(self.pool, cache)
            graph.capture_begin()
        else:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool)
        try:
            yield graph
        finally:
            graph.capture_end()

    def _build(self, model, cache):
        s, head = model.store, model.lm_head
        if self.resident:
            with self._capture(cache) as self.graph:
                masks = []
                active = self.graph if isinstance(self.graph, _HybridGraph) else cache
                h = model._body(self.input, active, cache.pos, masks)
                self.logits = head(h)
                expanded = torch.cat(masks).sum()
                if self.pool is not None:
                    s.graph_expanded.add_(expanded)
                cache.pos.add_(1)
            return

        # Python wires outputs directly into the next capture. The pool can
        # reuse temporary storage once the last consumer has been recorded.
        for v, (i, slot, repeat) in enumerate(model.schedule):
            moe = model.layers[i].moe
            ahead = model.schedule[v + 2] if cache.uses_two_tier_kv and v + 2 < len(model.schedule) else None
            hybrid = cache.uses_two_tier_kv and (
                cache.k2v1_slots[slot] is not None or (ahead and cache.k2v1_slots[ahead[1]] is not None)
            )
            with self._capture(cache if hybrid else None) as pre:
                if v == 0:
                    state = _Loop(model, self.input, cache, cache.pos)
                state.cache = pre if isinstance(pre, _HybridGraph) else cache
                x = state.before(i, slot, repeat, ahead)
                state.cache = cache
                ids, weights, expand, rot = moe.route(x, slot)
                routes = moe.pack_routes(ids, weights, expand)
            fixed = Visit(s.pinned[i], s.arena, s.desc_dev, [])
            with self._capture() as post:
                out = moe._project(rot, fixed, weights[:1])
                if not s.cpu_cold_compute:
                    state.after(i, slot, out)
            tail = None
            if s.cpu_cold_compute:
                with self._capture() as tail:
                    state.after(i, slot, out)
            if self.pool is not None:
                self.visits.append(
                    (
                        moe,
                        slot,
                        pre,
                        routes,
                        rot if tail is not None else None,
                        post,
                        out if tail is not None else None,
                        tail,
                    )
                )
        with self._capture() as self.coarse:
            rotated, scores, self.ids = head.shortlist(state.final())
        with self._capture() as self.refine:
            self.logits = head.finish(rotated, scores, self.ids, self.rows)
            cache.pos.add_(1)

    def replay(self, model, token):
        s = model.store
        model.embed([token], out=self.input)
        if self.resident:
            self.graph.replay()
            s.token_visits += len(model.schedule)
            s.l1_hits += len(model.schedule) * s.k
        else:
            for moe, slot, pre, routes, rot, post, out, tail in self.visits:
                pre.replay()
                visit, weights = moe.prepare(routes, rot, slot)
                if len(visit.cold) < s.k:
                    post.replay()
                if tail is not None:
                    if visit.cold:
                        # When every expert is cold this overwrites the entire
                        # static output. Otherwise the GPU has summed its hits.
                        moe.combine_cold(visit, weights, out)
                    tail.replay()
            self.coarse.replay()
            model.lm_head._gather(self.ids, out=self.rows)
            self.refine.replay()
        return self.logits


def _rss_mb():
    if Path("/proc/self/statm").exists():
        return (
            int(Path("/proc/self/statm").read_text().split()[1])
            * os.sysconf("SC_PAGE_SIZE")
            / 1e6
        )
    return (
        int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))
        * 1024
        / 1e6
    )


class Inkling2StackedCUDA:
    """Decode a single text stream, with independent cache slots for every loop visit."""

    def __init__(
        self,
        bundle,
        *,
        device="cuda",
        hot_fraction=0.25,
        vram_cache_bytes=1_000_000_000,
        cpu_cache_bytes=9_200_000_000,
        cpu_cold_compute=False,
        prefetch=True,
        head_topk=2048,
        gate_kind="energy",
        gate_value=0.9,
        global_kv_mode: str | None = None,
    ):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if self.cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable. Use device='cpu' for reference tests."
            )
        requested = _default_global_kv_mode(global_kv_mode)
        self.global_kv_mode = requested if self.cuda else "fp16"
        self._stack = ExitStack()
        root = self.root = Path(bundle)
        m = self.manifest = json.loads((root / "manifest.json").read_text())
        if m["format"] != "inkling-stacked-mac-v1" or m.get("partial"):
            raise ValueError("expected a complete inkling-stacked-mac-v1 bundle")
        self.cfg = _config(m["model_config"])
        self.layers = []
        try:
            self.store = self._stack.enter_context(
                TieredExpertStore(
                    root,
                    m["experts"],
                    self.cfg,
                    hot_fraction,
                    vram_cache_bytes,
                    cpu_cache_bytes,
                    device=self.device,
                    prefetch=prefetch,
                    cpu_cold_compute=cpu_cold_compute,
                )
            )
            self._load(cpu_cache_bytes, head_topk)
            self.set_gate(gate_kind, gate_value)
        except BaseException:
            self.close()
            raise

    def _load(self, cpu_budget, topk):
        m, root, c = self.manifest, self.root, self.cfg
        cpu_luts = load_file(root / m["luts_file"])
        luts = {k: v.to(self.device) for k, v in cpu_luts.items()}
        if self.cuda:
            luts["rtr2_g2"] = rtr_multitable(luts["rtr2"], 2, 2)
        st = {}
        with safe_open(root / m["steering_file"], framework="pt") as file:
            for key in file.keys():  # noqa: SIM118 - safe_open exposes keys(), not iteration
                if not key.startswith(
                    (
                        "experts_",
                        "model.layers.",
                        "model.embed_tokens.embed_norm.",
                        "model.final_",
                        "model.norm.",
                        "model.message_input",
                    )
                ):
                    continue
                value = file.get_tensor(key).to(self.device, dtype=torch.float32)
                if key.endswith("_input_q"):
                    key = key[:-2] + ".query"
                st["model.norm.weight" if key == "model.final_norm.weight" else key] = (
                    value
                )
        self.norm, self.final = st["model.norm.weight"], st["model.final_input.query"]
        self.messages = st.get("model.message_input.query")
        self.embed_norm = st["model.embed_tokens.embed_norm.weight"]
        self.embed = _Embedding(root, m["embed"], self.store, self._stack)
        self.lm_head = _Head(
            root,
            m["lm_head"],
            luts,
            self.store,
            self._stack,
            c.final_logit_softcapping,
            topk,
            cpu_budget,
        )
        if (
            self.embed.dim != c.hidden_size
            or self.lm_head.dim != c.hidden_size
            or self.lm_head.rows != c.unpadded_vocab_size
        ):
            raise ValueError("inconsistent text dimensions")
        with safe_open(root / m["attn_file"], framework="pt") as arrays:
            for i in range(c.num_hidden_layers):
                moe = _MoE(i, c, self.store, st, luts, cpu_luts)
                self.layers.append(
                    _Layer(
                        i,
                        c,
                        moe,
                        st,
                        arrays,
                        m["non_expert"]["linears"],
                        luts,
                        cpu_luts,
                    )
                )
        self.schedule = [(i, i, 0) for i in range(c.loop_end)]
        for p in range(1, c.loop_passes):
            off = c.num_hidden_layers + (p - 1) * (c.loop_end - c.loop_start)
            self.schedule += [
                (i, off + i - c.loop_start, p) for i in range(c.loop_start, c.loop_end)
            ]
        self.schedule += [(i, i, 0) for i in range(c.loop_end, c.num_hidden_layers)]
        if self.store.prefetch_enabled:
            for (i, slot, _), (j, _, _) in zip(self.schedule, self.schedule[1:]):
                target = self.layers[j].moe
                self.layers[i].moe.lookahead[slot] = (j, target.router, target.bias)

    def set_gate(self, kind, value=0):
        if (
            kind not in ("threshold", "energy", "fixed", "base_only")
            or not math.isfinite(value)
            or kind == "energy"
            and not 0 <= value <= 1
            or kind == "fixed"
            and (not 0 <= value <= self.cfg.num_experts_per_tok or value != int(value))
        ):
            raise ValueError("invalid expansion gate")
        self.gate_kind, self.gate_value = kind, float(value)
        for layer in self.layers:
            layer.moe.gate(kind, value)

    def make_cache(self, capacity=1024, prefill_chunk: int | None = None):
        c = self.cfg
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        chunk = prefill_size(prefill_chunk, capacity, 512)
        if self.cuda:
            mode = resolve_inkling_cuda_kv_mode(c, capacity, self.device, chunk, self.global_kv_mode)
            if mode == "k2v1":
                chunk = prefill_size(prefill_chunk, capacity, 2048)
            return Inkling2Cache(
                c, capacity, self.device, global_kv_mode=mode, shared_loop_kv=False, prefill_chunk=chunk,
            )
        kv_dim = c.num_key_value_heads * c.head_dim
        return SimpleNamespace(
            capacity=capacity,
            global_kv_mode="fp16",
            uses_two_tier_kv=False,
            prefill_chunk=chunk,
            seq_len=0,
            kv=torch.zeros(
                c.total_visits,
                2,
                c.num_key_value_heads,
                capacity,
                c.head_dim,
                dtype=torch.float16,
            ),
            conv_state=[
                [
                    torch.zeros(3, n)
                    for n in (kv_dim, kv_dim, c.hidden_size, c.hidden_size)
                ]
                for _ in range(c.total_visits)
            ],
        )

    def _body(self, embedding, cache, pos, masks=None):
        state = _Loop(self, embedding, cache, pos)
        scratch = None
        if embedding.is_cuda and len(embedding) >= GEMM_MIN_TOKENS and (
            self.store.resident or not self.store.cpu_cold_compute
        ):
            scratch = embedding.new_empty((2 * self.cfg.intermediate_size, self.cfg.hidden_size), dtype=torch.float16)
        lookahead = cache.uses_two_tier_kv and len(embedding) == 1
        for visit, (i, slot, repeat) in enumerate(self.schedule):
            ahead = self.schedule[visit + 2] if lookahead and visit + 2 < len(self.schedule) else None
            x = state.before(i, slot, repeat, ahead)
            state.after(i, slot, self.layers[i].moe(x, slot, masks, scratch))
        return state.final()

    def _hidden(self, ids, cache):
        if self.cuda and len(ids) == 1:
            pos = cache.pos
        else:
            pos = torch.arange(
                cache.seq_len, cache.seq_len + len(ids), dtype=torch.int32, device=self.device
            )
        h = self._body(self.embed(ids), cache, pos)
        cache.seq_len += len(ids)
        if self.cuda:
            cache.pos.add_(len(ids))
        self.store.tokens += len(ids)
        return h

    @torch.no_grad()
    def _last(self, ids, cache, prefill_chunk: int | None = None):
        if not len(ids) or cache.seq_len + len(ids) > cache.capacity:
            raise ValueError("empty input or cache capacity exceeded")
        chunk = prefill_size(prefill_chunk, len(ids), cache.prefill_chunk)
        if self.cuda and chunk > cache.prefill_chunk and any(cache.slot_ring):
            # A separately allocated cache may have a smaller sliding ring.
            chunk = cache.prefill_chunk
        storage = cache.prefill_storage(len(ids)) if cache.uses_two_tier_kv and len(ids) > 1 else nullcontext()
        with storage:
            for start in range(0, len(ids), chunk):
                try:
                    h = self._hidden(ids[start : start + chunk], cache)
                finally:
                    # Bound the queue of transfer events and resident route masks.
                    self.store.finish_token()
            return self.lm_head(h), h

    def prefill(self, ids, cache, prefill_chunk: int | None = None):
        return self._last(ids, cache, prefill_chunk)[0]

    @torch.no_grad()
    def prepare_decode(self, cache):
        if self.cuda and getattr(cache, "_stacked_graph", None) is None:
            with torch.cuda.device(self.device):
                cache._stacked_graph = _DecodeGraph(self, cache)

    @torch.no_grad()
    def decode_step(self, token_id, cache):
        """CUDA returns a static logits buffer overwritten by the next replay."""
        if not self.cuda:
            return self.prefill([int(token_id)], cache)
        if cache.seq_len >= cache.capacity:
            raise ValueError("cache capacity exceeded")
        self.prepare_decode(cache)
        try:
            logits = cache._stacked_graph.replay(self, int(token_id))
            cache.seq_len += 1
            self.store.tokens += 1
            return logits
        finally:
            self.store.finish_token()

    def generate(self, prompt_ids, max_new_tokens, *, eos_token_id=None):
        if max_new_tokens < 1:
            return
        cache = self.make_cache(len(prompt_ids) + max_new_tokens)
        logits = self.prefill(prompt_ids, cache)
        for i in range(max_new_tokens):
            token = int(logits.argmax())
            yield token
            if token == eos_token_id or i + 1 == max_new_tokens:
                break
            logits = self.decode_step(token, cache)

    def verify_parity(self):
        check = self.manifest.get("parity_check")
        if not check:
            return {"available": False}
        thresholds = self.manifest["experts"].get("thresholds") or self.manifest.get(
            "thresholds", {}
        )
        original = self.gate_kind, self.gate_value
        cases = {
            k: v
            for k, v in check.items()
            if isinstance(v, dict) and "pytorch_top10_ids" in v
        }
        if not cases and "pytorch_top10_ids" in check:
            cases["default"] = check
        if not cases:
            raise ValueError("unrecognized parity_check")
        results = {}
        try:
            for name, item in cases.items():
                if name.startswith("threshold_m"):
                    gate = "threshold", thresholds[name.removeprefix("threshold_m")]
                elif name.startswith("cover_"):
                    gate = "energy", float(name.removeprefix("cover_")) / 100
                elif name == "base_only":
                    gate = "base_only", 0.0
                elif (
                    name == "default" and "4" in thresholds and "gate_kind" not in item
                ):
                    gate = "threshold", thresholds["4"]
                else:
                    gate = (
                        item.get("gate_kind", original[0]),
                        item.get("gate_value", original[1]),
                    )
                self.set_gate(*gate)
                prompt = item.get("prompt_ids", check.get("prompt_ids"))
                logits, h = self._last(prompt, self.make_cache(len(prompt)))
                ref = torch.tensor(item["pytorch_top10_logits"]).reshape(-1)
                ids = torch.tensor(item["pytorch_top10_ids"]).reshape(-1)
                scores = logits.cpu()
                if (
                    not torch.isfinite(scores).all()
                    or ids.min() < 0
                    or ids.max() >= len(scores)
                    or len(ids) != len(ref)
                ):
                    raise ValueError("invalid parity checkpoint or logits")
                top = scores.topk(len(ids)).indices.tolist()
                results[name] = {
                    "gate": gate[0],
                    "gate_value": gate[1],
                    "max_logit_diff": float((scores[ids] - ref).abs().max()),
                    "top1_match": top[0] == int(ids[0]),
                    "top5_overlap": len(set(top[:5]) & set(ids.tolist()[:5])),
                    "top10_ids": top,
                    "top10_logits": scores[top].tolist(),
                    "last_hidden_norm_diff": abs(
                        float(h.norm()) - item["pytorch_last_hidden_norm"]
                    ),
                }
        finally:
            self.set_gate(*original)
        return {
            "available": True,
            "by_mode": results,
            "top1_match": all(v["top1_match"] for v in results.values()),
            "top5_overlap": min(v["top5_overlap"] for v in results.values()),
            "max_logit_diff": max(v["max_logit_diff"] for v in results.values()),
        }

    def memory_report(self, cache=None):
        s = self.store
        host = s.host_bytes + self.embed.host_bytes + self.lm_head.host_bytes
        if self.cuda and cache is not None:
            host += cache.kv_host_bytes()
        return {
            "cuda_allocated_mb": torch.cuda.memory_allocated(self.device) / 1e6
            if self.cuda
            else 0.0,
            "cuda_peak_mb": torch.cuda.max_memory_allocated(self.device) / 1e6
            if self.cuda
            else 0.0,
            "cuda_reserved_mb": torch.cuda.memory_reserved(self.device) / 1e6
            if self.cuda
            else 0.0,
            "cpu_pinned_mb": host / 1e6 if self.cuda else 0.0,
            "rss_mb": _rss_mb(),
            "expert_arena_mb": s.arena.nbytes / 1e6,
            "expert_pinned_vram_mb": s.pinned_bytes / 1e6 if self.cuda else 0.0,
            "expert_host_mb": s.host_bytes / 1e6,
            "kv_mb": (cache.kv_vram_bytes() if self.cuda else cache.kv.nbytes) / 1e6
            if cache
            else 0.0,
        }

    def close(self):
        try:
            self._stack.close()
        finally:
            self.layers.clear()
            self.lm_head = self.embed = self.messages = self.norm = self.final = (
                self.embed_norm
            ) = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def stream_stacked_cuda(
    model, prompt_ids, *, max_tokens, eos_ids=(), blocked_token=None, temperature=0.0,
    top_p=1.0, top_k=0, seed=None, stats_out=None, prefill_chunk: int | None = None,
) -> Iterator[int]:
    """Emit the first token after any graph setup so decode timing starts warm."""
    from runtime_cuda.qwen4.model import _sample_next

    if not len(prompt_ids):
        raise ValueError("prompt must contain at least one token")
    if type(max_tokens) is not int:
        raise ValueError("max_tokens must be an integer")
    if max_tokens <= 0:
        return
    eos = set(eos_ids)
    generator = None
    if temperature:
        generator = torch.Generator(device=model.device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
    cache = model.make_cache(len(prompt_ids) + max_tokens, prefill_chunk=prefill_chunk)
    # The embedding and output head both use the store's read and transfer counters.
    if stats_out is not None:
        before = model.store.telemetry()
    emitted = 0
    prefill_seconds = graph_setup_seconds = 0.0
    try:
        start = time.perf_counter()
        logits = model.prefill(prompt_ids, cache, prefill_chunk=prefill_chunk)
        while True:
            if blocked_token is not None and 0 <= blocked_token < logits.numel():
                # Never mask the graph's persistent output buffer in place.
                logits = logits.clone()
                logits[blocked_token] = -torch.inf
            token = _sample_next(logits, temperature, top_p, top_k, generator=generator)
            if not emitted:
                prefill_seconds = time.perf_counter() - start
                if max_tokens > 1 and model.cuda:
                    setup = time.perf_counter()
                    model.prepare_decode(cache)
                    torch.cuda.current_stream(model.device).synchronize()
                    graph_setup_seconds = time.perf_counter() - setup
            emitted += 1
            yield token
            if emitted == max_tokens or token in eos:
                break
            logits = model.decode_step(token, cache)
    finally:
        if stats_out is not None:
            after = model.store.telemetry()

            def delta(key):
                return after[key] - before[key]

            stats_out.update(
                prefill_seconds=prefill_seconds,
                graph_setup_seconds=graph_setup_seconds,
                global_kv_mode=cache.global_kv_mode,
                memory_preset=getattr(model, "active_memory_preset", None),
                peak_gb=torch.cuda.max_memory_allocated(model.device) / 1e9 if model.cuda else 0.0,
                ssd_mb_per_tok=delta("ssd_bytes_read") / max(1, emitted) / 1e6,
                pcie_mb_per_tok=delta("pcie_bytes_h2d") / max(1, emitted) / 1e6,
                l1_hit_rate=delta("l1_hits") / max(1, delta("l1_requests")),
            )
