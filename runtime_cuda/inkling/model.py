"""Standalone PyTorch + Triton implementation of bit-packed Inkling-2-Mini (Inkling2Loop) for NVIDIA GPUs.

Follows `runtime_mlx/inkling/model.py` (which matches transformers' `modeling_inkling2_loop.py`):
  - 24 physical layers with L6..17 looped 3x (48 logical visits), one KV + 4 conv-state cache slot per visit
  - Block attention residuals (`attention_input`, `mlp_input`, `final_input`) and cross-pass `message_input`
  - Loop message gates (`{q,k,v,mlp}_message_gate`) on passes 1 and 2
  - Static and dynamic causal 4-tap convolutions, L2 clips, log-scaled queries on full-attention layers
  - Relative position bias + per-token sinks, gated attention output, sigmoid top-8 router, softcapped SwiGLU
Packed matrices run through the Triton fused decode+matmul kernels in `triton_kernels.py`.

The cache is pre-allocated and the decode step for one token touches no Python-side state that changes between
steps (position lives on the device), so `generate.py` can capture a step in a CUDA graph and replay it.
"""
from __future__ import annotations

import functools
import json
import math
import os
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from ..lora import _NativeTrainingModel
from .reference import PackedExperts

from ..format_metadata import FMT_ID, FMT_PARAMS, NVFP4_FID
from .artifacts import layer_lut_overrides, load_arrays, open_packed, packed_path
from .formats import (
    decode_lm,
    decode_trellis,
    rht_in,
    rht_in_stack,
    rht_out,
    rht_out_stack,
)
from .k2v1_cache import CudaK2V1Slot, SharedPrefillSlabs
from .kv_policy import (
    _default_global_kv_mode,
    _normalize_kv_mode,
    _slot_is_sliding,
    _slot_phys_layer,
    parse_kv_mode,
    resolve_inkling_cuda_kv_mode,
    sliding_cache_capacity,
)
from .packed_modules import FastPackedLinear, FastPackedLMHead, _Mat, _signs, _t
from .schema import validate_packed_dir
from .tuning import tuning_for


@dataclass
class Inkling2Config:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    local_layer_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22)
    sconv_kernel_size: int = 4
    final_logit_softcapping: float = 30.0
    sliding_window_size: int = 1024
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    loop_start: int = 6
    loop_end: int = 18
    loop_passes: int = 3
    loop_gate_rank: int = 64

    @classmethod
    def from_json(cls, path: Path) -> "Inkling2Config":
        raw = json.loads(Path(path).read_text())
        tc = raw.get("text_config", raw)
        lc = tc.get("loop_config", {})
        return cls(
            hidden_size=tc["hidden_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            vocab_size=tc["vocab_size"],
            unpadded_vocab_size=tc.get("unpadded_vocab_size", tc["vocab_size"]),
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            d_rel=tc["d_rel"],
            rel_extent=tc["rel_extent"],
            log_scaling_n_floor=tc["log_scaling_n_floor"],
            log_scaling_alpha=tc["log_scaling_alpha"],
            rms_norm_eps=tc["rms_norm_eps"],
            qk_l2_clip_threshold=tc["qk_l2_clip_threshold"],
            rel_l2_clip_threshold=tc["rel_l2_clip_threshold"],
            local_layer_ids=tuple(tc["local_layer_ids"]),
            sconv_kernel_size=tc.get("sconv_kernel_size", 4),
            final_logit_softcapping=tc["final_logit_softcapping"],
            sliding_window_size=tc["sliding_window_size"],
            n_layers_per_attn_res_block=tc["n_layers_per_attn_res_block"],
            n_routed_experts=tc["n_routed_experts"],
            num_experts_per_tok=tc["num_experts_per_tok"],
            intermediate_size=tc["intermediate_size"],
            mlp_gate_softcap=tc["mlp_gate_softcap"],
            mlp_up_softcap=tc["mlp_up_softcap"],
            route_scale=tc["route_scale"],
            loop_start=lc.get("core_start", 6),
            loop_end=lc.get("core_end", 18),
            loop_passes=lc.get("num_passes", 3),
            loop_gate_rank=lc.get("gate_rank", 64),
        )

    @property
    def total_visits(self) -> int:
        return self.num_hidden_layers + (self.loop_passes - 1) * (self.loop_end - self.loop_start)


# ----------------------------------------------------------------------------- Primitives (float32, as transformers)
# Pure functions; `_fused` ones are compiled by torch.compile into one or two generated kernels each (set
# LAMQ_CUDA_COMPILE=0 to run them eagerly). Cache writes stay outside them as plain in-place copies. They compile
# with symbolic shapes from the first call: otherwise the first prompt length gets its own specialised kernels and
# later lengths recompile into symbolic ones, which round differently, so the same prompt could generate different
# text depending on what ran before it.

_COMPILE = os.environ.get("LAMQ_CUDA_COMPILE", "1") != "0"
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)


def _cuda_device_index(args, kwargs) -> int | None:
    for v in (*args, *kwargs.values()):
        if isinstance(v, torch.Tensor) and v.is_cuda:
            return v.device.index
    return None


def _fused(fn):
    if not _COMPILE:
        return fn
    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    eager_devices: set[int] = set()

    @functools.wraps(fn)
    def run(*args, **kwargs):
        # Inductor skips some bf16 graphs below SM 80. Keep the fallback local to this helper and GPU.
        if eager_devices and _cuda_device_index(args, kwargs) in eager_devices:
            return fn(*args, **kwargs)
        try:
            return compiled(*args, **kwargs)
        except RuntimeError as error:
            if "found no compiled frames" not in str(error):
                raise
            index = _cuda_device_index(args, kwargs)
            if index is None or torch.cuda.get_device_capability(index)[0] >= 8:
                raise
            eager_devices.add(index)
            return fn(*args, **kwargs)

    return run


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return y * weight if weight is not None else y


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    norm = x.norm(dim=-1, keepdim=True)
    return x * torch.clamp(threshold / (norm + 1e-6), max=1.0)


def log_scale(x: torch.Tensor, pos: torch.Tensor, alpha: float, n_floor: int) -> torch.Tensor:
    """x `[T, heads, d]`, pos `[T]`."""
    tau = 1.0 + alpha * torch.log(torch.clamp((pos.float() + 1.0) / float(n_floor), min=1.0))
    return x * tau[:, None, None]


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def softcapped_swiglu(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g, u = gate_up.float().chunk(2, dim=-1)
    return softcap(g, gate_cap) * torch.sigmoid(g) * softcap(u, up_cap)


@_fused
def block_attn_res(query: torch.Tensor, block_states: list[torch.Tensor], partial: torch.Tensor) -> torch.Tensor:
    """Attention over the stacked block states of each token. query `[Q, H]` -> `[Q, T, H]`."""
    st = rms_norm(torch.stack(block_states + [partial.float()], dim=-2), None, 1e-6)  # [T, S, H]
    H = st.shape[-1]
    w = torch.softmax((st @ query.T).transpose(-1, -2) * H ** -0.5, dim=-1)  # [T, Q, S]
    return (w @ st).transpose(0, 1)


@_fused
def norm_f(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm(x, weight, eps)


@_fused
def message_gate(h, msg, dw, fw, mw):
    """transformers' Inkling2LoopMessageGate: down_proj in bf16, the two gates in float32."""
    g = (torch.cat([rms_norm(h, None, 1e-6), rms_norm(msg, None, 1e-6)], dim=-1).to(dw.dtype) @ dw.T).float()
    return (1 - torch.tanh(g @ fw.T)) * h + torch.tanh(g @ mw.T) * msg


@_fused
def message_gate_3(h3, msgs3, dw3, fw3, mw3):
    """The q, k and v message gates in one call: h3 / msgs3 `[3, T, H]`, weights stacked `[3, ...]`."""
    g = (torch.cat([rms_norm(h3, None, 1e-6), rms_norm(msgs3, None, 1e-6)], dim=-1).to(dw3.dtype) @ dw3.transpose(1, 2)).float()
    return (1 - torch.tanh(g @ fw3.transpose(1, 2))) * h3 + torch.tanh(g @ mw3.transpose(1, 2)) * msgs3


@_fused
def q_post(q_raw, scale, pos, thr: float, alpha: float, n_floor: int, full: bool):
    """`[T, heads * d]` -> clipped, log-scaled (full-attention layers) `[T, heads, d]`."""
    T, nh, d = q_raw.shape[0], scale.shape[0], scale.shape[1]
    q = l2_clip(q_raw.reshape(T, nh, d) * scale, thr)
    return log_scale(q, pos, alpha, n_floor) if full else q


@_fused
def conv4(prev, x, w_kc):
    """Static causal conv on `ctx = [prev3, x]`. Returns (out, new prev3)."""
    T = x.shape[0]
    ctx = torch.cat([prev, x.float()], dim=0)
    out = ctx[0:T] * w_kc[0] + ctx[1 : T + 1] * w_kc[1] + ctx[2 : T + 2] * w_kc[2] + ctx[3 : T + 3] * w_kc[3]
    return (out + x.float()) * (1.0 / math.sqrt(5.0)), ctx[-3:]


@_fused
def dyn_conv4(prev, x, dyn_in, st_hdk, proj_w):
    """Dynamic conv on full-attention K/V: taps = static + per-token projection, shared within each head;
    `st_hdk` is `[heads, head_dim, 4]`, tap 0 weights the current token. Returns (out, new prev3)."""
    T, C = x.shape
    nh = st_hdk.shape[0]
    hd = C // nh
    ctx = torch.cat([prev, x.float()], dim=0)
    w = st_hdk[None] + (dyn_in.float() @ proj_w.T).reshape(T, nh, 1, 4)
    c0, c1 = ctx[3 : T + 3].reshape(T, nh, hd), ctx[2 : T + 2].reshape(T, nh, hd)
    c2, c3 = ctx[1 : T + 1].reshape(T, nh, hd), ctx[0:T].reshape(T, nh, hd)
    out = (c0 * w[..., 0] + c1 * w[..., 1] + c2 * w[..., 2] + c3 * w[..., 3]).reshape(T, C)
    return (out + x.float()) * (1.0 / math.sqrt(9.0)), ctx[-3:]


@_fused
def kv_post(k_raw, v_raw, nkv: int, thr: float, eps: float):
    T = k_raw.shape[0]
    k = l2_clip(k_raw.reshape(T, nkv, -1), thr)
    v = rms_norm(v_raw.reshape(T, nkv, -1), None, eps)
    return k.transpose(0, 1).half(), v.transpose(0, 1).half()


@_fused
def rel_post(rel_raw, scale, proj, q_in, sink_w, pos, thr: float, alpha: float, n_floor: int, full: bool):
    T, nh, dr = rel_raw.shape[0], scale.shape[0], scale.shape[1]
    rel = l2_clip(rel_raw.reshape(T, nh, dr) * scale, thr)
    if full:
        rel = log_scale(rel, pos, alpha, n_floor)
    return rel @ proj, q_in @ sink_w.T  # rel logits [T, nh, extent], sinks [T, nh]


@_fused
def rel_state(rel_raw, scale, q_in, sink_w, pos, thr: float, alpha: float, n_floor: int, full: bool):
    """Decode: the clipped (log-scaled) relative-position states `[T, nh, d_rel]` and sinks; the attention kernel
    computes the bias from them."""
    T, nh, dr = rel_raw.shape[0], scale.shape[0], scale.shape[1]
    rel = l2_clip(rel_raw.reshape(T, nh, dr) * scale, thr)
    if full:
        rel = log_scale(rel, pos, alpha, n_floor)
    return rel, q_in @ sink_w.T


@_fused
def gate_mul(attn, gate_raw):
    return attn.reshape(gate_raw.shape) * torch.sigmoid(gate_raw)


@_fused
def route_top8(h, router_w, router_bias, k: int, route_scale: float):
    scores = torch.sigmoid(h.float() @ router_w.T)
    idx = torch.topk(scores + router_bias, k, dim=-1, sorted=False).indices
    w = scores.gather(1, idx)
    return idx, w / (w.sum(-1, keepdim=True) + 1e-20) * route_scale


@_fused
def swiglu_f(gate_up, gate_cap: float, up_cap: float):
    return softcapped_swiglu(gate_up, gate_cap, up_cap)


@_fused
def moe_combine(dn, w):
    T, K = w.shape
    return (dn.reshape(T, K, -1) * w[..., None]).sum(1)


# ----------------------------------------------------------------------------- 48-visit static cache

def _default_global_kv_plan() -> str | None:
    raw = os.environ.get("LAMQ_CUDA_GLOBAL_KV_PLAN", "").strip()
    return raw or None


def _default_shared_loop_kv() -> bool:
    return os.environ.get("LAMQ_CUDA_SHARED_LOOP_KV", "0").strip().lower() in ("1", "true", "yes")


def _default_kv_vram_cells() -> int | None:
    raw = os.environ.get("LAMQ_CUDA_KV_VRAM_CELLS", "").strip()
    if not raw:
        return None
    val = int(raw)
    if val < 0:
        raise ValueError("LAMQ_CUDA_KV_VRAM_CELLS must be >= 0")
    return val


def _parse_plan_entry_mode(spec) -> str:
    if isinstance(spec, (tuple, list)):
        if len(spec) != 2:
            raise ValueError(f"Expected (k_bits, v_bits) pair, got {spec!r}")
        kb, vb = int(spec[0]), int(spec[1])
        if kb == 16 and vb == 16:
            return "fp16"
        if kb == 8 and vb == 8:
            return "q8_0"
        return _normalize_kv_mode(f"lm{kb}" if kb == vb else f"lm{kb}_{vb}")
    s = str(spec).strip().lower()
    if s in ("2", "3", "4"):
        return f"lm{s}"
    if "," in s:
        p0, p1 = (x.strip() for x in s.split(",", 1))
        if p0.isdigit() and p1.isdigit():
            return _parse_plan_entry_mode((int(p0), int(p1)))
        if p0.startswith("lm") and p1.startswith("lm") and p0[2:].isdigit() and p1[2:].isdigit():
            return _parse_plan_entry_mode((int(p0[2:]), int(p1[2:])))
        raise ValueError(f"Unsupported KV plan entry {spec!r}")
    return _normalize_kv_mode(s)


def _resolve_slot_modes(
    cfg: Inkling2Config,
    n_slots: int,
    is_sliding: list[bool],
    default_mode: str,
    plan: str | dict | None,
) -> tuple[list[str], str | None]:
    fallback = _normalize_kv_mode(default_mode)
    entries: dict[int, str] = {}
    if plan is not None:
        if isinstance(plan, str):
            items = [seg.strip() for seg in plan.split(";") if seg.strip()]
            for seg in items:
                if ":" not in seg:
                    raise ValueError(f"Invalid LAMQ_CUDA_GLOBAL_KV_PLAN segment {seg!r} (expected 'layer:k,v' or 'layer:b')")
                k_raw, v_raw = (x.strip() for x in seg.split(":", 1))
                mode = _parse_plan_entry_mode(v_raw)
                if k_raw.lower() in ("*", "default"):
                    fallback = mode
                else:
                    entries[int(k_raw)] = mode
        elif isinstance(plan, dict):
            for k_raw, v_raw in plan.items():
                mode = _parse_plan_entry_mode(v_raw)
                if isinstance(k_raw, str) and k_raw.strip().lower() in ("*", "default"):
                    fallback = mode
                else:
                    entries[int(k_raw)] = mode
        else:
            raise ValueError(f"global_kv_plan must be str, dict, or None, got {type(plan).__name__}")

    for idx in entries:
        if not (0 <= idx < n_slots):
            raise ValueError(f"KV plan layer/slot {idx} out of range [0, {n_slots})")
        if is_sliding[idx]:
            raise ValueError(f"KV plan layer/slot {idx} is a sliding-window layer (must stay fp16)")

    slot_modes = []
    for s in range(n_slots):
        if is_sliding[s]:
            slot_modes.append("fp16")
        elif s in entries:
            slot_modes.append(entries[s])
        else:
            phys = _slot_phys_layer(cfg, s)
            slot_modes.append(entries[phys] if phys in entries else fallback)
    plan_parts = [f"*:{fallback}"] if fallback != default_mode else []
    plan_parts.extend(f"{k}:{entries[k]}" for k in sorted(entries))
    return slot_modes, ";".join(plan_parts) or None


def _snapshot_pair(vram: torch.Tensor, host: torch.Tensor | None, n_save: int, vc: int | None, dim: int) -> torch.Tensor:
    if vc is not None and n_save > vc:
        assert host is not None
        part_v = vram.narrow(dim, 0, vc).detach().cpu()
        part_h = host.narrow(dim, 0, n_save - vc).detach().cpu()
        return torch.cat([part_v, part_h], dim=dim).contiguous()
    return vram.narrow(dim, 0, n_save).detach().cpu().contiguous()


def _restore_pair(vram: torch.Tensor, host: torch.Tensor | None, src: torch.Tensor, vc: int | None, dim: int) -> None:
    n_src = src.shape[dim]
    if vc is not None and n_src > vc:
        assert host is not None
        vram.narrow(dim, 0, vc).copy_(src.narrow(dim, 0, vc), non_blocking=True)
        host.narrow(dim, 0, n_src - vc).copy_(src.narrow(dim, vc, n_src - vc))
    else:
        vram.narrow(dim, 0, n_src).copy_(src, non_blocking=True)


class Inkling2Cache:
    """Per-class 48-visit KV + causal-conv cache, CUDA-graph-capturable and long-context ready.

    - The 40 sliding-window visits allocate fixed FP16 ring buffers of `min(capacity, window + prefill_chunk)`
      cells (~335 MB total at any context length up to 262k).
    - The 8 global visits support `fp16` (32 KiB/tok), `q8_0` (17 KiB/tok), `q4_0` (9 KiB/tok), and Hadamard
      Lloyd-Max (`lm4`, `lm4_3`, `lm4_2`, `lm3`, `lm3_2`, `lm2`, plus per-layer `global_kv_plan`), optional
      `shared_loop_kv` aliasing across loop passes (`L11/L17` passes 0,1 -> canonical slots `41,47`), and
      optional tiered VRAM + pinned host-RAM UVA storage (`kv_vram_cells`).
    - `pos` lives on the device so a captured CUDA decode graph replays at any sequence length without host sync.
    """

    adapter_id: str | None = None

    def __init__(
        self,
        cfg: Inkling2Config,
        capacity: int,
        device: torch.device,
        *,
        global_kv_mode: str | None = None,
        kv_vram_cells: int | None = None,
        prefill_chunk: int = 1024,
        shared_loop_kv: bool | None = None,
        global_kv_plan: str | dict | None = None,
    ):
        from .conv import default_rht_signs, lm_bytes_per_head

        self.cfg, self.capacity, self.device = cfg, int(capacity), device
        self.prefill_chunk = int(prefill_chunk)
        if kv_vram_cells is None:
            kv_vram_cells = _default_kv_vram_cells()
        self.kv_vram_cells = kv_vram_cells
        self.shared_loop_kv = _default_shared_loop_kv() if shared_loop_kv is None else bool(shared_loop_kv)
        if global_kv_plan is None:
            global_kv_plan = _default_global_kv_plan()
        if global_kv_plan is None:
            self.global_kv_mode = resolve_inkling_cuda_kv_mode(
                cfg, self.capacity, device, self.prefill_chunk, requested=global_kv_mode,
            )
        else:
            # Unspecified layers in an explicit plan keep their historical FP16 fallback.
            mode = _default_global_kv_mode(global_kv_mode)
            self.global_kv_mode = "fp16" if mode == "auto" else mode

        n, kvh, d = cfg.total_visits, cfg.num_key_value_heads, cfg.head_dim
        sw_cap = sliding_cache_capacity(cfg, self.capacity, self.prefill_chunk)
        self.is_sliding = [_slot_is_sliding(cfg, s) for s in range(n)]
        self.slot_mode, self.global_kv_plan_str = _resolve_slot_modes(
            cfg, n, self.is_sliding, self.global_kv_mode, global_kv_plan,
        )

        share_active = self.shared_loop_kv and (cfg.loop_passes > 1)
        n_loop = cfg.loop_end - cfg.loop_start
        final_loop_offset = cfg.num_hidden_layers + (cfg.loop_passes - 2) * n_loop - cfg.loop_start
        self.canonical_slot: list[int] = []
        for s in range(n):
            if share_active and (not self.is_sliding[s]):
                phys = _slot_phys_layer(cfg, s)
                if cfg.loop_start <= phys < cfg.loop_end:
                    self.canonical_slot.append(phys + final_loop_offset)
                    continue
            self.canonical_slot.append(s)

        self.slot_family: list[str] = [""] * n
        self.slot_k_bits: list[int] = [16] * n
        self.slot_v_bits: list[int] = [16] * n
        self.slot_ring: list[bool] = [False] * n
        self.kv: list[torch.Tensor | None] = [None] * n
        self.scales: list[torch.Tensor | None] = [None] * n
        self.kv_host: list[torch.Tensor | None] = [None] * n
        self.scales_host: list[torch.Tensor | None] = [None] * n
        self.k_buf: list[torch.Tensor | None] = [None] * n
        self.k_sc: list[torch.Tensor | None] = [None] * n
        self.k_host: list[torch.Tensor | None] = [None] * n
        self.k_sc_host: list[torch.Tensor | None] = [None] * n
        self.v_buf: list[torch.Tensor | None] = [None] * n
        self.v_sc: list[torch.Tensor | None] = [None] * n
        self.v_host: list[torch.Tensor | None] = [None] * n
        self.v_sc_host: list[torch.Tensor | None] = [None] * n
        self.vram_cells: list[int | None] = [None] * n

        self.k2v1_slots: list[CudaK2V1Slot | None] = [None] * n
        self.lru_slots: int = max(128, int(os.environ.get("LAMQ_CUDA_KV_LRU_SLOTS", "4096")))
        self.prefetch_topk: int = max(64, int(os.environ.get("LAMQ_CUDA_KV_PREFETCH_TOPK", "1024")))
        self.recent_exact: int = max(16, int(os.environ.get("LAMQ_CUDA_KV_RECENT_EXACT", "64")))
        self.prefill_slab: int = max(1024, int(os.environ.get("LAMQ_CUDA_KV_PREFILL_SLAB", "32768")))
        self.offload_k2v1_prefill_mode: str = os.environ.get("LAMQ_CUDA_KV_OFFLOAD_K2V1_PREFILL", "auto").strip().lower()

        any_lm = False
        any_k2v1 = False
        for s in range(n):
            if self.canonical_slot[s] != s:
                continue
            sw = self.is_sliding[s]
            mode = self.slot_mode[s]
            fam, kb, vb = parse_kv_mode(mode)
            ring = sw and sw_cap < self.capacity
            cap_s = sw_cap if sw else self.capacity
            self.slot_family[s] = fam
            self.slot_k_bits[s] = kb
            self.slot_v_bits[s] = vb
            self.slot_ring[s] = ring

            tiered = (not sw) and (kv_vram_cells is not None) and (0 < kv_vram_cells < cap_s)
            v_cells = int(kv_vram_cells) if tiered else cap_s
            h_cells = cap_s - v_cells
            if fam == "k2v1":
                any_lm = True
                any_k2v1 = True
                self.k2v1_slots[s] = CudaK2V1Slot(
                    n_kv=kvh,
                    head_dim=d,
                    capacity=cap_s,
                    device=device,
                    lru_slots=self.lru_slots,
                    n_sinks=4,
                    recent_protect=self.recent_exact,
                    prefetch_topk=self.prefetch_topk,
                )
            elif fam == "lm":
                any_lm = True
                kb_bytes = lm_bytes_per_head(d, kb)
                vb_bytes = lm_bytes_per_head(d, vb)
                self.k_buf[s] = torch.zeros(kvh, v_cells, kb_bytes, dtype=torch.uint8, device=device)
                self.k_sc[s] = torch.zeros(kvh, v_cells, dtype=torch.float16, device=device)
                self.v_buf[s] = torch.zeros(kvh, v_cells, vb_bytes, dtype=torch.uint8, device=device)
                self.v_sc[s] = torch.zeros(kvh, v_cells, dtype=torch.float16, device=device)
                if tiered:
                    self.k_host[s] = torch.zeros(kvh, h_cells, kb_bytes, dtype=torch.uint8, pin_memory=True)
                    self.k_sc_host[s] = torch.zeros(kvh, h_cells, dtype=torch.float16, pin_memory=True)
                    self.v_host[s] = torch.zeros(kvh, h_cells, vb_bytes, dtype=torch.uint8, pin_memory=True)
                    self.v_sc_host[s] = torch.zeros(kvh, h_cells, dtype=torch.float16, pin_memory=True)
                    self.vram_cells[s] = v_cells
            else:
                if fam == "fp16":
                    dtype, d_store, need_sc = torch.float16, d, False
                elif fam == "q8_0":
                    dtype, d_store, need_sc = torch.int8, d, True
                else:  # q4_0
                    dtype, d_store, need_sc = torch.uint8, d // 2, True
                self.kv[s] = torch.zeros(2, kvh, v_cells, d_store, dtype=dtype, device=device)
                if need_sc:
                    self.scales[s] = torch.zeros(2, kvh, v_cells, d // 32, dtype=torch.float16, device=device)
                if tiered:
                    self.kv_host[s] = torch.zeros(2, kvh, h_cells, d_store, dtype=dtype, pin_memory=True)
                    if need_sc:
                        self.scales_host[s] = torch.zeros(2, kvh, h_cells, d // 32, dtype=torch.float16, pin_memory=True)
                    self.vram_cells[s] = v_cells

        for s in range(n):
            c = self.canonical_slot[s]
            if c == s:
                continue
            self.slot_mode[s] = self.slot_mode[c]
            self.slot_family[s] = self.slot_family[c]
            self.slot_k_bits[s] = self.slot_k_bits[c]
            self.slot_v_bits[s] = self.slot_v_bits[c]
            self.slot_ring[s] = self.slot_ring[c]
            self.kv[s] = self.kv[c]
            self.scales[s] = self.scales[c]
            self.kv_host[s] = self.kv_host[c]
            self.scales_host[s] = self.scales_host[c]
            self.k_buf[s] = self.k_buf[c]
            self.k_sc[s] = self.k_sc[c]
            self.k_host[s] = self.k_host[c]
            self.k_sc_host[s] = self.k_sc_host[c]
            self.v_buf[s] = self.v_buf[c]
            self.v_sc[s] = self.v_sc[c]
            self.v_host[s] = self.v_host[c]
            self.v_sc_host[s] = self.v_sc_host[c]
            self.vram_cells[s] = self.vram_cells[c]
            self.k2v1_slots[s] = self.k2v1_slots[c]

        self.uses_two_tier_kv: bool = any_k2v1
        self.prefill_slabs: SharedPrefillSlabs | None = (
            SharedPrefillSlabs(kvh, d, self.prefill_slab, device) if any_k2v1 else None
        )
        self.rht_signs = default_rht_signs(d, device) if any_lm else None

        kv_dim, H = kvh * d, cfg.hidden_size
        self.conv_state = [
            [torch.zeros(3, kv_dim, device=device), torch.zeros(3, kv_dim, device=device),
             torch.zeros(3, H, device=device), torch.zeros(3, H, device=device)]
            for _ in range(n)
        ]
        self.pos = torch.zeros(1, dtype=torch.int32, device=device)
        self.seq_len = 0  # host mirror, updated by the caller after prefill/decode

    def kv_vram_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for seq in (self.kv, self.scales, self.k_buf, self.k_sc, self.v_buf, self.v_sc):
            for t in seq:
                if t is not None and id(t) not in seen:
                    seen.add(id(t))
                    total += t.numel() * t.element_size()
        for ks in self.k2v1_slots:
            if ks is not None and id(ks) not in seen:
                seen.add(id(ks))
                total += ks.vram_bytes()
        return total

    def kv_host_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for seq in (self.kv_host, self.scales_host, self.k_host, self.k_sc_host, self.v_host, self.v_sc_host):
            for t in seq:
                if t is not None and id(t) not in seen:
                    seen.add(id(t))
                    total += t.numel() * t.element_size()
        for ks in self.k2v1_slots:
            if ks is not None and id(ks) not in seen:
                seen.add(id(ks))
                total += ks.host_bytes()
        return total

    def maybe_k2v1_prefetch(self, layer, target_slot, h_in, b_list, pos, target_msgs=None):
        from .attention import k2_lookahead_prob_score

        k2slot = self.k2v1_slots[target_slot]
        if k2slot is None or k2slot.offloaded_prefill or k2slot.kv_len <= k2slot.lru_slots or k2slot.k2_buf is None:
            return
        assert self.prefill_slabs is not None
        q_ap = layer.approx_q(h_in, b_list, pos, messages=target_msgs)
        probs = k2_lookahead_prob_score(q_ap, k2slot.k2_buf, k2slot.k2_sc, k2slot.kv_len, rht_signs=self.rht_signs)
        k_sel = min(k2slot.prefetch_topk, k2slot.kv_len)
        top_idx = torch.topk(probs, k_sel, sorted=False).indices if k_sel < k2slot.kv_len else torch.arange(k2slot.kv_len, device=probs.device)
        k2slot.start_prefetch(
            top_idx.detach().cpu().numpy().astype(np.int32),
            cur_len=k2slot.kv_len,
            copy_stream=self.prefill_slabs.copy_stream,
        )

    def _q8_slabs(self, k2slot, q, q8_kv_c, q8_sc_c, rel_logits, pos, start_pos):
        """Overlap copies of the next history slab with attention on the current one."""
        from .attention import prefill_attention_q8_slab_online

        if start_pos > 0:
            assert self.prefill_slabs is not None
            assert k2slot.host_q8_kv is not None and k2slot.host_q8_sc is not None
            slab_sz = self.prefill_slab
            slab_kv_pair, slab_sc_pair = self.prefill_slabs.ensure(start_pos)
            copy_s = self.prefill_slabs.copy_stream
            comp_s = torch.cuda.current_stream(q.device)
            ranges = [(s0, min(start_pos, s0 + slab_sz)) for s0 in range(0, start_pos, slab_sz)]
            ready_ev = [torch.cuda.Event(), torch.cuda.Event()]
            done_ev = [torch.cuda.Event(), torch.cuda.Event()]

            def _enqueue_slab(buf_i: int, s0: int, s1: int, wait_done: bool) -> None:
                slen = s1 - s0
                with torch.cuda.device(q.device), torch.cuda.stream(copy_s):
                    if wait_done:
                        copy_s.wait_event(done_ev[buf_i])
                    slab_kv_pair[buf_i][:slen].copy_(k2slot.host_q8_kv[s0:s1], non_blocking=True)
                    slab_sc_pair[buf_i][:slen].copy_(k2slot.host_q8_sc[s0:s1], non_blocking=True)
                    ready_ev[buf_i].record(copy_s)

            # Ensure prior D2H writes landed on host before reading prefix slabs
            copy_s.wait_stream(comp_s)
            _enqueue_slab(0, ranges[0][0], ranges[0][1], wait_done=False)
            for idx_r, (s0, s1) in enumerate(ranges):
                bi = idx_r & 1
                comp_s.wait_event(ready_ev[bi])
                if idx_r + 1 < len(ranges):
                    nxt_i = (idx_r + 1) & 1
                    _enqueue_slab(nxt_i, ranges[idx_r + 1][0], ranges[idx_r + 1][1], wait_done=(idx_r >= 1))
                yield prefill_attention_q8_slab_online(
                    q, slab_kv_pair[bi], slab_sc_pair[bi], rel_logits, pos, s1 - s0, s0, self.cfg.rel_extent,
                )
                done_ev[bi].record(comp_s)
        # The current chunk is already on the device.
        yield prefill_attention_q8_slab_online(
            q, q8_kv_c, q8_sc_c, rel_logits, pos, len(q), start_pos, self.cfg.rel_extent,
        )

    def _decode_k2v1(self, slot, pos, q, packed, rel, proj, sinks):
        """Only the host LRU and attention over its changing extent need eager execution."""
        from .attention import decode_attention_k2v1_twotier

        ks = self.k2v1_slots[slot]
        start = int(self.seq_len)
        ks.append_chunk(start, *packed, update_lru=True, commit=self.canonical_slot[slot] == slot)
        return decode_attention_k2v1_twotier(
            q,
            ks.lru_kv, ks.lru_sc, ks.lru_pos_gpu, ks.n_lru_used,
            ks.k2_buf, ks.k2_sc, ks.v1_buf, ks.v1_sc, ks.pos_to_lru_gpu,
            rel, sinks, pos, start + len(q), self.cfg.rel_extent, proj=proj,
            rht_signs=self.rht_signs, block_k=tuning_for(q.device).attn_block_k,
        )

    def attend(self, slot, pos, decode, q, k_raw, v_raw, rel_raw, q_in, rel_scale, rel_proj, sink_w,
               *, w_k=None, w_v=None, dyn=None):
        """Write convolved keys and values and dispatch attention for this visit's cache layout."""
        from .attention import (
            decode_attention,
            decode_attention_lm,
            merge_q8_prefill_slabs_cuda,
            prefill_attention_kv,
            prefill_attention_kv_lm,
        )
        from .conv import kv_conv_quant_k2v1_, kv_conv_write_, kv_conv_write_lm_

        cfg, eps = self.cfg, self.cfg.rms_norm_eps
        T, nkv = len(q), cfg.num_key_value_heads
        full = not self.is_sliding[slot]
        pk, pv = self.conv_state[slot][:2]
        window = 0 if full else cfg.sliding_window_size
        if self.slot_family[slot] == "k2v1":
            k2slot = self.k2v1_slots[slot]
            assert k2slot is not None
            # A final one-token prefill remainder still needs the slab path
            # when the decode buffers have been offloaded to host memory.
            decode = decode and not k2slot.offloaded_prefill
            packed = kv_conv_quant_k2v1_(
                k_raw, v_raw, pk, pv,
                cfg.qk_l2_clip_threshold, eps, nkv,
                w_k=w_k, w_v=w_v, dyn=dyn,
                rht_signs=self.rht_signs,
            )
            if decode:
                rel, sinks = rel_state(
                    rel_raw, rel_scale, q_in, sink_w, pos,
                    cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, full,
                )
                return self._decode_k2v1(slot, pos, q, packed, rel, rel_proj, sinks)
            start_pos = int(self.seq_len)
            k2slot.append_chunk(
                start_pos, *packed, update_lru=not k2slot.offloaded_prefill,
                commit=self.canonical_slot[slot] == slot,
            )
            rel_logits, sinks_v = rel_post(
                rel_raw, rel_scale, rel_proj, q_in, sink_w, pos,
                cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, full,
            )
            slabs = self._q8_slabs(k2slot, q, packed[0], packed[1], rel_logits, pos, start_pos)
            attn = merge_q8_prefill_slabs_cuda(slabs, sinks_v)
        elif self.slot_family[slot] == "lm":
            k_buf, k_sc = self.k_buf[slot], self.k_sc[slot]
            v_buf, v_sc = self.v_buf[slot], self.v_sc[slot]
            lm_kw = dict(
                k_bits=self.slot_k_bits[slot],
                v_bits=self.slot_v_bits[slot],
                rht_signs=self.rht_signs,
                ring=self.slot_ring[slot],
                k_host=self.k_host[slot],
                k_sc_host=self.k_sc_host[slot],
                v_host=self.v_host[slot],
                v_sc_host=self.v_sc_host[slot],
                vram_cells=self.vram_cells[slot],
            )
            kv_conv_write_lm_(k_raw, v_raw, pk, pv, k_buf, k_sc, v_buf, v_sc, pos,
                               cfg.qk_l2_clip_threshold, eps, nkv, w_k=w_k, w_v=w_v, dyn=dyn, **lm_kw)
            if decode:
                rel, sinks = rel_state(rel_raw, rel_scale, q_in, sink_w, pos,
                                       cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, full)
                tn = tuning_for(q.device)
                attn = decode_attention_lm(
                    q[0], k_buf, k_sc, v_buf, v_sc, rel[0], sinks[0], pos, window, cfg.rel_extent,
                    proj=rel_proj, nsplit=tn.attn_nsplit, block_k=tn.attn_block_k, **lm_kw,
                )[None]
            else:
                rel_logits, sinks = rel_post(rel_raw, rel_scale, rel_proj, q_in, sink_w, pos,
                                             cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, full)
                L = int(pos[-1].item()) + 1  # prefill: host knows the length
                attn = prefill_attention_kv_lm(
                    q, k_buf, k_sc, v_buf, v_sc, rel_logits, sinks, pos, L, window, cfg.rel_extent, **lm_kw,
                )
        else:
            kv = self.kv[slot]
            kv_kw = dict(
                ring=self.slot_ring[slot],
                kv_mode=self.slot_mode[slot],
                scales=self.scales[slot],
                kv_host=self.kv_host[slot],
                scales_host=self.scales_host[slot],
                vram_cells=self.vram_cells[slot],
            )
            kv_conv_write_(k_raw, v_raw, pk, pv, kv, pos, cfg.qk_l2_clip_threshold, eps, nkv,
                           w_k=w_k, w_v=w_v, dyn=dyn, **kv_kw)
            if decode:
                rel, sinks = rel_state(rel_raw, rel_scale, q_in, sink_w, pos,
                                       cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, full)
                tn = tuning_for(q.device)
                attn = decode_attention(q[0], kv, rel[0], sinks[0], pos, window, cfg.rel_extent, proj=rel_proj,
                                        nsplit=tn.attn_nsplit, block_k=tn.attn_block_k, **kv_kw)[None]
            else:
                rel_logits, sinks = rel_post(rel_raw, rel_scale, rel_proj, q_in, sink_w, pos,
                                             cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, full)
                L = int(pos[-1].item()) + 1  # prefill: host knows the length
                attn = prefill_attention_kv(q, kv, rel_logits, sinks, pos, L, window, cfg.rel_extent, **kv_kw)
        return attn

    @contextmanager
    def prefill_storage(self, prompt_tokens: int):
        """Restore decode state and free the shared staging buffers even on failure."""
        offloaded = self.begin_prefill_offload(prompt_tokens)
        try:
            yield
        finally:
            if offloaded:
                self.end_prefill_offload()
            elif self.prefill_slabs is not None:
                self.prefill_slabs.release()

    def begin_prefill_offload(self, prompt_tokens: int) -> bool:
        """Temporarily offload K2V1 + LRU buffers to host RAM during prefill when VRAM headroom is tight."""
        if not self.uses_two_tier_kv or prompt_tokens < 2:
            return False
        mode = self.offload_k2v1_prefill_mode
        if mode in ("0", "false", "no", "off"):
            return False
        should = mode in ("1", "true", "yes", "force")
        if not should and prompt_tokens >= 2048:
            try:
                free_b, _ = torch.cuda.mem_get_info(self.device)
                should = free_b < int(3.5 * (1024 ** 3))
            except Exception:
                should = False
        if not should:
            return False
        seen: set[int] = set()
        for ks in self.k2v1_slots:
            if ks is not None and id(ks) not in seen:
                seen.add(id(ks))
                ks.offload_k2v1_for_prefill()
        torch.cuda.empty_cache()
        return True

    def end_prefill_offload(self) -> None:
        """Restore K2V1 buffers back to VRAM and rebuild the 4,096-slot Q8 LRU cache after prefill."""
        if not self.uses_two_tier_kv:
            return
        if self.prefill_slabs is not None:
            self.prefill_slabs.release()
        seen: set[int] = set()
        for ks in self.k2v1_slots:
            if ks is not None and id(ks) not in seen:
                seen.add(id(ks))
                ks.restore_k2v1_after_prefill()

    def reset(self):
        self.pos.zero_()
        self.seq_len = 0
        for slot in self.conv_state:
            for c in slot:
                c.zero_()
        if self.uses_two_tier_kv:
            seen: set[int] = set()
            for ks in self.k2v1_slots:
                if ks is not None and id(ks) not in seen:
                    seen.add(id(ks))
                    ks.reset()

    def snapshot_cpu(self) -> dict:
        """Copy active KV + conv state to CPU tensors for `CudaPromptCache`."""
        L = int(self.seq_len)
        tensors: dict[str, torch.Tensor] = {}
        slot_lens: list[int] = []
        for s in range(len(self.kv)):
            if self.is_sliding[s]:
                cap_s = self.kv[s].shape[2]
                n_save = min(L, cap_s) if not self.slot_ring[s] else cap_s
            else:
                n_save = L
            slot_lens.append(n_save)
            if self.canonical_slot[s] == s:
                vc = self.vram_cells[s]
                if self.slot_family[s] == "k2v1":
                    assert self.k2v1_slots[s] is not None
                    for tk, tv in self.k2v1_slots[s].snapshot_cpu(n_save).items():
                        tensors[f"k2v1.{s}.{tk}"] = tv
                elif self.slot_family[s] == "lm":
                    tensors[f"k_buf.{s}"] = _snapshot_pair(self.k_buf[s], self.k_host[s], n_save, vc, dim=1)
                    tensors[f"k_sc.{s}"] = _snapshot_pair(self.k_sc[s], self.k_sc_host[s], n_save, vc, dim=1)
                    tensors[f"v_buf.{s}"] = _snapshot_pair(self.v_buf[s], self.v_host[s], n_save, vc, dim=1)
                    tensors[f"v_sc.{s}"] = _snapshot_pair(self.v_sc[s], self.v_sc_host[s], n_save, vc, dim=1)
                else:
                    tensors[f"kv.{s}"] = _snapshot_pair(self.kv[s], self.kv_host[s], n_save, vc, dim=2)
                    if self.scales[s] is not None:
                        tensors[f"sc.{s}"] = _snapshot_pair(self.scales[s], self.scales_host[s], n_save, vc, dim=2)
            for ci, c_arr in enumerate(self.conv_state[s]):
                tensors[f"conv.{s}.{ci}"] = c_arr.detach().cpu().contiguous()
        return {
            "tensors": tensors,
            "meta": {
                "seq_len": L,
                "adapter_id": self.adapter_id,
                "global_kv_mode": self.global_kv_mode,
                "global_kv_plan": self.global_kv_plan_str,
                "shared_loop_kv": self.shared_loop_kv,
                "slot_mode": list(self.slot_mode),
                "canonical_slot": list(self.canonical_slot),
                "slot_lens": slot_lens,
                "slot_ring": list(self.slot_ring),
            },
        }

    def restore_from_snapshot(self, snap: dict) -> None:
        """Restore active KV + conv state from a `snapshot_cpu()` dict."""
        meta = snap["meta"]
        if meta.get("adapter_id") != self.adapter_id:
            raise ValueError("The prompt snapshot belongs to a different adapter. Start with an empty prompt cache.")
        if meta["global_kv_mode"] != self.global_kv_mode:
            raise ValueError(f"snapshot kv mode {meta['global_kv_mode']!r} != cache {self.global_kv_mode!r}")
        if bool(meta.get("shared_loop_kv", False)) != self.shared_loop_kv:
            raise ValueError(
                f"snapshot shared_loop_kv={bool(meta.get('shared_loop_kv', False))} != cache {self.shared_loop_kv}"
            )
        if meta.get("slot_mode") is not None and list(meta["slot_mode"]) != self.slot_mode:
            raise ValueError("snapshot slot_mode does not match cache slot_mode")
        L = int(meta["seq_len"])
        if L > self.capacity:
            raise ValueError(f"snapshot length {L} exceeds cache capacity {self.capacity}")
        tensors = snap["tensors"]
        for s in range(len(self.kv)):
            if self.canonical_slot[s] == s:
                vc = self.vram_cells[s]
                if self.slot_family[s] == "k2v1":
                    assert self.k2v1_slots[s] is not None
                    self.k2v1_slots[s].restore_from_snapshot(
                        {tk: tensors[f"k2v1.{s}.{tk}"] for tk in ("q8_kv", "q8_sc", "k2_buf", "k2_sc", "v1_buf", "v1_sc")}
                    )
                elif self.slot_family[s] == "lm":
                    _restore_pair(self.k_buf[s], self.k_host[s], tensors[f"k_buf.{s}"], vc, dim=1)
                    _restore_pair(self.k_sc[s], self.k_sc_host[s], tensors[f"k_sc.{s}"], vc, dim=1)
                    _restore_pair(self.v_buf[s], self.v_host[s], tensors[f"v_buf.{s}"], vc, dim=1)
                    _restore_pair(self.v_sc[s], self.v_sc_host[s], tensors[f"v_sc.{s}"], vc, dim=1)
                else:
                    _restore_pair(self.kv[s], self.kv_host[s], tensors[f"kv.{s}"], vc, dim=2)
                    if self.scales[s] is not None:
                        _restore_pair(self.scales[s], self.scales_host[s], tensors[f"sc.{s}"], vc, dim=2)
            for ci in range(4):
                self.conv_state[s][ci].copy_(tensors[f"conv.{s}.{ci}"], non_blocking=True)
        self.seq_len = L
        self.pos.fill_(L)

    def conv(self, slot: int, idx: int, x: torch.Tensor, w_kc: torch.Tensor) -> torch.Tensor:
        from .conv import conv4_

        return conv4_(self.conv_state[slot][idx], x, w_kc)

    def dyn_conv(self, slot: int, idx: int, x, dyn_in, st_hdk, proj_w) -> torch.Tensor:
        from .conv import dyn_conv4_

        return dyn_conv4_(self.conv_state[slot][idx], x, dyn_in, st_hdk, proj_w)


# ----------------------------------------------------------------------------- MoE

def _mat_spec(mat):
    """(fmt, m, codes, scales, table) of a packed_modules._Mat, for DenseStageGEMV."""
    return (mat.fmt, mat.m, mat.codes, mat.scales, mat.levels if mat.fmt.startswith("lm") else mat.lut)


class PackedMoE:
    """Sigmoid top-8 router + packed experts. Small batches use one block per (token, expert) pair, built on the
    device without a host sync (capturable); large batches group pairs by expert first."""

    def __init__(self, arrays, luts, router_w, router_bias, cfg: Inkling2Config, device):
        from .gemv import MoESideGEMV
        from .triton_kernels import SMALL_BLOCK_T

        self.BLOCK_T = SMALL_BLOCK_T
        self.cfg = cfg
        self.router_w = router_w.float()
        self.router_bias = router_bias.float()
        self.gu_signs = _signs(arrays["gu_signs_in"], device)
        self.dn_signs = _signs(arrays["dn_signs_in"], device)
        self.gu_signs_out = _signs(arrays["gu_signs_out"], device) if "gu_signs_out" in arrays else None
        self.dn_signs_out = _signs(arrays["dn_signs_out"], device) if "dn_signs_out" in arrays else None
        E = cfg.n_routed_experts
        self.sides = {}
        self.row_groups = {}
        self.nvfp4 = {}  # side -> (codes [E_nv, m, n/2] u8, block scales [E_nv, m, n/16] u8, outer [E_nv] f32, local [E] i32)
        for side, (m, n) in (("gu", (2 * cfg.intermediate_size, cfg.hidden_size)), ("dn", (cfg.hidden_size, cfg.intermediate_size))):
            grouped_key = f"{side}_rg_map"
            emap = np.asarray(arrays[grouped_key if grouped_key in arrays else f"{side}_map"], dtype=np.int64)
            groups = emap.shape[1] if emap.ndim == 3 else 1
            if emap.shape[0] != E or not groups or m % groups:
                raise ValueError(f"Invalid {side} expert row-group layout")
            self.row_groups[side] = groups
            rows = m // groups
            emap = emap.reshape(-1, 2)
            mats = []
            for fmt in FMT_PARAMS:
                if f"{side}_{fmt}_codes" not in arrays:
                    continue
                local = np.full(E * groups, -1, dtype=np.int64)
                sel = emap[:, 0] == FMT_ID[fmt]
                local[sel] = emap[sel, 1]
                codes = _t(arrays[f"{side}_{fmt}_codes"], device)
                mats.append((_Mat(fmt, rows, n, codes, _t(arrays[f"{side}_{fmt}_scales"], device), lut=luts[fmt]),
                             torch.from_numpy(local).to(device=device, dtype=torch.int32), codes.shape[0]))
            if f"{side}_nvfp4_codes" in arrays:
                local = np.full(E * groups, -1, dtype=np.int64)
                sel = emap[:, 0] == NVFP4_FID
                local[sel] = emap[sel, 1]
                self.nvfp4[side] = (_t(arrays[f"{side}_nvfp4_codes"], device), _t(arrays[f"{side}_nvfp4_scales"], device),
                                    _t(arrays[f"{side}_nvfp4_outer"], device).float(),
                                    torch.from_numpy(local).to(device=device, dtype=torch.int32))
            self.sides[side] = (m, n, mats)
        # Disk format IDs are independent of the kernel's eight trellis slots and native NVFP4 slot.
        self.unified = {}
        for side, (m, n, mats) in self.sides.items():
            groups = self.row_groups[side]
            if len(mats) > MoESideGEMV.MAX_SLABS:
                raise ValueError(f"Triton supports up to {MoESideGEMV.MAX_SLABS} trellis formats per {side} projection")
            slab_of = torch.zeros(E * groups, dtype=torch.int32, device=device)
            loc_of = torch.zeros_like(slab_of)
            for j, (mat, local, _) in enumerate(mats):
                sel = local >= 0
                slab_of[sel] = j
                loc_of[sel] = local[sel]
            nv = self.nvfp4.get(side)
            if nv is not None:
                sel = nv[3] >= 0
                slab_of[sel] = MoESideGEMV.NV_SLAB
                loc_of[sel] = nv[3][sel]
            self.unified[side] = MoESideGEMV([(mat.fmt, mat.codes, mat.scales, mat.lut) for mat, _, _ in mats], slab_of, loc_of, m, n,
                                             nvfp4=nv[:3] if nv is not None else None, groups=groups)
        self._pair_blocks: dict[int, torch.Tensor] = {}

    def route(self, h: torch.Tensor):
        return route_top8(h, self.router_w, self.router_bias, self.cfg.num_experts_per_tok, self.cfg.route_scale)

    def _blocks_per_pair(self, P: int, device) -> torch.Tensor:
        if P not in self._pair_blocks:
            bp = torch.full((P, self.BLOCK_T), -1, dtype=torch.int32, device=device)
            bp[:, 0] = torch.arange(P, dtype=torch.int32, device=device)
            self._pair_blocks[P] = bp.reshape(-1)
        return self._pair_blocks[P]

    def _side(self, side: str, x: torch.Tensor | None, x_raw: torch.Tensor, eids: torch.Tensor, x_div: int, grouped: bool) -> torch.Tensor:
        """`x` the rotated input (trellis experts; None if the side has none), `x_raw` the unrotated one (NVFP4)."""
        from .triton_kernels import group_by_expert, packed_matmul, prefill_block_t

        m, n, mats = self.sides[side]
        nv = self.nvfp4.get(side)
        P = eids.numel()
        if not grouped or self.row_groups[side] > 1:
            return self.unified[side](x if x is not None else x_raw, eids, x_div, x_raw=x_raw if nv is not None else None)
        y = torch.zeros(P, m, dtype=torch.float32, device=x_raw.device)
        groups = [(mat, local, n_local, x) for mat, local, n_local in mats]
        if nv is not None:
            groups.append((None, nv[3], nv[0].shape[0], x_raw))
        for mat, local, n_local, xin in groups:
            loc = local[eids]  # [P], -1 where the expert uses another format
            pairs = torch.nonzero(loc >= 0).squeeze(1)
            if pairs.numel() == 0:
                continue
            fmt = "nvfp4" if mat is None else mat.fmt
            # Only step up to 64-token blocks once experts average >32 pairs; sparse short prompts are 2.5x slower at 64.
            bt = prefill_block_t(fmt, x_raw.device) if pairs.numel() > n_local * 32 else self.BLOCK_T
            be, bp = group_by_expert(loc[pairs].long(), n_local, bt)
            bp = torch.where(bp >= 0, pairs.to(torch.int32)[bp.clamp(min=0).long()], bp)
            if mat is None:
                packed_matmul(xin, nv[0], nv[1], fmt, m, n, levels=nv[2], block_expert=be, block_pairs=bp,
                              n_pairs=P, x_div=x_div, BLOCK_T=bt, out=y)
            else:
                mat(xin, block_expert=be, block_pairs=bp, n_pairs=P, x_div=x_div, BLOCK_T=bt, out=y)
        return y

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        from .rht import rht

        T = h.shape[0]
        K = self.cfg.num_experts_per_tok
        idx, w = self.route(h)
        eids = idx.reshape(-1)
        grouped = T * K > 64
        rot = lambda side, a, s: rht_in(a, s) if self.sides[side][2] else None  # noqa: E731  trellis experts only
        gu = self._side("gu", rot("gu", h, self.gu_signs), h, eids, K, grouped)
        if self.gu_signs_out is not None and self.sides["gu"][2]:
            if "gu" in self.nvfp4:
                # Keep the fixed pair shape so greedy decode can replay this in a CUDA graph.
                trellis = self.nvfp4["gu"][3][eids] < 0
                signs = self.gu_signs_out.expand(gu.shape[0], -1)
                gu = rht(gu[:, None], signs, out=True, mask=trellis)[:, 0]
            else:
                gu = rht_out(gu, self.gu_signs_out)
        act = swiglu_f(gu, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
        dn = self._side("dn", rot("dn", act, self.dn_signs), act, eids, 1, grouped)
        if self.dn_signs_out is not None and self.sides["dn"][2]:
            if "dn" in self.nvfp4:
                is_nv = (self.nvfp4["dn"][3][eids] >= 0).reshape_as(w)
                trellis = moe_combine(dn, w.masked_fill(is_nv, 0))
                native = moe_combine(dn, w.masked_fill(~is_nv, 0))
                return rht_out(trellis, self.dn_signs_out) + native
            return rht_out(moe_combine(dn, w), self.dn_signs_out)
        return moe_combine(dn, w)


# ----------------------------------------------------------------------------- Decoder layer

_ATTENTION_PROJECTIONS = {
    "q_lin": "self_attn.q_proj.linear",
    "k_lin": "self_attn.k_proj.linear",
    "v_lin": "self_attn.v_proj.linear",
    "o_lin": "self_attn.o_proj.linear",
    "o_gate": "self_attn.o_proj.gate_proj",
    "rel_lin": "self_attn.relative_position_bias.linear",
}


class PackedDecoderLayer:
    def __init__(self, i: int, cfg: Inkling2Config, packed_dir: Path, luts, st: dict[str, torch.Tensor], device):
        from .gemv import DenseStageGEMV

        self.i, self.cfg = i, cfg
        self.is_sliding = i in cfg.local_layer_ids
        self.is_loop = cfg.loop_start <= i < cfg.loop_end
        self.is_block_boundary = i % cfg.n_layers_per_attn_res_block == 0
        p = f"model.layers.{i}."
        meta = json.loads((packed_dir / f"layer_{i:02d}_meta.json").read_text())
        stem = f"layer_{i:02d}"
        arrays = load_arrays(packed_dir, f"{stem}_packed")
        overrides = layer_lut_overrides(packed_dir, stem, arrays)
        if overrides:
            luts = luts | {fmt: _t(table, device) for fmt, table in overrides.items()}
        for attr, name in _ATTENTION_PROJECTIONS.items():
            setattr(self, attr, FastPackedLinear(meta["linears"][name], arrays, luts, device))
        # the five matrices reading the attention input share one rotation launch (one sign vector each)
        self.in_stage = [self.q_lin, self.k_lin, self.v_lin, self.rel_lin, self.o_gate]
        self.in_signs = torch.stack([l.signs_in for l in self.in_stage])
        # their output rotations, batched by output size
        self.out_groups: dict[int, list[int]] = {}
        for j, l in enumerate(self.in_stage):
            if l.signs_out is not None:
                self.out_groups.setdefault(l.out_features, []).append(j)
        self.out_signs = {m: torch.stack([self.in_stage[j].signs_out for j in js]) for m, js in self.out_groups.items()}
        self.in_dense = DenseStageGEMV([_mat_spec(l.mat) for l in self.in_stage], cfg.hidden_size, x_rows=list(range(5)))

        f32 = lambda k: st[p + k].float()  # noqa: E731
        self.attn_in_q = f32("attention_input.query").reshape(-1, cfg.hidden_size) if p + "attention_input.query" in st else None
        self.mlp_in_q = f32("mlp_input.query").reshape(1, cfg.hidden_size)
        if self.is_sliding:
            self.in_ln = f32("input_layernorm.weight")
            self.k_conv = f32("self_attn.k_proj.sconv.conv1d.weight")[:, 0, :].T.contiguous()  # [4, C]
            self.v_conv = f32("self_attn.v_proj.sconv.conv1d.weight")[:, 0, :].T.contiguous()
        else:
            self.q_in_ln, self.k_in_ln, self.v_in_ln = (f32(f"{x}_input_layernorm.weight") for x in "qkv")
            self.qkv_ln = torch.stack([self.q_in_ln, self.k_in_ln, self.v_in_ln])
            nkv, hd = cfg.num_key_value_heads, cfg.head_dim
            self.k_dyn = (f32("self_attn.k_proj.sconv.static_weight").T.reshape(nkv, hd, 4).contiguous(), f32("self_attn.k_proj.sconv.weight_proj.weight"))
            self.v_dyn = (f32("self_attn.v_proj.sconv.static_weight").T.reshape(nkv, hd, 4).contiguous(), f32("self_attn.v_proj.sconv.weight_proj.weight"))
        self.post_attn_ln = f32("post_attention_layernorm.weight")
        self.q_scale = f32("self_attn.q_proj.norm.scale")
        self.rel_scale = f32("self_attn.relative_position_bias.norm.scale")
        self.rel_proj = f32("self_attn.relative_position_bias.proj").contiguous()
        self.sink_w = f32("self_attn.sink_proj.weight")
        self.post_attn_conv = f32("post_attention_convolution.conv1d.weight")[:, 0, :].T.contiguous()
        self.post_mlp_conv = f32("post_mlp_convolution.conv1d.weight")[:, 0, :].T.contiguous()
        if self.is_loop:  # transformers' dtypes: down_proj in the model dtype (bf16), the two gate projections in f32
            self.msg_gates = {
                g: (st[p + f"{g}.down_proj.weight"].to(torch.bfloat16), f32(f"{g}.forget_gate_proj.weight"), f32(f"{g}.message_gate_proj.weight"))
                for g in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
            }
            self.qkv_gate = tuple(torch.stack([self.msg_gates[f"{x}_message_gate"][i] for x in "qkv"]).contiguous() for i in range(3))
            self.mlp_gate = tuple(w[None].contiguous() for w in self.msg_gates["mlp_message_gate"])
        self.moe = PackedMoE(arrays, luts, st[p + "mlp.gate.weight"], st[p + "mlp.gate.e_score_correction_bias"], cfg, device)

    def _in_stage(self, q_in, k_in, v_in):
        """q, k, v, relative-bias and gate projections: one stacked input rotation, five packed matmuls, the output
        rotations batched by size."""
        inputs = (q_in, k_in, v_in, q_in, q_in)
        if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
            # Fused inference kernels have no backward. Each projection recomputes its own base.
            return [linear(x) for linear, x in zip(self.in_stage, inputs)]
        xs = q_in[None].expand(5, -1, -1) if q_in is k_in is v_in else torch.stack(inputs)
        x_rot = rht_in_stack(xs, self.in_signs)
        if xs.shape[1] == 1 and self.in_dense is not None:  # decode: the five matrices in one launch
            ys = [y[None] for y in self.in_dense.split(self.in_dense(x_rot[:, 0]))]
        else:
            ys = [l.mat(x_rot[j]) for j, l in enumerate(self.in_stage)]
        for m, js in self.out_groups.items():
            if len(js) == 1:
                ys[js[0]] = rht_out(ys[js[0]], self.out_signs[m][0])
            else:
                rot = rht_out_stack(torch.stack([ys[j] for j in js]), self.out_signs[m])
                for i, j in enumerate(js):
                    ys[j] = rot[i]
        for j, linear in enumerate(self.in_stage):
            if linear.user_loras:
                ys[j] = linear.apply_user_loras(inputs[j], ys[j])
        return ys

    def _msg_gate(self, name, h, msg):
        return message_gate(h, msg, *self.msg_gates[name])

    def approx_q(self, h: torch.Tensor, block_states: list[torch.Tensor], pos: torch.Tensor, messages=None) -> torch.Tensor:
        """Compute approximate global query `[H, D]` from residual state `h` two layers ahead (only Q projection)."""
        from .fused import block_attn_res_fused, message_gates_fused

        cfg, eps = self.cfg, self.cfg.rms_norm_eps
        h0 = h[:1]
        bs0 = [b[:1] for b in block_states]
        if messages is None:
            q_in = block_attn_res_fused(self.attn_in_q[0:1], bs0 + [h0], self.q_in_ln[None], eps)[0]
        else:
            q_h = block_attn_res_fused(self.attn_in_q[0:1], bs0 + [h0])[0]
            m0 = messages[0][:1]
            gated = message_gates_fused(q_h[None], m0[None], *(w[0:1] for w in self.qkv_gate))[0]
            q_in = norm_f(gated, self.q_in_ln, eps)
        if getattr(self, "_dense_in_w", None) is not None:
            q_raw = F.linear(q_in.to(self._dense_in_w.dtype), self._dense_in_w[: self._q_m]).float()
            q_raw = self.q_lin.apply_user_loras(q_in, q_raw)
        else:
            q_raw = self.q_lin(q_in)
        pos0 = pos[:1]
        q = q_post(q_raw, self.q_scale, pos0, cfg.qk_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, True)
        return q[0]

    def __call__(self, h, block_states, pos, cache: Inkling2Cache, slot: int, messages=None, decode: bool = False):
        from .fused import block_attn_res_fused, message_gates_fused

        cfg, eps = self.cfg, self.cfg.rms_norm_eps
        full = not self.is_sliding
        block_residual = h

        if self.is_sliding:
            if self.attn_in_q is None:  # layer 0
                q_in = k_in = v_in = norm_f(h, self.in_ln, eps)
            elif messages is None:
                q_in = k_in = v_in = block_attn_res_fused(self.attn_in_q, block_states + [h], self.in_ln[None], eps)[0]
            else:
                ha = block_attn_res_fused(self.attn_in_q, block_states + [h])[0]
                gated = message_gates_fused(ha[None].expand(3, -1, -1), messages[:3], *self.qkv_gate)
                q_in, k_in, v_in = norm_f(gated, self.in_ln, eps).unbind(0)
        else:
            if messages is None:
                q_in, k_in, v_in = block_attn_res_fused(self.attn_in_q, block_states + [h], self.qkv_ln, eps).unbind(0)
            else:
                qkv_h = block_attn_res_fused(self.attn_in_q, block_states + [h])
                gated = message_gates_fused(qkv_h, messages[:3], *self.qkv_gate)
                q_in, k_in, v_in = norm_f(gated, self.qkv_ln[:, None, :], eps).unbind(0)

        q_raw, k_raw, v_raw, rel_raw, gate_raw = self._in_stage(q_in, k_in, v_in)
        q = q_post(q_raw, self.q_scale, pos, cfg.qk_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, full)
        conv = (dict(w_k=self.k_conv, w_v=self.v_conv) if self.is_sliding
                else dict(dyn=(k_in, v_in, self.k_dyn, self.v_dyn)))
        attn = cache.attend(slot, pos, decode, q, k_raw, v_raw, rel_raw, q_in,
                            self.rel_scale, self.rel_proj, self.sink_w, **conv)
        attn = gate_mul(attn, gate_raw)
        attn_out = cache.conv(slot, 2, self.o_lin(attn), self.post_attn_conv)

        if self.is_block_boundary:
            local_blocks, residual, h_post = block_states + [block_residual.float()], attn_out, attn_out
        else:
            local_blocks = block_states
            residual = h_post = block_residual.float() + attn_out
        if messages is None:
            h_mlp = block_attn_res_fused(self.mlp_in_q, local_blocks + [h_post], self.post_attn_ln[None], eps)[0]
        else:
            h_mlp = block_attn_res_fused(self.mlp_in_q, local_blocks + [h_post])
            h_mlp = norm_f(message_gates_fused(h_mlp, messages[3][None], *self.mlp_gate)[0], self.post_attn_ln, eps)
        mlp_out = cache.conv(slot, 3, self.moe(h_mlp), self.post_mlp_conv)
        return residual + mlp_out


# ----------------------------------------------------------------------------- Model

class Inkling2LoopPacked:
    """Packed CUDA inference. Projections and the head support gradients independently.

    The cached decoder, convolutions and routed expert kernels are inference-only.
    Switch adapters between requests and discard caller-owned decode graphs, KV caches
    and prompt snapshots before reuse. Direct graph replay bypasses Python checks.
    """

    _adapter_id: str | None = None

    def __init__(
        self,
        packed_dir: str | Path,
        device: str | torch.device = "cuda",
        *,
        codec: str = "full",
        tokenizer: Any | None = None,
        global_kv_mode: str | None = None,
    ):
        from runtime_mlx.inkling_codec import build_latin_codec_mask, resolve_codec

        from .gemv import DenseStageGEMV

        self.packed_dir = Path(packed_dir)
        self.device = torch.device(device)
        self.global_kv_mode = global_kv_mode
        self.codec = resolve_codec(codec)
        validate_packed_dir(self.packed_dir)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        dev = self.device
        self.cfg = cfg = Inkling2Config.from_json(self.packed_dir / "config.json")
        luts = {k: _t(v, dev) for k, v in load_arrays(self.packed_dir, "luts").items()}
        st = load_file(str(self.packed_dir / "steering.safetensors"), device=str(dev))

        keep_mask: np.ndarray | None = None
        if self.codec == "latin":
            tok = tokenizer
            if tok is None:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(str(self.packed_dir), local_files_only=True)
            with open_packed(packed_path(self.packed_dir, "head_packed")) as arrays:
                order_full = np.asarray(arrays["order"], dtype=np.int64)
            keep_mask = np.asarray(build_latin_codec_mask(tok, order_full.tolist()), dtype=np.bool_)

        self.embed_norm_w = st["model.embed_tokens.embed_norm.weight"].float()
        self.embed = self._build_embedding(luts)
        self.final_in_q = st["model.final_input.query"].float().reshape(1, -1)
        self.final_norm_w = st["model.norm.weight"].float()
        self.message_in_q = st["model.message_input.query"].float()  # [loop layers, 4, H]
        with torch.cuda.device(dev):
            self.layers = [PackedDecoderLayer(i, cfg, self.packed_dir, luts, st, dev) for i in range(cfg.num_hidden_layers)]
            self.lm_head = FastPackedLMHead(self.packed_dir, luts, dev, cfg.hidden_size, keep_mask=keep_mask)
        self.order = self.lm_head.order
        self._head_keep_mask_np = keep_mask
        self.head_signs = torch.stack(self.lm_head.signs)
        self.head_dense = None
        if len(self.lm_head.mats) <= 8:
            self.head_dense = DenseStageGEMV([_mat_spec(mat) for mat in self.lm_head.mats], cfg.hidden_size,
                                             x_rows=list(range(len(self.lm_head.mats))))

    def named_lora_targets(self):
        """Each physical attention projection is shared by all its loop visits."""
        for i, layer in enumerate(self.layers):
            for attr, name in _ATTENTION_PROJECTIONS.items():
                yield f"layers.{i}.{name}", getattr(layer, attr)

    def attach_adapter(self, loaded_adapters) -> int:
        """Validate all adapter pairs before replacing the active set."""
        from ..lora import _adapter_pairs

        linears = dict(self.named_lora_targets())
        targets = {
            name: (linear.in_features, linear.out_features, linear.signs_in.device)
            for name, linear in linears.items()
        }
        pairs = list(_adapter_pairs(loaded_adapters, targets))
        self.clear_adapters()
        for name, _, a, b in pairs:
            linears[name].user_loras.append((a, b))
        if pairs:
            self._adapter_id = uuid.uuid4().hex
        return len(pairs)

    def clear_adapters(self) -> None:
        if self._adapter_id is not None and self.device.type == "cuda":
            # A caller-owned graph may still have kernels reading the old factors.
            torch.cuda.synchronize(self.device)
        for _, linear in self.named_lora_targets():
            linear.user_loras.clear()
        self._adapter_id = None

    def _build_embedding(self, luts) -> torch.Tensor:
        """Dense bf16 `[V, H]` table in the original basis, decoded once (0.9 GB)."""
        meta = json.loads((self.packed_dir / "embed_meta.json").read_text())
        hidden = self.cfg.hidden_size
        with open_packed(packed_path(self.packed_dir, "embed_packed")) as arrays:
            order = _t(arrays["order"].astype(np.int64), self.device)
            out = torch.empty((len(order), hidden), dtype=torch.bfloat16, device=self.device)
            offset = 0
            for bm in meta:
                kb, n_rows, fmt = bm["kb"], int(bm["rows"]), bm["opt"]
                raw_codes = arrays[f"b{kb}_codes"].reshape(n_rows, -1)
                scales = _t(arrays[f"b{kb}_scales"], self.device)
                signs = _signs(arrays[f"b{kb}_signs_in"], self.device)
                levels = _t(arrays[f"b{kb}_levels"], self.device) if fmt.startswith("lm") else None
                for s in range(0, n_rows, 16384):
                    e = min(n_rows, s + 16384)
                    codes = _t(raw_codes[s:e], self.device)
                    if levels is not None:
                        Q = decode_lm(codes, scales[s:e], levels, e - s, hidden, int(fmt[2:]))
                    else:
                        Q = decode_trellis(codes, scales[s:e], luts[fmt], hidden, fmt)
                    out[order[offset + s : offset + e]] = rht_out(Q, signs).to(torch.bfloat16)
                offset += n_rows
        return out

    def make_cache(
        self,
        capacity: int = 4096,
        *,
        global_kv_mode: str | None = None,
        kv_vram_cells: int | None = None,
        prefill_chunk: int = 1024,
        shared_loop_kv: bool | None = None,
        global_kv_plan: str | dict | None = None,
    ) -> Inkling2Cache:
        cache = Inkling2Cache(
            self.cfg, capacity, self.device,
            global_kv_mode=self.global_kv_mode if global_kv_mode is None else global_kv_mode,
            kv_vram_cells=kv_vram_cells, prefill_chunk=prefill_chunk,
            shared_loop_kv=shared_loop_kv, global_kv_plan=global_kv_plan,
        )
        cache.adapter_id = self._adapter_id
        return cache

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor, cache: Inkling2Cache, pos: torch.Tensor, decode: bool = False, tap_visits=()):
        """Final hidden states `[T, H]` for token ids `[T]` at positions `pos` `[T]` (int32, on device)."""
        if cache.adapter_id != self._adapter_id:
            raise ValueError("Adapters changed. Create a new Inkling cache and decode graph.")
        from .fused import block_attn_res_fused

        cfg = self.cfg
        h = norm_f(self.embed[ids.long()], self.embed_norm_w, cfg.rms_norm_eps)
        blocks: list[torch.Tensor] = []
        taps = {}
        visit = 0
        k2v1_lookahead = cache.uses_two_tier_kv and decode

        def _maybe_k2v1_prefetch(target_phys, target_slot, h_in, b_list, target_msgs=None):
            cache.maybe_k2v1_prefetch(self.layers[target_phys], target_slot, h_in, b_list, pos, target_msgs)

        def run(L, h, blocks, slot, messages=None):
            nonlocal visit
            if visit in tap_visits:
                taps[visit] = h.clone()
            new_h = L(h, blocks, pos, cache, slot, messages, decode)
            if L.is_block_boundary:
                blocks = blocks + [h.float()]
            visit += 1
            return new_h, blocks

        for i in range(cfg.loop_start):
            if k2v1_lookahead and i + 2 < cfg.loop_start and not self.layers[i + 2].is_sliding:
                _maybe_k2v1_prefetch(i + 2, i + 2, h, blocks)
            h, blocks = run(self.layers[i], h, blocks, i)
        pre_h, pre_blocks = h, list(blocks)
        n_pre = len(pre_blocks)
        for i in range(cfg.loop_start, cfg.loop_end):
            if k2v1_lookahead and i + 2 < cfg.loop_end and not self.layers[i + 2].is_sliding:
                _maybe_k2v1_prefetch(i + 2, i + 2, h, blocks)
            h, blocks = run(self.layers[i], h, blocks, i)
        n_loop = cfg.loop_end - cfg.loop_start
        for p in range(1, cfg.loop_passes):
            prev_blocks, prev_h = blocks[n_pre + 1 :], h
            h, blocks = pre_h, list(pre_blocks)
            offset = cfg.num_hidden_layers + (p - 1) * n_loop - cfg.loop_start
            for j, i in enumerate(range(cfg.loop_start, cfg.loop_end)):
                if k2v1_lookahead and i + 2 < cfg.loop_end and not self.layers[i + 2].is_sliding:
                    t_msgs = block_attn_res_fused(self.message_in_q[j + 2], prev_blocks + [prev_h])
                    _maybe_k2v1_prefetch(i + 2, i + 2 + offset, h, blocks, target_msgs=t_msgs)
                msgs = block_attn_res_fused(self.message_in_q[j], prev_blocks + [prev_h])
                h, blocks = run(self.layers[i], h, blocks, i + offset, msgs)
        for i in range(cfg.loop_end, cfg.num_hidden_layers):
            if k2v1_lookahead and i + 2 < cfg.num_hidden_layers and not self.layers[i + 2].is_sliding:
                _maybe_k2v1_prefetch(i + 2, i + 2, h, blocks)
            h, blocks = run(self.layers[i], h, blocks, i)
        h = block_attn_res_fused(self.final_in_q, blocks + [h], self.final_norm_w[None], cfg.rms_norm_eps)[0]
        if visit in tap_visits:
            taps[visit] = h.clone()
        return (h, taps) if tap_visits else h

    def ordered_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Pre-softcap logits in bucket order (column o is token `order[o]`)."""
        x = h.reshape(-1, h.shape[-1])
        if x.shape[0] == 1 and self.head_dense is not None and not (torch.is_grad_enabled() and x.requires_grad):
            x_rot = rht_in_stack(x[None].expand(len(self.lm_head.mats), -1, -1), self.head_signs)[:, 0]
            return self.head_dense(x_rot)[None]
        return torch.cat([mat.project(x, s) for mat, s in zip(self.lm_head.mats, self.lm_head.signs)], dim=-1)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head.token_order(softcap(self.ordered_logits(h), self.cfg.final_logit_softcapping))

    def blocked_columns(self, token_ids) -> torch.Tensor | None:
        """Bucket-order columns of tokens `argmax` must never pick (None if there are none)."""
        ids = sorted({int(t) for t in token_ids or ()})
        if not ids:
            return None
        cols = self.lm_head.inv_order[torch.tensor(ids, device=self.device)]
        if self.lm_head.active_vocab_size < self.lm_head.vocab_size:
            cols = cols[cols < self.lm_head.active_vocab_size]
        return cols

    def argmax(self, h: torch.Tensor, blocked: torch.Tensor | None = None) -> torch.Tensor:
        """Greedy next tokens without the 200K gather (softcap is monotonic). `blocked` comes from `blocked_columns`."""
        lg = self.ordered_logits(h)
        if blocked is not None:
            lg = lg.index_fill(-1, blocked, float("-inf"))
        return self.order[lg.argmax(-1)]

    @torch.no_grad()
    def prefill(self, ids: list[int] | torch.Tensor, cache: Inkling2Cache, all_logits: bool = False, chunk: int = 1024):
        """Runs the prompt through the model and the cache. Returns logits of the last token (or all tokens)."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(-1)
        outs = []
        with cache.prefill_storage(int(ids.numel())):
            for s in range(0, ids.numel(), chunk):
                part = ids[s : s + chunk]
                start = cache.seq_len
                pos = torch.arange(start, start + part.numel(), device=self.device, dtype=torch.int32)
                h = self.hidden(part, cache, pos)
                cache.seq_len += part.numel()
                cache.pos.fill_(cache.seq_len)
                outs.append(self.logits(h) if all_logits else (self.logits(h[-1:]) if s + chunk >= ids.numel() else None))
        return torch.cat([o for o in outs if o is not None], 0)

    @torch.no_grad()
    def decode_step(self, token: torch.Tensor, cache: Inkling2Cache) -> torch.Tensor:
        """One token (`[1]` int on device) at position `cache.pos`; advances `cache.pos` on the device. Returns the final
        hidden state `[1, H]`. Touches only fixed buffers, so it can be captured in a CUDA graph."""
        h = self.hidden(token, cache, cache.pos, decode=True)
        cache.pos.add_(1)
        if cache.uses_two_tier_kv:
            cache.seq_len += 1
        return h


# ----------------------------------------------------------------------------- Cache-free LoRA training


def _eager(fn, *args):
    """Reuse the torch primitives without compiling a second set of kernels for training."""
    return getattr(fn, "__wrapped__", fn)(*args)


class _ExpertProduct(torch.autograd.Function):
    """An active expert's frozen linear map. Neither direction saves a decoded matrix."""

    @staticmethod
    def forward(ctx, x, experts, side, eid):
        ctx.experts, ctx.side, ctx.eid = experts, side, eid
        w, rotated = experts.decode(side, eid)
        ctx.signs_in = getattr(experts, side + "_signs") if rotated else None
        ctx.signs_out = getattr(experts, side + "_signs_out") if rotated else None
        y = F.linear(rht_in(x, ctx.signs_in) if rotated else x.float(), w)
        return rht_out(y, ctx.signs_out) if ctx.signs_out is not None else y

    @staticmethod
    def backward(ctx, grad):
        w, rotated = ctx.experts.decode(ctx.side, ctx.eid)
        if ctx.signs_out is not None:
            grad = rht_in(grad, ctx.signs_out)
        dx = grad.float() @ w
        return (rht_out(dx, ctx.signs_in) if rotated else dx), None, None, None


class _TrainExperts(PackedExperts):
    def __init__(self, arrays, luts, cfg, device, directory, split_layer):
        self.cold = None
        if split_layer is not None:
            # The split index replaces the two expert maps. Only kept entries index resident slabs.
            self.entries = split_layer["experts"]
            for side in ("gu", "dn"):
                arrays[side + "_map"] = np.array([(e[side]["fid"], e[side].get("loc", -1)) for e in self.entries])
            if any(not e["kept"] for e in self.entries):
                self.cold = np.memmap(directory / split_layer["cold_file"], mode="c", dtype=np.uint8)
        # Some resident NVFP4 slabs are stored as uint32 words, unlike the byte-addressed cold file.
        for side in ("gu", "dn"):
            codes = side + "_nvfp4_codes"
            if codes in arrays:
                arrays[codes] = arrays[codes].view(np.uint8)
        super().__init__(arrays, luts, None, cfg.hidden_size, cfg.intermediate_size, device)
        self.cfg = cfg

    def decode(self, side, e):
        if self.cold is None or self.entries[e]["kept"]:
            return super().decode(side, e)
        from .formats import ID_TO_FMT, decode_nvfp4

        entry = self.entries[e]
        spec, offset = entry[side], entry["off"]
        if side == "dn":
            offset += entry["gu"]["codes"] + entry["gu"]["scales"]
        rows, width = (2 * self.inter, self.hidden) if side == "gu" else (self.hidden, self.inter)
        mid = offset + spec["codes"]
        codes = self.cold[offset:mid]
        scales = self.cold[mid:mid + spec["scales"]]
        device = self.gu_signs.device
        if spec["fid"] == NVFP4_FID:
            return decode_nvfp4(_t(codes.reshape(rows, -1), device), _t(scales.reshape(rows, -1), device),
                                self.gu_signs.new_tensor(spec["outer"])), False
        fmt = ID_TO_FMT[spec["fid"]]
        return decode_trellis(_t(codes.view("<u4").reshape(rows, -1), device), _t(scales.view("<f2"), device),
                              self.luts[fmt], width, fmt), True

    def forward(self, h, indices, weights):
        # Group the token/expert pairs once. The routing weights stay on the tape.
        ids, order = indices.flatten().sort()
        active, counts = torch.unique_consecutive(ids, return_counts=True)
        out = torch.zeros_like(h)
        for e, pairs in zip(active.tolist(), order.split(counts.tolist())):
            tokens = pairs // indices.shape[1]
            gu = _ExpertProduct.apply(h[tokens], self, "gu", e)
            act = softcapped_swiglu(gu, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
            y = _ExpertProduct.apply(act, self, "dn", e)
            out.index_add_(0, tokens, (y * weights.flatten()[pairs, None]).to(h.dtype))
        return out


class _TrainEmbedding(FastPackedLMHead):
    """The input uses the same bucket layout as the head. Decode only the requested rows."""

    def __init__(self, directory, luts, device, cfg, norm, split):
        nn.Module.__init__(self)
        self.norm, self.eps = norm.float(), cfg.rms_norm_eps
        self.input_grads = False
        self.split = split is not None
        if self.split:
            info = split["embed"]
            path = directory / info["file"]
            self.codes = np.memmap(path, mode="r", dtype=np.int8, shape=(info["rows"], info["dim"]))
            self.scales = np.memmap(path, mode="r", dtype="<f2", offset=info["scales_offset"], shape=info["rows"])
        else:
            meta = json.loads((directory / "embed_meta.json").read_text())
            with open_packed(packed_path(directory, "embed_packed")) as arrays:
                self._load_buckets(meta, arrays, luts, device, cfg.hidden_size, None)

    def forward(self, input_ids):
        if self.split:
            ids = input_ids.cpu().numpy()
            x = _t(self.codes[ids], self.norm.device).float() * _t(self.scales[ids], self.norm.device)[..., None]
        else:
            indices = self.inv_order[input_ids.flatten()]
            x = self.norm.new_empty(indices.numel(), self.norm.numel())
            offset = 0
            for mat, signs in zip(self.mats, self.signs):
                pos, = torch.where((indices >= offset) & (indices < offset + mat.m))
                rows = indices[pos] - offset
                offset += mat.m
                if not pos.numel():
                    continue
                codes = mat.codes.reshape(mat.m, -1)[rows]
                scales = mat.scales[0, rows]
                if mat.levels is not None:
                    q = decode_lm(codes, scales, mat.levels, len(pos), mat.n, int(mat.fmt[2:]))
                else:
                    q = decode_trellis(codes, scales, mat.lut, mat.n, mat.fmt)
                x[pos] = rht_out(q, signs)
            x = x.view(*input_ids.shape, -1)
        x = rms_norm(x, self.norm, self.eps)
        return x.requires_grad_() if self.input_grads and torch.is_grad_enabled() else x


def _training_head(directory, tables, device, cfg):
    # The largest vocabulary bucket has 65,536 rows. Limit the backward decode to
    # a query projection's worth of rows, sharing the original packed storage.
    head = FastPackedLMHead(directory, tables, device, cfg.hidden_size)
    rows = cfg.num_attention_heads * cfg.head_dim
    mats, signs = [], []
    for mat, sign in zip(head.mats, head.signs):
        codes = mat.codes.reshape(mat.m, -1)
        for start in range(0, mat.m, rows):
            block = codes[start:start + rows]
            packed = block.flatten() if mat.levels is not None else block[None]
            mats.append(_Mat(mat.fmt, len(block), mat.n, packed, mat.scales[:, start:start + rows],
                             mat.lut, mat.levels))
            signs.append(sign)
    head.mats, head.signs = mats, signs
    return head


_MSG_USER, _MSG_MODEL, _CONTENT_TEXT, _CONTENT_THINK, _END_MSG = 200000, 200001, 200004, 200008, 200010


def _effort0_router(dual, ids):
    if not dual:
        return False
    mode = os.getenv("LAMQ_SPLIT_ROUTER_MODE", "auto").strip().lower()
    if mode in ("he", "high", "high_effort", "fast", "flash"):
        return False
    if mode in ("effort0", "effort_0", "none", "0", "instant"):
        return True
    if mode not in ("", "auto"):
        raise ValueError(f"Unknown LAMQ_SPLIT_ROUTER_MODE={mode!r}")
    marker = dual.get("effort0_marker_ids", [200002, _CONTENT_TEXT, 34182, 279, 154554, 150628, 25, 220, 15, _END_MSG])
    end = ids.index(_MSG_USER) if _MSG_USER in ids else len(ids)
    return bool(marker) and any(ids[i:i + len(marker)] == marker for i in range(end - len(marker) + 1))


class _TrainL18(nn.Module):
    """Prompt and token product-key lookups followed by the active low-rank tree leaves."""

    def __init__(self, directory, cfg, device):
        super().__init__()
        self.layer_idx = cfg["layer_idx"]
        self.special = set(cfg["special_ids"])
        self.pkm, self.tree = cfg["pkm"], cfg["tree"]
        self.flash = np.memmap(directory / cfg["flash_file"], mode="r", dtype=np.uint8)
        ram = load_file(str(directory / cfg["ram_file"]), device=str(device))
        self.ram = {k: t.float() if t.is_floating_point() else t.long() for k, t in ram.items()}
        for key in ("pkm.k1", "pkm.k2"):
            self.ram[key] = rms_norm(self.ram[key], None, 1e-6)

    def _rows(self, spec, ids, width):
        # Views over the file. Only the indexed rows cross to the training device.
        off, size = spec["offset"], spec["packed_bytes"]
        codes = self.flash[off:off + size].reshape(-1, width // 2)
        scales = self.flash[off + size:off + size + spec["scale_bytes"]].view("<f2")
        index = ids.cpu().numpy()
        c = _t(codes[index], ids.device)
        s = _t(scales[index], ids.device).float()[..., None]
        q = torch.stack((c & 15, c >> 4), -1).flatten(-2).float() - 8
        return torch.where(s > 0, q * s, 0.)

    def _lookup(self, h, suffix):
        p, w = self.pkm, self.ram
        k = min(p["top_k"], p["sub_k"])
        q = F.linear(rms_norm(h, None, 1e-6), w["pkm.w_q" + suffix])
        q = rms_norm(q.reshape(len(h), p["n_heads"], 2, p["key_dim"]), None, 1e-6)
        (a, ia), (b, ib) = [torch.einsum("thd,hkd->thk", part, w[key]).topk(k)
                            for part, key in zip(q.unbind(2), ("pkm.k1", "pkm.k2"))]
        scores, pairs = (a.unsqueeze(-1) + b.unsqueeze(-2)).flatten(-2).topk(k)
        ids = ia.gather(-1, pairs // k) * p["sub_k"] + ib.gather(-1, pairs % k)
        probs = torch.softmax(scores * (4 / math.sqrt(p["key_dim"])), -1)
        values = self._rows(p, ids, p["emb_dim"])
        return (values * probs[..., None]).sum(-2).mean(1)

    @staticmethod
    def _gate(x, margin):
        return (x.tanh() - margin).clamp_min(0) / max(1e-4, 1 - margin)

    def _delta(self, h, e, prompt=False):
        w = self.ram
        suffix, prefix = ("_prompt", "pkm.prompt_") if prompt else ("", "pkm.")
        q = h @ w["pkm.w_gate_prompt" if prompt else "pkm.w_gate_tok"].T
        score = (rms_norm(q, None, 1e-6) * rms_norm(e, None, 1e-6)).sum(-1, keepdim=True) / math.sqrt(e.shape[-1])
        bias = w["pkm.prompt_gate_bias" if prompt else "pkm.tok_gate_bias"]
        alpha = self._gate(score + bias, self.pkm["silence_margin"])
        gamma = w[prefix + "film_scale"] * torch.tanh(e @ w["pkm.w_gamma" + suffix].T)
        return alpha * w[prefix + "out_scale"] * (e @ w["pkm.w_v" + suffix].T + gamma * h)

    def _trees(self, h):
        w, rank = self.ram, self.tree["rank"]
        norm = rms_norm(h, None, 1e-6)
        gate = self._gate(norm @ w["tree.w_gate_w"].T + w["tree.w_gate_b"], self.tree["silence_margin"])
        active, = torch.where(gate[:, 0] > 0)
        if not len(active):
            return h
        z = h[active].detach() @ w["tree.route_proj"]
        x = norm[active]
        delta = torch.zeros_like(x)
        for i, spec in enumerate(self.tree["trees"]):
            prefix = f"tree.{i}."
            node = torch.zeros_like(active)
            for _ in range(spec["max_depth"]):
                right = (z * w[prefix + "node_w"][node]).sum(-1) > w[prefix + "node_b"][node]
                nxt = torch.where(right, w[prefix + "right_child"][node], w[prefix + "left_child"][node])
                node = torch.where(w[prefix + "is_internal"][node].bool(), nxt, node)
            leaf = w[prefix + "node_to_leaf"][node]
            rows = torch.arange(2 * rank + 1, device=x.device)
            a, b, bias = self._rows(spec, leaf[:, None] * len(rows) + rows, x.shape[-1]).split((rank, rank, 1), 1)
            update = b.transpose(1, 2) @ (a @ x[..., None])
            scale = w["tree.tree_scales"][i] * w[prefix + "eb_shrink"][leaf, None]
            delta = delta + scale * (update.squeeze(-1) + bias[:, 0])
        return h.index_add(0, active, gate[active] * delta)

    def forward(self, h, ids):
        # Keep a separate causal prompt anchor for each user turn, including in packed conversations.
        tokens, thinking, anchors, generation, turns = [], [], [], [], []
        prompt, generating, think = [], False, False
        for j, tid in enumerate(ids):
            if tid == _MSG_USER:
                prompt, generating, think = [], False, False
            elif tid == _MSG_MODEL and not generating:
                generating = True
                if prompt:
                    anchors.append(h[prompt].float().mean(0))
            elif generating and tid in (_CONTENT_THINK, _CONTENT_TEXT, _END_MSG):
                think = tid == _CONTENT_THINK
            if tid in self.special:
                continue
            if not generating:
                prompt.append(j)
            elif prompt:
                generation.append(len(tokens))
                turns.append(len(anchors) - 1)
            tokens.append(j)
            thinking.append(think)
        if not tokens:
            return h
        with torch.autocast(device_type=h.device.type, enabled=False):
            idx = torch.tensor(tokens, device=h.device)
            x = h[idx].float()
            scale = self.ram["pkm.think_scale"].clamp(0, 2)
            delta = self._delta(x, self._lookup(x, "")) * torch.where(x.new_tensor(thinking).bool()[:, None], scale, 1.)
            if generation:
                gen = torch.tensor(generation, device=h.device)
                e = self._lookup(torch.stack(anchors), "_prompt")
                delta = delta.index_add(0, gen, self._delta(x[gen], e[turns], prompt=True))
            return h.index_copy(0, idx, self._trees(x + delta).to(h.dtype))


class _TrainInklingLayer(nn.Module):
    def __init__(self, i, cfg, directory, luts, steering, device, dtype, split):
        super().__init__()
        self.cfg = cfg
        self.sliding = i in cfg.local_layer_ids
        self.boundary = i % cfg.n_layers_per_attn_res_block == 0
        prefix = f"model.layers.{i}."
        self.w = {k[len(prefix):]: v.to(dtype if k.endswith(".down_proj.weight") else torch.float32)
                  for k, v in steering.items() if k.startswith(prefix)}
        stem = f"layer_{i:02d}"
        meta = json.loads((directory / f"{stem}_meta.json").read_text())
        arrays = load_arrays(directory, stem + "_packed")
        luts = luts | layer_lut_overrides(directory, stem, arrays)
        tables = {k: _t(v, device) for k, v in luts.items()}
        self.self_attn = nn.Module()
        for name in _ATTENTION_PROJECTIONS.values():
            _, parent, leaf = name.split(".")
            if not hasattr(self.self_attn, parent):
                self.self_attn.add_module(parent, nn.Module())
            linear = FastPackedLinear(meta["linears"][name], arrays, tables, device).to(dtype=dtype)
            setattr(getattr(self.self_attn, parent), leaf, linear)
        self.mlp = nn.Module()
        self.mlp.experts = _TrainExperts(arrays, luts, cfg, device, directory, split and split["layers"][i])

    def _message(self, name, h, msg):
        prefix = name + "_message_gate."
        return _eager(message_gate, h, msg, *(self.w[prefix + k + ".weight"]
                      for k in ("down_proj", "forget_gate_proj", "message_gate_proj")))

    def _conv(self, name, x, dyn_in=None):
        prev = x.new_zeros(3, x.shape[-1])
        if dyn_in is None or self.sliding:
            return _eager(conv4, prev, x, self.w[name + ".conv1d.weight"][:, 0].T)[0]
        static = self.w[name + ".static_weight"].T.reshape(self.cfg.num_key_value_heads, self.cfg.head_dim, 4)
        return _eager(dyn_conv4, prev, x, dyn_in, static, self.w[name + ".weight_proj.weight"])[0]

    def _attention(self, q_in, k_in, v_in, pos):
        cfg, a, w = self.cfg, self.self_attn, self.w
        scale = (cfg.log_scaling_alpha, cfg.log_scaling_n_floor, not self.sliding)
        q = _eager(q_post, a.q_proj.linear(q_in), w["self_attn.q_proj.norm.scale"], pos,
                   cfg.qk_l2_clip_threshold, *scale)
        k = self._conv("self_attn.k_proj.sconv", a.k_proj.linear(k_in), k_in)
        v = self._conv("self_attn.v_proj.sconv", a.v_proj.linear(v_in), v_in)
        shape = (len(pos), cfg.num_key_value_heads, cfg.head_dim)
        k = l2_clip(k.view(shape), cfg.qk_l2_clip_threshold)
        v = rms_norm(v.view(shape), None, cfg.rms_norm_eps)
        rel, sinks = _eager(rel_post, a.relative_position_bias.linear(q_in),
                            w["self_attn.relative_position_bias.norm.scale"],
                            w["self_attn.relative_position_bias.proj"][:, :len(pos)], q_in,
                            w["self_attn.sink_proj.weight"], pos, cfg.rel_l2_clip_threshold, *scale)
        dist = pos[:, None] - pos
        bias = rel.gather(-1, dist.clamp(0, rel.shape[-1] - 1)[:, None].expand(-1, q.shape[1], -1))
        bias = bias.masked_fill(dist[:, None] >= cfg.rel_extent, 0.)
        invalid = dist < 0
        if self.sliding:
            invalid = invalid | (dist >= cfg.sliding_window_size)
        # Appending a zero key and value makes the extra logit a sink in the same softmax.
        bias = torch.cat((bias.masked_fill(invalid[:, None], -torch.inf), sinks[..., None]), -1)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1), F.pad(k.transpose(0, 1), (0, 0, 0, 1)), F.pad(v.transpose(0, 1), (0, 0, 0, 1)),
            attn_mask=bias.transpose(0, 1), enable_gqa=True,
        )
        gated = _eager(gate_mul, attn.transpose(0, 1), a.o_proj.gate_proj(q_in))
        return self._conv("post_attention_convolution", a.o_proj.linear(gated))

    def forward(self, h, blocks, pos, messages, effort0=False):
        cfg, w = self.cfg, self.w
        query = w.get("attention_input.query")
        reads = h[None] if query is None else _eager(block_attn_res, query.view(-1, cfg.hidden_size), blocks, h)
        inputs = []
        for j, name in enumerate("qkv"):
            x = reads[0 if len(reads) == 1 else j]
            if messages is not None:
                x = self._message(name, x, messages[j])
            norm = "input_layernorm.weight" if self.sliding else f"{name}_input_layernorm.weight"
            inputs.append(rms_norm(x, w[norm], cfg.rms_norm_eps))
        a = self._attention(*inputs, pos)
        residual = a if self.boundary else h + a
        local = blocks + [h] if self.boundary else blocks
        x = _eager(block_attn_res, w["mlp_input.query"].view(1, -1), local, residual)[0]
        if messages is not None:
            x = self._message("mlp", x, messages[3])
        x = rms_norm(x, w["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        gate = "effort0" if effort0 else "mlp.gate"
        ids, weights = _eager(route_top8, x, w[gate + ".weight"], w[gate + ".e_score_correction_bias"],
                              cfg.num_experts_per_tok, cfg.route_scale)
        return residual + self._conv("post_mlp_convolution", self.mlp.experts(x, ids, weights))


class _TrainInkling(_NativeTrainingModel):
    def __init__(self, directory, device, dtype):
        from transformers import PretrainedConfig

        class InklingTextConfig(PretrainedConfig):
            # PEFT reopens the original config to check the vocabulary when saving.
            base_config_key = "text_config"
            model_type = "inkling2_loop_text"

        super().__init__()
        cfg = self.cfg = Inkling2Config.from_json(directory / "config.json")
        self.config = InklingTextConfig(**vars(cfg), tie_word_embeddings=False, use_cache=False)
        self.name_or_path = str(directory)
        self._init_trainer()
        self.gradient_checkpointing = False
        split_path = directory / "split.json"
        split = json.loads(split_path.read_text()) if split_path.is_file() else None
        self.dual = split and split.get("dual_routers")
        memory = split and split.get("l18")
        self.l18_memory = _TrainL18(directory, memory, device) if memory else None
        st = load_file(str(directory / "steering.safetensors"), device=str(device))
        luts = load_arrays(directory, "luts")
        tables = {k: _t(v, device) for k, v in luts.items()}
        self.model = nn.Module()
        self.model.embed_tokens = _TrainEmbedding(directory, tables, device, cfg,
                                                  st["model.embed_tokens.embed_norm.weight"], split)
        self.model.layers = nn.ModuleList(
            _TrainInklingLayer(i, cfg, directory, luts, st, device, dtype, split)
            for i in range(cfg.num_hidden_layers)
        )
        if split:
            self._load_routers(directory, split)
        self.message_query = st["model.message_input.query"].float()
        self.final_query = st["model.final_input.query"].float().view(1, -1)
        # PEFT infers the single-device placement from the first parameter before attaching adapters.
        self.final_norm = nn.Parameter(st["model.norm.weight"].float(), requires_grad=False)
        self.lm_head = _training_head(directory, tables, device, cfg)

    def _load_routers(self, directory, split):
        from safetensors import safe_open

        if self.dual:
            # Keep the small router pairs immutable. Different rows of one checkpointed
            # batch can use different modes, even when backward revisits them in reverse.
            files = {"mlp.gate": self.dual.get("he_file", "steering.safetensors"),
                     "effort0": self.dual["effort0_file"]}
            for gate, file in files.items():
                if gate == "mlp.gate" and file == "steering.safetensors":
                    continue
                with safe_open(directory / file, framework="pt") as f:
                    for i, layer in enumerate(self.model.layers):
                        for name in ("weight", "e_score_correction_bias"):
                            t = f.get_tensor(f"model.layers.{i}.mlp.gate.{name}")
                            layer.w[f"{gate}.{name}"] = t.to(layer.w["mlp.gate.weight"])
        bonus = float(os.getenv("LAMQ_SPLIT_ROUTER_BIAS") or 0)
        if bonus:
            for layer, spec in zip(self.model.layers, split["layers"]):
                name = "mlp.gate.e_score_correction_bias"
                bias = layer.w[name]
                layer.w[name] = bias + bonus * bias.new_tensor([e["kept"] for e in spec["experts"]])

    @property
    def device(self):
        return self.final_norm.device

    def _apply(self, fn, recurse=True):
        # The inference and reference modules also keep tensors in plain Python
        # containers. Follow device moves without casting their storage formats.
        old_device = self.device
        super()._apply(fn, recurse=recurse)
        if self.device != old_device:
            from torch.utils._pytree import tree_map_only

            def move(obj, *names):
                for name in names:
                    value = tree_map_only(torch.Tensor, lambda t: t.to(self.device), getattr(obj, name))
                    setattr(obj, name, value)

            move(self, "message_query", "final_query")
            if self.l18_memory is not None:
                move(self.l18_memory, "ram")
            move(self.model.embed_tokens, "norm")
            for table in (self.model.embed_tokens, self.lm_head):
                if hasattr(table, "mats"):
                    move(table, "signs", "order", "inv_order")
                    for mat in table.mats:
                        mat.to(self.device)
            for layer in self.model.layers:
                move(layer, "w")
                move(layer.mlp.experts, "slabs", "luts", "gu_signs", "dn_signs", "gu_signs_out", "dn_signs_out")
        return self

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def _vocab_blocks(self):
        start = 0
        for mat, signs in zip(self.lm_head.mats, self.lm_head.signs):
            rows = self.lm_head.order[start:start + mat.m]
            lut = mat.levels if mat.levels is not None else mat.lut
            yield rows, mat.fmt, mat.codes, mat.scales[0], lut, signs
            start += mat.m

    def enable_input_require_grads(self):
        self.model.embed_tokens.input_grads = True

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids, "attention_mask": kwargs.get("attention_mask")}

    def _hidden(self, h, input_ids):
        from torch.utils.checkpoint import checkpoint

        cfg = self.cfg
        pos = torch.arange(len(h), device=h.device)
        ids = []
        if self.dual or self.l18_memory is not None:
            if input_ids is None:
                raise ValueError("Split router and layer 18 memory selection require input_ids")
            ids = input_ids.tolist()
        effort0 = _effort0_router(self.dual, ids)
        memory = None if effort0 and self.dual.get("bypass_l18_on_effort0", True) else self.l18_memory
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        def visit(i, h, blocks, messages=None):
            layer = self.model.layers[i]
            if recompute:
                y = checkpoint(layer, h, blocks, pos, messages, effort0, use_reentrant=False)
            else:
                y = layer(h, blocks, pos, messages, effort0)
            if memory is not None and i == memory.layer_idx:
                y = checkpoint(memory, y, ids, use_reentrant=False) if recompute else memory(y, ids)
            return y, blocks + [h] if layer.boundary else blocks

        blocks = []
        for i in range(cfg.loop_start):
            h, blocks = visit(i, h, blocks)
        pre_h, pre_blocks = h, blocks
        for p in range(cfg.loop_passes):
            # Each pass restarts at the pre-loop residual and reads messages from the prior pass.
            prev_h, prev_blocks = h, blocks[len(pre_blocks) + 1:]
            h, blocks = pre_h, pre_blocks
            for j, i in enumerate(range(cfg.loop_start, cfg.loop_end)):
                msgs = _eager(block_attn_res, self.message_query[j], prev_blocks, prev_h) if p else None
                h, blocks = visit(i, h, blocks, msgs)
        for i in range(cfg.loop_end, cfg.num_hidden_layers):
            h, blocks = visit(i, h, blocks)
        h = _eager(block_attn_res, self.final_query, blocks, h)[0]
        return rms_norm(h, self.final_norm, cfg.rms_norm_eps)

    def base_model(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        x = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if attention_mask is None:
            h = torch.stack([self._hidden(row, input_ids[i] if input_ids is not None else None)
                             for i, row in enumerate(x)])
        else:
            # Padding must not enter the causal convolutions, including on the left.
            mask = attention_mask.bool()
            h = torch.zeros_like(x)
            for i, valid in enumerate(mask):
                rows = x[i, valid]
                if len(rows):
                    h[i, valid] = self._hidden(rows, input_ids[i, valid] if input_ids is not None else None)
        return BaseModelOutputWithPast(last_hidden_state=h)

    def forward(self, input_ids=None, labels=None, attention_mask=None, inputs_embeds=None, return_dict=True, **kw):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        h = self.base_model(input_ids, attention_mask, inputs_embeds).last_hidden_state
        logits = softcap(self.lm_head(h), self.cfg.final_logit_softcapping)
        loss = None
        if labels is not None:
            targets = labels[..., 1:]
            if attention_mask is not None:
                mask = attention_mask.bool()
                targets = targets.masked_fill(~(mask[..., :-1] & mask[..., 1:]), -100)
            loss = F.cross_entropy(logits[..., :-1, :].float().flatten(0, 1), targets.flatten())
        if return_dict is False:
            return (logits,) if loss is None else (loss, logits)
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def load_inkling_trainable(path, device="cuda", dtype=torch.bfloat16) -> nn.Module:
    """Load a frozen packed Inkling2Loop base with replaceable Hugging Face attention projections."""
    return _TrainInkling(Path(path), torch.device(device), dtype).requires_grad_(False)
