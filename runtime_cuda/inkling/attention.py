"""Attention for Inkling-2-Mini: GQA with a relative-position bias and one sink logit per head and query.

Both `decode_attention` (split-K flash decoding, CUDA-graph-capturable) and `prefill_attention` /
`prefill_attention_kv` (tiled O(1)-memory banded FlashAttention-2 with causal/window block skipping)
support:
  - FP16 linear or sliding-window ring buffers (`ring=True`, `pos % kv_cap`)
  - Block-32 `q8_0` (int8 + fp16 scales) and `q4_0` (packed uint8 nibbles + fp16 scales) global caches
  - Hadamard Lloyd-Max (`lm2`, `lm3`, `lm4`, and asymmetric `lm4_3`, `lm4_2`, `lm3_2`) separate K/V caches
  - Tiered VRAM + pinned host-RAM global caches (`kv_host` / `k_host`+`v_host`, `vram_cells`)

Semantics (transformers `eager_attention_forward` + MLX `_gqa_sdpa_sinks`):
    score[h, k] = q[h] . K[k] / sqrt(d) + (rel[h, dist] if 0 <= dist < rel_extent else 0),   dist = pos_q - pos_k
    allowed: dist >= 0, and dist < window on sliding layers
    out[h] = sum_k softmax([scores, sink[h]])[k] * V[k]
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .conv import KV_MODE_IDS, _fwht, _fwht_2d, default_rht_signs, lm_levels_tensor


@triton.jit
def _load_kv_tile(
    KV, SC, KV_HOST, SC_HOST,
    kvh, kk, ok, is_v,
    stride_kv_s, stride_kv_h, stride_kv_t,
    stride_sc_s, stride_sc_h, stride_sc_t,
    stride_hkv_s, stride_hkv_h, stride_hkv_t,
    stride_hsc_s, stride_hsc_h, stride_hsc_t,
    KV_CAP, VRAM_CELLS,
    D: tl.constexpr, BK: tl.constexpr,
    RING: tl.constexpr, KV_MODE: tl.constexpr, HAS_HOST: tl.constexpr,
):
    """Load and dequantize one `[BK, D]` tile of K (`is_v=0`) or V (`is_v=1`) into float32."""
    slot_kk = (kk % KV_CAP) if RING else kk
    if HAS_HOST:
        in_vram = ok & (slot_kk < VRAM_CELLS)
        in_host = ok & (slot_kk >= VRAM_CELLS)
        vk = tl.where(in_vram, slot_kk, 0).to(tl.int64)
        hk = tl.where(in_host, slot_kk - VRAM_CELLS, 0).to(tl.int64)
    else:
        in_vram = ok
        vk = tl.where(ok, slot_kk, 0).to(tl.int64)
        in_host = ok & False
        hk = vk

    n_groups: tl.constexpr = D // 32
    if KV_MODE == 0:  # FP16 / FP32
        d = tl.arange(0, D)
        base_v = KV + is_v * stride_kv_s + kvh * stride_kv_h + vk[:, None] * stride_kv_t + d[None, :]
        val = tl.load(base_v, mask=in_vram[:, None], other=0.0).to(tl.float32)
        if HAS_HOST:
            base_h = KV_HOST + is_v * stride_hkv_s + kvh * stride_hkv_h + hk[:, None] * stride_hkv_t + d[None, :]
            hval = tl.load(base_h, mask=in_host[:, None], other=0.0).to(tl.float32)
            val = tl.where(in_host[:, None], hval, val)
        return val
    elif KV_MODE == 1:  # q8_0: int8 [BK, D] + fp16 scales [BK, D//32]
        d = tl.arange(0, D)
        g = tl.arange(0, n_groups)
        base_v = KV + is_v * stride_kv_s + kvh * stride_kv_h + vk[:, None] * stride_kv_t + d[None, :]
        sc_v = SC + is_v * stride_sc_s + kvh * stride_sc_h + vk[:, None] * stride_sc_t + g[None, :]
        q = tl.load(base_v, mask=in_vram[:, None], other=0).to(tl.float32)
        sc = tl.load(sc_v, mask=in_vram[:, None], other=0.0).to(tl.float32)
        if HAS_HOST:
            base_h = KV_HOST + is_v * stride_hkv_s + kvh * stride_hkv_h + hk[:, None] * stride_hkv_t + d[None, :]
            sc_h = SC_HOST + is_v * stride_hsc_s + kvh * stride_hsc_h + hk[:, None] * stride_hsc_t + g[None, :]
            qh = tl.load(base_h, mask=in_host[:, None], other=0).to(tl.float32)
            sch = tl.load(sc_h, mask=in_host[:, None], other=0.0).to(tl.float32)
            q = tl.where(in_host[:, None], qh, q)
            sc = tl.where(in_host[:, None], sch, sc)
        return tl.reshape(tl.reshape(q, (BK, n_groups, 32)) * sc[:, :, None], (BK, D))
    else:  # KV_MODE == 2: q4_0 packed uint8 [BK, D//2] + fp16 scales [BK, D//32]
        dh = tl.arange(0, D // 2)
        g = tl.arange(0, n_groups)
        base_v = KV + is_v * stride_kv_s + kvh * stride_kv_h + vk[:, None] * stride_kv_t + dh[None, :]
        sc_v = SC + is_v * stride_sc_s + kvh * stride_sc_h + vk[:, None] * stride_sc_t + g[None, :]
        packed = tl.load(base_v, mask=in_vram[:, None], other=0x88)
        sc = tl.load(sc_v, mask=in_vram[:, None], other=0.0).to(tl.float32)
        if HAS_HOST:
            base_h = KV_HOST + is_v * stride_hkv_s + kvh * stride_hkv_h + hk[:, None] * stride_hkv_t + dh[None, :]
            sc_h = SC_HOST + is_v * stride_hsc_s + kvh * stride_hsc_h + hk[:, None] * stride_hsc_t + g[None, :]
            ph = tl.load(base_h, mask=in_host[:, None], other=0x88)
            sch = tl.load(sc_h, mask=in_host[:, None], other=0.0).to(tl.float32)
            packed = tl.where(in_host[:, None], ph, packed)
            sc = tl.where(in_host[:, None], sch, sc)
        lo = (packed & 0x0F).to(tl.float32) - 8.0
        hi = (packed >> 4).to(tl.float32) - 8.0
        unpacked = tl.reshape(tl.join(lo, hi), (BK, n_groups, 32))
        return tl.reshape(unpacked * sc[:, :, None], (BK, D))


@triton.jit
def _decode_attn_split_kernel(
    Q, KV, SC, KV_HOST, SC_HOST, REL, SINK, POS, PM, PL, PACC, PROJ,
    stride_kv_s, stride_kv_h, stride_kv_t,
    stride_sc_s, stride_sc_h, stride_sc_t,
    stride_hkv_s, stride_hkv_h, stride_hkv_t,
    stride_hsc_s, stride_hsc_h, stride_hsc_t,
    KV_CAP, VRAM_CELLS,
    scale,
    N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, REL_EXT: tl.constexpr,
    WINDOW: tl.constexpr, BLOCK_K: tl.constexpr, NSPLIT: tl.constexpr, D_REL: tl.constexpr,
    INLINE_REL: tl.constexpr, RING: tl.constexpr, KV_MODE: tl.constexpr, HAS_HOST: tl.constexpr,
):
    """One (kv head, split) program: online softmax over its share of the keys. Split 0 also carries the sink."""
    kvh = tl.program_id(0)
    sp = tl.program_id(1)
    scale = scale.to(tl.float32)  # torch.compile passes Python floats as float64
    pos = tl.load(POS).to(tl.int32)
    r = tl.arange(0, R_PAD)
    r_ok = r < N_REP
    heads = kvh * N_REP + r
    d = tl.arange(0, D)
    q = tl.load(Q + heads[:, None] * D + d[None, :], mask=r_ok[:, None], other=0.0)  # [R, D]
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(pos - (WINDOW - 1), 0)
    n_blocks = tl.cdiv(pos + 1 - lo, BLOCK_K)
    per = tl.cdiv(n_blocks, NSPLIT)
    b0 = sp * per
    b1 = tl.minimum(b0 + per, n_blocks)
    if sp == 0:
        m_i = tl.load(SINK + heads, mask=r_ok, other=0.0)  # the sink: one logit with weight 1 and a zero value
        l_i = tl.full((R_PAD,), 1.0, tl.float32)
    else:
        m_i = tl.full((R_PAD,), -1.0e30, tl.float32)
        l_i = tl.zeros((R_PAD,), tl.float32)
    acc = tl.zeros((R_PAD, D), tl.float32)
    if INLINE_REL:  # REL holds the [H, D_REL] relative-position states; the bias is rel . proj[:, dist]
        kr = tl.arange(0, D_REL)
        relq = tl.load(REL + heads[:, None] * D_REL + kr[None, :], mask=r_ok[:, None], other=0.0)  # [R, D_REL]
    for blk in range(b0, b1):
        kk = lo + blk * BLOCK_K + tl.arange(0, BLOCK_K)
        dist = pos - kk
        ok = dist >= 0
        k = _load_kv_tile(
            KV, SC, KV_HOST, SC_HOST, kvh, kk, ok, 0,
            stride_kv_s, stride_kv_h, stride_kv_t,
            stride_sc_s, stride_sc_h, stride_sc_t,
            stride_hkv_s, stride_hkv_h, stride_hkv_t,
            stride_hsc_s, stride_hsc_h, stride_hsc_t,
            KV_CAP, VRAM_CELLS,
            D=D, BK=BLOCK_K, RING=RING, KV_MODE=KV_MODE, HAS_HOST=HAS_HOST,
        )
        v = _load_kv_tile(
            KV, SC, KV_HOST, SC_HOST, kvh, kk, ok, 1,
            stride_kv_s, stride_kv_h, stride_kv_t,
            stride_sc_s, stride_sc_h, stride_sc_t,
            stride_hkv_s, stride_hkv_h, stride_hkv_t,
            stride_hsc_s, stride_hsc_h, stride_hsc_t,
            KV_CAP, VRAM_CELLS,
            D=D, BK=BLOCK_K, RING=RING, KV_MODE=KV_MODE, HAS_HOST=HAS_HOST,
        )
        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale  # [R, BK]
        in_rel = ok & (dist < REL_EXT)
        if INLINE_REL:
            pj = tl.load(PROJ + kr[:, None] * REL_EXT + tl.where(in_rel, dist, 0)[None, :], mask=in_rel[None, :], other=0.0)
            b = tl.where(in_rel[None, :], tl.sum(relq[:, :, None] * pj[None, :, :], axis=1), 0.0)
        else:
            b = tl.load(REL + heads[:, None] * REL_EXT + tl.where(in_rel, dist, 0)[None, :], mask=r_ok[:, None] & in_rel[None, :], other=0.0)
        s = tl.where(ok[None, :], s + b, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new
    o = (kvh * NSPLIT + sp) * R_PAD + r
    tl.store(PM + o, m_i)
    tl.store(PL + o, l_i)
    tl.store(PACC + o[:, None] * D + d[None, :], acc)


@triton.jit
def _decode_attn_merge_kernel(PM, PL, PACC, OUT, N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, NSPLIT: tl.constexpr):
    kvh = tl.program_id(0)
    r = tl.program_id(1)
    sp = tl.arange(0, NSPLIT)
    o = (kvh * NSPLIT + sp) * R_PAD + r
    m = tl.load(PM + o)
    l = tl.load(PL + o)
    mx = tl.max(m, axis=0)
    w = tl.exp(m - mx)
    d = tl.arange(0, D)
    acc = tl.sum(tl.load(PACC + o[:, None] * D + d[None, :]) * w[:, None], axis=0)
    if r < N_REP:
        tl.store(OUT + (kvh * N_REP + r) * D + d, acc / tl.sum(l * w, axis=0))


def decode_attention(
    q, kv, rel, sink, pos, window: int, rel_extent: int,
    block_k: int = 32, nsplit: int = 16, proj=None,
    *,
    ring: bool = False,
    kv_mode: str = "fp16",
    scales=None,
    kv_host=None,
    scales_host=None,
    vram_cells: int | None = None,
):
    """q `[H, D]` f32, kv `[2, H_kv, cap, D_stored]` holding keys up to `pos`, rel `[H, rel_extent]` f32 (or, with
    `proj` `[d_rel, rel_extent]`, the `[H, d_rel]` states whose bias the kernel computes), sink `[H]` f32, pos int32
    `[1]` on device. Returns `[H, D]` f32. Keys are split across `nsplit` programs a head (flash-decoding), merged."""
    H, D = q.shape
    H_kv = kv.shape[1]
    n_rep = H // H_kv
    R = triton.next_power_of_2(n_rep)
    dev = q.device
    mode_id = KV_MODE_IDS[kv_mode]
    sc = scales if scales is not None else kv
    has_host = kv_host is not None and vram_cells is not None
    hkv = kv_host if has_host else kv
    hsc = scales_host if (has_host and scales_host is not None) else sc
    kv_cap = int(kv.shape[2])
    v_cells = int(vram_cells) if has_host else kv_cap
    pm = torch.empty(H_kv * nsplit * R, device=dev)
    pl = torch.empty_like(pm)
    pacc = torch.empty(H_kv * nsplit * R, D, device=dev)
    out = torch.empty(H, D, device=dev)
    with torch.cuda.device(dev):
        _decode_attn_split_kernel[(H_kv, nsplit)](
            q.float().contiguous(), kv, sc, hkv, hsc,
            rel.float().contiguous(), sink.float().contiguous(), pos, pm, pl, pacc,
            proj if proj is not None else rel,
            kv.stride(0), kv.stride(1), kv.stride(2),
            sc.stride(0), sc.stride(1), sc.stride(2),
            hkv.stride(0), hkv.stride(1), hkv.stride(2),
            hsc.stride(0), hsc.stride(1), hsc.stride(2),
            kv_cap, v_cells,
            1.0 / math.sqrt(D),
            N_REP=n_rep, R_PAD=R, D=D, REL_EXT=rel_extent, WINDOW=window, BLOCK_K=block_k, NSPLIT=nsplit,
            D_REL=rel.shape[-1] if proj is not None else 16, INLINE_REL=proj is not None,
            RING=ring, KV_MODE=mode_id, HAS_HOST=has_host,
        )
        _decode_attn_merge_kernel[(H_kv, R)](pm, pl, pacc, out, N_REP=n_rep, R_PAD=R, D=D, NSPLIT=nsplit)
    return out


@triton.jit
def _prefill_flash_attn_kernel(
    Q, KV, SC, KV_HOST, SC_HOST, REL, SINK, Q_POS, OUT,
    stride_q_t, stride_q_h,
    stride_kv_s, stride_kv_h, stride_kv_t,
    stride_sc_s, stride_sc_h, stride_sc_t,
    stride_hkv_s, stride_hkv_h, stride_hkv_t,
    stride_hsc_s, stride_hsc_h, stride_hsc_t,
    stride_rel_t, stride_rel_h,
    stride_sink_t, stride_sink_h,
    stride_o_t, stride_o_h,
    T, L, KV_CAP, VRAM_CELLS, scale,
    N_REP: tl.constexpr, D: tl.constexpr, REL_EXT: tl.constexpr, WINDOW: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
    RING: tl.constexpr, KV_MODE: tl.constexpr, HAS_HOST: tl.constexpr,
):
    """Tiled O(1)-memory banded FlashAttention-2 with causal/window block skipping, rel-pos bias, and sinks."""
    h = tl.program_id(0)
    qb = tl.program_id(1)
    kvh = h // N_REP
    scale = scale.to(tl.float32)

    q_offs = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_ok = q_offs < T
    d = tl.arange(0, D)

    q = tl.load(Q + q_offs[:, None] * stride_q_t + h * stride_q_h + d[None, :], mask=q_ok[:, None], other=0.0).to(tl.float32)
    q_pos = tl.load(Q_POS + q_offs, mask=q_ok, other=0).to(tl.int32)
    m_i = tl.load(SINK + q_offs * stride_sink_t + h * stride_sink_h, mask=q_ok, other=0.0).to(tl.float32)
    l_i = tl.where(q_ok, 1.0, 0.0)
    acc = tl.zeros((BLOCK_Q, D), tl.float32)

    # Contiguous query positions for this tile -> exact non-empty key span [k_lo, k_hi)
    q_pos_first = tl.load(Q_POS + qb * BLOCK_Q).to(tl.int32)
    last_idx = tl.minimum((qb + 1) * BLOCK_Q - 1, T - 1)
    q_pos_last = tl.load(Q_POS + last_idx).to(tl.int32)
    k_lo = tl.maximum(q_pos_first - (WINDOW - 1), 0) if WINDOW > 0 else 0
    k_hi = tl.minimum(L, q_pos_last + 1)

    for k0 in range(k_lo, k_hi, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        k_valid = kk < k_hi
        k = _load_kv_tile(
            KV, SC, KV_HOST, SC_HOST, kvh, kk, k_valid, 0,
            stride_kv_s, stride_kv_h, stride_kv_t,
            stride_sc_s, stride_sc_h, stride_sc_t,
            stride_hkv_s, stride_hkv_h, stride_hkv_t,
            stride_hsc_s, stride_hsc_h, stride_hsc_t,
            KV_CAP, VRAM_CELLS,
            D=D, BK=BLOCK_K, RING=RING, KV_MODE=KV_MODE, HAS_HOST=HAS_HOST,
        )
        v = _load_kv_tile(
            KV, SC, KV_HOST, SC_HOST, kvh, kk, k_valid, 1,
            stride_kv_s, stride_kv_h, stride_kv_t,
            stride_sc_s, stride_sc_h, stride_sc_t,
            stride_hkv_s, stride_hkv_h, stride_hkv_t,
            stride_hsc_s, stride_hsc_h, stride_hsc_t,
            KV_CAP, VRAM_CELLS,
            D=D, BK=BLOCK_K, RING=RING, KV_MODE=KV_MODE, HAS_HOST=HAS_HOST,
        )
        # tf32x3: three tensor-core products per dot, ~1e-7 relative like float32; "ieee" ran these dots on CUDA
        # cores and made this kernel 45% of an 8k-token prefill.
        s = tl.dot(q, tl.trans(k), input_precision="tf32x3") * scale  # [BQ, BK]
        dist = q_pos[:, None] - kk[None, :]
        ok = q_ok[:, None] & k_valid[None, :] & (dist >= 0)
        if WINDOW > 0:
            ok = ok & (dist < WINDOW)
        if q_pos_first - (k0 + BLOCK_K - 1) < REL_EXT:
            in_rel = ok & (dist < REL_EXT)
            safe_d = tl.where(in_rel, dist, 0)
            b = tl.load(
                REL + q_offs[:, None] * stride_rel_t + h * stride_rel_h + safe_d,
                mask=in_rel,
                other=0.0,
            ).to(tl.float32)
            s = s + b
        s = tl.where(ok, s, float("-inf"))
        m_tile = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(ok, tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="tf32x3")
        m_i = m_new

    out = acc / tl.where(q_ok, l_i, 1.0)[:, None]
    tl.store(OUT + q_offs[:, None] * stride_o_t + h * stride_o_h + d[None, :], out, mask=q_ok[:, None])


def prefill_attention_kv(
    q, kv, rel, sink, q_pos, L: int, window: int, rel_extent: int,
    *,
    ring: bool = False,
    kv_mode: str = "fp16",
    scales=None,
    kv_host=None,
    scales_host=None,
    vram_cells: int | None = None,
    block_q: int = 32,
    block_k: int = 32,
):
    """Tiled O(1)-memory banded FlashAttention-2 reading directly from a KV cache slot.

    q: `[T, H, D]` f32, kv: `[2, H_kv, cap, D_stored]`, rel: `[T, H, rel_extent]` f32,
    sink: `[T, H]` f32, q_pos: `[T]` int32/int64 (monotone increasing). Returns `[T, H, D]` f32.
    """
    T, H, D = q.shape
    H_kv = kv.shape[1]
    n_rep = H // H_kv
    mode_id = KV_MODE_IDS[kv_mode]
    sc = scales if scales is not None else kv
    has_host = kv_host is not None and vram_cells is not None
    hkv = kv_host if has_host else kv
    hsc = scales_host if (has_host and scales_host is not None) else sc
    kv_cap = int(kv.shape[2])
    v_cells = int(vram_cells) if has_host else kv_cap
    qf = q.float().contiguous()
    relf = rel.float().contiguous()
    sinkf = sink.float().contiguous()
    qpos_i32 = q_pos.to(torch.int32).contiguous()
    out = torch.empty(T, H, D, dtype=torch.float32, device=q.device)
    with torch.cuda.device(q.device):
        grid = (H, triton.cdiv(T, block_q))
        _prefill_flash_attn_kernel[grid](
            qf, kv, sc, hkv, hsc, relf, sinkf, qpos_i32, out,
            qf.stride(0), qf.stride(1),
            kv.stride(0), kv.stride(1), kv.stride(2),
            sc.stride(0), sc.stride(1), sc.stride(2),
            hkv.stride(0), hkv.stride(1), hkv.stride(2),
            hsc.stride(0), hsc.stride(1), hsc.stride(2),
            relf.stride(0), relf.stride(1),
            sinkf.stride(0), sinkf.stride(1),
            out.stride(0), out.stride(1),
            T, int(L), kv_cap, v_cells, 1.0 / math.sqrt(D),
            N_REP=n_rep, D=D, REL_EXT=rel_extent, WINDOW=window,
            BLOCK_Q=block_q, BLOCK_K=block_k,
            RING=ring, KV_MODE=mode_id, HAS_HOST=has_host,
            num_warps=4, num_stages=1,
        )
    return out


def prefill_attention(q, K, V, rel, sink, q_pos, k_pos, window: int, rel_extent: int):
    """q `[H, T, D]`, K/V `[H_kv, L, D]`, rel `[T, H, rel_extent]`, sink `[T, H]`, positions `[T]` and `[L]`.
    Returns `[T, H, D]` f32. Uses O(1)-memory tiled FlashAttention-2 when `k_pos` is `0..L-1` on CUDA."""
    H, T, D = q.shape
    H_kv, L, _ = K.shape
    if q.is_cuda and D in (64, 128) and L > 0:
        # Fast tiled path whenever k_pos is standard contiguous 0..L-1 and q_pos is monotone
        if T <= 1 or bool((q_pos[1:] >= q_pos[:-1]).all()):
            kv = torch.stack([K.contiguous(), V.contiguous()], dim=0)
            return prefill_attention_kv(
                q.transpose(0, 1), kv, rel, sink, q_pos, L, window, rel_extent,
            )
    n_rep = H // H_kv
    dist = q_pos[:, None] - k_pos[None, :]  # [T, L]
    ok = dist >= 0
    if window > 0:
        ok = ok & (dist < window)
    in_rel = ok & (dist < rel_extent)
    idx = dist.clamp(0, rel_extent - 1)
    bias = torch.gather(rel.permute(1, 0, 2), 2, idx[None].expand(H, T, L))  # [H, T, L]
    bias = torch.where(in_rel[None], bias, 0.0)
    bias = torch.where(ok[None], bias, float("-inf"))
    bias = torch.cat([bias, sink.T[:, :, None]], dim=-1)  # sink: one extra key, zero value
    Kp = torch.cat([K.float(), K.new_zeros(H_kv, 1, D, dtype=torch.float32)], dim=1)
    Vp = torch.cat([V.float(), V.new_zeros(H_kv, 1, D, dtype=torch.float32)], dim=1)
    Kp = Kp.repeat_interleave(n_rep, 0)
    Vp = Vp.repeat_interleave(n_rep, 0)
    out = F.scaled_dot_product_attention(q.float()[None], Kp[None], Vp[None], attn_mask=bias[None])[0]  # [H, T, D]
    return out.transpose(0, 1)


@triton.jit
def _load_lm_tile(
    BUF, SC, BUF_HOST, SC_HOST, LUT,
    kvh, kk, ok,
    stride_buf_h, stride_buf_t,
    stride_sc_h, stride_sc_t,
    stride_hbuf_h, stride_hbuf_t,
    stride_hsc_h, stride_hsc_t,
    KV_CAP, VRAM_CELLS,
    D: tl.constexpr, BK: tl.constexpr, BITS: tl.constexpr,
    RING: tl.constexpr, HAS_HOST: tl.constexpr,
):
    """Load and dequantize one `[BK, D]` Hadamard Lloyd-Max tile into float32 (Hadamard space)."""
    slot_kk = (kk % KV_CAP) if RING else kk
    if HAS_HOST:
        in_vram = ok & (slot_kk < VRAM_CELLS)
        in_host = ok & (slot_kk >= VRAM_CELLS)
        vk = tl.where(in_vram, slot_kk, 0).to(tl.int64)
        hk = tl.where(in_host, slot_kk - VRAM_CELLS, 0).to(tl.int64)
    else:
        in_vram = ok
        vk = tl.where(ok, slot_kk, 0).to(tl.int64)
        in_host = ok & False
        hk = vk

    sc = tl.load(SC + kvh * stride_sc_h + vk * stride_sc_t, mask=in_vram, other=0.0).to(tl.float32)
    if HAS_HOST:
        sch = tl.load(SC_HOST + kvh * stride_hsc_h + hk * stride_hsc_t, mask=in_host, other=0.0).to(tl.float32)
        sc = tl.where(in_host, sch, sc)

    if BITS == 4:
        dh = tl.arange(0, D // 2)
        packed = tl.load(BUF + kvh * stride_buf_h + vk[:, None] * stride_buf_t + dh[None, :], mask=in_vram[:, None], other=0)
        if HAS_HOST:
            ph = tl.load(BUF_HOST + kvh * stride_hbuf_h + hk[:, None] * stride_hbuf_t + dh[None, :], mask=in_host[:, None], other=0)
            packed = tl.where(in_host[:, None], ph, packed)
        lo = (packed & 0x0F).to(tl.int32)
        hi = (packed >> 4).to(tl.int32)
        idx = tl.reshape(tl.join(lo, hi), (BK, D))
    elif BITS == 3:
        n_oct: tl.constexpr = D // 8
        d_oct = tl.arange(0, n_oct)
        base_v = BUF + kvh * stride_buf_h + vk[:, None] * stride_buf_t
        p0 = tl.load(base_v + d_oct[None, :], mask=in_vram[:, None], other=0)
        p1 = tl.load(base_v + (n_oct + d_oct)[None, :], mask=in_vram[:, None], other=0)
        p2 = tl.load(base_v + (2 * n_oct + d_oct)[None, :], mask=in_vram[:, None], other=0)
        if HAS_HOST:
            base_h = BUF_HOST + kvh * stride_hbuf_h + hk[:, None] * stride_hbuf_t
            p0h = tl.load(base_h + d_oct[None, :], mask=in_host[:, None], other=0)
            p1h = tl.load(base_h + (n_oct + d_oct)[None, :], mask=in_host[:, None], other=0)
            p2h = tl.load(base_h + (2 * n_oct + d_oct)[None, :], mask=in_host[:, None], other=0)
            p0 = tl.where(in_host[:, None], p0h, p0)
            p1 = tl.where(in_host[:, None], p1h, p1)
            p2 = tl.where(in_host[:, None], p2h, p2)
        sh = tl.arange(0, 8)[None, None, :]
        b0 = (p0[:, :, None].to(tl.int32) >> sh) & 1
        b1 = (p1[:, :, None].to(tl.int32) >> sh) & 1
        b2 = (p2[:, :, None].to(tl.int32) >> sh) & 1
        idx = tl.reshape(b0 | (b1 << 1) | (b2 << 2), (BK, D))
    elif BITS == 1:
        n_oct: tl.constexpr = D // 8
        d_oct = tl.arange(0, n_oct)
        base_v = BUF + kvh * stride_buf_h + vk[:, None] * stride_buf_t
        p0 = tl.load(base_v + d_oct[None, :], mask=in_vram[:, None], other=0)
        if HAS_HOST:
            base_h = BUF_HOST + kvh * stride_hbuf_h + hk[:, None] * stride_hbuf_t
            p0h = tl.load(base_h + d_oct[None, :], mask=in_host[:, None], other=0)
            p0 = tl.where(in_host[:, None], p0h, p0)
        sh = tl.arange(0, 8)[None, None, :]
        idx = tl.reshape((p0[:, :, None].to(tl.int32) >> sh) & 1, (BK, D))
    else:  # BITS == 2
        dq = tl.arange(0, D // 4)
        packed = tl.load(BUF + kvh * stride_buf_h + vk[:, None] * stride_buf_t + dq[None, :], mask=in_vram[:, None], other=0)
        if HAS_HOST:
            ph = tl.load(BUF_HOST + kvh * stride_hbuf_h + hk[:, None] * stride_hbuf_t + dq[None, :], mask=in_host[:, None], other=0)
            packed = tl.where(in_host[:, None], ph, packed)
        p01 = (packed & 0x0F).to(tl.int32)
        p23 = ((packed >> 4) & 0x0F).to(tl.int32)
        pairs = tl.reshape(tl.join(p01, p23), (BK, D // 2))
        q0 = pairs & 0x03
        q1 = (pairs >> 2) & 0x03
        idx = tl.reshape(tl.join(q0, q1), (BK, D))

    return tl.load(LUT + idx).to(tl.float32) * sc[:, None]


@triton.jit
def _decode_attn_lm_split_kernel(
    Q, K_BUF, K_SC, K_HOST, K_SC_HOST, K_LUT,
    V_BUF, V_SC, V_HOST, V_SC_HOST, V_LUT,
    RHT_S, REL, SINK, POS, PM, PL, PACC, PROJ,
    stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
    stride_hkb_h, stride_hkb_t, stride_hks_h, stride_hks_t,
    stride_vb_h, stride_vb_t, stride_vs_h, stride_vs_t,
    stride_hvb_h, stride_hvb_t, stride_hvs_h, stride_hvs_t,
    KV_CAP, VRAM_CELLS,
    scale,
    N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, REL_EXT: tl.constexpr,
    WINDOW: tl.constexpr, BLOCK_K: tl.constexpr, NSPLIT: tl.constexpr, D_REL: tl.constexpr,
    K_BITS: tl.constexpr, V_BITS: tl.constexpr,
    INLINE_REL: tl.constexpr, RING: tl.constexpr, HAS_HOST: tl.constexpr,
):
    """Split-K flash decoding in Hadamard space for asymmetric K/V Lloyd-Max caches."""
    kvh = tl.program_id(0)
    sp = tl.program_id(1)
    scale = scale.to(tl.float32)
    pos = tl.load(POS).to(tl.int32)
    r = tl.arange(0, R_PAD)
    r_ok = r < N_REP
    heads = kvh * N_REP + r
    d = tl.arange(0, D)
    rht_s = tl.load(RHT_S + d).to(tl.float32)
    q = tl.load(Q + heads[:, None] * D + d[None, :], mask=r_ok[:, None], other=0.0).to(tl.float32)
    q = _fwht_2d(q * rht_s[None, :], R_PAD, D)
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(pos - (WINDOW - 1), 0)
    n_blocks = tl.cdiv(pos + 1 - lo, BLOCK_K)
    per = tl.cdiv(n_blocks, NSPLIT)
    b0 = sp * per
    b1 = tl.minimum(b0 + per, n_blocks)
    if sp == 0:
        m_i = tl.load(SINK + heads, mask=r_ok, other=0.0)
        l_i = tl.full((R_PAD,), 1.0, tl.float32)
    else:
        m_i = tl.full((R_PAD,), -1.0e30, tl.float32)
        l_i = tl.zeros((R_PAD,), tl.float32)
    acc = tl.zeros((R_PAD, D), tl.float32)
    if INLINE_REL:
        kr = tl.arange(0, D_REL)
        relq = tl.load(REL + heads[:, None] * D_REL + kr[None, :], mask=r_ok[:, None], other=0.0)
    for blk in range(b0, b1):
        kk = lo + blk * BLOCK_K + tl.arange(0, BLOCK_K)
        dist = pos - kk
        ok = dist >= 0
        k = _load_lm_tile(
            K_BUF, K_SC, K_HOST, K_SC_HOST, K_LUT, kvh, kk, ok,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            stride_hkb_h, stride_hkb_t, stride_hks_h, stride_hks_t,
            KV_CAP, VRAM_CELLS, D=D, BK=BLOCK_K, BITS=K_BITS, RING=RING, HAS_HOST=HAS_HOST,
        )
        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
        in_rel = ok & (dist < REL_EXT)
        if INLINE_REL:
            pj = tl.load(PROJ + kr[:, None] * REL_EXT + tl.where(in_rel, dist, 0)[None, :], mask=in_rel[None, :], other=0.0)
            b = tl.where(in_rel[None, :], tl.sum(relq[:, :, None] * pj[None, :, :], axis=1), 0.0)
        else:
            b = tl.load(REL + heads[:, None] * REL_EXT + tl.where(in_rel, dist, 0)[None, :], mask=r_ok[:, None] & in_rel[None, :], other=0.0)
        s = tl.where(ok[None, :], s + b, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = _load_lm_tile(
            V_BUF, V_SC, V_HOST, V_SC_HOST, V_LUT, kvh, kk, ok,
            stride_vb_h, stride_vb_t, stride_vs_h, stride_vs_t,
            stride_hvb_h, stride_hvb_t, stride_hvs_h, stride_hvs_t,
            KV_CAP, VRAM_CELLS, D=D, BK=BLOCK_K, BITS=V_BITS, RING=RING, HAS_HOST=HAS_HOST,
        )
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new
    o = (kvh * NSPLIT + sp) * R_PAD + r
    tl.store(PM + o, m_i)
    tl.store(PL + o, l_i)
    tl.store(PACC + o[:, None] * D + d[None, :], acc)


@triton.jit
def _decode_attn_lm_merge_kernel(
    PM, PL, PACC, RHT_S, OUT,
    N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, NSPLIT: tl.constexpr,
):
    kvh = tl.program_id(0)
    r = tl.program_id(1)
    sp = tl.arange(0, NSPLIT)
    o = (kvh * NSPLIT + sp) * R_PAD + r
    m = tl.load(PM + o)
    l = tl.load(PL + o)
    mx = tl.max(m, axis=0)
    w = tl.exp(m - mx)
    d = tl.arange(0, D)
    acc_rot = tl.sum(tl.load(PACC + o[:, None] * D + d[None, :]) * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    if r < N_REP:
        rht_s = tl.load(RHT_S + d).to(tl.float32)
        out = _fwht(acc_rot, D) * rht_s
        tl.store(OUT + (kvh * N_REP + r) * D + d, out)


def _prepare_lm_args(
    k_buf, k_sc, v_buf, v_sc,
    k_bits: int, v_bits: int, rht_signs,
    k_host, k_sc_host, v_host, v_sc_host, vram_cells: int | None,
    head_dim: int, device,
):
    if k_bits not in (2, 3, 4) or v_bits not in (1, 2, 3, 4):
        raise ValueError(f"k_bits must be in (2, 3, 4) and v_bits in (1, 2, 3, 4), got ({k_bits}, {v_bits})")
    signs = default_rht_signs(head_dim, device) if rht_signs is None else rht_signs.float().contiguous()
    k_lut = lm_levels_tensor(k_bits, device)
    v_lut = lm_levels_tensor(v_bits, device)
    has_any_host = any(x is not None for x in (k_host, k_sc_host, v_host, v_sc_host))
    has_host = has_any_host and vram_cells is not None
    if has_any_host and not has_host:
        raise ValueError("vram_cells is required when host KV buffers are provided")
    if has_host and any(x is None for x in (k_host, k_sc_host, v_host, v_sc_host)):
        raise ValueError("k_host, k_sc_host, v_host, and v_sc_host must all be provided together")
    hk_buf = k_host if has_host else k_buf
    hk_sc = k_sc_host if has_host else k_sc
    hv_buf = v_host if has_host else v_buf
    hv_sc = v_sc_host if has_host else v_sc
    kv_cap = int(vram_cells + k_host.shape[1]) if has_host else int(k_buf.shape[1])
    v_cells = int(vram_cells) if has_host else kv_cap
    return signs, k_lut, v_lut, has_host, hk_buf, hk_sc, hv_buf, hv_sc, kv_cap, v_cells


def decode_attention_lm(
    q, k_buf, k_sc, v_buf, v_sc, rel, sink, pos, window: int, rel_extent: int,
    block_k: int = 32, nsplit: int = 16, proj=None,
    *,
    k_bits: int = 4,
    v_bits: int = 4,
    rht_signs=None,
    ring: bool = False,
    k_host=None,
    k_sc_host=None,
    v_host=None,
    v_sc_host=None,
    vram_cells: int | None = None,
):
    """Split-K flash decoding over separate Hadamard Lloyd-Max K and V buffers (CUDA-graph-capturable)."""
    H, D = q.shape
    H_kv = k_buf.shape[0]
    n_rep = H // H_kv
    R = triton.next_power_of_2(n_rep)
    dev = q.device
    signs, k_lut, v_lut, has_host, hk_buf, hk_sc, hv_buf, hv_sc, kv_cap, v_cells = _prepare_lm_args(
        k_buf, k_sc, v_buf, v_sc, k_bits, v_bits, rht_signs,
        k_host, k_sc_host, v_host, v_sc_host, vram_cells, D, dev,
    )
    pm = torch.empty(H_kv * nsplit * R, device=dev)
    pl = torch.empty_like(pm)
    pacc = torch.empty(H_kv * nsplit * R, D, device=dev)
    out = torch.empty(H, D, device=dev)
    with torch.cuda.device(dev):
        _decode_attn_lm_split_kernel[(H_kv, nsplit)](
            q.float().contiguous(),
            k_buf, k_sc, hk_buf, hk_sc, k_lut,
            v_buf, v_sc, hv_buf, hv_sc, v_lut,
            signs, rel.float().contiguous(), sink.float().contiguous(), pos, pm, pl, pacc,
            proj if proj is not None else rel,
            k_buf.stride(0), k_buf.stride(1), k_sc.stride(0), k_sc.stride(1),
            hk_buf.stride(0), hk_buf.stride(1), hk_sc.stride(0), hk_sc.stride(1),
            v_buf.stride(0), v_buf.stride(1), v_sc.stride(0), v_sc.stride(1),
            hv_buf.stride(0), hv_buf.stride(1), hv_sc.stride(0), hv_sc.stride(1),
            kv_cap, v_cells, 1.0 / math.sqrt(D),
            N_REP=n_rep, R_PAD=R, D=D, REL_EXT=rel_extent, WINDOW=window, BLOCK_K=block_k, NSPLIT=nsplit,
            D_REL=rel.shape[-1] if proj is not None else 16,
            K_BITS=k_bits, V_BITS=v_bits,
            INLINE_REL=proj is not None, RING=ring, HAS_HOST=has_host,
        )
        _decode_attn_lm_merge_kernel[(H_kv, R)](
            pm, pl, pacc, signs, out, N_REP=n_rep, R_PAD=R, D=D, NSPLIT=nsplit,
        )
    return out


@triton.jit
def _prefill_flash_attn_lm_kernel(
    Q,
    K_BUF, K_SC, K_HOST, K_SC_HOST, K_LUT,
    V_BUF, V_SC, V_HOST, V_SC_HOST, V_LUT,
    RHT_S, REL, SINK, Q_POS, OUT,
    stride_q_t, stride_q_h,
    stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
    stride_hkb_h, stride_hkb_t, stride_hks_h, stride_hks_t,
    stride_vb_h, stride_vb_t, stride_vs_h, stride_vs_t,
    stride_hvb_h, stride_hvb_t, stride_hvs_h, stride_hvs_t,
    stride_rel_t, stride_rel_h,
    stride_sink_t, stride_sink_h,
    stride_o_t, stride_o_h,
    T, L, KV_CAP, VRAM_CELLS, scale,
    N_REP: tl.constexpr, D: tl.constexpr, REL_EXT: tl.constexpr, WINDOW: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
    K_BITS: tl.constexpr, V_BITS: tl.constexpr,
    RING: tl.constexpr, HAS_HOST: tl.constexpr,
):
    """Tiled FlashAttention-2 in Hadamard space (`BLOCK_Q=32, BLOCK_K=32, num_stages=1, num_warps=4` for Ada SMEM)."""
    h = tl.program_id(0)
    qb = tl.program_id(1)
    kvh = h // N_REP
    scale = scale.to(tl.float32)

    q_offs = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_ok = q_offs < T
    d = tl.arange(0, D)

    rht_s = tl.load(RHT_S + d).to(tl.float32)
    q = tl.load(Q + q_offs[:, None] * stride_q_t + h * stride_q_h + d[None, :], mask=q_ok[:, None], other=0.0).to(tl.float32)
    q = _fwht_2d(q * rht_s[None, :], BLOCK_Q, D)
    q_pos = tl.load(Q_POS + q_offs, mask=q_ok, other=0).to(tl.int32)
    m_i = tl.load(SINK + q_offs * stride_sink_t + h * stride_sink_h, mask=q_ok, other=0.0).to(tl.float32)
    l_i = tl.where(q_ok, 1.0, 0.0)
    acc = tl.zeros((BLOCK_Q, D), tl.float32)

    q_pos_first = tl.load(Q_POS + qb * BLOCK_Q).to(tl.int32)
    last_idx = tl.minimum((qb + 1) * BLOCK_Q - 1, T - 1)
    q_pos_last = tl.load(Q_POS + last_idx).to(tl.int32)
    k_lo = tl.maximum(q_pos_first - (WINDOW - 1), 0) if WINDOW > 0 else 0
    k_hi = tl.minimum(L, q_pos_last + 1)

    for k0 in range(k_lo, k_hi, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        k_valid = kk < k_hi
        k = _load_lm_tile(
            K_BUF, K_SC, K_HOST, K_SC_HOST, K_LUT, kvh, kk, k_valid,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            stride_hkb_h, stride_hkb_t, stride_hks_h, stride_hks_t,
            KV_CAP, VRAM_CELLS, D=D, BK=BLOCK_K, BITS=K_BITS, RING=RING, HAS_HOST=HAS_HOST,
        )
        s = tl.dot(q, tl.trans(k), input_precision="tf32x3") * scale
        dist = q_pos[:, None] - kk[None, :]
        ok = q_ok[:, None] & k_valid[None, :] & (dist >= 0)
        if WINDOW > 0:
            ok = ok & (dist < WINDOW)
        if q_pos_first - (k0 + BLOCK_K - 1) < REL_EXT:
            in_rel = ok & (dist < REL_EXT)
            safe_d = tl.where(in_rel, dist, 0)
            b = tl.load(
                REL + q_offs[:, None] * stride_rel_t + h * stride_rel_h + safe_d,
                mask=in_rel,
                other=0.0,
            ).to(tl.float32)
            s = s + b
        s = tl.where(ok, s, float("-inf"))
        m_tile = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(ok, tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = _load_lm_tile(
            V_BUF, V_SC, V_HOST, V_SC_HOST, V_LUT, kvh, kk, k_valid,
            stride_vb_h, stride_vb_t, stride_vs_h, stride_vs_t,
            stride_hvb_h, stride_hvb_t, stride_hvs_h, stride_hvs_t,
            KV_CAP, VRAM_CELLS, D=D, BK=BLOCK_K, BITS=V_BITS, RING=RING, HAS_HOST=HAS_HOST,
        )
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="tf32x3")
        m_i = m_new

    out_rot = acc / tl.where(q_ok, l_i, 1.0)[:, None]
    out = _fwht_2d(out_rot, BLOCK_Q, D) * rht_s[None, :]
    tl.store(OUT + q_offs[:, None] * stride_o_t + h * stride_o_h + d[None, :], out, mask=q_ok[:, None])


def prefill_attention_kv_lm(
    q, k_buf, k_sc, v_buf, v_sc, rel, sink, q_pos, L: int, window: int, rel_extent: int,
    *,
    k_bits: int = 4,
    v_bits: int = 4,
    rht_signs=None,
    ring: bool = False,
    k_host=None,
    k_sc_host=None,
    v_host=None,
    v_sc_host=None,
    vram_cells: int | None = None,
    block_q: int = 32,
    block_k: int = 32,
):
    """Tiled O(1)-memory FlashAttention-2 reading separate Hadamard Lloyd-Max K and V buffers."""
    T, H, D = q.shape
    H_kv = k_buf.shape[0]
    n_rep = H // H_kv
    signs, k_lut, v_lut, has_host, hk_buf, hk_sc, hv_buf, hv_sc, kv_cap, v_cells = _prepare_lm_args(
        k_buf, k_sc, v_buf, v_sc, k_bits, v_bits, rht_signs,
        k_host, k_sc_host, v_host, v_sc_host, vram_cells, D, q.device,
    )
    qf = q.float().contiguous()
    relf = rel.float().contiguous()
    sinkf = sink.float().contiguous()
    qpos_i32 = q_pos.to(torch.int32).contiguous()
    out = torch.empty(T, H, D, dtype=torch.float32, device=q.device)
    with torch.cuda.device(q.device):
        grid = (H, triton.cdiv(T, block_q))
        _prefill_flash_attn_lm_kernel[grid](
            qf,
            k_buf, k_sc, hk_buf, hk_sc, k_lut,
            v_buf, v_sc, hv_buf, hv_sc, v_lut,
            signs, relf, sinkf, qpos_i32, out,
            qf.stride(0), qf.stride(1),
            k_buf.stride(0), k_buf.stride(1), k_sc.stride(0), k_sc.stride(1),
            hk_buf.stride(0), hk_buf.stride(1), hk_sc.stride(0), hk_sc.stride(1),
            v_buf.stride(0), v_buf.stride(1), v_sc.stride(0), v_sc.stride(1),
            hv_buf.stride(0), hv_buf.stride(1), hv_sc.stride(0), hv_sc.stride(1),
            relf.stride(0), relf.stride(1),
            sinkf.stride(0), sinkf.stride(1),
            out.stride(0), out.stride(1),
            T, int(L), kv_cap, v_cells, 1.0 / math.sqrt(D),
            N_REP=n_rep, D=D, REL_EXT=rel_extent, WINDOW=window,
            BLOCK_Q=block_q, BLOCK_K=block_k,
            K_BITS=k_bits, V_BITS=v_bits,
            RING=ring, HAS_HOST=has_host,
            num_warps=4, num_stages=1,
        )
    return out


# ----------------------------------------------------------------------------- Two-Tier K2V1 + Q8_0 Offloading Kernels


@triton.jit(do_not_specialize=["L"])
def _k2_lookahead_stats_kernel(
    Q, K_BUF, K_SC, K_LUT, RHT_S,
    PM, PL,
    stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
    L, scale,
    N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr, NSPLIT: tl.constexpr,
):
    """Pass 1 of 2-layer-ahead K2 scoring: Split-K per-head `(m_h, l_h)` over VRAM `K2`."""
    kvh = tl.program_id(0)
    sp = tl.program_id(1)
    scale = scale.to(tl.float32)
    r = tl.arange(0, R_PAD)
    r_ok = r < N_REP
    heads = kvh * N_REP + r
    d = tl.arange(0, D)
    rht_s = tl.load(RHT_S + d).to(tl.float32)
    q = tl.load(Q + heads[:, None] * D + d[None, :], mask=r_ok[:, None], other=0.0).to(tl.float32)
    q = _fwht_2d(q * rht_s[None, :], R_PAD, D) * scale

    n_blocks = tl.cdiv(L, BLOCK_K)
    per = tl.cdiv(n_blocks, NSPLIT)
    b0 = sp * per
    b1 = tl.minimum(b0 + per, n_blocks)
    m_i = tl.full((R_PAD,), -1.0e30, tl.float32)
    l_i = tl.zeros((R_PAD,), tl.float32)
    for blk in range(b0, b1):
        kk = blk * BLOCK_K + tl.arange(0, BLOCK_K)
        ok = kk < L
        k = _load_lm_tile(
            K_BUF, K_SC, K_BUF, K_SC, K_LUT, kvh, kk, ok,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            L, L, D=D, BK=BLOCK_K, BITS=2, RING=False, HAS_HOST=False,
        )
        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2)
        s = tl.where(ok[None, :], s, float("-inf"))
        m_tile = tl.max(s, axis=1)
        has_any = m_tile > -1.0e20
        m_new = tl.where(has_any, tl.maximum(m_i, m_tile), m_i)
        alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
        p = tl.where(ok[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    o = (kvh * NSPLIT + sp) * R_PAD + r
    tl.store(PM + o, m_i)
    tl.store(PL + o, l_i)


@triton.jit(do_not_specialize=["L"])
def _k2_lookahead_pos_prob_kernel(
    Q_ROT, K_BUF, K_SC, K_LUT, HEAD_M, HEAD_INV_L, POS_PROB,
    stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
    L,
    H_KV: tl.constexpr, N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Pass 2 of 2-layer-ahead K2 scoring: per-position `max_h exp(s_h - m_h) / l_h` across all heads."""
    blk = tl.program_id(0)
    kk = blk * BLOCK_K + tl.arange(0, BLOCK_K)
    ok = kk < L
    d = tl.arange(0, D)
    r = tl.arange(0, R_PAD)
    r_ok = r < N_REP
    best = tl.zeros((BLOCK_K,), tl.float32)
    for kvh in range(H_KV):
        heads = kvh * N_REP + r
        q = tl.load(Q_ROT + heads[:, None] * D + d[None, :], mask=r_ok[:, None], other=0.0).to(tl.float32)
        hm = tl.load(HEAD_M + heads, mask=r_ok, other=0.0).to(tl.float32)
        hil = tl.load(HEAD_INV_L + heads, mask=r_ok, other=0.0).to(tl.float32)
        k = _load_lm_tile(
            K_BUF, K_SC, K_BUF, K_SC, K_LUT, kvh, kk, ok,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            L, L, D=D, BK=BLOCK_K, BITS=2, RING=False, HAS_HOST=False,
        )
        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2)
        p = tl.where(r_ok[:, None] & ok[None, :], tl.exp(s - hm[:, None]) * hil[:, None], 0.0)
        best = tl.maximum(best, tl.max(p, axis=0))
    tl.store(POS_PROB + kk, best, mask=ok)


def k2_lookahead_prob_score(
    q_approx: torch.Tensor,
    k2_buf: torch.Tensor,
    k2_sc: torch.Tensor,
    L: int,
    *,
    rht_signs: torch.Tensor | None = None,
    block_k: int = 32,
) -> torch.Tensor:
    """Fast `K2`-only lookahead scoring returning `float32[L]` max-over-heads softmax probability."""
    dev = q_approx.device
    if L <= 0:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    H, D = q_approx.shape
    H_kv = k2_buf.shape[0]
    n_rep = H // H_kv
    R = triton.next_power_of_2(n_rep)
    signs = default_rht_signs(D, dev) if rht_signs is None else rht_signs.float().contiguous()
    k_lut = lm_levels_tensor(2, dev)
    nsplit = 4 if L < 2048 else (16 if L < 32768 else 32)
    pm = torch.empty(H_kv * nsplit * R, dtype=torch.float32, device=dev)
    pl = torch.empty_like(pm)
    scale = 1.0 / math.sqrt(D)
    with torch.cuda.device(dev):
        _k2_lookahead_stats_kernel[(H_kv, nsplit)](
            q_approx.float().contiguous(), k2_buf, k2_sc, k_lut, signs,
            pm, pl,
            k2_buf.stride(0), k2_buf.stride(1), k2_sc.stride(0), k2_sc.stride(1),
            L, scale,
            N_REP=n_rep, R_PAD=R, D=D, BLOCK_K=block_k, NSPLIT=nsplit,
        )
        pm3 = pm.view(H_kv, nsplit, R)[:, :, :n_rep].permute(0, 2, 1).reshape(H, nsplit)
        pl3 = pl.view(H_kv, nsplit, R)[:, :, :n_rep].permute(0, 2, 1).reshape(H, nsplit)
        valid = pl3 > 0.0
        head_m = torch.where(valid, pm3, torch.full_like(pm3, -1e30)).max(dim=1).values
        head_l = torch.where(valid, pl3 * torch.exp(pm3 - head_m[:, None]), torch.zeros_like(pl3)).sum(dim=1)
        head_inv_l = 1.0 / head_l.clamp(min=1e-30)
        from .conv import rht_fwd

        q_rot = (rht_fwd(q_approx.float(), signs) * scale).contiguous()
        pos_prob = torch.empty(L, dtype=torch.float32, device=dev)
        _k2_lookahead_pos_prob_kernel[(triton.cdiv(L, block_k),)](
            q_rot, k2_buf, k2_sc, k_lut, head_m, head_inv_l, pos_prob,
            k2_buf.stride(0), k2_buf.stride(1), k2_sc.stride(0), k2_sc.stride(1),
            L,
            H_KV=H_kv, N_REP=n_rep, R_PAD=R, D=D, BLOCK_K=block_k,
        )
    return pos_prob


@triton.jit
def _prefill_flash_attn_q8_slab_kernel(
    Q, SLAB_KV, SLAB_SC, REL, Q_POS,
    OUT_M, OUT_L, OUT_O,
    stride_q_t, stride_q_h,
    stride_kv_t, stride_kv_s, stride_kv_h,
    stride_sc_t, stride_sc_s, stride_sc_h,
    stride_rel_t, stride_rel_h,
    stride_o_t, stride_o_h,
    T, SLAB_LEN, SLAB_START, scale,
    H_TOT: tl.constexpr, N_REP: tl.constexpr, D: tl.constexpr, REL_EXT: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Tiled FA2 over ONE token-major `q8_0` slab `[SLAB_LEN, 2, H_kv, D]`, outputting unnormalized `(m, l, o)`."""
    h = tl.program_id(0)
    qb = tl.program_id(1)
    kvh = h // N_REP
    scale = scale.to(tl.float32)

    q_offs = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_ok = q_offs < T
    d = tl.arange(0, D)
    n_groups: tl.constexpr = D // 32
    g_idx = tl.arange(0, n_groups)

    q = tl.load(Q + q_offs[:, None] * stride_q_t + h * stride_q_h + d[None, :], mask=q_ok[:, None], other=0.0).to(tl.float16)
    q_pos = tl.load(Q_POS + q_offs, mask=q_ok, other=0).to(tl.int32)
    m_i = tl.full((BLOCK_Q,), -1.0e30, tl.float32)
    l_i = tl.zeros((BLOCK_Q,), tl.float32)
    acc = tl.zeros((BLOCK_Q, D), tl.float32)

    q_pos_first = tl.load(Q_POS + qb * BLOCK_Q).to(tl.int32)
    last_idx = tl.minimum((qb + 1) * BLOCK_Q - 1, T - 1)
    q_pos_last = tl.load(Q_POS + last_idx).to(tl.int32)
    k_hi = tl.minimum(SLAB_LEN, tl.maximum(q_pos_last - SLAB_START + 1, 0))

    for k0 in range(0, k_hi, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        k_valid = kk < k_hi
        kk64 = tl.where(k_valid, kk, 0).to(tl.int64)
        kq = tl.load(
            SLAB_KV + kk64[:, None] * stride_kv_t + 0 * stride_kv_s + kvh * stride_kv_h + d[None, :],
            mask=k_valid[:, None], other=0,
        ).to(tl.float16)
        ksc = tl.load(
            SLAB_SC + kk64[:, None] * stride_sc_t + 0 * stride_sc_s + kvh * stride_sc_h + g_idx[None, :],
            mask=k_valid[:, None], other=0.0,
        ).to(tl.float16)
        k = tl.reshape(tl.reshape(kq, (BLOCK_K, n_groups, 32)) * ksc[:, :, None], (BLOCK_K, D))

        s = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        abs_k = SLAB_START + kk
        dist = q_pos[:, None] - abs_k[None, :]
        ok = q_ok[:, None] & k_valid[None, :] & (dist >= 0)
        if q_pos_first - (SLAB_START + k0 + BLOCK_K - 1) < REL_EXT:
            in_rel = ok & (dist < REL_EXT)
            safe_d = tl.where(in_rel, dist, 0)
            b = tl.load(
                REL + q_offs[:, None] * stride_rel_t + h * stride_rel_h + safe_d,
                mask=in_rel, other=0.0,
            ).to(tl.float32)
            s = s + b
        s = tl.where(ok, s, float("-inf"))
        m_tile = tl.max(s, axis=1)
        has_any = m_tile > -1.0e20
        m_new = tl.where(has_any, tl.maximum(m_i, m_tile), m_i)
        alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
        p = tl.where(ok, tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        vq = tl.load(
            SLAB_KV + kk64[:, None] * stride_kv_t + 1 * stride_kv_s + kvh * stride_kv_h + d[None, :],
            mask=k_valid[:, None], other=0,
        ).to(tl.float16)
        vsc = tl.load(
            SLAB_SC + kk64[:, None] * stride_sc_t + 1 * stride_sc_s + kvh * stride_sc_h + g_idx[None, :],
            mask=k_valid[:, None], other=0.0,
        ).to(tl.float16)
        v = tl.reshape(tl.reshape(vq, (BLOCK_K, n_groups, 32)) * vsc[:, :, None], (BLOCK_K, D))

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v).to(tl.float32)
        m_i = m_new

    tl.store(OUT_M + q_offs * H_TOT + h, m_i, mask=q_ok)
    tl.store(OUT_L + q_offs * H_TOT + h, l_i, mask=q_ok)
    tl.store(OUT_O + q_offs[:, None] * stride_o_t + h * stride_o_h + d[None, :], acc, mask=q_ok[:, None])


def prefill_attention_q8_slab_online(
    q: torch.Tensor,
    slab_kv: torch.Tensor,
    slab_sc: torch.Tensor,
    rel: torch.Tensor,
    q_pos: torch.Tensor,
    slab_len: int,
    slab_start: int,
    rel_extent: int,
    *,
    block_q: int = 32,
    block_k: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `q8_0` FA2 over ONE token-major slab `[slab_len, 2, H_kv, D]`, returning `(m, l, o)`."""
    T, H, D = q.shape
    H_kv = slab_kv.shape[2]
    n_rep = H // H_kv
    dev = q.device
    qf = q.float().contiguous()
    relf = rel.float().contiguous()
    out_m = torch.empty((T, H), dtype=torch.float32, device=dev)
    out_l = torch.empty((T, H), dtype=torch.float32, device=dev)
    out_o = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    with torch.cuda.device(dev):
        _prefill_flash_attn_q8_slab_kernel[(H, triton.cdiv(T, block_q))](
            qf, slab_kv, slab_sc, relf, q_pos.contiguous(),
            out_m, out_l, out_o,
            qf.stride(0), qf.stride(1),
            slab_kv.stride(0), slab_kv.stride(1), slab_kv.stride(2),
            slab_sc.stride(0), slab_sc.stride(1), slab_sc.stride(2),
            relf.stride(0), relf.stride(1),
            out_o.stride(0), out_o.stride(1),
            T, int(slab_len), int(slab_start), 1.0 / math.sqrt(D),
            H_TOT=H, N_REP=n_rep, D=D, REL_EXT=rel_extent,
            BLOCK_Q=block_q, BLOCK_K=block_k,
            num_stages=1, num_warps=4,
        )
    return out_m, out_l, out_o


def merge_q8_prefill_slabs_cuda(
    slabs: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sink: torch.Tensor,
) -> torch.Tensor:
    """Merge online `(m, l, o)` outputs from streamed `q8_0` prefill slabs with learned `sink [T, H]`."""
    # Start with the learned sink and fold in each partial softmax as it
    # arrives. Retaining every [T, heads, dim] partial costs 24 MiB/slab at 2K.
    m_all = sink.float()
    l_all = torch.ones_like(m_all)
    o_all = None
    for ms, ls, os_t in slabs:
        new_max = torch.maximum(m_all, torch.where(ls > 0.0, ms, -1e30))
        old = torch.exp(m_all - new_max)
        sc = torch.where(ls > 0.0, torch.exp(ms - new_max), 0.0)
        l_all = l_all * old + ls * sc
        if o_all is None:
            o_all = os_t * sc[:, :, None]
        else:
            o_all.mul_(old[:, :, None]).addcmul_(os_t, sc[:, :, None])
        m_all = new_max
    return o_all / l_all[:, :, None]


@triton.jit(do_not_specialize=["N_LRU", "KV_LEN"])
def _k2v1_lru_exact_split_kernel(
    Q, LRU_KV, LRU_SC, LRU_POS,
    REL, PROJ, BASE_POS, TREE_DEPTH, TREE_ANC,
    PM, PL, PACC,
    stride_q_t, stride_q_h,
    stride_kv_t, stride_kv_s, stride_kv_h,
    stride_sc_t, stride_sc_s, stride_sc_h,
    stride_rel_t, stride_rel_h,
    N_LRU, KV_LEN, T, scale,
    H_KV: tl.constexpr, N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, REL_EXT: tl.constexpr,
    D_REL: tl.constexpr, BLOCK_K: tl.constexpr, NSPLIT: tl.constexpr,
    INLINE_REL: tl.constexpr, HAS_TREE: tl.constexpr,
):
    """Split-K exact `q8_0` attention over resident VRAM LRU slots `[0, N_LRU)` for `T >= 1`."""
    kvh = tl.program_id(0)
    sp = tl.program_id(1)
    t = tl.program_id(2)
    scale = scale.to(tl.float32)
    base_pos = tl.load(BASE_POS).to(tl.int32)
    t_depth = tl.load(TREE_DEPTH + t).to(tl.int32) if HAS_TREE else t
    q_pos = base_pos + t_depth
    kv_base = KV_LEN - T
    anc_mask = tl.load(TREE_ANC + t).to(tl.int32) if HAS_TREE else 0

    r = tl.arange(0, R_PAD)
    r_ok = r < N_REP
    heads = kvh * N_REP + r
    d = tl.arange(0, D)
    n_groups: tl.constexpr = D // 32
    g_idx = tl.arange(0, n_groups)

    q = tl.load(Q + t * stride_q_t + heads[:, None] * stride_q_h + d[None, :], mask=r_ok[:, None], other=0.0).to(tl.float32)
    if INLINE_REL:
        kr = tl.arange(0, D_REL)
        relq = tl.load(REL + t * stride_rel_t + heads[:, None] * stride_rel_h + kr[None, :], mask=r_ok[:, None], other=0.0).to(tl.float32)

    n_blocks = tl.cdiv(N_LRU, BLOCK_K)
    per = tl.cdiv(n_blocks, NSPLIT)
    b0 = sp * per
    b1 = tl.minimum(b0 + per, n_blocks)

    m_i = tl.full((R_PAD,), -1.0e30, tl.float32)
    l_i = tl.zeros((R_PAD,), tl.float32)
    acc = tl.zeros((R_PAD, D), tl.float32)

    for blk in range(b0, b1):
        sl = blk * BLOCK_K + tl.arange(0, BLOCK_K)
        sl_ok = sl < N_LRU
        pos = tl.load(LRU_POS + sl, mask=sl_ok, other=-1).to(tl.int32)
        in_range = sl_ok & (pos >= 0) & (pos < KV_LEN)
        if HAS_TREE:
            is_new = pos >= kv_base
            u = tl.where(is_new, pos - kv_base, 0)
            u_ok = ((anc_mask >> u) & 1) != 0
            u_depth = tl.load(TREE_DEPTH + u, mask=in_range & is_new, other=0).to(tl.int32)
            dist = tl.where(is_new, t_depth - u_depth, q_pos - pos)
            ok = in_range & tl.where(is_new, u_ok, True)
        else:
            dist = q_pos - pos
            ok = in_range & (dist >= 0)

        sl64 = tl.where(ok, sl, 0).to(tl.int64)
        kq = tl.load(
            LRU_KV + sl64[:, None] * stride_kv_t + 0 * stride_kv_s + kvh * stride_kv_h + d[None, :],
            mask=ok[:, None], other=0,
        ).to(tl.float32)
        ksc = tl.load(
            LRU_SC + sl64[:, None] * stride_sc_t + 0 * stride_sc_s + kvh * stride_sc_h + g_idx[None, :],
            mask=ok[:, None], other=0.0,
        ).to(tl.float32)
        k = tl.reshape(tl.reshape(kq, (BLOCK_K, n_groups, 32)) * ksc[:, :, None], (BLOCK_K, D))

        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
        in_rel = ok & (dist < REL_EXT) & (dist >= 0)
        if INLINE_REL:
            pj = tl.load(PROJ + kr[:, None] * REL_EXT + tl.where(in_rel, dist, 0)[None, :], mask=in_rel[None, :], other=0.0)
            b = tl.where(in_rel[None, :], tl.sum(relq[:, :, None] * pj[None, :, :], axis=1), 0.0)
        else:
            b = tl.load(REL + t * stride_rel_t + heads[:, None] * stride_rel_h + tl.where(in_rel, dist, 0)[None, :], mask=r_ok[:, None] & in_rel[None, :], other=0.0)
        s = tl.where(ok[None, :], s + b, float("-inf"))
        m_tile = tl.max(s, axis=1)
        has_any = m_tile > -1.0e20
        m_new = tl.where(has_any, tl.maximum(m_i, m_tile), m_i)
        alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
        p = tl.where(ok[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        vq = tl.load(
            LRU_KV + sl64[:, None] * stride_kv_t + 1 * stride_kv_s + kvh * stride_kv_h + d[None, :],
            mask=ok[:, None], other=0,
        ).to(tl.float32)
        vsc = tl.load(
            LRU_SC + sl64[:, None] * stride_sc_t + 1 * stride_sc_s + kvh * stride_sc_h + g_idx[None, :],
            mask=ok[:, None], other=0.0,
        ).to(tl.float32)
        v = tl.reshape(tl.reshape(vq, (BLOCK_K, n_groups, 32)) * vsc[:, :, None], (BLOCK_K, D))
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new

    o = ((t * H_KV + kvh) * NSPLIT + sp) * R_PAD + r
    tl.store(PM + o, m_i)
    tl.store(PL + o, l_i)
    tl.store(PACC + o[:, None] * D + d[None, :], acc)


@triton.jit(do_not_specialize=["KV_LEN"])
def _k2v1_tail_split_kernel(
    Q, K_BUF, K_SC, K_LUT, V_BUF, V_SC, V_LUT, RHT_S, POS_TO_LRU,
    REL, PROJ, BASE_POS, TREE_DEPTH, TREE_ANC,
    PM, PL, PACC,
    stride_q_t, stride_q_h,
    stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
    stride_vb_h, stride_vb_t, stride_vs_h, stride_vs_t,
    stride_rel_t, stride_rel_h,
    KV_LEN, T, scale,
    H_KV: tl.constexpr, N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, REL_EXT: tl.constexpr,
    D_REL: tl.constexpr, BLOCK_K: tl.constexpr, NSPLIT: tl.constexpr,
    INLINE_REL: tl.constexpr, HAS_TREE: tl.constexpr,
):
    """Split-K compressed `K2V1` tail over `[0, KV_LEN)` skipping all resident positions (`pos_to_lru[j] >= 0`)."""
    kvh = tl.program_id(0)
    sp = tl.program_id(1)
    t = tl.program_id(2)
    scale = scale.to(tl.float32)
    base_pos = tl.load(BASE_POS).to(tl.int32)
    t_depth = tl.load(TREE_DEPTH + t).to(tl.int32) if HAS_TREE else t
    q_pos = base_pos + t_depth
    kv_base = KV_LEN - T
    anc_mask = tl.load(TREE_ANC + t).to(tl.int32) if HAS_TREE else 0

    r = tl.arange(0, R_PAD)
    r_ok = r < N_REP
    heads = kvh * N_REP + r
    d = tl.arange(0, D)
    rht_s = tl.load(RHT_S + d).to(tl.float32)
    q = tl.load(Q + t * stride_q_t + heads[:, None] * stride_q_h + d[None, :], mask=r_ok[:, None], other=0.0).to(tl.float32)
    q = _fwht_2d(q * rht_s[None, :], R_PAD, D)
    if INLINE_REL:
        kr = tl.arange(0, D_REL)
        relq = tl.load(REL + t * stride_rel_t + heads[:, None] * stride_rel_h + kr[None, :], mask=r_ok[:, None], other=0.0).to(tl.float32)

    n_blocks = tl.cdiv(KV_LEN, BLOCK_K)
    per = tl.cdiv(n_blocks, NSPLIT)
    b0 = sp * per
    b1 = tl.minimum(b0 + per, n_blocks)

    m_i = tl.full((R_PAD,), -1.0e30, tl.float32)
    l_i = tl.zeros((R_PAD,), tl.float32)
    acc = tl.zeros((R_PAD, D), tl.float32)

    for blk in range(b0, b1):
        kk = blk * BLOCK_K + tl.arange(0, BLOCK_K)
        in_range = kk < KV_LEN
        lru_id = tl.load(POS_TO_LRU + kk, mask=in_range, other=0).to(tl.int32)
        is_tail = in_range & (lru_id < 0)
        if HAS_TREE:
            is_new = kk >= kv_base
            u = tl.where(is_new, kk - kv_base, 0)
            u_ok = ((anc_mask >> u) & 1) != 0
            u_depth = tl.load(TREE_DEPTH + u, mask=is_tail & is_new, other=0).to(tl.int32)
            dist = tl.where(is_new, t_depth - u_depth, q_pos - kk)
            ok = is_tail & tl.where(is_new, u_ok, True)
        else:
            dist = q_pos - kk
            ok = is_tail & (dist >= 0)

        k = _load_lm_tile(
            K_BUF, K_SC, K_BUF, K_SC, K_LUT, kvh, kk, ok,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            stride_kb_h, stride_kb_t, stride_ks_h, stride_ks_t,
            KV_LEN, KV_LEN, D=D, BK=BLOCK_K, BITS=2, RING=False, HAS_HOST=False,
        )
        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
        in_rel = ok & (dist < REL_EXT) & (dist >= 0)
        if INLINE_REL:
            pj = tl.load(PROJ + kr[:, None] * REL_EXT + tl.where(in_rel, dist, 0)[None, :], mask=in_rel[None, :], other=0.0)
            b = tl.where(in_rel[None, :], tl.sum(relq[:, :, None] * pj[None, :, :], axis=1), 0.0)
        else:
            b = tl.load(REL + t * stride_rel_t + heads[:, None] * stride_rel_h + tl.where(in_rel, dist, 0)[None, :], mask=r_ok[:, None] & in_rel[None, :], other=0.0)
        s = tl.where(ok[None, :], s + b, float("-inf"))
        m_tile = tl.max(s, axis=1)
        has_any = m_tile > -1.0e20
        m_new = tl.where(has_any, tl.maximum(m_i, m_tile), m_i)
        alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
        p = tl.where(ok[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = _load_lm_tile(
            V_BUF, V_SC, V_BUF, V_SC, V_LUT, kvh, kk, ok,
            stride_vb_h, stride_vb_t, stride_vs_h, stride_vs_t,
            stride_vb_h, stride_vb_t, stride_vs_h, stride_vs_t,
            KV_LEN, KV_LEN, D=D, BK=BLOCK_K, BITS=1, RING=False, HAS_HOST=False,
        )
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new

    o = ((t * H_KV + kvh) * NSPLIT + sp) * R_PAD + r
    tl.store(PM + o, m_i)
    tl.store(PL + o, l_i)
    tl.store(PACC + o[:, None] * D + d[None, :], acc)


@triton.jit
def _k2v1_twotier_merge_kernel(
    EM, EL, EACC,
    TM, TL, TACC,
    SINK, RHT_S, OUT,
    stride_s_t, stride_o_t,
    H_KV: tl.constexpr, N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr,
    NSPLIT_E: tl.constexpr, NSPLIT_T: tl.constexpr, HAS_TAIL: tl.constexpr,
):
    """Merge exact-LRU Q8 splits + (optional) un-rotated K2V1 tail splits + learned sink in log-sum-exp."""
    kvh = tl.program_id(0)
    r = tl.program_id(1)
    t = tl.program_id(2)
    if r >= N_REP:
        return
    h = kvh * N_REP + r
    d = tl.arange(0, D)

    sp_e = tl.arange(0, NSPLIT_E)
    oe = ((t * H_KV + kvh) * NSPLIT_E + sp_e) * R_PAD + r
    em = tl.load(EM + oe)
    el = tl.load(EL + oe)
    e_ok = el > 0.0
    em_max = tl.max(tl.where(e_ok, em, -1.0e30), axis=0)
    ew = tl.where(e_ok, tl.exp(em - em_max), 0.0)
    el_sum = tl.sum(el * ew, axis=0)
    eacc = tl.sum(tl.load(EACC + oe[:, None] * D + d[None, :]) * ew[:, None], axis=0)

    tm_max = tl.full((), -1.0e30, tl.float32)
    tl_sum = tl.full((), 0.0, tl.float32)
    tacc_unrot = tl.zeros((D,), tl.float32)
    if HAS_TAIL:
        sp_t = tl.arange(0, NSPLIT_T)
        ot = ((t * H_KV + kvh) * NSPLIT_T + sp_t) * R_PAD + r
        tm = tl.load(TM + ot)
        tll = tl.load(TL + ot)
        t_ok = tll > 0.0
        tm_max = tl.max(tl.where(t_ok, tm, -1.0e30), axis=0)
        tw = tl.where(t_ok, tl.exp(tm - tm_max), 0.0)
        tl_sum = tl.sum(tll * tw, axis=0)
        tacc_rot = tl.sum(tl.load(TACC + ot[:, None] * D + d[None, :]) * tw[:, None], axis=0)
        rht_s = tl.load(RHT_S + d).to(tl.float32)
        tacc_unrot = _fwht(tacc_rot, D) * rht_s

    sk = tl.load(SINK + t * stride_s_t + h).to(tl.float32)
    m_all = sk
    m_all = tl.where(el_sum > 0.0, tl.maximum(m_all, em_max), m_all)
    m_all = tl.where(tl_sum > 0.0, tl.maximum(m_all, tm_max), m_all)
    l_all = tl.exp(sk - m_all)
    acc_all = tl.zeros((D,), tl.float32)
    sc_e = tl.where(el_sum > 0.0, tl.exp(em_max - m_all), 0.0)
    l_all = l_all + el_sum * sc_e
    acc_all = acc_all + eacc * sc_e
    sc_t = tl.where(tl_sum > 0.0, tl.exp(tm_max - m_all), 0.0)
    l_all = l_all + tl_sum * sc_t
    acc_all = acc_all + tacc_unrot * sc_t

    tl.store(OUT + t * stride_o_t + h * D + d, acc_all / l_all)


def decode_attention_k2v1_twotier(
    q: torch.Tensor,
    lru_kv: torch.Tensor,
    lru_sc: torch.Tensor,
    lru_pos: torch.Tensor,
    n_lru: int,
    k2_buf: torch.Tensor,
    k2_sc: torch.Tensor,
    v1_buf: torch.Tensor,
    v1_sc: torch.Tensor,
    pos_to_lru: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    base_pos: torch.Tensor,
    kv_len: int,
    rel_extent: int,
    *,
    proj: torch.Tensor | None = None,
    rht_signs: torch.Tensor | None = None,
    tree_depth: torch.Tensor | None = None,
    tree_anc: torch.Tensor | None = None,
    block_k: int = 32,
) -> torch.Tensor:
    """Two-tier Exact-LRU (`q8_0`) + Compressed-Tail (`K2V1`) attention for `T=1` decode or `T=2..8` spec/tree verify."""
    single = q.ndim == 2
    if single:
        q = q[None]
        rel = rel[None]
        sink = sink[None]
    T, H, D = q.shape
    H_kv = lru_kv.shape[2]
    n_rep = H // H_kv
    R = triton.next_power_of_2(n_rep)
    dev = q.device
    qf = q.float().contiguous()
    relf = rel.float().contiguous()
    sinkf = sink.float().contiguous()
    signs = default_rht_signs(D, dev) if rht_signs is None else rht_signs.float().contiguous()
    k_lut = lm_levels_tensor(2, dev)
    v_lut = lm_levels_tensor(1, dev)
    has_tree = tree_depth is not None and tree_anc is not None
    td = tree_depth.to(torch.int32).contiguous() if has_tree else base_pos
    ta = tree_anc.to(torch.int32).contiguous() if has_tree else base_pos
    scale = 1.0 / math.sqrt(D)
    inline_rel = proj is not None
    d_rel = relf.shape[-1] if inline_rel else 16
    proj_t = proj if inline_rel else relf

    nsplit_e = 4 if n_lru < 512 else (8 if n_lru < 2048 else 16)
    em = torch.empty((T, H_kv, nsplit_e, R), dtype=torch.float32, device=dev)
    el = torch.empty_like(em)
    eacc = torch.empty((T, H_kv, nsplit_e, R, D), dtype=torch.float32, device=dev)

    has_tail = kv_len > n_lru
    nsplit_t = (4 if kv_len < 4096 else (16 if kv_len < 32768 else 32)) if has_tail else 1
    tm = torch.empty((T, H_kv, nsplit_t, R), dtype=torch.float32, device=dev)
    tll = torch.empty_like(tm)
    tacc = torch.empty((T, H_kv, nsplit_t, R, D), dtype=torch.float32, device=dev)
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)

    with torch.cuda.device(dev):
        _k2v1_lru_exact_split_kernel[(H_kv, nsplit_e, T)](
            qf, lru_kv, lru_sc, lru_pos,
            relf, proj_t, base_pos, td, ta,
            em, el, eacc,
            qf.stride(0), qf.stride(1),
            lru_kv.stride(0), lru_kv.stride(1), lru_kv.stride(2),
            lru_sc.stride(0), lru_sc.stride(1), lru_sc.stride(2),
            relf.stride(0), relf.stride(1),
            int(n_lru), int(kv_len), int(T), scale,
            H_KV=H_kv, N_REP=n_rep, R_PAD=R, D=D, REL_EXT=rel_extent,
            D_REL=d_rel, BLOCK_K=block_k, NSPLIT=nsplit_e,
            INLINE_REL=inline_rel, HAS_TREE=has_tree,
        )
        if has_tail:
            _k2v1_tail_split_kernel[(H_kv, nsplit_t, T)](
                qf, k2_buf, k2_sc, k_lut, v1_buf, v1_sc, v_lut, signs, pos_to_lru,
                relf, proj_t, base_pos, td, ta,
                tm, tll, tacc,
                qf.stride(0), qf.stride(1),
                k2_buf.stride(0), k2_buf.stride(1), k2_sc.stride(0), k2_sc.stride(1),
                v1_buf.stride(0), v1_buf.stride(1), v1_sc.stride(0), v1_sc.stride(1),
                relf.stride(0), relf.stride(1),
                int(kv_len), int(T), scale,
                H_KV=H_kv, N_REP=n_rep, R_PAD=R, D=D, REL_EXT=rel_extent,
                D_REL=d_rel, BLOCK_K=block_k, NSPLIT=nsplit_t,
                INLINE_REL=inline_rel, HAS_TREE=has_tree,
            )
        _k2v1_twotier_merge_kernel[(H_kv, R, T)](
            em, el, eacc,
            tm, tll, tacc,
            sinkf, signs, out,
            sinkf.stride(0), out.stride(0),
            H_KV=H_kv, N_REP=n_rep, R_PAD=R, D=D,
            NSPLIT_E=nsplit_e, NSPLIT_T=nsplit_t, HAS_TAIL=has_tail,
        )
    return out[0] if single else out
