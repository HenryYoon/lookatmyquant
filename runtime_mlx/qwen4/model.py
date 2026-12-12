"""High-efficiency Apple Silicon MLX / Metal 4 inference engine for LookAtMyQuant
`qwen4-packed-1` and `qwen4-packed-1-split` models.

Performance architecture (zero accuracy compromise, exact parity with `runtime_cuda.qwen4`):
  - Tiled sparse attention and chunked prompt evaluation with bounded intermediate storage
  - Fused Metal 4 `DenseStage` across `QKV+Z`, `Q+K+V`, `shared gate+up`, `PLE key+value`, `hc_dn/up`,
    and the entire 248K-row bucketed `lm_head` (1 Metal 4 launch instead of 11!)
  - Single-launch multi-format `UnifiedMoESide` + batched Metal RHT across all 8 active experts (E=256)
    on whole-RAM builds, plus 4096B-aligned `os.pread` + 256 MB LRU cold-expert cache for Stage 5/6 splits
  - Pre-allocated static KV + QSA compressed-group + GDN + PLE caches
"""
from __future__ import annotations

import json
import math
import time
import weakref
from functools import lru_cache, partial
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from runtime_cuda.format_metadata import CUSTOM_RTR_FORMATS, e4m3_table_np, rtr_wpr
from runtime_cuda.qwen4.codec import (
    ColdExpertBlobStore,
    E2M1_NP,
    ID_TO_FMT,
    PERIODIC_RTR_KSEQ,
    PLETableReader,
    Qwen4Config,
    SplitRouters,
    compute_qwen4_ngram_ids_np,
    expert_lut_overrides,
    expert_slab_formats,
    decode_trellis_np,
    fwht_pow2_np,
    h16_matrix_np,
    is_rtr_fmt,
    normalize_qwen4_kv,
    resolve_ple_table_dir,
    unpack_lm_codes_np,
    unpack_signs_np,
)
from runtime_cuda.qwen4.embedding import StreamingEmbedding

from .. import lamq as L
from ..chunk_gdn import CHUNK_SIZE, chunk_gated_delta_mlx
from ..model import _with_vjp
from ..vision_common import IMAGE_TOKEN_ID
from ..prompt_cache_disk import CudaPromptCache
from ..inkling.fast_kernels import (
    DenseStage,
    FMT_ID as FK_FMT_ID,
    UnifiedMoESide,
    _is_m4,
    _lut_inputs,
    _make_dense_dequant_kernel,
    _make_moe_plan_only_kernel,
    _make_unified_moe_kernel,
    _moe_kernel_fids,
    _moe_scalar_fids,
    _run_moe_prefill,
    _u32,
    _use_moe_prefill_mpp,
    build_fast_luts,
    compute_moe_sorted_offsets,
)
from ..inkling.kernels import trellis_dense_matmul
from ..inkling.model import logits_to_probs

if TYPE_CHECKING:
    from .mtp import Qwen4NativeMTPCacheMLX, Qwen4NativeMTPMLX

_LM_DENSE_FMTS = {"lm5", "lm6", "lm8"}
_FAST_DENSE_FMTS = {*PERIODIC_RTR_KSEQ, *_LM_DENSE_FMTS}
_FAST_MOE_FMTS = {*PERIODIC_RTR_KSEQ, "nvfp4r"}

_E2M1_MX: mx.array | None = None
_E4M3_MX: mx.array | None = None
_H16_MX: mx.array | None = None


def _nvfp4_luts_mx() -> tuple[mx.array, mx.array, mx.array]:
    global _E2M1_MX, _E4M3_MX, _H16_MX
    if _E2M1_MX is None:
        _E2M1_MX = mx.array(E2M1_NP, dtype=mx.float32)
        _E4M3_MX = mx.array(e4m3_table_np(), dtype=mx.float32)
        _H16_MX = mx.array(h16_matrix_np(), dtype=mx.float32)
    return _E2M1_MX, _E4M3_MX, _H16_MX


def _u32_view(arr: mx.array, m: int) -> mx.array:
    return arr.view(mx.uint32).reshape(m, -1)


_ROT_P_CACHE: dict[tuple[int, bool], tuple[int, int, mx.array]] = {}


def _rot_apply_vec(
    x: mx.array, signs: mx.array, transpose: bool = False, mask: mx.array | None = None, out_half: bool = False,
) -> mx.array:
    """Single-launch Metal normalized randomized Hadamard (`x`: `[..., n]`, `signs`: `[n]` or `[S, n]`)."""
    n = x.shape[-1]
    if mask is None and n in L._ROT_POW2_WIDTHS:
        return L.rot_pow2_apply(x, signs, transpose, out_half)
    key = (n, transpose)
    ent = _ROT_P_CACHE.get(key)
    if ent is None:
        A, p = L._factor(n)
        P = np.ones((1, 1), dtype=np.float32) if p == 1 else (
            np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32) if p == 2 else L._paley(p - 1).astype(np.float32)
        )
        Pm = mx.array((P.T if transpose else P).reshape(-1))
        ent = _ROT_P_CACHE[key] = (A, p, Pm)
    A, p, Pm = ent
    y = L.rot_apply(x, signs, Pm, A, p, transpose, mask)
    return y.astype(mx.float16) if out_half else y


def _rotate_expert_output(y, eids, signs, mask):
    if signs is None:
        return y
    return _rot_apply_vec(y, signs[eids], transpose=True, mask=mask[eids] if mask is not None else None)


def _block16_rht_in_mx(x: mx.array, s_blk: mx.array) -> mx.array:
    _, _, H16 = _nvfp4_luts_mx()
    orig = x.shape
    n = orig[-1]
    if s_blk.ndim == 2:
        xb = x.astype(mx.float32).reshape(orig[0], n // 16, 16) * s_blk.astype(mx.float32)[:, None, :]
    else:
        xb = x.astype(mx.float32).reshape(-1, n // 16, 16) * s_blk.astype(mx.float32)[None, None, :]
    return (xb @ H16.T).reshape(orig)


_q4_group_sum_k = mx.fast.metal_kernel(
    name="q4_group_sum", input_names=["x"], output_names=["out"],
    source="""
        #pragma clang fp contract(off)
        uint row = threadgroup_position_in_grid.x;
        uint base = row * D + 4 * thread_index_in_threadgroup;
        threadgroup float buf[D / 128];
        float sum = 0.f;
        for (uint j = 0; j < 4; ++j) {
            float a = float(x[base + j]);
            sum += a * a;
        }
        sum = simd_sum(sum);
        uint lane = thread_index_in_simdgroup;
        if (lane == 0) buf[simdgroup_index_in_threadgroup] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdgroup_index_in_threadgroup == 0) {
            sum = simd_sum(lane < D / 128 ? buf[lane] : 0.f);
            if (lane == 0) out[row] = sum;
        }
    """,
)


@mx.compile
def _q4_group_norm(x, weight, eps, group_size):
    # Read four values per thread in MLX reduction order, without writing
    # expanded FP32 activations or their squares. Let MLX apply its own
    # reciprocal and rsqrt so the last BF16 rounding matches mx.mean.
    sums = _q4_group_sum_k(
        inputs=[x], template=[("D", group_size)],
        grid=(x.size // 4, 1, 1), threadgroup=(group_size // 4, 1, 1),
        output_shapes=[(x.size // group_size, 1)], output_dtypes=[mx.float32],
    )[0]
    xg = x.astype(mx.float32).reshape(-1, group_size)
    out = (xg * mx.rsqrt(sums * (1.0 / group_size) + eps)).reshape(x.shape)
    return (out * (1.0 + weight.astype(mx.float32))).astype(x.dtype)


_q4_hc_mix_k = mx.fast.metal_kernel(
    name="q4_hc_mix", input_names=["x", "gate"], output_names=["out"],
    source="""
        #pragma clang fp contract(off)
        uint t = thread_position_in_grid.x;
        uint base = (t / H) * (4 * H) + t % H;
        ACT total = ACT(0);
        for (uint i = 0; i < 4; ++i) {
            uint idx = base + i * H;
            ACT g = gate[idx];
            const auto z = 1 / (1 + metal::precise::exp(metal::abs(g)));
            ACT w = g < 0 ? z : 1 - z;
            ACT v = w * x[idx];
            total += v;
        }
        out[t] = ACT(total * ACT(0.25f));
    """,
)


def _q4_hc_mix(gate, x, h):
    return _q4_hc_mix_k(
        inputs=[x, gate], template=[("H", h), ("ACT", x.dtype)],
        grid=(x.size // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(*x.shape[:-1], h)], output_dtypes=[x.dtype],
    )[0]


_q4_moe_sum_k = mx.fast.metal_kernel(
    name="q4_moe_sum", input_names=["x", "weights", "shared"], output_names=["out"],
    source="""
        #pragma clang fp contract(off)
        uint t = thread_position_in_grid.x;
        uint row = t / H;
        uint base = row * (8 * H) + t % H;
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            total += x[base + i * H] * weights[row * 8 + i];
        }
        out[t] = ACT(total) + shared[t];
    """,
)


def _q4_moe_sum(x, weights, shared):
    return _q4_moe_sum_k(
        inputs=[x, weights, shared], template=[("H", shared.shape[-1]), ("ACT", shared.dtype)],
        grid=(shared.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[shared.shape], output_dtypes=[shared.dtype],
    )[0]


@mx.compile
def _rms_norm_plain_c(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (out * (1.0 + weight.astype(mx.float32))).astype(dt)


@mx.compile
def _rms_norm_group_c(x: mx.array, weight: mx.array, eps: float, group_size: int) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    orig = xf.shape
    xg = xf.reshape(*orig[:-1], -1, group_size)
    out = (xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + eps)).reshape(orig)
    return (out * (1.0 + weight.astype(mx.float32))).astype(dt)


def qwen4_rms_norm_mx(x: mx.array, weight: mx.array, eps: float = 1e-6, group_size: int | None = None) -> mx.array:
    if group_size == 2048 and mx.default_device() == mx.gpu:
        return _q4_group_norm(x, weight, eps, group_size)
    if group_size is not None:
        return _rms_norm_group_c(x, weight, eps, group_size)
    return _rms_norm_plain_c(x, weight, eps)


@mx.compile
def _rms_norm_gated_sig_c(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(dt) * weight
    return (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(dt)


@mx.compile
def _rms_norm_gated_silu_c(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(dt) * weight
    return (out.astype(mx.float32) * nn.silu(gate.astype(mx.float32))).astype(dt)


def qwen4_rms_norm_gated_mx(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float = 1e-6, activation: str = "sigmoid"
) -> mx.array:
    if activation == "sigmoid":
        return _rms_norm_gated_sig_c(x, gate, weight, eps)
    return _rms_norm_gated_silu_c(x, gate, weight, eps)


@mx.compile
def _hc_silu_div_c(x: mx.array, inv_c: float) -> mx.array:
    return nn.silu(x * inv_c)


@mx.compile
def _hc_mix_reference(up_out: mx.array, h_norm: mx.array, hc_count: int, hidden_size: int) -> mx.array:
    w = mx.sigmoid(up_out).reshape(*h_norm.shape[:-1], hc_count, hidden_size)
    return mx.mean(w * h_norm.reshape(*h_norm.shape[:-1], hc_count, hidden_size), axis=-2)


def _hc_mix_c(up_out, h_norm, hc_count, hidden_size):
    if (hc_count == 4 and h_norm.dtype == up_out.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu):
        return _q4_hc_mix(up_out, h_norm, hidden_size)
    return _hc_mix_reference(up_out, h_norm, hc_count, hidden_size)


@mx.compile
def _hc_inj_c(raw: mx.array, inv_c: float) -> mx.array:
    return 2.0 * mx.sigmoid(raw * inv_c)


@mx.compile
def _hc_combine_c(hyper_in: mx.array, delta: mx.array, inj: mx.array) -> mx.array:
    return hyper_in + (mx.expand_dims(delta, axis=-2) * mx.expand_dims(inj, axis=-1)).reshape(hyper_in.shape)


@mx.compile
def _pc_swiglu_c(gu: mx.array, inter: int) -> mx.array:
    return nn.silu(gu[..., :inter]) * gu[..., inter:]


_qwen4_swiglu_rht512_k = L._make_rot_pow2_kernel("qwen4_swiglu_rht512", """
    template <typename T>
    inline float rot_read(const device T* gu, uint row, uint n, uint i) {
        const uint idx = row * (2 * n) + i;
        const T g = gu[idx];
        // Match MLX Sigmoid's precise exponential before rounding each product.
        const auto z = 1 / (1 + metal::precise::exp(metal::abs(g)));
        const T sigmoid = g < 0 ? z : 1 - z;
        const T silu = g * sigmoid;
        const T mid = silu * gu[idx + n];
        return float(mid);
    }
""")


def _qwen4_swiglu_rht512(gu: mx.array, signs: mx.array) -> mx.array:
    """Fuse SwiGLU and signed rotation of each expert slot into one half-precision output."""
    if mx.default_device() == mx.gpu and gu.shape[-1] == 1024:
        return L._launch_rot_pow2(_qwen4_swiglu_rht512_k, gu, signs, 512, False, True)
    return _rot_apply_vec(_pc_swiglu_c(gu, gu.shape[-1] // 2), signs, out_half=True)


@mx.compile
def _fa_gate_c(attn_out: mx.array, gate: mx.array) -> mx.array:
    return attn_out * mx.sigmoid(gate)


@mx.compile
def _moe_reduce_c(dn_out: mx.array, top_w: mx.array, sh: mx.array, N: int, k: int, H: int) -> mx.array:
    routed = mx.sum(dn_out.reshape(N, k, H) * mx.expand_dims(top_w, axis=-1), axis=1).astype(sh.dtype)
    return routed + sh


@mx.compile
def _rope_single_c(q: mx.array, cos: mx.array, sin: mx.array, axis: int) -> mx.array:
    c = mx.expand_dims(cos, axis=axis)
    s = mx.expand_dims(sin, axis=axis)
    rd = c.shape[-1]
    h = rd // 2
    qr, qn = q[..., :rd], q[..., rd:]
    qr_rot = mx.concatenate([-qr[..., h:], qr[..., :h]], axis=-1)
    return mx.concatenate([(qr * c) + (qr_rot * s), qn], axis=-1)


@mx.compile
def _rope_pair_c(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, axis: int):
    c = mx.expand_dims(cos, axis=axis)
    s = mx.expand_dims(sin, axis=axis)
    rd = c.shape[-1]
    h = rd // 2
    qr, qn = q[..., :rd], q[..., rd:]
    qr_rot = mx.concatenate([-qr[..., h:], qr[..., :h]], axis=-1)
    kr, kn = k[..., :rd], k[..., rd:]
    kr_rot = mx.concatenate([-kr[..., h:], kr[..., :h]], axis=-1)
    return (
        mx.concatenate([(qr * c) + (qr_rot * s), qn], axis=-1),
        mx.concatenate([(kr * c) + (kr_rot * s), kn], axis=-1),
    )


def _apply_partial_rope_mx(q: mx.array, k: mx.array | None, cos: mx.array, sin: mx.array, axis: int = 1):
    if k is None:
        return _rope_single_c(q, cos, sin, axis)
    return _rope_pair_c(q, k, cos, sin, axis)


# Three Metal launches for GatedDeltaNet, from one-token decode through batched prefill.
# One threadgroup per (batch, token, head). Round the convolution to activation
# precision before normalizing Q/K, as in the unfused path.
_q4_gdn_pre_batch_k = mx.fast.metal_kernel(
    name="qwen4_gdn_pre_batch",
    input_names=["qkv", "cs", "w", "ab", "A_exp_neg", "dt_bias"],
    output_names=["out", "cs_out", "gates"],
    source="""
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint T = qkv_shape[1];
    const uint row = b * T + t;
    const uint i = row * CD + c;
    const uint j = b * 3 * CD + c;
    const float s0 = t >= 3 ? float(qkv[i - 3 * CD]) : float(cs[j + t * CD]);
    const float s1 = t >= 2 ? float(qkv[i - 2 * CD]) : float(cs[j + (t + 1) * CD]);
    const float s2 = t >= 1 ? float(qkv[i - CD]) : float(cs[j + 2 * CD]);
    const float s3 = float(qkv[i]);
    float v = s0 * w[c] + s1 * w[CD + c] + s2 * w[2 * CD + c] + s3 * w[3 * CD + c];
    v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
    if (HIST || t == T - 1) {
        const uint dst = HIST ? (t * qkv_shape[0] + b) * 3 * CD + c : j;
        cs_out[dst] = ACT(s1);
        cs_out[dst + CD] = ACT(s2);
        cs_out[dst + 2 * CD] = ACT(s3);
    }
    const uint head = c / DK;
    if (head < 2 * HK) {
        threadgroup float red[DK / 32];
        float ss = simd_sum(v * v);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = 0.0f;
        for (uint k = 0; k < DK / 32; k++) ss += red[k];
        v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
    }
    out[i] = v;

    // Compute each gate once, shared by all DV rows of its value head.
    if (c < HV) {
        const uint a = row * 2 * HV + c;
        const float sp = float(ab[a]) + dt_bias[c];
        const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
        const uint g = (row * HV + c) * 2;
        gates[g] = metal::precise::exp(A_exp_neg[c] * softp);
        gates[g + 1] = 1.0f / (1.0f + metal::precise::exp(-float(ab[a + HV])));
    }
    """,
)


@lru_cache(maxsize=None)
def _q4_gdn_prefill_k(n_states: int):
    # Separate output buffers let rollback free rejected states immediately.
    # Long histories use one time-major buffer to stay within Metal's binding limit.
    states = [f"state_out{i}" for i in range(n_states)]
    src = """
    // Each SIMD group owns one row of [B, HV, DV, DK] across the entire sequence.
    device float* states[] = {STATE_OUTPUTS};
    constexpr uint buffers = sizeof(states) / sizeof(states[0]);
    const uint bh = thread_position_in_grid.z;
    const uint hv = bh % HV;
    const uint hk = hv / (HV / HK);
    const uint dv = thread_position_in_grid.y;
    const uint T = buffers > 1 ? buffers : x_shape[1];
    constexpr uint CD = 2 * HK * DK + HV * DV;
    constexpr uint N = DK / 32;
    const uint lane = thread_index_in_simdgroup * N;
    const uint idx = (bh * DV + dv) * DK + lane;
    float st[N];
    for (uint i = 0; i < N; ++i) st[i] = state_in[idx + i];

    for (uint t = 0; t < T; ++t) {
        const uint row = (bh / HV) * T + t;
        const uint h = row * HV + hv;
        const device float* q = x + row * CD + hk * DK + lane;
        const device float* k = q + HK * DK;
        const float v = x[row * CD + 2 * HK * DK + hv * DV + dv];
        const float g = gates[2 * h], beta = gates[2 * h + 1];
        float kv_mem = 0.0f;
        for (uint i = 0; i < N; ++i) {
            st[i] *= g;
            kv_mem += st[i] * k[i];
        }
        const float delta = (v - simd_sum(kv_mem)) * beta;
        float o = 0.0f;
        for (uint i = 0; i < N; ++i) {
            st[i] += k[i] * delta;
            o += st[i] * q[i];
            if (HIST) {
                if (buffers > 1) states[t][idx + i] = st[i];
                else states[0][t * x_shape[0] * HV * DV * DK + idx + i] = st[i];
            }
        }
        o = simd_sum(o);
        if (thread_index_in_simdgroup == 0) y[h * DV + dv] = o;
    }
    if (!HIST) {
        for (uint i = 0; i < N; ++i) states[0][idx + i] = st[i];
    }
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_prefill_{n_states}",
        input_names=["x", "gates", "state_in"],
        output_names=["y", *states],
        source=src.replace("STATE_OUTPUTS", ", ".join(states)),
    )


@lru_cache(maxsize=None)
def _q4_gdn_post_batch_k(eps: float, gate_sigmoid: bool):
    # Flatten B, T and HV into the grid. Each DV threads normalize one head.
    src = """
    const uint i = thread_position_in_grid.x;
    const float v = float(ACT(y[i]));
    threadgroup float red[DV / 32];
    float ss = simd_sum(v * v);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint j = 0; j < DV / 32; j++) ss += red[j];
    const float zz = float(z[i]);
    const float g = GATE_SIGMOID ? (1.0f / (1.0f + metal::precise::exp(-zz))) : (zz / (1.0f + metal::precise::exp(-zz)));
    const ACT norm = ACT(v * metal::precise::rsqrt(ss / (float)DV + EPS));
    out[i] = ACT(float(ACT(float(norm) * float(w[i % DV]))) * g);
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_post_batch_{int(gate_sigmoid)}",
        input_names=["y", "z", "w"],
        output_names=["out"],
        source=src.replace("EPS", f"{eps!r}f").replace("GATE_SIGMOID", "1" if gate_sigmoid else "0"),
    )


def _can_use_dense_stage_mx(fmt: str, n: int) -> bool:
    return (fmt in _FAST_DENSE_FMTS) and (n >= 256) and ((n % 256) == 0)


def _dense_stage_item(fmt, m, tensors, luts):
    item = {"fmt": fmt, "m": m, "codes": tensors["codes"], "scales": tensors["scales"]}
    if fmt in _LM_DENSE_FMTS:
        item["levels"] = tensors.get("lut", luts.get(fmt))
    elif "lut" in tensors:
        item["lut"] = tensors["lut"]
    return item


class _Qwen4DenseStage(DenseStage):
    # The evolved path is tuned for Inkling's projection widths.
    _use_evolved = False

    def matmul_rotated_f16(self, x_rot_f16, T, W_cached=None):
        # Keep low-rank projections on one reduction order across chunks.
        # GEMM rounds the weights to half before accumulating, unlike sg8.
        if W_cached is None and self.total_out < 256:
            return self.matmul_rotated_sg8_f16(self._pack_x_for_sg8(x_rot_f16, T, 1), T=T)
        return super().matmul_rotated_f16(x_rot_f16, T, W_cached)


def _dense_linear(x: mx.array, w: mx.array) -> mx.array:
    # The FP32 block-rotation path needs the same reduction order as prefill.
    # Plain FP16/BF16 projections can use Metal's vector kernel for decode.
    rows = x.reshape(-1, x.shape[-1])
    n = rows.shape[0]
    if n < 16 and (n > 1 or w.dtype == mx.float32):
        rows = mx.pad(rows, [(0, 16 - n), (0, 0)])
    return (rows @ w.T)[:n].reshape(*x.shape[:-1], w.shape[0])


def _steering_linear(x: mx.array, weight: mx.array) -> mx.array:
    if weight.dtype == x.dtype:
        return x @ weight.T
    return (x.astype(weight.dtype) @ weight.T).astype(x.dtype)


def _nvfp4_weight(codes, block_scales, outer, m, n):
    e2m1, e4m3, _ = _nvfp4_luts_mx()
    c = codes.astype(mx.uint32)
    vals = mx.stack([e2m1[c & 0xF], e2m1[c >> 4]], axis=-1).reshape(m, n // 16, 16)
    bs = e4m3[block_scales.astype(mx.uint32)]
    return (vals * bs[..., None]).reshape(m, n) * outer.astype(mx.float32).reshape(1, 1)


def _materialize(x):
    """Make a new leaf at a first-order custom VJP boundary.

    MLX retains the graph of arrays evaluated inside a VJP, including all
    decoded weights. Copy just the result through unified memory to release
    its producers. The buffer protocol has no bfloat16 format.
    """
    if x.dtype == mx.bfloat16:
        return mx.array(memoryview(x.view(mx.uint16))).view(mx.bfloat16)
    return mx.array(memoryview(x))


def _packed_transpose(gy, fmt, m, n, codes, scales=None, lut=None, s_in=None, s_out=None,
                      block_scales=None, outer=None, s_blk=None):
    """Transpose one frozen projection. Only the current matrix is decoded."""
    g = gy.reshape(-1, m).astype(mx.float32)
    if fmt == "fp16":
        return g @ codes.astype(gy.dtype).astype(mx.float32)
    if fmt == "nvfp4r":
        _, _, h16 = _nvfp4_luts_mx()
        gx = g @ _nvfp4_weight(codes, block_scales, outer, m, n)
        return ((gx.reshape(-1, 16) @ h16) * s_blk).reshape(-1, n)
    if s_out is not None:
        g = _rot_apply_vec(g, s_out)
    words = _u32_view(codes, m)
    scales = scales.astype(mx.float16)
    if fmt in CUSTOM_RTR_FORMATS:
        # Reuse DenseStage's periodic decoder for one matrix. With a per-matrix
        # lookup table the seven shared table arguments are unused.
        fid = FK_FMT_ID[fmt]
        kernel = _make_dense_dequant_kernel(n, (fid,), matrix_luts=True)
        dims = _u32(fid, m, words.shape[1], 0, 0, 0, 0, 0)
        table = lut.astype(mx.float16)
        ntg = 10 if _is_m4() else 160
        w = kernel(template=[("N_MATS", 1)], inputs=[words, scales, table, dims, *([table] * 7), _u32(m, 1, ntg)],
                   grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[(m, n)], output_dtypes=[mx.float16])[0]
    elif is_rtr_fmt(fmt):
        w = L.tr_dequant(words, lut, scales, m, n, PERIODIC_RTR_KSEQ[fmt][0])
    else:
        w = L.lm_dequant(words, lut, scales, m, n, int(fmt[2:]))
    return _rot_apply_vec(g.astype(mx.float16) @ w, s_in, transpose=True)


def _packed_matvec_mx(
    x: mx.array,
    fmt: str,
    codes: mx.array,
    scales: mx.array | None,
    lut: mx.array | None,
    m: int,
    n: int,
    s_in: mx.array | None = None,
    s_out: mx.array | None = None,
    block_scales: mx.array | None = None,
    outer: mx.array | None = None,
    s_blk: mx.array | None = None,
    pre_rotated: bool = False,
    dense_stage: DenseStage | None = None,
) -> mx.array:
    """Compute `x @ W.T` on Apple Silicon Metal using `DenseStage` or `lamq` kernels."""
    orig = x.shape[:-1]
    x2 = x.reshape(-1, n)
    T = x2.shape[0]
    dt = x.dtype

    if fmt == "fp16":
        return _dense_linear(x2, codes.astype(dt)).reshape(*orig, m)

    if fmt == "nvfp4r":
        xr = _block16_rht_in_mx(x2, s_blk)
        W = _nvfp4_weight(codes, block_scales, outer, m, n)
        return _dense_linear(xr, W).astype(dt).reshape(*orig, m)

    xr = x2 if pre_rotated else _rot_apply_vec(x2, s_in, out_half=dense_stage is not None)
    if dense_stage is not None:
        y = dense_stage.matmul_rotated_f16(xr.astype(mx.float16), T)
    elif fmt in CUSTOM_RTR_FORMATS:
        y = trellis_dense_matmul(
            xr.astype(mx.float32), _u32_view(codes, m), scales.astype(mx.float16), lut.astype(mx.float16),
            m, n, k=fmt, g=1, lut_entries=4096, hash_mult=0,
        )
    else:
        cw = _u32_view(codes, m)
        sc = scales.astype(mx.float16)
        # Keep the decoded weights and dot-product precision identical when
        # routing sends different numbers of tokens to an expert in each chunk.
        trellis = is_rtr_fmt(fmt)
        bits = PERIODIC_RTR_KSEQ[fmt][0] if trellis else int(fmt[2:])
        gemm = L.tr_gemm_few if trellis else L.lm_gemm_few
        xr = xr.astype(mx.float16)
        tiles = [gemm(xr[i:i + L.GEMM_MAX_T], cw, lut, sc, m, n, bits)
                 for i in range(0, T, L.GEMM_MAX_T)]
        y = tiles[0] if len(tiles) == 1 else mx.concatenate(tiles)

    if s_out is not None:
        y = _rot_apply_vec(y, s_out, transpose=True)
    return y.astype(dt).reshape(*orig, m)


def _add_user_loras(y, x, loras):
    for a, b, scale in loras:
        dx = _dense_linear(x.astype(mx.float32), a)
        y = y + (_dense_linear(dx, b) * scale).astype(x.dtype)
    return y


class PackedQwen4LinearMLX:
    def __init__(
        self,
        fmt: str,
        shape: tuple[int, int],
        tensors: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array] | None = None,
        lora_A: mx.array | None = None,
        lora_B: mx.array | None = None,
        row_scale: mx.array | None = None,
    ):
        self.fmt = fmt
        self.m, self.n = int(shape[0]), int(shape[1])
        self.out_features, self.in_features = self.m, self.n
        self.user_loras: list[tuple[mx.array, mx.array, float]] = []
        self.train_lora = None
        self._training_mode = False
        self.lut = tensors.get("lut", luts.get(fmt))
        self.codes = tensors["dense" if fmt == "fp16" else "codes"]
        self.scales = tensors.get("scales")
        self.biases = tensors.get("biases")
        self.s_in = tensors.get("s_in")
        self.s_out = tensors.get("s_out")
        self.block_scales = tensors.get("block_scales")
        self.outer = tensors.get("outer")
        self.s_blk = tensors.get("s_blk")
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.row_scale = row_scale

        self._stage: DenseStage | None = None
        self._stage_item = _dense_stage_item(fmt, self.m, tensors, luts) if _can_use_dense_stage_mx(fmt, self.n) else None
        if fast_luts is not None and self._stage_item is not None:
            self._stage = _Qwen4DenseStage([self._stage_item], self.n, fast_luts)
            self._use_stage_storage(self._stage.codes, self._stage.scales)

    def _use_stage_storage(self, padded_codes, scales):
        # Keep individual projection and Q8 repack entry points usable as views
        # of the owning stage. DenseStage appends four read-ahead words.
        words = padded_codes[:-4].reshape(self.m, -1)
        self.codes = words.view(mx.uint8) if self.fmt in _LM_DENSE_FMTS else words
        self.scales = scales
        self._stage_item.update(codes=self.codes, scales=scales)
        if self._stage is not None:
            self._stage.codes = padded_codes
            self._stage.scales = scales

    def _post(self, y: mx.array, x: mx.array) -> mx.array:
        if self.row_scale is not None:
            y = (y.astype(mx.float32) * self.row_scale.astype(mx.float32)).astype(x.dtype)
        if self.lora_A is not None and self.lora_B is not None:
            dx = _dense_linear(x.astype(mx.float32), self.lora_A.astype(mx.float32))
            y = y + _dense_linear(dx, self.lora_B.astype(mx.float32)).astype(x.dtype)
        if self.user_loras:
            y = _add_user_loras(y, x, self.user_loras)
        if self._training_mode and self.train_lora is not None:
            y = y + self.train_lora.delta(x)
        return y

    def _forward(self, x):
        return _packed_matvec_mx(
            x, self.fmt, self.codes, self.scales, self.lut, self.m, self.n,
            s_in=self.s_in, s_out=self.s_out,
            block_scales=self.block_scales, outer=self.outer, s_blk=self.s_blk,
            dense_stage=self._stage,
        )

    def _backward(self, gy):
        return _packed_transpose(gy, self.fmt, self.m, self.n, self.codes, self.scales, self.lut,
                                 self.s_in, self.s_out, self.block_scales, self.outer, self.s_blk)

    def _vjp(self, x, gy, _):
        return (self._backward(gy).reshape(x.shape).astype(x.dtype),)

    def _as_q8(self, extra_rows=None):
        codes, scales, biases = _repack_packed_linear_to_mlx_q8(self, extra_rows)
        return PackedQwen4LinearMLX("q8", (self.m, self.n), dict(codes=codes, scales=scales, biases=biases), {})

    def _q8(self, x):
        return _q8_matmul(x, (self.codes, self.scales, self.biases))

    def __call__(self, x: mx.array) -> mx.array:
        if self.fmt == "q8":
            return self._post(self._q8(x)[..., :self.m], x)
        y = _with_vjp(self._forward, self._vjp)(x) if self._training_mode else self._forward(x)
        return self._post(y, x)


class FusedDenseStageMLX:
    """Fuses 2+ `PackedQwen4LinearMLX` modules sharing identical input width `n` into ONE Metal 4 `DenseStage` launch."""

    def __init__(self, linears: list[PackedQwen4LinearMLX], fast_luts: dict[str, mx.array]):
        self.linears = linears
        self.n = linears[0].n
        self.can_fuse = (
            len(linears) >= 2
            and all(lin._stage_item is not None and lin.n == self.n for lin in linears)
        )
        if self.can_fuse:
            items = [lin._stage_item for lin in linears]
            self.stage = _Qwen4DenseStage(items, self.n, fast_luts)
            word = 0
            for lin, (lo, hi) in zip(linears, self.stage.slices):
                n_words = lin.codes.size // 4 if lin.fmt in _LM_DENSE_FMTS else lin.codes.size
                lin._use_stage_storage(self.stage.codes[word:word + n_words + 4], self.stage.scales[lo:hi])
                word += n_words
            self.s_in_stack = mx.stack([lin.s_in.astype(mx.float32) for lin in linears], axis=0)  # [n_mats, n]
            self.all_same_m_rot = (len({lin.m for lin in linears}) == 1) and all(lin.s_out is not None for lin in linears)
            self.s_out_stack = mx.stack([lin.s_out.astype(mx.float32) for lin in linears], axis=0) if self.all_same_m_rot else None
            mx.eval(self.s_in_stack)
            if self.s_out_stack is not None:
                mx.eval(self.s_out_stack)
        else:
            self.stage = None
            self.s_in_stack = None
            self.all_same_m_rot = False
            self.s_out_stack = None

    def __call__(self, x: mx.array) -> list[mx.array]:
        if not self.can_fuse:
            return [lin(x) for lin in self.linears]
        forward = _with_vjp(self._forward, self._vjp) if self.linears[0]._training_mode else self._forward
        return [lin._post(y, x) for lin, y in zip(self.linears, forward(x))]

    def _vjp(self, x, grads, _):
        gx = sum(lin._backward(gy) for lin, gy in zip(self.linears, grads))
        return (gx.reshape(x.shape).astype(x.dtype),)

    def _forward(self, x):
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.n)
        T = x2.shape[0]
        nm = len(self.linears)
        # Note: L.rot_apply indexes signs by (v % srows), so tile [T, nm, n] -> rot -> transpose [nm, T, n]
        x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.n))
        xr = _rot_apply_vec(x_tnm, self.s_in_stack, out_half=True).transpose(1, 0, 2)
        if self.all_same_m_rot:
            m0 = self.linears[0].m
            y_all = self.stage.matmul_rotated_f16(xr, T)  # [T, nm * m0]
            yr = _rot_apply_vec(y_all.reshape(T, nm, m0), self.s_out_stack, transpose=True)
            return [yr[:, idx, :].astype(x.dtype).reshape(*orig, m0) for idx in range(nm)]
        parts = self.stage.matmul_rotated_f16_parts(xr, T, out_dtype=mx.float32)
        outs = []
        for p, lin in zip(parts, self.linears):
            if lin.s_out is not None:
                p = _rot_apply_vec(p, lin.s_out, transpose=True)
            outs.append(p.astype(x.dtype).reshape(*orig, lin.m))
        return outs


class PackedQwen4EmbedMLX:
    """Stream untouched 16-bit embeddings, keeping quantized buckets on the CPU."""

    def __init__(self, packed_dir: Path, luts_np: dict[str, np.ndarray]):
        self.meta = json.loads((packed_dir / "embed_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        path = packed_dir / "embed_packed.safetensors"
        self._stream = StreamingEmbedding.open_if_dense(path, self.meta)
        if self._stream is not None:
            return
        st = mx.load(str(path))
        self.row_to_bucket = np.array(st["row_to_bucket"], dtype=np.uint8)
        self.row_to_local = np.array(st["row_to_local"], dtype=np.int32)
        self.buckets: list[dict[str, Any]] = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            d: dict[str, Any] = {"fmt": fmt}
            if fmt == "fp16":
                d["dense"] = np.array(st[f"b{kb}.dense"].astype(mx.float32), dtype=np.float32)
            else:
                d["codes"] = np.array(st[f"b{kb}.codes"])
                d["scales"] = np.array(st[f"b{kb}.scales"].astype(mx.float16), dtype=np.float16)
                d["s_in"] = np.array(st[f"b{kb}.s_in"], dtype=np.float32)
                key = f"b{kb}.lut"
                d["lut"] = np.array(st[key], dtype=np.float32) if key in st else luts_np[fmt]
            self.buckets.append(d)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()

    def lookup(self, ids_np: np.ndarray | mx.array) -> mx.array:
        """Decode rows, preserving the stored precision of dense 16-bit embeddings."""
        ids_np = np.asarray(ids_np)
        if self._stream is not None:
            return mx.array(self._stream.lookup(ids_np))
        flat = ids_np.reshape(-1)
        out_np = np.empty((len(flat), self.D), dtype=np.float32)
        b_ids = self.row_to_bucket[flat]
        locs = self.row_to_local[flat]
        for kb in np.unique(b_ids):
            mask = b_ids == kb
            pos = np.flatnonzero(mask)
            loc = locs[mask]
            bk = self.buckets[int(kb)]
            fmt = bk["fmt"]
            if fmt == "fp16":
                rows = bk["dense"][loc]
            else:
                c = bk["codes"][loc]
                s = bk["scales"][loc]
                if is_rtr_fmt(fmt):
                    Q = decode_trellis_np(c, s, bk["lut"], self.D, fmt)
                else:
                    idx = unpack_lm_codes_np(c, self.D, int(fmt[2:]))
                    Q = bk["lut"][idx] * s.astype(np.float32)[:, None]
                rows = fwht_pow2_np(Q) * bk["s_in"][None, :]
            out_np[pos] = rows
        return mx.array(out_np, dtype=mx.bfloat16).reshape(*ids_np.shape, self.D)

    def lookup_np(self, ids_np: np.ndarray) -> mx.array:
        """Return BF16 model activations."""
        return self.lookup(ids_np).astype(mx.bfloat16)

    def __call__(self, input_ids: mx.array) -> mx.array:
        return self.lookup_np(np.array(input_ids, dtype=np.int64))


class PackedQwen4LMHeadMLX:
    """Bucketed 248K `lm_head` fused into ONE Metal 4 `DenseStage` launch (+ tiny FP16 special-token slice)."""

    def __init__(self, packed_dir: Path, luts: dict[str, mx.array], fast_luts: dict[str, mx.array]):
        self._training_mode = False
        self.meta = json.loads((packed_dir / "head_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts = luts
        st = mx.load(str(packed_dir / "head_packed.safetensors"))
        self.buckets: list[dict[str, Any]] = []
        order_parts = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            order_parts.append(np.array(st[f"b{kb}.rows"], dtype=np.int64))
            d: dict[str, Any] = {"fmt": fmt, "m": int(bm["rows"])}
            if fmt == "fp16":
                d["dense"] = st[f"b{kb}.dense"]
            else:
                d["codes"] = st[f"b{kb}.codes"]
                d["scales"] = st[f"b{kb}.scales"]
                d["s_in"] = st[f"b{kb}.s_in"]
                if f"b{kb}.lut" in st:
                    d["lut"] = st[f"b{kb}.lut"]
            self.buckets.append(d)

        full_order = np.concatenate(order_parts, axis=0)
        self.order = mx.array(full_order, dtype=mx.int32)
        inv = np.empty(self.V, dtype=np.int32)
        inv[full_order] = np.arange(self.V, dtype=np.int32)
        self.inv_perm = mx.array(inv, dtype=mx.int32)

        # Fuse ALL contiguous eligible quantized buckets into ONE Metal 4 DenseStage launch!
        self._fast_groups: list[dict[str, Any]] = []
        cur_q: list[dict[str, Any]] = []

        def _flush() -> None:
            if not cur_q:
                return
            items = [_dense_stage_item(b["fmt"], b["m"], b, luts) for b in cur_q]
            st_g = _Qwen4DenseStage(items, self.D, fast_luts)
            s_in_g = mx.stack([b["s_in"].astype(mx.float32) for b in cur_q], axis=0)
            mx.eval(s_in_g)
            self._fast_groups.append({"kind": "stage", "stage": st_g, "s_in": s_in_g, "n_mats": len(cur_q)})
            # Keep only views into the fused packed buffers for bucket-wise backward.
            word = 0
            for i, (bucket, (lo, hi)) in enumerate(zip(cur_q, st_g.slices)):
                size = bucket["codes"].nbytes // 4
                bucket.update(codes=st_g.codes[word:word + size], scales=st_g.scales[lo:hi], s_in=s_in_g[i])
                word += size
            cur_q.clear()

        for b in self.buckets:
            if _can_use_dense_stage_mx(b["fmt"], self.D):
                cur_q.append(b)
            else:
                _flush()
                self._fast_groups.append({"kind": "single", "bucket": b})
        _flush()
        mx.eval(self.inv_perm)

    def __call__(self, x: mx.array) -> mx.array:
        if self._training_mode:
            return _with_vjp(self._forward, self._vjp)(x)
        return self._forward(x)

    def _vjp(self, x, gy, _):
        g = gy.reshape(-1, self.V)
        gx = mx.zeros((g.shape[0], self.D), mx.float32)
        lo = 0
        for b in self.buckets:
            fmt, m = b["fmt"], b["m"]
            gx = gx + _packed_transpose(
                g[:, self.order[lo:lo + m]], fmt, m, self.D,
                b["dense"].astype(x.dtype) if fmt == "fp16" else b["codes"], b.get("scales"),
                b.get("lut", self.luts.get(fmt)), b.get("s_in"),
            )
            # Release this bucket's dense weights before decoding the next.
            gx = _materialize(gx)
            lo += m
        return (gx.reshape(x.shape).astype(x.dtype),)

    def _forward(self, x):
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.D)
        T = x2.shape[0]
        parts = []
        for g in self._fast_groups:
            if g["kind"] == "stage":
                nm = g["n_mats"]
                x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.D))
                xr = _rot_apply_vec(x_tnm, g["s_in"], out_half=True).transpose(1, 0, 2)
                parts.append(g["stage"].matmul_rotated_f16(xr, T))
            else:
                bk = g["bucket"]
                fmt = bk["fmt"]
                y_b = _packed_matvec_mx(
                    x2, fmt,
                    bk["dense"] if fmt == "fp16" else bk["codes"],
                    bk.get("scales"),
                    bk.get("lut", self.luts.get(fmt)),
                    bk["m"], self.D,
                    s_in=bk.get("s_in"),
                ).astype(mx.float32)
                parts.append(y_b)
        packed_logits = mx.concatenate(parts, axis=-1)
        logits = packed_logits[:, self.inv_perm].reshape(*orig, self.V)
        # The custom backward only needs the packed buckets. Release the
        # decoded head and intermediate logits before replaying the layers.
        return _materialize(logits) if self._training_mode else logits


_MAX_ROUTED_SLOTS = 256  # The grouped Metal kernel encodes each slot index in one byte.


@lru_cache(maxsize=_MAX_ROUTED_SLOTS)
def _single_expert_plan(count: int) -> mx.array:
    """The grouped prefill kernel's routing plan when every row uses slot zero."""
    plan = _make_moe_plan_only_kernel((0,), plan_cap=_MAX_ROUTED_SLOTS, n_experts=1)(
        inputs=[mx.zeros(count, mx.uint32), _u32(0), _u32(count)],
        grid=(128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1 + 2 * _MAX_ROUTED_SLOTS,)], output_dtypes=[mx.uint32],
    )[0]
    mx.eval(plan)
    return plan


class _StreamedMoESide:
    """Bind the whole-pack Metal kernel directly to one hot or streamed expert's buffers."""

    def __init__(self, formats, luts, fast_luts, m, n):
        self.m, self.n = m, n
        by_id = {FK_FMT_ID[f]: f for f in formats if is_rtr_fmt(f)}
        self.fids = _moe_kernel_fids(by_id, n)
        self.tables = _lut_inputs(fast_luts)
        self.prefill_mpp = _use_moe_prefill_mpp(n, m, self.fids)
        self.prefill_tables = _lut_inputs(fast_luts, staged=not self.prefill_mpp)
        self.nv_tables = [fast_luts["nvfp4_e2m1"], fast_luts["nvfp4_e4m3"]]
        scalar_fids = _moe_scalar_fids(self.fids)
        if scalar_fids:
            empty = mx.zeros(4096, mx.float16)
            self.tables[-1] = mx.concatenate([
                luts[by_id[fid]].astype(mx.float16).reshape(4096) if fid in by_id else empty
                for fid in scalar_fids
            ])
            self.prefill_tables[-1] = self.tables[-1]
            mx.eval(self.tables[-1])

    def __call__(self, xr, fmt, weights, routed_slots):
        # Select the same accumulation order as the whole pack for the original token batch.
        count = xr.shape[0]
        x = xr.astype(mx.float16).reshape(-1)
        if fmt == "nvfp4r":
            fid = FK_FMT_ID["nvfp4"]
            fids, scales = (fid,), self.tables[0]
            extra = [x, weights["block_scales"], _u32(0), weights["outer"].reshape(1), *self.nv_tables]
        else:
            fid = FK_FMT_ID[fmt]
            fids, scales, extra = self.fids, weights["scales"].astype(mx.float16), []
        if routed_slots > _MAX_ROUTED_SLOTS:
            units = [(0, i, min(32, count - i)) for i in range(0, count, 32)]
            plan = (mx.array(units, mx.uint32).reshape(-1), _u32(len(units)), len(units))
            return _run_moe_prefill(
                self.n, self.m, fids, x, weights["codes"].view(mx.uint32), scales,
                _u32(fid), _u32(0), _u32(0), self.prefill_tables, extra,
                plan, _u32(0), count, 1, use_mpp=self.prefill_mpp, sorted_in=True, sorted_out=True,
            )
        if routed_slots <= 8:
            sg, ntg = (4, 60) if _is_m4() else (8, 160)
            kernel = _make_unified_moe_kernel(self.n, fids, "t1", rps=4, sg=sg)
            route = [mx.zeros(count, mx.uint32), _u32(self.m, count, 1, ntg)]
        else:
            sg, ntg = 8, 160
            lpr = 16 if _is_m4() and self.n == 2304 and routed_slots > 32 else 8
            kernel = _make_unified_moe_kernel(self.n, fids, "grouped", rps=2 if _is_m4() else 4, sg=sg, lpr=lpr)
            plan = _single_expert_plan(count)
            route = [plan, _u32(self.m, 1, ntg, 1 + plan.size // 2)]
        return kernel(
            inputs=[x, weights["codes"].view(mx.uint32), scales, _u32(fid), _u32(0), _u32(0),
                    *self.tables, *route, *extra],
            grid=(ntg * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
            output_shapes=[(count, self.m)], output_dtypes=[mx.float32],
        )[0]


_qwen4_softmax_top8_norm_k = mx.fast.metal_kernel(
    name="qwen4_softmax_top8_norm",
    input_names=["logits"], output_names=["ids", "weights"],
    source="""
        uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.x;
        // Pair the two 128-element reductions used by MLX softmax. Select on
        // rounded probabilities (including underflow), breaking ties by index.
        float p[8], m = -INFINITY;
        for (uint i = 0; i < 8; ++i) {
            uint id = 4 * lane + (i & 3) + (i / 4) * 128;
            p[i] = logits[row * 256 + id];
            m = max(m, p[i]);
        }
        m = simd_max(m);
        float sums[2] = {};
        for (uint i = 0; i < 8; ++i) {
            p[i] = fast::exp(p[i] - m);
            sums[i / 4] += p[i];
        }
        float inv = 1.f / (simd_sum(sums[0]) + simd_sum(sums[1]));
        for (uint i = 0; i < 8; ++i) p[i] *= inv;
        float w[8];
        for (uint j = 0; j < 8; ++j) {
            float best = -1.f;
            uint idx = 0;
            for (uint i = 0; i < 8; ++i) {
                if (p[i] > best) { best = p[i]; idx = i; }
            }
            w[j] = simd_max(best);
            uint id = 4 * lane + (idx & 3) + (idx / 4) * 128;
            uint winner = simd_min(best == w[j] ? id : 256u);
            if (id == winner) p[idx] = -1.f;
            if (lane == 0) ids[row * 8 + j] = winner;
        }
        float total = 0.f;
        for (uint j = 0; j < 8; ++j) total += w[j];
        if (lane < 8) weights[row * 8 + lane] = w[lane] / total;
    """,
)


def _qwen4_softmax_top8_norm(logits):
    rows = logits.shape[0]
    return _qwen4_softmax_top8_norm_k(
        inputs=[logits], grid=(32 * rows, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, 8)] * 2, output_dtypes=[mx.uint32, mx.float32],
    )


def _can_repack_hc_q8(down, up):
    """Keep the existing native 8-bit policy confined to lm6/lm8 mixer pairs."""
    return all(lin.fmt in ("lm6", "lm8") and lin._stage is not None
               and lin.m >= 256 and lin.n >= 256 and lin.n % 64 == 0 and lin.lora_A is None
               for lin in (down, up))


def _linear_weight_bf16(lin):
    """Undo the packed layer's input and output rotations before quantization."""
    if lin._stage is None:
        raise ValueError("Repacking requires a dense stage")
    W = lin._stage.dequant_f16().astype(mx.float32)
    if lin.s_in is not None:
        W = _rot_apply_vec(W, lin.s_in, transpose=True)
    if lin.s_out is not None:
        W = _rot_apply_vec(W.T, lin.s_out, transpose=True).T
    if lin.row_scale is not None:
        W = W * lin.row_scale.astype(mx.float32)[:, None]
    return W.astype(mx.bfloat16)


def _repack_packed_linear_to_mlx_q8(lin: PackedQwen4LinearMLX, extra_rows_bf16: mx.array | None = None):
    w = _linear_weight_bf16(lin)
    if extra_rows_bf16 is not None:
        w = mx.concatenate([w, extra_rows_bf16.astype(mx.bfloat16)], axis=0)
    packed = mx.quantize(w, group_size=64, bits=8)
    mx.eval(*packed)
    return packed


def _q8_matmul(x, packed):
    return mx.quantized_matmul(x, *packed, transpose=True, group_size=64, bits=8)


class PackedQwen4MoEMLX:
    """256-expert MoE + gated shared expert with zero-eval-stall single-launch `UnifiedMoESide` on Metal 4."""

    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        prefix: str | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.luts = luts
        self._training_mode = False
        self.cold_store = cold_store
        self.is_split = bool(layer_meta.get("is_split", False))
        pref = prefix or f"model.language_model.layers.{layer_idx}"

        self.router_w = steering[f"{pref}.mlp.gate.weight"].astype(mx.float32)
        shared_gate_w = steering[f"{pref}.mlp.shared_expert_gate.weight"]
        self.shared_gate_w = shared_gate_w if pref.startswith("mtp.") else shared_gate_w.astype(mx.bfloat16)

        def _mk(sub: str) -> PackedQwen4LinearMLX:
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4LinearMLX(
                info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.shared_gate = _mk("mlp.shared_expert.gate_proj")
        self.shared_up = _mk("mlp.shared_expert.up_proj")
        self.shared_down = _mk("mlp.shared_expert.down_proj")
        self.shared_gu_fused = FusedDenseStageMLX([self.shared_gate, self.shared_up], fast_luts)

        self.gu_s_in = layer_tensors["exp.gu.s_in"].astype(mx.float32)
        self.gu_fmt = np.array(layer_tensors["exp.gu.fmt"], dtype=np.uint8)
        self.dn_fmt = np.array(layer_tensors["exp.dn.fmt"], dtype=np.uint8)
        self.gu_slot = np.array(layer_tensors["exp.gu.hot_slot" if self.is_split else "exp.gu.slot"], dtype=np.int32)
        self.dn_slot = np.array(layer_tensors["exp.dn.hot_slot" if self.is_split else "exp.dn.slot"], dtype=np.int32)

        em = layer_meta["experts"]

        def _side_luts(side, format_ids):
            overrides = expert_lut_overrides(side, em[f"{side}_formats"], format_ids, layer_tensors, luts)
            return luts | overrides if overrides else luts

        self.gu_luts = _side_luts("gu", self.gu_fmt)
        self.dn_luts = _side_luts("dn", self.dn_fmt)

        self.H = int(em["hidden_size"])
        self.I = int(em["intermediate_size"])
        self.E = int(len(self.gu_fmt))
        self.gu_slabs: dict[str, dict[str, mx.array]] = {}
        self.dn_slabs: dict[str, dict[str, mx.array]] = {}

        used = {side: {ID_TO_FMT[int(i)] for i in np.unique(ids)}
                for side, ids in (("gu", self.gu_fmt), ("dn", self.dn_fmt))}
        all_formats = used["gu"] | used["dn"]
        fast_layout = self.H % 256 == 0 and self.I % 256 == 0 and all_formats <= _FAST_MOE_FMTS
        self._disabled_out_rot: dict[str, set[str]] = {}
        self._streamed_sides = {}
        for side, slabs, fmt_ids, slots, width in (
            ("gu", self.gu_slabs, self.gu_fmt, self.gu_slot, 2 * self.I),
            ("dn", self.dn_slabs, self.dn_fmt, self.dn_slot, self.H),
        ):
            formats, self._disabled_out_rot[side] = expert_slab_formats(
                em[f"{side}_formats"], fmt_ids, slots, split=self.is_split,
            )
            if self.is_split and fast_layout:
                n = self.H if side == "gu" else self.I
                tables = self.gu_luts if side == "gu" else self.dn_luts
                side_fast_luts = fast_luts
                if not used[side] & CUSTOM_RTR_FORMATS:
                    overrides = {f: tables[f] for f in used[side] if is_rtr_fmt(f) and tables[f] is not luts.get(f)}
                    if overrides:
                        side_fast_luts = build_fast_luts(overrides, base=fast_luts)
                self._streamed_sides[side] = _StreamedMoESide(used[side], tables, side_fast_luts, width, n)
            for fmt in formats:
                prefix = f"exp.{side}.{fmt}."
                d = {"codes": layer_tensors[prefix + "codes"]}
                if fmt == "nvfp4r":
                    d["block_scales"] = layer_tensors[prefix + "block_scales"]
                    d["outer"] = layer_tensors[prefix + "outer"]
                    d["s_blk"] = layer_tensors[prefix + "s_blk"].astype(mx.float32)
                else:
                    d["scales"] = layer_tensors[prefix + "scales"]
                    if side == "dn":
                        d["s_in"] = mx.array(unpack_signs_np(layer_tensors[prefix + "s_in_bits"], self.I), dtype=mx.float32)
                    signs = self._unpack_output_signs(side, fmt, layer_tensors.get(prefix + "s_out_bits"), width)
                    if signs is not None:
                        d["s_out"] = signs
                slabs[fmt] = d

        # Build zero-sync single-launch Metal 4 UnifiedMoESide for whole-RAM models (H%256==0, I%256==0)
        self._fast_moe = False
        if not self.is_split and fast_layout:
            self._init_fast_mlx_moe(em, fast_luts)
        elif self.is_split:
            mx.eval(self.gu_slabs, self.dn_slabs, self.gu_s_in, self.router_w)

    def _unpack_output_signs(self, side, fmt, bits, width):
        if bits is None or fmt in self._disabled_out_rot[side]:
            return None
        return mx.array(unpack_signs_np(bits, width), dtype=mx.float32)

    def _init_fast_mlx_moe(self, em: dict[str, Any], fast_luts: dict[str, mx.array]) -> None:
        def _build_side(slabs_dict, luts, fmts, fmt_arr, slot_arr, m_dim, n_dim, has_s_in: bool):
            slabs_list = []
            nv_tup = None
            has_nv = "nvfp4r" in slabs_dict
            for f in fmts:
                sd = slabs_dict[f]
                if f == "nvfp4r":
                    nv_tup = (sd["codes"].view(mx.uint32), sd["block_scales"], sd["outer"])
                else:
                    fid = FK_FMT_ID[f]
                    slabs_list.append((fid, sd["codes"].view(mx.uint32), sd["scales"].astype(mx.float16), None, None))

            map_fid = np.zeros(self.E, dtype=np.int32)
            map_loc = np.zeros(self.E, dtype=np.uint32)
            s_in_np = np.ones((self.E, n_dim), dtype=np.int8) if has_s_in else None
            s_blk_np = np.ones((self.E, 16), dtype=np.float32) if has_nv else None

            # Pre-extract numpy sign tables once during load
            s_out_cache = {f: np.array(sd["s_out"], dtype=np.float32) for f, sd in slabs_dict.items() if "s_out" in sd}
            expert_fmts = [ID_TO_FMT[int(fid)] for fid in fmt_arr]
            rotate_out = np.array([f in s_out_cache for f in expert_fmts], dtype=bool)
            s_out_np = np.ones((self.E, m_dim), dtype=np.float32) if rotate_out.any() else None
            s_in_cache = {f: np.array(sd["s_in"], dtype=np.int8) for f, sd in slabs_dict.items() if f != "nvfp4r"} if has_s_in else {}
            s_blk_cache = np.array(slabs_dict["nvfp4r"]["s_blk"], dtype=np.float32) if has_nv else None

            for e, f in enumerate(expert_fmts):
                loc = int(slot_arr[e])
                map_loc[e] = loc
                if f == "nvfp4r":
                    map_fid[e] = 7
                    s_blk_np[e] = s_blk_cache[loc]
                else:
                    map_fid[e] = FK_FMT_ID[f]
                    if rotate_out[e]:
                        s_out_np[e] = s_out_cache[f][loc]
                    if has_s_in:
                        s_in_np[e] = s_in_cache[f][loc]

            overrides = {f: table for f, table in luts.items() if table is not self.luts.get(f)}
            side = UnifiedMoESide(
                slabs_list,
                mx.array(map_fid),
                mx.array(map_loc),
                m_dim, n_dim,
                build_fast_luts(overrides, base=fast_luts) if overrides else fast_luts,
                nvfp4_slab=nv_tup,
            )
            s_out_mx = mx.array(s_out_np) if s_out_np is not None else None
            out_mask = mx.array(rotate_out) if s_out_np is not None and not rotate_out.all() else None
            s_in_mx = mx.array(s_in_np) if has_s_in else None
            s_blk_mx = mx.array(s_blk_np) if has_nv else None
            mx.eval([v for v in (s_out_mx, out_mask, s_in_mx, s_blk_mx) if v is not None])
            return side, s_out_mx, out_mask, s_in_mx, s_blk_mx

        (
            self._gu_side, self._gu_s_out_all, self._gu_out_mask, _, self._gu_s_blk_all,
        ) = _build_side(self.gu_slabs, self.gu_luts, em["gu_formats"], self.gu_fmt, self.gu_slot, 2 * self.I, self.H, has_s_in=False)
        (
            self._dn_side, self._dn_s_out_all, self._dn_out_mask, self._dn_s_in_all, self._dn_s_blk_all,
        ) = _build_side(self.dn_slabs, self.dn_luts, em["dn_formats"], self.dn_fmt, self.dn_slot, self.H, self.I, has_s_in=True)
        # Both unified buffers and their sign tables are materialized at this point.
        self.gu_slabs.clear()
        self.dn_slabs.clear()
        self._fast_moe = True

    @staticmethod
    def _unified_weights(e, fmt, side, s_blk, s_out, mask):
        """Read one expert from the single packed allocation owned by UnifiedMoESide."""
        m, n = side.m_rows, side.n_cols

        def take(buffer, offsets, width):
            return mx.slice(buffer, offsets[e:e + 1], [0], [m * width]).reshape(m, width)

        if fmt == "nvfp4r":
            return dict(codes=take(side.codes, side.exp_code_off, n // 8).view(mx.uint8),
                        block_scales=take(side.nv_scales, side.exp_nv_scale_off, n // 16),
                        outer=side.nv_outer[e], s_blk=s_blk[e])
        weights = dict(codes=take(side.codes, side.exp_code_off, rtr_wpr(n, fmt)),
                       scales=take(side.scales, side.exp_scale_off, 1).reshape(m))
        if s_out is not None and (mask is None or np.asarray(mask)[e]):
            weights["s_out"] = s_out[e]
        return weights

    def _expert_weights(self, e):
        gf, df = ID_TO_FMT[int(self.gu_fmt[e])], ID_TO_FMT[int(self.dn_fmt[e])]
        if self._fast_moe:
            gu = self._unified_weights(e, gf, self._gu_side, self._gu_s_blk_all, self._gu_s_out_all, self._gu_out_mask)
            dn = self._unified_weights(e, df, self._dn_side, self._dn_s_blk_all, self._dn_s_out_all, self._dn_out_mask)
            dn["s_in"] = self._dn_s_in_all[e]
        elif self.gu_slot[e] >= 0:
            gu = {k: v[self.gu_slot[e]] for k, v in self.gu_slabs[gf].items()}
            dn = {k: v[self.dn_slot[e]] for k, v in self.dn_slabs[df].items()}
        else:
            raw = self.cold_store.get_expert_raw(self.layer_idx, e)

            def unpack(side, fmt, width):
                parts = raw[side]
                weights = {k: mx.array(v) for k, v in parts.items() if k not in ("s_in_bits", "s_out_bits")}
                if "s_in_bits" in parts:
                    weights["s_in"] = mx.array(unpack_signs_np(parts["s_in_bits"], self.I), dtype=mx.float32)
                signs = self._unpack_output_signs(side, fmt, parts.get("s_out_bits"), width)
                if signs is not None:
                    weights["s_out"] = signs
                return weights

            gu = unpack("gu", gf, 2 * self.I)
            dn = unpack("dn", df, self.H)
        return gf, df, gu, dn

    def _run_one_expert(self, e: int, x: mx.array, xr_gu: mx.array, routed_slots: int):
        gf, df, gu, dn = self._expert_weights(e)

        def project(side, fmt, weights, x, xr, m, n, tables):
            signs = weights.get("s_out")
            if side in self._streamed_sides:
                if fmt == "nvfp4r":
                    xr = _block16_rht_in_mx(x, weights["s_blk"])
                elif xr is None:
                    xr = _rot_apply_vec(x, weights["s_in"])
                y = self._streamed_sides[side](xr, fmt, weights, routed_slots)
                return _rot_apply_vec(y, signs, transpose=True) if signs is not None else y
            if fmt == "nvfp4r":
                return _packed_matvec_mx(x, fmt, weights["codes"], None, None, m, n,
                                         block_scales=weights["block_scales"], outer=weights["outer"], s_blk=weights["s_blk"])
            return _packed_matvec_mx(x if xr is None else xr, fmt, weights["codes"], weights["scales"], tables[fmt],
                                     m, n, s_in=weights.get("s_in"), s_out=signs, pre_rotated=xr is not None)

        gu_out = project("gu", gf, gu, x, xr_gu, 2 * self.I, self.H, self.gu_luts).astype(x.dtype)
        mid = _pc_swiglu_c(gu_out, self.I)
        return project("dn", df, dn, mid, None, self.H, self.I, self.dn_luts), gu_out

    def _fast_experts(self, x, part, top_w=None, sh=None):
        """Reuse one expert ordering for both tiled projections."""
        k = part.shape[1]
        eids = part.reshape(-1).astype(mx.uint32)
        order = compute_moe_sorted_offsets(eids, self.E) if eids.size > _MAX_ROUTED_SLOTS else None
        xr_gu = _rot_apply_vec(x, self.gu_s_in, out_half=True)

        if self._gu_s_blk_all is not None:
            x_rep = mx.repeat(x, k, axis=0)
            xr_rep = mx.repeat(xr_gu, k, axis=0)
            x_nv = _block16_rht_in_mx(x_rep, self._gu_s_blk_all[eids]).astype(mx.float16)
            gu_y = self._gu_side(xr_rep, eids, x_div=1, x_raw_f16=x_nv, sorted_cache=order)
        else:
            gu_y = self._gu_side(xr_gu, eids, x_div=k, sorted_cache=order)
        gu_out = _rotate_expert_output(gu_y, eids, self._gu_s_out_all, self._gu_out_mask).astype(x.dtype)

        signs = self._dn_s_in_all[eids]
        if self.I == 512 and self._dn_s_blk_all is None and self._gu_s_out_all is None:
            xr_dn = _qwen4_swiglu_rht512(gu_out, signs)
        else:
            mid = _pc_swiglu_c(gu_out, self.I)
            xr_dn = _rot_apply_vec(mid, signs, out_half=True)

        if self._dn_s_blk_all is not None:
            mid_nv = _block16_rht_in_mx(mid, self._dn_s_blk_all[eids]).astype(mx.float16)
            dn_y = self._dn_side(xr_dn, eids, x_div=1, x_raw_f16=mid_nv, sorted_cache=order)
        else:
            dn_y = self._dn_side(xr_dn, eids, x_div=1, sorted_cache=order)
        dn_out = _rotate_expert_output(dn_y, eids, self._dn_s_out_all, self._dn_out_mask)

        if self._training_mode:
            return dn_out, gu_out
        if k == 8 and dn_out.dtype == top_w.dtype == mx.float32 and mx.default_device() == mx.gpu:
            return _q4_moe_sum(dn_out, top_w, sh)
        return _moe_reduce_c(dn_out, top_w, sh, x.shape[0], k, self.H)

    def _experts_vjp(self, inputs, grads, outputs):
        x, part = inputs
        # Only dn feeds the loss. gu is saved for the SwiGLU derivative.
        g_dn, _ = grads
        _, gu_out = outputs
        ids = np.asarray(part).reshape(-1)
        chunks, positions, pending = [], [], []
        experts = np.unique(ids)
        for i, e in enumerate(experts, 1):
            pos = mx.array(np.flatnonzero(ids == e), mx.int32)
            gf, df, gu, dn = self._expert_weights(e)
            g_mid = _packed_transpose(g_dn[pos], df, self.H, self.I, lut=self.dn_luts.get(df), **dn)
            _, (g_gu,) = mx.vjp(lambda z: _pc_swiglu_c(z, self.I), [gu_out[pos]], [g_mid.astype(x.dtype)])
            dx = _packed_transpose(g_gu, gf, 2 * self.I, self.H, lut=self.gu_luts.get(gf), s_in=self.gu_s_in, **gu)
            positions.append(pos)
            pending.append(dx)
            # Bound decoded weights for resident packs as well as flash.
            # Finish the partial group too, before another layer is replayed.
            if i % 8 == 0 or i == len(experts) or self.gu_slot[e] < 0:
                chunks.append(_materialize(mx.concatenate(pending)))
                pending.clear()
        rows = mx.concatenate(positions) // part.shape[1]
        gx = mx.zeros(x.shape, mx.float32).at[rows].add(mx.concatenate(chunks))
        return gx.astype(x.dtype), mx.zeros_like(part)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        N = x.shape[0]
        k = self.cfg.num_experts_per_tok
        kth = min(k, self.E - 1)  # argpartition needs an in-range index even when routing to every expert.

        sh_g, sh_u = self.shared_gu_fused(x)
        sh = self.shared_down(nn.silu(sh_g) * sh_u)
        sh = mx.sigmoid(_steering_linear(x, self.shared_gate_w)) * sh

        logits = x.astype(mx.float32) @ self.router_w.T
        if not self._training_mode and self.E == 256 and k == 8 and self.cfg.norm_topk_prob and mx.default_device() == mx.gpu:
            part, top_w = _qwen4_softmax_top8_norm(logits)
        else:
            probs = mx.softmax(logits, axis=-1)
            part = mx.argpartition(-probs, kth, axis=-1)[:, :k]
            if self._training_mode:
                # Hold the discrete choices fixed and differentiate the selected probabilities.
                part = mx.stop_gradient(part)
            top_w = mx.take_along_axis(probs, part, axis=-1)
            if self.cfg.norm_topk_prob:
                top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)

        run = self._fast_experts if self._fast_moe else self._stream_experts
        chunk_n = max(1, _MAX_ROUTED_SLOTS // k) if self._streamed_sides else N
        if self._training_mode:
            # Resident packs can process the entire prefill. Group streamed chunks
            # for backward so each active expert is decoded only once per batch.
            def routed(x, part):
                if N <= chunk_n:
                    return run(x, part)
                chunks = [run(x[i:i + chunk_n], part[i:i + chunk_n]) for i in range(0, N, chunk_n)]
                return tuple(mx.concatenate(values) for values in zip(*chunks))

            dn, _ = _with_vjp(routed, self._experts_vjp)(x, part)
            return _moe_reduce_c(dn, top_w, sh, N, k, H).reshape(B, T, H)

        if N <= chunk_n:
            return run(x, part, top_w, sh).reshape(B, T, H)
        chunks = []
        for start in range(0, N, chunk_n):
            rows = slice(start, start + chunk_n)
            chunks.append(self._stream_experts(x[rows], part[rows], top_w[rows], sh[rows], N * k))
        return mx.concatenate(chunks).reshape(B, T, H)

    def _stream_experts(self, x, part, top_w=None, sh=None, routed_slots=None):
        N, H = x.shape
        k = part.shape[1]
        # Stream one expert at a time, then restore router order for the same reduction as whole packs.
        ids = np.asarray(part).reshape(-1)
        xr_all = _rot_apply_vec(x, self.gu_s_in, transpose=False)
        positions, outputs, gates = [], [], []
        for e in np.unique(ids):
            pos = np.flatnonzero(ids == e)
            tok = mx.array(pos // k, dtype=mx.int32)
            y, gu = self._run_one_expert(e, x[tok], xr_all[tok], routed_slots or N * k)
            y = y.astype(mx.float32)
            if self._training_mode:
                gates.append(gu)
            if self.gu_slot[e] < 0:
                # Break the lazy graph's references to cold weights before staging another expert.
                mx.eval(y)
            positions.append(pos)
            outputs.append(y)
        order = mx.array(np.argsort(np.concatenate(positions)), dtype=mx.int32)
        routed = mx.concatenate(outputs)[order]
        if self._training_mode:
            return routed, mx.concatenate(gates)[order]
        return _moe_reduce_c(routed, top_w, sh, N, k, H)


class Qwen4GatedResidualMLX:
    def __init__(self, prefix: str, layer_idx: int | None, layer_tensors, layer_meta, steering, luts, fast_luts, cfg: Qwen4Config, use_combine: bool = True):
        self.hc_count = cfg.hc_count
        self.inv_hc = 1.0 / float(cfg.hc_count)
        self.hidden_size = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        native = prefix.startswith("mtp.")
        def weight(role):
            w = steering[f"{prefix}.{role}.weight"]
            return w if native else w.astype(mx.bfloat16)
        self.hc_norm = weight("hc_norm")
        self.use_combine = use_combine
        self.block_inject = weight("block_inject_weight") if use_combine else None
        self._fast_q8 = False

        if layer_idx is None:
            self._down_w = weight("input_mix_weight_down")
            self._up_w = weight("input_mix_weight_up")
            self.down = lambda x: _steering_linear(x, self._down_w)
            self.up = lambda x: _steering_linear(x, self._up_w)
        else:
            sub_base = prefix.split(f"layers.{layer_idx}.")[-1]
            def _mk(s: str):
                sub = f"{sub_base}.{s}"
                info = layer_meta["linears"][sub]
                td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
                return PackedQwen4LinearMLX(
                    info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                    lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                    lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                    row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
                )
            dn = _mk("input_mix_weight_down")
            up = _mk("input_mix_weight_up")
            if not native and _can_repack_hc_q8(dn, up):
                self.down = dn._as_q8(self.block_inject)
                self.up = up._as_q8()
                self._fast_q8 = True
                self.block_inject = None
                del dn, up
                mx.clear_cache()
            else:
                self.down = dn
                self.up = up

    def __call__(self, hyper_input: mx.array, *, training=False):
        # The final mixer has dense steering weights instead of packed linears.
        training = getattr(self.down, "_training_mode", training)
        norm = _rms_norm_group_c if training else qwen4_rms_norm_mx
        mix = _hc_mix_reference if training else _hc_mix_c
        h_norm = norm(hyper_input, self.hc_norm, self.eps, self.hidden_size)
        if self._fast_q8:
            # Only the first rows are the projection. Injection shares its matmul.
            dn_all = self.down._q8(h_norm)
            down = self.down._post(dn_all[..., :self.down.m], h_norm)
        else:
            down = self.down(h_norm)
        mix_w = _hc_silu_div_c(down, self.inv_hc)
        mixed = mix(self.up(mix_w), h_norm, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        raw = dn_all[..., self.down.m:] if self._fast_q8 else _steering_linear(h_norm, self.block_inject)
        inj = _hc_inj_c(raw, self.inv_hc)
        return mixed, hyper_input, inj


def _grown_capacity(cap: int, needed: int, alignment: int = 1) -> int:
    n = max(needed, cap + min(cap, 4096))
    return ((n + alignment - 1) // alignment) * alignment


def _pad_capacity(a: mx.array, axis: int, capacity: int) -> mx.array:
    pad = [(0, 0)] * a.ndim
    pad[axis] = (0, capacity - a.shape[axis])
    grown = mx.pad(a, pad)
    # Release the previous allocation before growing the next buffer.
    mx.eval(grown)
    return grown


def _write_ring(ring: mx.array, raw: mx.array, start: int) -> mx.array:
    size = ring.shape[1]
    count = min(size, raw.shape[1])
    offset = (start + raw.shape[1] - count) % size
    first = min(count, size - offset)
    ring = mx.array(ring)
    tail = raw[:, -count:]
    ring[:, offset:offset + first] = tail[:, :first]
    if first < count:
        ring[:, :count - first] = tail[:, first:]
    return ring


class Qwen4CacheMLX:
    """Mutable pre-allocated inference cache for Qwen4-35B-A3B on MLX."""

    _kv_names = ("k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias")

    def __init__(
        self,
        cfg: Qwen4Config,
        max_seq: int = 2048,
        kv_mode: str | None = None,
    ):
        self.cfg = cfg
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self.bits = {"bf16": 0, "q8_0": 8, "q4_0": 4}[self.kv_mode]
        self.raw_ring = max(8, 2 * cfg.indexer_compress_ratio)
        gs = cfg.indexer_compress_ratio
        self.cap = ((max(64, int(max_seq)) + gs - 1) // gs) * gs
        self.clear()

    def clear(self) -> None:
        self.seen_tokens = 0
        self.rope_delta = 0
        self.gdn_conv: dict[int, mx.array | None] = {}
        self.gdn_rec: dict[int, mx.array | None] = {}
        self.gdn_tail = {}
        self.k_cache: dict[int, mx.array] = {}
        self.v_cache: dict[int, mx.array] = {}
        self.k_scale: dict[int, mx.array] = {}
        self.v_scale: dict[int, mx.array] = {}
        self.k_bias: dict[int, mx.array] = {}
        self.v_bias: dict[int, mx.array] = {}
        self.qsa_k_raw: dict[int, mx.array | None] = {}
        self.qsa_k_cmp: dict[int, mx.array | None] = {}
        self.ple_ctx: dict[int, np.ndarray | None] = {}
        self.ple_conv: dict[int, mx.array | None] = {}

        # Per-step state for speculative verification.
        self.gdn_conv_hist: dict[int, list[mx.array]] = {}
        self.gdn_rec_hist: dict[int, list[mx.array]] = {}
        self.ple_conv_hist: dict[int, list[mx.array]] = {}
        self.qsa_raw_hist: dict[int, tuple[mx.array, mx.array]] = {}
        self.ple_ctx_hist: dict[int, np.ndarray] = {}

    def clear_verify_history(self) -> None:
        self.gdn_conv_hist.clear()
        self.gdn_rec_hist.clear()
        self.ple_conv_hist.clear()
        self.qsa_raw_hist.clear()
        self.ple_ctx_hist.clear()

    def rollback_verify(
        self,
        n_keep: int,
        start_pos: int,
        prev_ple_ctx: dict[int, np.ndarray] | None = None,
        kept_ids: list[int] | None = None,
    ) -> None:
        """Restore recurrent states and the raw indexer ring at the accepted boundary."""
        idx = n_keep - 1
        for li, hl in self.gdn_conv_hist.items():
            self.gdn_conv[li] = hl[idx]
        for li, hl in self.gdn_rec_hist.items():
            self.gdn_rec[li] = hl[idx]
        for li, hl in self.ple_conv_hist.items():
            self.ple_conv[li] = hl[idx]
        for li, (old_ring, incoming) in self.qsa_raw_hist.items():
            self.qsa_k_raw[li] = _write_ring(old_ring, incoming[:, :n_keep], start_pos)
        if self.ple_ctx_hist:
            for li, hist in self.ple_ctx_hist.items():
                self.ple_ctx[li] = hist[:, n_keep:n_keep + self.cfg.ngram_size - 1].copy()
        elif prev_ple_ctx is not None and kept_ids is not None:
            ctx_len = self.cfg.ngram_size - 1
            for li, prev in prev_ple_ctx.items():
                seq = np.concatenate([prev[0], np.asarray(kept_ids, dtype=np.int64)])
                self.ple_ctx[li] = seq[-ctx_len:].reshape(1, ctx_len).copy()
        self.seen_tokens = start_pos + n_keep
        self.clear_verify_history()

    def ensure_capacity(self, needed: int, batch_size: int = 1) -> None:
        if needed <= self.cap:
            return
        gs = self.cfg.indexer_compress_ratio
        new_cap = _grown_capacity(self.cap, needed, gs)
        for name in self._kv_names:
            buffers = getattr(self, name)
            for li in buffers:
                buffers[li] = _pad_capacity(buffers[li], 2, new_cap)
        for li in self.qsa_k_cmp:
            self.qsa_k_cmp[li] = _pad_capacity(self.qsa_k_cmp[li], 1, new_cap // gs)
        self.cap = new_cap

    def append_kv(self, li: int, start: int, k: mx.array, v: mx.array):
        """Append a chunk and return packed K/V components, still at cache capacity."""
        stored = []
        for x, names in ((k, self._kv_names[:3]), (v, self._kv_names[3:])):
            parts = mx.quantize(x, group_size=32, bits=self.bits) if self.bits else (x,)
            group = []
            for part, name in zip(parts, names):
                buffers = getattr(self, name)
                if li not in buffers:
                    b, h, _, d = part.shape
                    buffers[li] = mx.zeros((b, h, self.cap, d), dtype=part.dtype)
                buffers[li][:, :, start:start + x.shape[2]] = part
                group.append(buffers[li])
            stored.append(group)
        return stored

    def write_raw_ring(self, li, ring, raw, start):
        self.qsa_k_raw[li] = _write_ring(ring, raw, start)

    def materialize(self, *outputs) -> None:
        mx.eval(*outputs, self.gdn_rec, self.gdn_tail, self.gdn_conv, self.ple_conv, self.qsa_k_raw,
                self.qsa_k_cmp, *(getattr(self, name) for name in self._kv_names))

    def clone_state(self) -> dict[str, Any]:
        return {
            "seen": self.seen_tokens,
            "rope_delta": self.rope_delta,
            "qsa_k_raw": {li: mx.array(r) for li, r in self.qsa_k_raw.items()},
            "gdn_conv": dict(self.gdn_conv),
            "gdn_rec": dict(self.gdn_rec),
            "ple_ctx": {k: None if v is None else v.copy() for k, v in self.ple_ctx.items()},
            "ple_conv": dict(self.ple_conv),
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.seen_tokens = snap["seen"]
        self.rope_delta = snap.get("rope_delta", 0)
        self.qsa_k_raw = {li: mx.array(r) for li, r in snap["qsa_k_raw"].items()}
        self.gdn_conv = dict(snap["gdn_conv"])
        self.gdn_rec = dict(snap["gdn_rec"])
        self.gdn_tail.clear()
        self.ple_ctx = {k: None if v is None else v.copy() for k, v in snap["ple_ctx"].items()}
        self.ple_conv = dict(snap["ple_conv"])

    def snapshot_cpu(self, n_tokens: int | None = None) -> dict[str, Any]:
        """Compact snapshot in unified memory. Recurrent state is exact at the current boundary."""
        seen = self.seen_tokens
        if n_tokens is not None and n_tokens != seen:
            raise ValueError("Qwen4 snapshots must be taken at the current token boundary")
        snap = self.clone_state()
        snap.update(seen_tokens=seen, kv_mode=self.kv_mode)
        for name in self._kv_names:
            snap[name] = {li: mx.array(a[:, :, :seen]) for li, a in getattr(self, name).items()}
        groups = seen // self.cfg.indexer_compress_ratio
        snap["qsa_k_cmp"] = {li: mx.array(a[:, :groups]) for li, a in self.qsa_k_cmp.items()}
        # Convolution tails may be small views of whole prefill chunks.
        for name in ("gdn_conv", "ple_conv"):
            snap[name] = {li: mx.array(a) for li, a in snap[name].items()}
        mx.eval(snap)
        return snap

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        if snap["kv_mode"] != self.kv_mode:
            raise ValueError("Qwen4 snapshot KV mode differs from the active cache")
        gs = self.cfg.indexer_compress_ratio
        self.cap = max(self.cap, ((snap["seen_tokens"] + gs - 1) // gs) * gs)
        for name in self._kv_names:
            setattr(self, name, {li: _pad_capacity(a, 2, self.cap) for li, a in snap[name].items()})
        self.qsa_k_cmp = {li: _pad_capacity(a, 1, self.cap // gs) for li, a in snap["qsa_k_cmp"].items()}
        self.restore_state(snap)
        self.clear_verify_history()


def _unpack_kv(parts: list[mx.array] | tuple, bits: int) -> mx.array:
    return mx.dequantize(*parts, group_size=32, bits=bits) if bits else parts[0]


def _gather_kv(parts, indices: mx.array, bits: int) -> mx.array:
    # [B, queries, selected] -> [B * queries, KV heads, selected, D]
    b, n, count = indices.shape
    heads = parts[0].shape[1]
    batches = mx.arange(b)[:, None, None, None]
    kv_heads = mx.arange(heads)[None, None, :, None]
    rows = [a[batches, kv_heads, indices[:, :, None, :]].reshape(b * n, heads, count, -1)
            for a in parts]
    return _unpack_kv(rows, bits)


@lru_cache(None)
def _q4_qsa_sparse_sdpa_k(bits: int):
    # K and V share the same packing. MLX affine dequantization rounds the
    # fused multiply-add once to the scale dtype, before the FP32 dot product.
    names = ["q", "selected", "params", "keys", "values"]
    if bits:
        names += ["ks", "kb", "vs", "vb"]
        load = """
            uint word = ix / (32 / BITS);
            uint group = ix / 32;
            uint kw = keys[word], vw = values[word];
            constexpr uint mask = (1u << BITS) - 1u;
            for (uint u = 0; u < VEC; ++u) {
                uint shift = u * BITS;
                float k = float((kw >> shift) & mask);
                float v = float((vw >> shift) & mask);
                tk[j + u] = KV(fma(k, float(ks[group]), float(kb[group])));
                tv[j + u] = KV(fma(v, float(vs[group]), float(vb[group])));
            }
        """
    else:
        load = """
            tk[j] = keys[ix];
            tv[j] = values[ix];
        """
    source = """
        constexpr uint W = (D + 31) / 32;
        constexpr uint NT = NS * 32;
        threadgroup KV tk[BK * D], tv[BK * D];
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint b = threadgroup_position_in_grid.z;
        uint t = threadgroup_position_in_grid.y;
        uint kvh = threadgroup_position_in_grid.x / ((R + NS - 1) / NS);
        uint h = threadgroup_position_in_grid.x % ((R + NS - 1) / NS) * NS + sg;
        uint qh = kvh * R + h;
        uint length = q_shape[2], keep = selected_shape[2];
        uint qbase = ((b * q_shape[1] + qh) * length + t) * D;
        uint kbase = (b * keys_shape[1] + kvh) * keys_shape[2];
        uint count = params[0] + t + 1;
        uint complete = count / GS;
        uint picked = min(complete, keep) * GS;
        uint n = picked + count % GS;
        const auto sel = selected + (b * length + t) * keep;
        float query[W], acc[W] = {};
        for (uint i = 0; i < W; ++i) {
            uint c = i * 32 + lane;
            query[i] = h < R && c < D ? float(q[qbase + c]) * rsqrt(float(D)) : 0.f;
        }
        float m = -INFINITY, l = 0.f;
        for (uint base = 0; base < n; base += BK) {
            uint rows = min(uint(BK), n - base);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = thread_index_in_threadgroup * VEC; j < BK * D; j += VEC * NT) {
                // Duplicate a valid row for padding. Its score is masked below,
                // keeping the entire dot product and value loop branch-free.
                uint s = min(base + j / D, n - 1);
                uint pos = (s < picked ? sel[s / GS] : complete) * GS + s % GS;
                uint ix = (kbase + pos) * D + j % D;
    """ + load + """
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // One rescale per tile. No partial probabilities leave the group.
            float scores[BK], next_m = m;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < BK; ++r) {
                float a = 0.f;
                for (uint i = 0; i < W; ++i) {
                    uint c = i * 32 + lane;
                    if (c < D) a += query[i] * float(tk[r * D + c]);
                }
                a = simd_sum(a);
                scores[r] = r < rows ? a : -INFINITY;
                next_m = max(next_m, scores[r]);
            }
            float decay = fast::exp(m - next_m);
            l *= decay;
            for (uint i = 0; i < W; ++i) acc[i] *= decay;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < BK; ++r) {
                float weight = fast::exp(scores[r] - next_m);
                l += weight;
                for (uint i = 0; i < W; ++i) {
                    uint c = i * 32 + lane;
                    if (c < D) acc[i] += weight * float(tv[r * D + c]);
                }
            }
            m = next_m;
        }
        for (uint i = 0; i < W; ++i) {
            uint c = i * 32 + lane;
            if (h < R && c < D) out[qbase + c] = Q(acc[i] / l);
        }
    """
    return mx.fast.metal_kernel(name=f"q4_qsa_sparse_sdpa_{bits}", input_names=names,
                                output_names=["out"], source=source)


def _qsa_sparse_metal(q, selected, k_parts, v_parts, start, gs, bits):
    b, heads, length, dim = q.shape
    kv_heads = k_parts[0].shape[1]
    ratio = heads // kv_heads
    ns = min(ratio, 8)
    dtype = k_parts[1 if bits else 0].dtype
    # The two on-chip tiles together take at most 16 KiB.
    bk = min(16, (8192 // dim) // (4 if dtype == mx.float32 else 2))
    return _q4_qsa_sparse_sdpa_k(bits)(
        inputs=[q, selected, _u32(start), k_parts[0], v_parts[0], *k_parts[1:], *v_parts[1:]],
        template=[("D", dim), ("R", ratio), ("NS", ns), ("BK", bk), ("GS", gs),
                  ("BITS", bits), ("VEC", 32 // bits if bits else 1), ("KV", dtype), ("Q", q.dtype)],
        grid=(kv_heads * ((ratio + ns - 1) // ns) * ns * 32, length, b),
        threadgroup=(ns * 32, 1, 1), output_shapes=[q.shape], output_dtypes=[q.dtype],
    )[0]


def _qsa_attention(q, iq, groups, k_parts, v_parts, *, start: int, gs: int, budget: int, bits: int, training=False):
    b, heads, length, dim = q.shape
    end = start + length
    scale = dim ** -0.5
    # The Metal matrix SDPA rounds scores for both BF16 and FP32 (including
    # 256-wide heads). Use one FP32 pass over all groups in that case. The
    # vector kernel and CPU do not need this workaround.
    precise = (mx.default_device() == mx.gpu and length > 8 and dim <= 2048
               and q.dtype in (mx.bfloat16, mx.float32))
    if end <= budget and (training or not precise):
        k, v = (_unpack_kv([a[:, :, :end] for a in parts], bits) for parts in (k_parts, v_parts))
        if training:
            # MLX's short-query vector kernel omits the logsumexp needed by
            # backward. Left padding keeps the causal mask aligned to the keys.
            if length <= 8:
                q = mx.pad(q, [(0, 0), (0, 0), (16 - length, 0), (0, 0)])
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")[:, :, -length:]
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale,
                                                    mask="causal" if length > 1 else None)

    # Rank only completed groups, with stable ties at the budget boundary.
    # Incomplete groups are added separately, including for a one-token query.
    n_groups = end // gs
    keep = min(budget // gs, n_groups)
    candidates = mx.arange(n_groups, dtype=mx.uint32)
    if keep == n_groups:
        selected = mx.broadcast_to(candidates, (b, length, keep))
    else:
        keys = groups[:, :n_groups].astype(mx.float32).transpose(0, 2, 1)
        tiles = []
        for t in range(0, length, 128):
            n = min(128, length - t)
            complete = mx.arange(start + t + 1, start + t + n + 1)[None, :, None] // gs
            iq_tile = iq[:, t:t + n].reshape(b, n * iq.shape[2], -1).astype(mx.float32)
            scores = mx.maximum(iq_tile @ keys, 0).reshape(b, n, iq.shape[2], n_groups).sum(axis=2)
            scores = mx.where(candidates < complete, scores, -mx.inf)
            tiles.append(mx.argsort(-scores, axis=-1)[..., :keep])
        selected = tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=1)

    if training:
        selected = mx.stop_gradient(selected)
    elif mx.default_device() == mx.gpu and bits in (0, 4, 8) and dim <= 2048:
        return _qsa_sparse_metal(q, selected, k_parts, v_parts, start, gs, bits)

    if training and not bits:
        # Several queries gather the same rows. Accumulate their scatter-add
        # gradients in float32, independent of the order of bfloat16 updates.
        k_parts, v_parts = ([parts[0].astype(mx.float32)] for parts in (k_parts, v_parts))
    offsets = mx.arange(gs)
    outputs = []
    row_bytes = sum(a.shape[-1] * a.itemsize for parts in (k_parts, v_parts) for a in parts)
    if bits:
        row_bytes += 2 * dim * q.itemsize
    gather_bytes = b * k_parts[0].shape[1] * (budget + gs) * row_bytes
    gather_tile = max(1, min(16, (16 << 20) // gather_bytes))
    for t in range(0, length, gather_tile):
        n = min(gather_tile, length - t)
        counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
        complete = counts // gs
        tokens = (selected[:, t:t + n, :, None].astype(mx.int32) * gs + offsets).reshape(b, n, keep * gs)
        tails = mx.broadcast_to(complete * gs + offsets, (b, n, gs))
        indices = mx.minimum(mx.concatenate([tokens, tails], axis=-1), end - 1)
        valid = mx.concatenate([tokens < complete * gs, tails < counts], axis=-1)
        qt = q[:, :, t:t + n].transpose(0, 2, 1, 3).reshape(b * n, heads, 1, dim)
        kt, vt = (_gather_kv(parts, indices, bits) for parts in (k_parts, v_parts))
        if training:
            kt, vt = kt.astype(q.dtype), vt.astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(qt, kt, vt, scale=scale, mask=valid.reshape(b * n, 1, 1, -1))
        if length > gather_tile:
            mx.eval(out)
        outputs.append(out.reshape(b, n, heads, dim).transpose(0, 2, 1, 3))
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


class Qwen4DecoderLayerMLX:
    _training_mode = False
    _gate_loras = None

    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        ple_reader: PLETableReader | None = None,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        prefix: str | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.layer_type = cfg.layer_types[layer_idx]
        pref = prefix or f"model.language_model.layers.{layer_idx}"

        def _mk(sub: str) -> PackedQwen4LinearMLX:
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4LinearMLX(
                info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.attn_hc = Qwen4GatedResidualMLX(f"{pref}.attn_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True)
        self.mlp_hc = Qwen4GatedResidualMLX(f"{pref}.mlp_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True)
        self.mlp = PackedQwen4MoEMLX(layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg,
                                    cold_store=cold_store, prefix=pref)

        self.has_ple = (layer_idx + 1) in cfg.ple_layer_ids
        if self.has_ple:
            assert ple_reader is not None
            self.ple_reader = ple_reader
            self.ple_key_proj = _mk("ple.key_proj")
            self.ple_value_proj = _mk("ple.value_proj")
            self.ple_kv_fused = FusedDenseStageMLX([self.ple_key_proj, self.ple_value_proj], fast_luts)
            self.ple_norm_key = steering[f"{pref}.ple.norm_key.weight"].astype(mx.bfloat16)
            self.ple_norm_query = steering[f"{pref}.ple.norm_query.weight"].astype(mx.bfloat16)
            self.ple_norm_conv = steering[f"{pref}.ple.norm_conv.weight"].astype(mx.bfloat16)
            self.ple_conv_w = steering[f"{pref}.ple.conv1d.weight"].squeeze(1).T.astype(mx.float32)  # [4, 8192]
            self.ple_mult = np.array(steering[f"{pref}.ple.ple_embedding.layer_multipliers"], dtype=np.int64)
            self.ple_vsizes = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"], dtype=np.int64)
            self.ple_offsets = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"], dtype=np.int64)
            self.ple_dilation = cfg.ngram_size
            self.ple_state_len = (cfg.ple_conv_kernel_size - 1) * self.ple_dilation

        if self.layer_type == "linear_attention":
            self.in_proj_qkv = _mk("linear_attn.in_proj_qkv")
            self.in_proj_z = _mk("linear_attn.in_proj_z")
            self.qkvz_fused = FusedDenseStageMLX([self.in_proj_qkv, self.in_proj_z], fast_luts)
            self.out_proj = _mk("linear_attn.out_proj")
            self.in_proj_ab = mx.concatenate([
                steering[f"{pref}.linear_attn.in_proj_a.weight"].astype(mx.bfloat16),
                steering[f"{pref}.linear_attn.in_proj_b.weight"].astype(mx.bfloat16),
            ], axis=0)
            self._gate_loras = ([], [])
            self.conv_w = steering[f"{pref}.linear_attn.conv1d.weight"].squeeze(1).T.astype(mx.float32)
            self.A_log = steering[f"{pref}.linear_attn.A_log"].astype(mx.float32)
            self.A_exp_neg = -mx.exp(self.A_log)
            self.dt_bias = steering[f"{pref}.linear_attn.dt_bias"].astype(mx.float32)
            self.gdn_norm_w = steering[f"{pref}.linear_attn.norm.weight"].astype(mx.bfloat16)
            self.key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            self.val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        else:
            self.q_proj = _mk("self_attn.q_proj")
            native = pref.startswith("mtp.")
            def attn_weight(role):
                w = steering[f"{pref}.self_attn.{role}.weight"]
                return w if native else w.astype(mx.bfloat16)
            if native:
                # The native packer leaves both matrices in steering at source precision.
                k_weight, v_weight = attn_weight("k_proj"), attn_weight("v_proj")
                q_proj = self.q_proj
                self.qkv_fused = lambda x: (q_proj(x), _steering_linear(x, k_weight), _steering_linear(x, v_weight))
            else:
                self.k_proj = _mk("self_attn.k_proj")
                self.v_proj = _mk("self_attn.v_proj")
                self.qkv_fused = FusedDenseStageMLX([self.q_proj, self.k_proj, self.v_proj], fast_luts)
                if all(p.fmt == "fp16" and p.lora_A is None and p.row_scale is None
                       for p in (self.k_proj, self.v_proj)):
                    self.kv_weight = mx.concatenate([self.k_proj.codes, self.v_proj.codes], axis=0)
                    self.k_proj.codes, self.v_proj.codes = mx.split(self.kv_weight, 2, axis=0)
            self.o_proj = _mk("self_attn.o_proj")
            self.q_norm = attn_weight("q_norm")
            self.k_norm = attn_weight("k_norm")
            self.idx_qk_w = attn_weight("indexer.index_qk_proj")
            self.idx_q_norm = attn_weight("indexer.q_layernorm")
            self.idx_k_norm = attn_weight("indexer.k_layernorm")

        self._reset_decode_step()

    def _reset_decode_step(self):
        # Capture the fixed-shape, resident layer only. A weak reference avoids
        # keeping the packed weights alive after the decoder is released.
        self._decode_step = None
        if self.layer_type == "linear_attention" and self.mlp._fast_moe:
            self._decode_step = mx.compile(partial(type(self)._gdn_step, weakref.proxy(self)))

    def named_lora_targets(self) -> dict[str, PackedQwen4LinearMLX | tuple]:
        targets = {
            "attn_hyper_connection.dn": self.attn_hc.down,
            "attn_hyper_connection.up": self.attn_hc.up,
            "mlp_hyper_connection.dn": self.mlp_hc.down,
            "mlp_hyper_connection.up": self.mlp_hc.up,
            "mlp.shared_expert.gate_proj": self.mlp.shared_gate,
            "mlp.shared_expert.up_proj": self.mlp.shared_up,
            "mlp.shared_expert.down_proj": self.mlp.shared_down,
        }
        if self.has_ple:
            targets["ple.key_proj"] = self.ple_key_proj
            targets["ple.value_proj"] = self.ple_value_proj
        if self.layer_type == "linear_attention":
            for name in ("in_proj_qkv", "in_proj_z", "out_proj"):
                targets[f"linear_attn.{name}"] = getattr(self, name)
            # Dense steering matrices accept inference adapters only.
            a, b = mx.split(self.in_proj_ab, 2, axis=0)
            targets["linear_attn.in_proj_a"] = (a, self._gate_loras[0])
            targets["linear_attn.in_proj_b"] = (b, self._gate_loras[1])
        else:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(self, name):
                    targets[f"self_attn.{name}"] = getattr(self, name)
        return {f"layers.{self.layer_idx}.{name}": lin for name, lin in targets.items()}

    @staticmethod
    def _depthwise_causal_conv1d(x_btc: mx.array, w_kc: mx.array, state: mx.array | None, dilation: int) -> tuple[mx.array, mx.array]:
        B, T, C = x_btc.shape
        K = w_kc.shape[0]
        st_len = (K - 1) * dilation
        if state is None:
            state = mx.zeros((B, st_len, C), dtype=x_btc.dtype)
        cat = mx.concatenate([state, x_btc], axis=1)
        new_state = mx.array(cat[:, -st_len:, :])
        cat_f = cat.astype(mx.float32)
        out = mx.zeros((B, T, C), dtype=mx.float32)
        for ki in range(K):
            off = ki * dilation
            out = out + cat_f[:, off : off + T, :] * w_kc[ki][None, None, :]
        return nn.silu(out).astype(x_btc.dtype), new_state

    def _run_ple(self, hidden_states: mx.array, input_ids_np: np.ndarray, cache: Qwen4CacheMLX | None, *, record_hist: bool = False) -> mx.array:
        B, T, _ = hidden_states.shape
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
            if record_hist:
                cache.ple_ctx_hist[self.layer_idx] = np.concatenate([prev_ctx, input_ids_np], axis=1)

        emb_np = self.ple_reader.lookup_rows(ng_ids).reshape(B, T, self.cfg.ple_embed_dim)
        emb = mx.array(emb_np, dtype=hidden_states.dtype)

        k_raw, val = self.ple_kv_fused(emb)
        norm = _rms_norm_group_c if self._training_mode else qwen4_rms_norm_mx
        key_n = norm(k_raw, self.ple_norm_key, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        key_n = key_n.reshape(B, T, self.cfg.hc_count, self.cfg.hidden_size)
        q_n = norm(hidden_states, self.ple_norm_query, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        q_n = q_n.reshape(B, T, self.cfg.hc_count, self.cfg.hidden_size)
        gate = mx.sum(key_n.astype(mx.float32) * q_n.astype(mx.float32), axis=-1, keepdims=True) / math.sqrt(self.cfg.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gv = (mx.sigmoid(gate) * mx.expand_dims(val.astype(mx.float32), axis=-2)).astype(hidden_states.dtype).reshape(B, T, -1)
        gv_norm = norm(gv, self.ple_norm_conv, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)

        st = cache.ple_conv.get(self.layer_idx) if cache is not None else None
        if record_hist and cache is not None and B == 1:
            st_len = self.ple_state_len
            st_init = st if st is not None else mx.zeros((B, st_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            cat_full = mx.concatenate([st_init, gv_norm], axis=1)
            cache.ple_conv_hist[self.layer_idx] = [cat_full[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
        conv_out, new_st = self._depthwise_causal_conv1d(gv_norm, self.ple_conv_w, st, dilation=self.ple_dilation)
        if cache is not None:
            cache.ple_conv[self.layer_idx] = new_st
        return gv + conv_out

    def _apply_gate_loras(self, x, ab):
        if not self._gate_loras or not any(self._gate_loras):
            return ab
        a, b = mx.split(ab, 2, axis=-1)
        return mx.concatenate([_add_user_loras(a, x, self._gate_loras[0]),
                               _add_user_loras(b, x, self._gate_loras[1])], axis=-1)

    def _run_gdn(self, x: mx.array, cache: Qwen4CacheMLX | None, *, record_hist: bool = False) -> mx.array:
        B, T, _ = x.shape
        mixed_qkv, z_raw = self.qkvz_fused(x)

        HK = self.cfg.linear_num_key_heads
        HV = self.cfg.linear_num_value_heads
        DK = self.cfg.linear_key_head_dim
        DV = self.cfg.linear_value_head_dim

        if (
            not self._training_mode and B >= 1 and T >= 1
            and mx.default_device() == mx.gpu
            and self.cfg.linear_conv_kernel_dim == 4
            and DK == DV
            and DK % 32 == 0
            and HV % HK == 0
        ):
            # A single batched matrix-vector product keeps the gate reduction
            # identical to one-token decode regardless of the prefill chunk size.
            ab = self._apply_gate_loras(x, (self.in_proj_ab @ x[..., None]).squeeze(-1))
            CD = mixed_qkv.shape[-1]
            c_st = cache.gdn_conv.get(self.layer_idx) if cache is not None else None
            S = cache.gdn_rec.get(self.layer_idx) if cache is not None else None
            if c_st is None:
                c_st = mx.zeros((B, 3, CD), dtype=mixed_qkv.dtype)
            if S is None:
                S = mx.zeros((B, HV, DV, DK), dtype=mx.float32)

            hist = record_hist and cache is not None and T > 1
            steps = (T,) if hist else ()
            dims = [("HK", HK), ("HV", HV), ("DK", DK), ("HIST", hist)]
            x_gdn, conv, gates = _q4_gdn_pre_batch_k(
                inputs=[mixed_qkv, c_st, self.conv_w, ab, self.A_exp_neg, self.dt_bias],
                template=dims + [("CD", CD), ("ACT", mixed_qkv.dtype)],
                grid=(CD, T, B),
                threadgroup=(DK, 1, 1),
                output_shapes=[mixed_qkv.shape, steps + (B, 3, CD), (B, T, HV, 2)],
                output_dtypes=[mx.float32, mixed_qkv.dtype, mx.float32],
            )
            # Verification uses at most five proposals plus the anchor.
            n_states = T if hist and T <= 6 else 1
            state_shape = (B, HV, DV, DK) if n_states > 1 else steps + (B, HV, DV, DK)
            y, *states = _q4_gdn_prefill_k(n_states)(
                inputs=[x_gdn, gates, S],
                template=dims + [("DV", DV)],
                grid=(32, DV, B * HV),
                threadgroup=(32, 1, 1),
                output_shapes=[(B, T, HV * DV)] + [state_shape] * n_states,
                output_dtypes=[mx.float32] * (1 + n_states),
            )
            post_k = _q4_gdn_post_batch_k(self.cfg.rms_norm_eps, self.cfg.output_gate_type == "sigmoid")
            (core,) = post_k(
                inputs=[y, z_raw, self.gdn_norm_w],
                template=[("DV", DV), ("ACT", x.dtype)],
                grid=(B * T * HV * DV, 1, 1),
                threadgroup=(DV, 1, 1),
                output_shapes=[y.shape],
                output_dtypes=[x.dtype],
            )
            if cache is not None:
                if record_hist:
                    c_hist = [mx.array(conv[t]) for t in range(T)] if hist else [conv]
                    if hist and n_states == 1:
                        states = [mx.array(states[0][t]) for t in range(T)]
                    cache.gdn_conv_hist[self.layer_idx] = c_hist
                    cache.gdn_rec_hist[self.layer_idx] = states
                    conv = c_hist[-1]
                cache.gdn_conv[self.layer_idx] = conv
                cache.gdn_rec[self.layer_idx] = states[-1]
            return self.out_proj(core)

        a_p, b_p = mx.split(self._apply_gate_loras(x, x @ self.in_proj_ab.T), 2, axis=-1)
        tail = cache.gdn_tail.pop(self.layer_idx, None) if cache is not None else None
        z = z_raw.reshape(B, T, HV, DV)
        c_st = cache.gdn_conv.get(self.layer_idx) if cache is not None else None
        if record_hist and cache is not None and B == 1:
            st_len = self.cfg.linear_conv_kernel_dim - 1
            st_init = c_st if c_st is not None else mx.zeros((B, st_len, mixed_qkv.shape[-1]), dtype=mixed_qkv.dtype)
            cat_c = mx.concatenate([st_init, mixed_qkv], axis=1)
            cache.gdn_conv_hist[self.layer_idx] = [cat_c[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
        conv_y, new_c_st = self._depthwise_causal_conv1d(mixed_qkv, self.conv_w, c_st, dilation=1)
        if cache is not None:
            cache.gdn_conv[self.layer_idx] = new_c_st

        q = conv_y[..., : self.key_dim].reshape(B, T, HK, DK)
        k = conv_y[..., self.key_dim : 2 * self.key_dim].reshape(B, T, HK, DK)
        v = conv_y[..., 2 * self.key_dim :].reshape(B, T, HV, DV)

        rep = HV // HK
        chunked = self._training_mode and T > 1 and not record_hist
        if rep > 1 and not chunked:
            q = mx.repeat(q, rep, axis=2)
            k = mx.repeat(k, rep, axis=2)

        qf = q.astype(mx.float32)
        kf = k.astype(mx.float32)
        vf = v.astype(mx.float32)
        qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6) * (DK ** -0.5)
        kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)

        beta = mx.sigmoid(b_p.astype(mx.float32))
        g = self.A_exp_neg * nn.softplus(a_p.astype(mx.float32) + self.dt_bias)

        # Same [B, HV, DV, DK] state layout as Metal.
        S = cache.gdn_rec.get(self.layer_idx) if cache is not None else None
        if S is None:
            S = mx.zeros((B, HV, DV, DK), dtype=mx.float32)

        if T == 1:
            qt, kt, vt = qf[:, 0], kf[:, 0], vf[:, 0]
            bt, gt = beta[:, 0], mx.exp(g[:, 0])
            S = S * gt[:, :, None, None]
            v_pred = mx.matmul(S, mx.expand_dims(kt, axis=-1)).squeeze(-1)  # [B, HV, DV]
            delta = (vt - v_pred) * bt[:, :, None]
            S = S + delta[:, :, :, None] * kt[:, :, None, :]
            ot = mx.matmul(S, mx.expand_dims(qt, axis=-1)).squeeze(-1)
            core = mx.expand_dims(ot, axis=1).astype(x.dtype)
            if record_hist and cache is not None and B == 1:
                cache.gdn_rec_hist[self.layer_idx] = [S]
        elif chunked:
            inputs = (qf, kf, vf, g, beta)
            if tail is not None:
                # Resume at the last complete WY block. Changing the block
                # boundaries with the caller's prefill size can round a gate
                # differently and change subsequent expert routing.
                S, previous = tail
                inputs = tuple(mx.concatenate([a, b], axis=1) for a, b in zip(previous, inputs))
            length = inputs[0].shape[1]
            split = length - length % CHUNK_SIZE
            if cache is None or split == length:
                core, S = chunk_gated_delta_mlx(*inputs, S)
            else:
                if split:
                    prefix, S = chunk_gated_delta_mlx(*(a[:, :split] for a in inputs), S)
                    inputs = tuple(mx.array(a[:, split:]) for a in inputs)
                cache.gdn_tail[self.layer_idx] = (S, inputs)
                core, S = chunk_gated_delta_mlx(*inputs, S)
                if split:
                    core = mx.concatenate([prefix, core], axis=1)
            core = core[:, -T:].astype(x.dtype)
        else:
            outs = []
            s_hist_fb = []
            for t in range(T):
                qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
                bt, gt = beta[:, t], mx.exp(g[:, t])
                S = S * gt[:, :, None, None]
                v_pred = mx.matmul(S, mx.expand_dims(kt, axis=-1)).squeeze(-1)
                delta = (vt - v_pred) * bt[:, :, None]
                S = S + delta[:, :, :, None] * kt[:, :, None, :]
                if record_hist and cache is not None and B == 1:
                    s_hist_fb.append(S)
                outs.append(mx.matmul(S, mx.expand_dims(qt, axis=-1)).squeeze(-1))
            core = mx.stack(outs, axis=1).astype(x.dtype)
            if record_hist and cache is not None and B == 1:
                cache.gdn_rec_hist[self.layer_idx] = s_hist_fb

        if cache is not None:
            cache.gdn_rec[self.layer_idx] = S

        core = qwen4_rms_norm_gated_mx(
            core.reshape(-1, DV),
            z.reshape(-1, DV),
            self.gdn_norm_w,
            eps=self.cfg.rms_norm_eps,
            activation=self.cfg.output_gate_type,
        ).reshape(B, T, -1)
        return self.out_proj(core)

    def _run_full_attn_common(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        *,
        cache: Qwen4CacheMLX | None,
        start_pos: int,
        record_hist: bool = False,
        custom_rope: bool = False,
    ) -> mx.array:
        B, T, _ = x.shape
        if hasattr(self, "kv_weight"):
            q_raw = self.q_proj(x)
            k_raw, v_raw = mx.split(x @ self.kv_weight.astype(x.dtype).T, 2, axis=-1)
            k_raw = self.k_proj._post(k_raw, x)
            v_raw = self.v_proj._post(v_raw, x)
        else:
            q_raw, k_raw, v_raw = self.qkv_fused(x)

        q_raw = q_raw.reshape(B, T, self.cfg.num_attention_heads, self.cfg.head_dim * 2)
        q, gate = q_raw[..., : self.cfg.head_dim], q_raw[..., self.cfg.head_dim :].reshape(B, T, -1)
        q = qwen4_rms_norm_mx(q, self.q_norm, self.cfg.rms_norm_eps).transpose(0, 2, 1, 3)
        k_new = qwen4_rms_norm_mx(k_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim), self.k_norm, self.cfg.rms_norm_eps).transpose(0, 2, 1, 3)
        v_new = v_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
        q, k_new = _apply_partial_rope_mx(q, k_new, cos, sin, axis=1)

        gs = self.cfg.indexer_compress_ratio
        end_pos = start_pos + T
        iqk = _steering_linear(x, self.idx_qk_w)
        iq_dim = self.cfg.indexer_n_heads * self.cfg.indexer_head_dim
        iq = qwen4_rms_norm_mx(iqk[..., :iq_dim].reshape(B, T, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim), self.idx_q_norm, self.cfg.rms_norm_eps)
        iq = _apply_partial_rope_mx(iq, None, cos, sin, axis=2)
        ik = iqk[..., iq_dim:].reshape(B, T, self.cfg.indexer_head_dim)

        li = self.layer_idx
        g_lo, g_hi = start_pos // gs, end_pos // gs
        key_dim = ik.shape[-1]
        rope_dim = cos.shape[-1]
        ring = cache.qsa_k_raw.get(li) if cache is not None else None
        # A partial group may start in an image and finish in a later text chunk.
        # Keep its original rotation with the raw keys, including through verify rollback.
        with_rope = custom_rope or (ring is not None and ring.shape[-1] != key_dim)
        raw = ik
        if with_rope:
            shape = (B, T, rope_dim)
            raw = mx.concatenate([ik, mx.broadcast_to(cos, shape), mx.broadcast_to(sin, shape)], axis=-1)
        ik_ext = raw
        if cache is not None:
            k_parts, v_parts = cache.append_kv(li, start_pos, k_new, v_new)
            if ring is None:
                ring = mx.zeros((B, cache.raw_ring, raw.shape[-1]), dtype=raw.dtype)
                cache.qsa_k_cmp[li] = mx.zeros((B, cache.cap // gs, key_dim), dtype=ik.dtype)
            elif with_rope and ring.shape[-1] == key_dim:
                # The caller appended an image to a previously text-only cache.
                extra = mx.zeros((B, cache.raw_ring, 2 * rope_dim), dtype=raw.dtype)
                prior = start_pos % gs
                if prior:
                    first = start_pos - prior
                    p = first + cache.rope_delta
                    rotations = mx.concatenate([cos_table[p:p + prior], sin_table[p:p + prior]], axis=-1)
                    extra = _write_ring(extra, rotations[None], first)
                ring = mx.concatenate([ring, extra], axis=-1)
            if start_pos % gs:
                prev = mx.arange(g_lo * gs, start_pos) % cache.raw_ring
                ik_ext = mx.concatenate([mx.take(ring, prev, axis=1), raw], axis=1)
            if record_hist:
                cache.qsa_raw_hist[li] = (ring, raw)
            cache.write_raw_ring(li, ring, raw, start_pos)
        else:
            k_parts, v_parts = (k_new,), (v_new,)

        groups = None
        if g_hi > g_lo:
            n = g_hi - g_lo
            grouped = ik_ext[:, :n * gs].reshape(B, n, gs, raw.shape[-1])
            if with_rope:
                gk = grouped[..., :key_dim]
                group_cos = grouped[:, :, 0, key_dim:key_dim + rope_dim]
                group_sin = grouped[:, :, 0, key_dim + rope_dim:]
            else:
                gk = grouped
                starts = mx.arange(g_lo * gs, g_hi * gs, gs)
                group_cos, group_sin = cos_table[starts][None], sin_table[starts][None]
            pooled = mx.mean(gk.astype(mx.float32), axis=2).astype(ik.dtype)
            pooled = qwen4_rms_norm_mx(pooled, self.idx_k_norm, self.cfg.rms_norm_eps)
            groups = _apply_partial_rope_mx(pooled[:, :, None], None,
                                             group_cos, group_sin, axis=2).squeeze(2)
            if cache is not None:
                cache.qsa_k_cmp[li][:, g_lo:g_hi] = groups
        if cache is not None:
            groups = cache.qsa_k_cmp[li]

        attn_out = _qsa_attention(q, iq, groups, k_parts, v_parts, start=start_pos, gs=gs,
                                  budget=self.cfg.indexer_budget, bits=cache.bits if cache is not None else 0,
                                  training=self._training_mode)
        attn_out = _fa_gate_c(attn_out.transpose(0, 2, 1, 3).reshape(B, T, -1), gate)
        return self.o_proj(attn_out)

    def _finish_layer(self, hyper_in, a_out, inj):
        hidden_states = _hc_combine_c(hyper_in, a_out, inj)
        h_in, hyper_in, inj = self.mlp_hc(hidden_states)
        return _hc_combine_c(hyper_in, self.mlp(h_in), inj)

    def _gdn_step(self, hidden, conv, state):
        # This local cache exists only while tracing. State is passed explicitly
        # so retracing or switching between independent prompts is unnecessary.
        cache = Qwen4CacheMLX(self.cfg)
        li = self.layer_idx
        cache.gdn_conv[li], cache.gdn_rec[li] = conv, state
        h_in, hyper_in, inj = self.attn_hc(hidden)
        y = self._finish_layer(hyper_in, self._run_gdn(h_in, cache), inj)
        return y, cache.gdn_conv[li], cache.gdn_rec[li]

    def forward_pass1(
        self,
        hidden_states: mx.array,
        input_ids_np: np.ndarray,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        cache: Qwen4CacheMLX | None,
        *,
        start_pos: int,
        record_hist: bool = False,
        custom_rope: bool = False,
    ) -> mx.array:
        if self.has_ple:
            hidden_states = hidden_states + self._run_ple(hidden_states, input_ids_np, cache, record_hist=record_hist)

        li = self.layer_idx
        if (not self._training_mode and self._decode_step is not None and not record_hist and hidden_states.shape[1] == 1
                and cache is not None and li in cache.gdn_rec and li in cache.gdn_conv
                and mx.default_device() == mx.gpu):
            y, cache.gdn_conv[li], cache.gdn_rec[li] = self._decode_step(
                hidden_states, cache.gdn_conv[li], cache.gdn_rec[li],
            )
            return y

        h_in, hyper_in, inj = self.attn_hc(hidden_states)
        if self.layer_type == "linear_attention":
            a_out = self._run_gdn(h_in, cache, record_hist=record_hist)
        else:
            a_out = self._run_full_attn_common(
                h_in, cos, sin, cos_table, sin_table, cache=cache, start_pos=start_pos, record_hist=record_hist,
                custom_rope=custom_rope,
            )
        return self._finish_layer(hyper_in, a_out, inj)


class _Qwen4RotaryMLX:
    def __init__(self, cfg, theta):
        self.config = cfg
        rot_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
        axes = np.zeros(rot_dim // 2, dtype=np.intp)
        for axis in (1, 2):
            axes[axis:3 * self.config.mrope_section[axis]:3] = axis
        self._mrope_axes = np.tile(axes, 2)
        self.inv_freq = 1.0 / (theta ** (mx.arange(0, rot_dim, 2, dtype=mx.float32) / rot_dim))
        self._rope_len = 0
        self.cos_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)
        self.sin_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)

    def _ensure_rope(self, needed: int) -> None:
        if needed <= self._rope_len:
            return
        new_len = max(needed, self._rope_len * 2, 8192)
        pos = mx.arange(0, new_len, dtype=mx.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        self.cos_table = mx.cos(emb).astype(mx.bfloat16)
        self.sin_table = mx.sin(emb).astype(mx.bfloat16)
        mx.eval(self.cos_table, self.sin_table)
        self._rope_len = new_len

    @staticmethod
    def _positions_3d(position_ids_3d, length):
        positions = np.asarray(position_ids_3d)
        if (positions.shape != (3, length) or not np.issubdtype(positions.dtype, np.integer)
                or positions.min() < 0):
            raise ValueError(f"position_ids_3d must contain nonnegative integers of shape (3, {length})")
        return positions

    def angles(self, start_pos, T, delta, position_ids_3d):
        end_pos = start_pos + T
        if position_ids_3d is None:
            if start_pos + delta < 0:
                raise ValueError("rope_delta produces a negative rotary position")
            self._ensure_rope(end_pos + delta + self.config.indexer_compress_ratio + 16)
            cos = mx.expand_dims(self.cos_table[start_pos + delta:end_pos + delta], axis=0)
            sin = mx.expand_dims(self.sin_table[start_pos + delta:end_pos + delta], axis=0)
        else:
            positions = self._positions_3d(position_ids_3d, T)
            self._ensure_rope(int(positions.max()) + 1)
            # Select T/H/W independently for each rotary frequency, in both halves.
            rows = mx.array(positions[self._mrope_axes].T, dtype=mx.int32)
            columns = mx.arange(len(self._mrope_axes))
            cos, sin = self.cos_table[rows, columns][None], self.sin_table[rows, columns][None]
        return cos, sin


class Qwen4MLXModel(_Qwen4RotaryMLX):
    """Complete Apple Silicon MLX `qwen4-packed-1` and `qwen4-packed-1-split` engine."""

    def __init__(
        self,
        packed_dir: str | Path,
        router_mode: str | None = None,
        cold_cache_mb: int = 256,
        ple_ram_mb: float = 0.0,
        kv_mode: str | None = None,
        ple_table: str | Path | None = None,
    ):
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self._training_mode = False
        self.packed_dir = Path(packed_dir)
        self._prefix_identity = uuid4().hex
        self.manifest = json.loads((self.packed_dir / "manifest.json").read_text())
        cfg = json.loads((self.packed_dir / "config.json").read_text())
        self.config = Qwen4Config.from_dict(cfg)
        self.is_split = str(self.manifest.get("format", "")).endswith("-split")
        if not self.is_split and router_mode is not None:
            self.set_router_mode(router_mode)

        self.luts = mx.load(str(self.packed_dir / "luts.safetensors"))
        luts_np = {k: np.array(v, dtype=np.float32) for k, v in self.luts.items()}
        rtr_luts = {k: v.astype(mx.float16) for k, v in self.luts.items() if is_rtr_fmt(k)}
        self.fast_luts = build_fast_luts(rtr_luts)

        steering = mx.load(str(self.packed_dir / "steering.safetensors"))
        self._split_routers = SplitRouters(steering, self.manifest, self.config.num_hidden_layers)
        self.router_modes = self.available_router_modes = self._split_routers.modes
        self.active_router_mode = self.manifest.get("default_router_mode")
        if self.is_split and router_mode is not None:
            self.active_router_mode = router_mode
        if self.is_split and self.active_router_mode is not None:
            for i, weight in enumerate(self._split_routers.for_mode(self.active_router_mode)):
                steering[f"model.language_model.layers.{i}.mlp.gate.weight"] = weight
        ple_dir = resolve_ple_table_dir(self.packed_dir, self.manifest, ple_table)
        if ple_dir is None and any(1 <= i <= self.config.num_hidden_layers for i in self.config.ple_layer_ids):
            raise FileNotFoundError(f"Missing Qwen4 n-gram table for {self.packed_dir}. Set ple_table or --ple-table.")

        with ExitStack() as opened:
            self.embed = PackedQwen4EmbedMLX(self.packed_dir, luts_np)
            opened.callback(self.embed.close)
            self.lm_head = PackedQwen4LMHeadMLX(self.packed_dir, self.luts, self.fast_luts)
            self.ple_reader = PLETableReader(ple_dir, luts_np, ple_ram_mb) if ple_dir is not None else None
            if self.ple_reader is not None:
                opened.callback(self.ple_reader.close)

            layer_metas = [json.loads((self.packed_dir / f"layer_{i:02d}_meta.json").read_text()) for i in range(self.config.num_hidden_layers)]
            self.cold_store = ColdExpertBlobStore(self.packed_dir, layer_metas, max_cache_bytes=cold_cache_mb * 1024 * 1024) if self.is_split else None
            if self.cold_store is not None:
                opened.callback(self.cold_store.close)

            self.layers: list[Qwen4DecoderLayerMLX] = []
            for i in range(self.config.num_hidden_layers):
                lt = mx.load(str(self.packed_dir / f"layer_{i:02d}_packed.safetensors"))
                self.layers.append(Qwen4DecoderLayerMLX(
                    i, lt, layer_metas[i], steering, self.luts, self.fast_luts, self.config,
                    ple_reader=self.ple_reader, cold_store=self.cold_store,
                ))
                del lt
                # Return the temporary slab and packing buffers before reading the next layer.
                mx.clear_cache()

            self.final_mixer = Qwen4GatedResidualMLX(
                "model.language_model.hyper_connection_mixer", None, None, None, steering, self.luts, self.fast_luts, self.config, use_combine=False
            )

            super().__init__(self.config, self.config.rope_theta)
            self._ensure_rope(max(8192, min(self.config.max_position_embeddings, 32768)))

            self._close_files = weakref.finalize(self, opened.pop_all().close)

    def named_lora_targets(self) -> dict[str, PackedQwen4LinearMLX | tuple]:
        """Map canonical names to packed projections or inference-only (weight, adapters) pairs."""
        return {name: lin for layer in self.layers for name, lin in layer.named_lora_targets().items()}

    def set_training_mode(self, enabled: bool, first_trainable: int = 0) -> None:
        self._training_mode = self.lm_head._training_mode = enabled
        self._first_trainable = first_trainable if enabled else 0
        for i, layer in enumerate(self.layers):
            # Keep the same attention arithmetic across the detach boundary.
            layer._training_mode = enabled
            layer.mlp._training_mode = enabled and i >= self._first_trainable
            for lin in layer.named_lora_targets().values():
                if isinstance(lin, PackedQwen4LinearMLX):
                    lin._training_mode = layer.mlp._training_mode

    def _adapter_slots(self):
        return {
            name: (lin[0].shape, lin[1]) if isinstance(lin, tuple) else ((lin.m, lin.n), lin.user_loras)
            for name, lin in self.named_lora_targets().items()
        }

    def attach_adapter(self, loaded_adapters):
        """Replace the user stack only after validating all requested adapters."""
        from ..lora import _match_adapters

        slots = self._adapter_slots()
        grouped, stats = _match_adapters(loaded_adapters, {k: shape for k, (shape, _) in slots.items()})
        replacements = {
            k: [(mx.array(a, mx.float32), mx.array(b, mx.float32), scale) for a, b, scale in entries]
            for k, entries in grouped.items()
        }
        for name, (_, active) in slots.items():
            active[:] = replacements.get(name, [])
        self._adapters_changed()
        return stats

    def clear_adapters(self) -> None:
        """Drop inference adapters while preserving steering and training parameters."""
        for _, active in self._adapter_slots().values():
            active.clear()
        self._adapters_changed()

    def _adapters_changed(self):
        # Compiled single-token steps capture the adapter stack at trace time.
        for layer in self.layers:
            if layer._decode_step is not None:
                layer._reset_decode_step()
        self._prefix_identity = uuid4().hex

    def set_router_mode(self, mode: str) -> None:
        if not self.is_split:
            if mode != "stock":
                raise ValueError(f"Unknown router mode {mode!r} for a whole Qwen4 pack. Available mode: stock")
            return
        for layer, weight in zip(self.layers, self._split_routers.for_mode(mode)):
            layer.mlp.router_w = weight.astype(mx.float32)
        self.active_router_mode = mode

    def close(self) -> None:
        self._close_files()

    def make_cache(self, max_seq: int = 2048) -> Qwen4CacheMLX:
        return Qwen4CacheMLX(self.config, max_seq=max_seq, kv_mode=self.kv_mode)

    def _image_rows(self, ids, image_embeds, image_token_id):
        mask = ids == image_token_id
        count = int(mask.sum())
        images = mx.array(image_embeds)
        if images.shape != (count, self.config.hidden_size):
            raise ValueError(f"Expected image_embeds shape {(count, self.config.hidden_size)}, got {images.shape}")
        rows = np.full(ids.shape, -1, dtype=np.int32)
        rows[mask] = np.arange(count, dtype=np.int32)
        return images, rows

    def _embed_image_rows(self, ids, images, rows):
        x = self.embed.lookup_np(ids)
        batch, token = np.nonzero(rows >= 0)
        if len(token):
            x[mx.array(batch), mx.array(token)] = images[mx.array(rows[batch, token])].astype(x.dtype)
        return x

    def _checked_inputs_embeds(self, ids, inputs_embeds, image_embeds):
        if image_embeds is not None:
            raise ValueError("Pass either inputs_embeds or image_embeds")
        x = mx.array(inputs_embeds, dtype=mx.bfloat16)
        expected = (*ids.shape, self.config.hidden_size)
        if x.shape != expected:
            raise ValueError(f"Expected inputs_embeds shape {expected}, got {x.shape}")
        return x

    def __call__(
        self,
        input_ids: mx.array,
        cache: Qwen4CacheMLX | None = None,
        return_hidden: bool = False,
        *,
        ids_np: np.ndarray | None = None,
        record_hist: bool = False,
        return_wide_hidden: bool = False,
        logits_mode: str = "all",
        inputs_embeds: mx.array | None = None,
        image_embeds: mx.array | None = None,
        image_token_id: int = IMAGE_TOKEN_ID,
        position_ids_3d: np.ndarray | None = None,
        rope_delta: int = 0,
    ):
        if logits_mode not in ("all", "last", "none"):
            raise ValueError("logits_mode must be 'all', 'last', or 'none'")
        B, T = input_ids.shape
        if ids_np is None:
            ids_np = np.array(input_ids, dtype=np.int64)
        start_pos = cache.seen_tokens if cache is not None else 0
        end_pos = start_pos + T
        delta = int(rope_delta)
        if cache is not None and position_ids_3d is None and not delta:
            delta = cache.rope_delta
        cos, sin = self.angles(start_pos, T, delta, position_ids_3d)
        if inputs_embeds is not None:
            x = self._checked_inputs_embeds(ids_np, inputs_embeds, image_embeds)
        elif image_embeds is not None:
            images, rows = self._image_rows(ids_np, image_embeds, image_token_id)
            x = self._embed_image_rows(ids_np, images, rows)
        else:
            x = self.embed.lookup_np(ids_np)
        if cache is not None:
            cache.ensure_capacity(end_pos, batch_size=B)
        h = mx.tile(x, (1, 1, self.config.hc_count))

        custom_rope = position_ids_3d is not None or delta != 0
        # Overlap decode with construction of the following layers.
        submit = not self._training_mode and T <= 6 and not self.is_split and mx.default_device() == mx.gpu
        for i, layer in enumerate(self.layers):
            if self._training_mode and i and i == self._first_trainable:
                h = mx.stop_gradient(h)
                mx.eval(h)
            h = layer.forward_pass1(h, ids_np, cos, sin, self.cos_table, self.sin_table, cache,
                                    start_pos=start_pos, record_hist=record_hist, custom_rope=custom_rope)
            if submit:
                mx.async_eval(h)
        if cache is not None:
            cache.seen_tokens += T
            cache.rope_delta = delta
        # Native MTP consumes the residual before the final mixer. For its prompt
        # chunks only the last token requiring logits needs the target mixer.
        if return_wide_hidden:
            logits = None
            if logits_mode != "none":
                logits = self.lm_head(self.final_mixer(h[:, -1:] if logits_mode == "last" else h, training=self._training_mode))
            return logits, h
        if logits_mode == "none" and not return_hidden:
            return None
        h_final = self.final_mixer(h, training=self._training_mode)
        logits = None if logits_mode == "none" else self.lm_head(h_final[:, -1:] if logits_mode == "last" else h_final)
        return (logits, h_final) if return_hidden else logits

    def prefill(
        self, prompt_ids, cache: Qwen4CacheMLX, *, chunk: int = 512,
        drafter: Qwen4DrafterMLX | Qwen4NativeMTPMLX | None = None,
        d_kv: Qwen4DrafterCacheMLX | Qwen4NativeMTPCacheMLX | None = None,
        output_head: bool = True,
        inputs_embeds: mx.array | None = None, image_embeds: mx.array | None = None,
        image_token_id: int = IMAGE_TOKEN_ID, position_ids_3d: np.ndarray | None = None, rope_delta: int = 0,
    ):
        """Append a prompt or suffix, returning its last-token logits and hidden state."""
        ids = np.asarray(prompt_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("Qwen4 prefill requires a nonempty prompt")
        if (drafter is None) != (d_kv is None):
            raise ValueError("Pass both drafter and d_kv for incremental drafter prefill")
        if d_kv is not None and (d_kv.seen != max(0, cache.seen_tokens - 1)
                                 or (cache.seen_tokens and d_kv.last_hidden is None)):
            raise ValueError("Target and drafter prefill must resume at the same prefix")
        if inputs_embeds is not None:
            inputs_embeds = self._checked_inputs_embeds(ids, inputs_embeds, image_embeds)
        if image_embeds is not None:
            images, rows = self._image_rows(ids, image_embeds, image_token_id)
        if position_ids_3d is not None:
            position_ids_3d = self._positions_3d(position_ids_3d, ids.shape[1])
        step = chunk if chunk and chunk > 0 else 512
        wide = drafter is not None and drafter.needs_wide_hidden
        logits = h_cur = None
        for i in range(0, ids.shape[1], step):
            part = ids[:, i:i + step]
            embeddings = None
            if image_embeds is not None:
                embeddings = self._embed_image_rows(part, images, rows[:, i:i + step])
            elif inputs_embeds is not None:
                embeddings = inputs_embeds[:, i:i + step]
            elif drafter is not None:
                embeddings = self.embed.lookup_np(part)
            positions = None if position_ids_3d is None else position_ids_3d[:, i:i + step]
            last = i + part.shape[1] == ids.shape[1]
            need_hidden = drafter is not None or (last and output_head)
            result = self(mx.array(part, dtype=mx.int32), cache, return_hidden=need_hidden, ids_np=part,
                          logits_mode="last" if last and output_head else "none", inputs_embeds=embeddings,
                          position_ids_3d=positions, rope_delta=rope_delta, return_wide_hidden=wide)
            if need_hidden:
                logits, h = result
                h_cur = mx.array(h[:, -1:])
                if d_kv is not None:
                    offset = int(d_kv.last_hidden is None)
                    if wide:
                        d_kv.rope_delta = cache.rope_delta
                    if offset < part.shape[1]:
                        previous = h[:, :-1] if offset else mx.concatenate([d_kv.last_hidden, h[:, :-1]], axis=1)
                        tok_emb = embeddings[:, offset:]
                        if wide:
                            drafter.step(tok_emb, previous, kv_cache=d_kv, logits=False,
                                         position_ids_3d=None if positions is None else positions[:, offset:])
                        else:
                            drafter.step(tok_emb, previous, kv_cache=d_kv)
                    d_kv.last_hidden = h_cur
            pending = d_kv.pending_arrays() if d_kv is not None else ()
            cache.materialize(logits, h_cur, *pending)
        return logits, h_cur


class Qwen4DrafterCacheMLX:
    """Tiny pre-allocated 2-layer causal KV cache for `Qwen4DrafterMLX` (~4 KB/token)."""

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, max_seq: int = 2048):
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.cap = max(1, int(max_seq))
        self.seen = 0
        self.last_hidden: mx.array | None = None
        self.k = [mx.zeros((1, n_kv_heads, self.cap, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]
        self.v = [mx.zeros((1, n_kv_heads, self.cap, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]

    def ensure_capacity(self, needed: int, batch_size: int | None = None) -> None:
        if batch_size is not None and self.k[0].shape[0] != batch_size:
            if self.seen:
                raise ValueError("Qwen4 drafter cache batch size changed during inference")
            self.cap = max(self.cap, needed)
            shape = (batch_size, self.n_kv_heads, self.cap, self.head_dim)
            self.k = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
            self.v = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
        if needed <= self.cap:
            return
        new_cap = _grown_capacity(self.cap, needed)
        for buffers in (self.k, self.v):
            for li in range(self.n_layers):
                buffers[li] = _pad_capacity(buffers[li], 2, new_cap)
        self.cap = new_cap

    def snapshot_cpu(self) -> dict[str, Any]:
        snap = {"seen": self.seen, "last_hidden": self.last_hidden,
                "k": [mx.array(a[:, :, :self.seen]) for a in self.k],
                "v": [mx.array(a[:, :, :self.seen]) for a in self.v]}
        mx.eval(snap)
        return snap

    def pending_arrays(self):
        return self.k, self.v

    def truncate(self, pos: int) -> None:
        if not 0 <= pos <= self.seen:
            raise ValueError(f"Cannot truncate drafter cache from {self.seen} to {pos}")
        self.seen = pos

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        self.seen = snap["seen"]
        self.cap = max(self.cap, self.seen)
        self.k = [_pad_capacity(a, 2, self.cap) for a in snap["k"]]
        self.v = [_pad_capacity(a, 2, self.cap) for a in snap["v"]]
        self.last_hidden = snap["last_hidden"]


def _repack_nvfp4r_to_mlx_q4(lin: PackedQwen4LinearMLX) -> tuple[mx.array, mx.array, mx.array]:
    """Decode `nvfp4r` drafter weight once at load time into native Metal 4 `bfloat16` 4-bit (`group_size=64`)."""
    e2m1, e4m3, H16 = _nvfp4_luts_mx()
    m, n = lin.m, lin.n
    c = lin.codes.astype(mx.uint32)
    lo = e2m1[c & 0xF]
    hi = e2m1[c >> 4]
    vals = mx.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
    bs = e4m3[lin.block_scales.astype(mx.uint32)]
    W_rot = (vals * bs[..., None]) * lin.outer.astype(mx.float32).reshape(1, 1, 1)
    # Undo block-16 Hadamard input rotation: x @ (H16 diag(s_blk))^T @ W_rot^T = x @ (W_rot @ H16 * s_blk)^T
    W_eff = ((W_rot @ H16) * lin.s_blk.astype(mx.float32)[None, None, :]).reshape(m, n).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(W_eff, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def _drafter_attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Lower-right causal attention for a chunk appended after any length of prefix."""
    b, heads, length, dim = q.shape
    end = k.shape[2]
    if length == 1 or end <= 2048:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if length > 1 else None)
    if mx.default_device() == mx.gpu:
        try:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal", force_fused=True)
        except (TypeError, ValueError) as exc:
            if "force_fused" not in str(exc) and "no fused kernel" not in str(exc):
                raise

    # CPU and head sizes without a Metal flash-attention kernel. Merge key tiles
    # with online softmax so even the fallback has bounded score storage.
    kv_heads = k.shape[1]
    reps = heads // kv_heads
    outputs = []
    for i in range(0, length, 64):
        n = min(64, length - i)
        qt = q[:, :, i:i + n].astype(mx.float32).reshape(b, kv_heads, reps * n, dim)
        positions = mx.arange(end - length + i, end - length + i + n)[:, None]
        stop = end - length + i + n
        maximum = mx.full((b, kv_heads, reps * n, 1), -mx.inf)
        denom = mx.zeros_like(maximum)
        total = mx.zeros_like(qt)
        for j in range(0, stop, 2048):
            hi = min(j + 2048, stop)
            kt, vt = k[:, :, j:hi].astype(mx.float32), v[:, :, j:hi].astype(mx.float32)
            scores = (qt @ kt.swapaxes(-1, -2) * scale).reshape(b, kv_heads, reps, n, hi - j)
            scores = mx.where(mx.arange(j, hi) <= positions, scores, -mx.inf).reshape(b, kv_heads, reps * n, hi - j)
            m = mx.maximum(maximum, mx.max(scores, axis=-1, keepdims=True))
            rescale = mx.exp(maximum - m)
            weights = mx.exp(scores - m)
            total = total * rescale + weights @ vt
            denom = denom * rescale + mx.sum(weights, axis=-1, keepdims=True)
            maximum = m
            mx.eval(total, denom, maximum)
        outputs.append((total / denom).reshape(b, heads, n, dim).astype(q.dtype))
    return mx.concatenate(outputs, axis=2)


class Qwen4DrafterMLX:
    """51.9 MB 4-bit `nvfp4r` 2-layer Eagle-3 speculative drafter on Apple Silicon MLX."""

    needs_wide_hidden = False
    default_draft_steps = 2

    def __init__(self, drafter_dir: str | Path):
        p = Path(drafter_dir)
        self._prefix_identity = uuid4().hex
        self.cfg = json.loads((p / "config.json").read_text())
        self.d_model = int(self.cfg["d_model"])
        self.n_heads = int(self.cfg["n_heads"])
        self.n_kv_heads = int(self.cfg["n_kv_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(self.cfg["n_layers"])
        st = mx.load(str(p / "drafter_4bit.safetensors"))
        use_fast_q4 = self.d_model >= 512 and (self.d_model % 64) == 0

        def _mk(nm: str):
            info = self.cfg["linears"][nm]
            td = {k[len(nm) + 1 :]: v for k, v in st.items() if k.startswith(nm + ".")}
            lin = PackedQwen4LinearMLX("nvfp4r", tuple(info["shape"]), td, {})
            if use_fast_q4 and (lin.n % 64) == 0:
                wq, sc, bi = _repack_nvfp4r_to_mlx_q4(lin)
                return lambda x, _wq=wq, _sc=sc, _bi=bi: mx.quantized_matmul(x, _wq, _sc, _bi, transpose=True, group_size=64, bits=4)
            return lin

        self.fc_fuse = _mk("fc_fuse")
        self.norm_out = st["norm_out.weight"].astype(mx.bfloat16)
        self.blocks = []
        for i in range(self.n_layers):
            bp = f"blocks.{i}"
            self.blocks.append({
                "norm1": st[f"{bp}.norm1.weight"].astype(mx.bfloat16),
                "q_proj": _mk(f"{bp}.q_proj"),
                "k_proj": _mk(f"{bp}.k_proj"),
                "v_proj": _mk(f"{bp}.v_proj"),
                "o_proj": _mk(f"{bp}.o_proj"),
                "norm2": st[f"{bp}.norm2.weight"].astype(mx.bfloat16),
                "gate_proj": _mk(f"{bp}.gate_proj"),
                "up_proj": _mk(f"{bp}.up_proj"),
                "down_proj": _mk(f"{bp}.down_proj"),
            })

    def make_cache(self, max_seq: int = 2048) -> Qwen4DrafterCacheMLX:
        return Qwen4DrafterCacheMLX(self.n_layers, self.n_kv_heads, self.head_dim, max_seq=max_seq)

    @staticmethod
    @mx.compile
    def _rms(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype) * w

    def step(
        self,
        tok_emb: mx.array,
        h_prev: mx.array,
        kv_cache: Qwen4DrafterCacheMLX | None = None,
    ) -> mx.array:
        x = self.fc_fuse(mx.concatenate([tok_emb, h_prev], axis=-1))
        B, T, D = x.shape
        scale = self.head_dim ** -0.5
        if kv_cache is not None:
            pos = kv_cache.seen
            end = pos + T
            kv_cache.ensure_capacity(end, batch_size=B)
        for bi, blk in enumerate(self.blocks):
            u = self._rms(x, blk["norm1"])
            q = blk["q_proj"](u).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = blk["k_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = blk["v_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if kv_cache is not None:
                kv_cache.k[bi][:, :, pos:end, :] = k
                kv_cache.v[bi][:, :, pos:end, :] = v
                k_all = kv_cache.k[bi][:, :, :end, :]
                v_all = kv_cache.v[bi][:, :, :end, :]
            else:
                k_all, v_all = k, v
            att = _drafter_attention(q, k_all, v_all, scale)
            att = att.transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + blk["o_proj"](att)
            m = self._rms(x, blk["norm2"])
            x = x + blk["down_proj"](nn.silu(blk["gate_proj"](m)) * blk["up_proj"](m))
        if kv_cache is not None:
            kv_cache.seen = end
        return self._rms(x, self.norm_out)


def _sampling_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> mx.array:
    """Return Qwen4's normalized sampling distribution for each vocabulary row."""
    logits = logits.astype(mx.float32)
    if temp <= 0.0:
        return (mx.arange(logits.shape[-1]) == mx.argmax(logits, axis=-1, keepdims=True)).astype(mx.float32)
    # Qwen4 keeps ties at the kth logit and includes the token immediately
    # after an exact nucleus boundary. Inkling's filters differ in both cases.
    # Metal flushes subnormal scalars. Use CPU double precision only when
    # temperature scaling is outside Metal's normal single-precision range.
    wide_temp = not 2.0**-126 <= temp <= 2.0**126
    with mx.stream(mx.cpu) if wide_temp else nullcontext():
        if wide_temp:
            logits = logits.astype(mx.float64)
        order = None
        if 0.0 < top_p < 1.0:
            order = mx.argsort(-logits, axis=-1)
            logits = mx.take_along_axis(logits, order, axis=-1)
        if 0 < top_k < logits.shape[-1]:
            if order is not None:
                threshold = logits[..., top_k - 1:top_k]
            else:
                idx = logits.shape[-1] - top_k
                threshold = mx.partition(logits, idx, axis=-1)[..., idx:idx + 1]
            logits = mx.where(logits >= threshold, logits, -math.inf)
        logits = logits - mx.max(logits, axis=-1, keepdims=True)
        if wide_temp:
            logits = mx.where(logits == -math.inf, -math.inf, logits / mx.array(temp, mx.float64)).astype(mx.float32)
            temp = 1.0
    probs = logits_to_probs(logits, temp=temp)
    if order is not None:
        kept = mx.where(mx.cumsum(probs, axis=-1, inclusive=False) <= top_p, probs, 0.0)
        kept = kept / mx.sum(kept, axis=-1, keepdims=True)
        probs = mx.put_along_axis(mx.zeros_like(probs), order, kept, axis=-1)
    return probs


def _draw_token(weights: mx.array, key: mx.array | None) -> mx.array:
    # Categorical accepts unnormalized weights in log space. log(0) is -inf.
    return mx.random.categorical(mx.log(weights), key=key)


@mx.compile
def _verification_weights(probs: mx.array) -> mx.array:
    # Multiply all probabilities by the same power of two before subtracting.
    # Metal flushes FP32 subnormals in arithmetic. Decode their mantissas in
    # integer space so even the smallest positive residual stays representable.
    probs = probs.astype(mx.float32)
    bits = probs.view(mx.uint32)
    return mx.where(bits < (1 << 23), bits.astype(mx.float32) * 2.0**-117, probs * 2.0**32)


def _verify_sampled(
    proposals: mx.array, draft_probs: mx.array, target_probs: mx.array, *, key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Verify a draft block and draw its correction or bonus in vocabulary order."""
    k = proposals.shape[0]
    if k == 0:
        return [int(_draw_token(_verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p = _verification_weights(target_probs[rows, proposals])
    q = _verification_weights(draft_probs[rows, proposals])
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (q > 0) & ((p >= q) | (uniforms * q < p))
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = _verification_weights(target_probs[matches])
    q_row = _verification_weights(draft_probs[mx.minimum(matches, k - 1)])
    residual = mx.maximum(p_row - q_row, 0.0)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = _draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


def _sample_next_mx(
    logits: mx.array, temp: float = 0.0, top_p: float = 1.0, top_k: int = 0, *, key: mx.array | None = None,
) -> int:
    lg = logits.astype(mx.float32).reshape(-1)
    if temp <= 0.0:
        tok = mx.argmax(lg)
        mx.eval(tok)
        return int(tok.item())
    return int(_draw_token(_sampling_probs(lg, temp, top_p, top_k), key).item())


Qwen4PackedModelMLX = Qwen4MLXModel


def load_qwen4(
    path_or_dir: str | Path,
    router_mode: str | None = None,
    ple_ram_mb: float = 0.0,
    kv_mode: str | None = None,
    ple_table: str | Path | None = None,
):
    from transformers import AutoTokenizer

    p = Path(path_or_dir)
    model = Qwen4MLXModel(
        p,
        router_mode=router_mode,
        ple_ram_mb=ple_ram_mb,
        kv_mode=kv_mode,
        ple_table=ple_table,
    )
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    return model, tok


class Qwen4PromptCache(CudaPromptCache):
    """In-memory exact-prefix snapshots using the shared match/store LRU."""

    def __init__(self, max_entries: int = 2, min_tokens: int = 256):
        super().__init__(max_entries=max_entries, min_tokens=min_tokens)


def stream_qwen4(
    model: Qwen4MLXModel,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    eos_ids: set[int] | None = None,
    drafter: Qwen4DrafterMLX | Qwen4NativeMTPMLX | None = None,
    draft_steps: int | None = None,
    prefill_chunk: int = 512,
    prompt_cache: Qwen4PromptCache | None = None,
    stats_out: dict[str, Any] | None = None,
    image_embeds: mx.array | None = None,
    image_token_id: int = IMAGE_TOKEN_ID,
    position_ids_3d: np.ndarray | None = None,
    rope_delta: int = 0,
) -> Iterator[list[int]]:
    sampling = temp > 0.0
    if sampling and max_tokens <= 0:
        return
    rng_key = mx.random.key(int(seed) & ((1 << 64) - 1)) if sampling and seed is not None else None

    def next_key() -> mx.array | None:
        nonlocal rng_key
        if rng_key is None:
            return None
        rng_key, draw_key = mx.random.split(rng_key)
        return draw_key

    eos = eos_ids or {model.config.eos_token_id}
    t0 = time.perf_counter()
    n = len(prompt_ids)
    max_seq = min(n + max_tokens + 64, max(2048, n + 1024))
    cache = model.make_cache(max_seq=max_seq)
    if draft_steps is None:
        draft_steps = drafter.default_draft_steps if drafter is not None else 0
    drafter = drafter if draft_steps > 0 else None
    wide = drafter is not None and drafter.needs_wide_hidden
    d_kv = drafter.make_cache(max_seq=max_seq) if drafter is not None else None
    reused = 0
    if image_embeds is not None or position_ids_3d is not None or rope_delta:
        prompt_cache = None  # Text prefix keys identify token IDs only.
    if prompt_cache is not None and prompt_cache.max_entries > 0 and n - 1 >= max(1, prompt_cache.min_tokens):
        key = json.dumps((str(model.packed_dir), model._prefix_identity, model.active_router_mode,
                          model.kv_mode, drafter._prefix_identity if drafter is not None else None))
        hit = prompt_cache.match(prompt_ids, model_key=key)
        if hit is not None:
            tokens, snap = hit
            cache.restore_from_snapshot(snap["target"])
            if d_kv is not None:
                d_kv.restore_from_snapshot(snap["drafter"])
            reused = len(tokens)
        if reused < n - 1:
            model.prefill(prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv,
                          output_head=False)
            snap = {"target": cache.snapshot_cpu(), "drafter": d_kv.snapshot_cpu() if d_kv is not None else None}
            prompt_cache.store(prompt_ids[:-1], snap, model_key=key)
    logits, h_cur = model.prefill(prompt_ids[cache.seen_tokens:], cache, chunk=prefill_chunk,
                                  drafter=drafter, d_kv=d_kv, image_embeds=image_embeds,
                                  image_token_id=image_token_id, position_ids_3d=position_ids_3d, rope_delta=rope_delta)
    del image_embeds, position_ids_3d
    prompt_s = time.perf_counter() - t0
    if stats_out is not None:
        # A streaming caller can close the generator as soon as it sees EOS.
        stats_out.update(prompt_s=prompt_s, prompt_cached_tokens=reused)
    next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())

    generated = 1
    yield [next_id]
    if next_id in eos or generated >= max_tokens:
        if stats_out is not None:
            stats_out.update({"rounds_s": 0.0, "decode_tokens": 0})
        return

    t_dec = time.perf_counter()
    decode_tokens = 0
    verify_calls = 0

    while generated < max_tokens:
        k_d = min(draft_steps, max_tokens - generated) if drafter is not None else 0
        if k_d <= 0:
            step_np = np.array([[next_id]], dtype=np.int64)
            step_in = mx.array(step_np, dtype=mx.int32)
            logits = model(step_in, cache=cache, ids_np=step_np)
            next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())
            generated += 1
            decode_tokens += 1
            yield [next_id]
            if next_id in eos:
                break
        else:
            assert drafter is not None and d_kv is not None
            d_base = d_kv.seen
            draft_ids: list[int] = []
            draft_probs: list[mx.array] = []
            h_d = h_cur
            t_d = next_id
            for _ in range(k_d):
                emb_d = model.embed.lookup_np(np.array([[t_d]], dtype=np.int64))
                if wide:
                    lg_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                else:
                    h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                    lg_d = model.lm_head(h_d)
                if sampling:
                    q = _sampling_probs(lg_d[0, 0], temp, top_p, top_k)
                    draft_probs.append(q)
                    tok_d = _draw_token(q, next_key())
                else:
                    tok_d = mx.argmax(lg_d[0, 0])
                # The packed embeddings live on the host and need this token ID.
                mx.eval(tok_d, h_d)
                t_d = int(tok_d.item())
                draft_ids.append(t_d)

            start_pos = cache.seen_tokens
            verify_ids = [next_id] + draft_ids
            v_np = np.array([verify_ids], dtype=np.int64)
            v_in = mx.array(v_np, dtype=mx.int32)
            v_logits, v_h = model(v_in, cache=cache, return_hidden=True, ids_np=v_np, record_hist=True,
                                  return_wide_hidden=wide)
            verify_calls += 1
            if sampling:
                p = _sampling_probs(v_logits[0], temp, top_p, top_k)
                accepted, n_match = _verify_sampled(v_in[0, 1:], mx.stack(draft_probs), p, key=next_key())
            else:
                v_toks = mx.argmax(v_logits[0], axis=-1)
                mx.eval(v_toks, v_h)
                v_tok_list = [int(x) for x in v_toks.tolist()]
                accepted = []
                n_match = 0
                for j in range(k_d):
                    tgt = v_tok_list[j]
                    if tgt == draft_ids[j]:
                        accepted.append(tgt)
                        n_match += 1
                    else:
                        accepted.append(tgt)
                        break
                else:
                    if generated + len(accepted) < max_tokens:
                        accepted.append(v_tok_list[k_d])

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
            if sampling:
                # The anchor and all emitted tokens before the next anchor
                # belong in both caches, even if EOS fell inside the block.
                n_keep = min(n_keep, len(emit))
            if n_keep < len(verify_ids):
                cache.rollback_verify(n_keep, start_pos)
            else:
                cache.clear_verify_history()
            h_cur = v_h[:, n_keep - 1 : n_keep, :]

            d_kv.truncate(d_base + 1)
            if n_keep > 1:
                acc_emb = model.embed.lookup_np(np.array([verify_ids[1:n_keep]], dtype=np.int64))
                if wide:
                    drafter.step(acc_emb, v_h[:, :n_keep - 1], kv_cache=d_kv, logits=False)
                else:
                    drafter.step(acc_emb, v_h[:, :n_keep - 1], kv_cache=d_kv)
            d_kv.last_hidden = h_cur
            if wide:
                # The raw indexer history is only read on a rewind. Submit
                # accepted writes now so a long decode has bounded lazy state.
                mx.async_eval(*d_kv.pending_arrays())

            yield emit
            if hit_eos:
                break

    rounds_s = time.perf_counter() - t_dec
    if stats_out is not None:
        stats_out.update({
            "rounds_s": rounds_s,
            "decode_tokens": decode_tokens,
            "tokens_per_check": (decode_tokens / verify_calls) if verify_calls > 0 else 1.0,
        })
