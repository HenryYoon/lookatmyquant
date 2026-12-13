"""Two-tier K2V1 + Q8_0 Metal kernels for long-context Inkling-2-Mini on Apple Silicon (MLX).

Implements:
  - `kv_q8_quantize` / `kv_q8_dequantize`: block-32 symmetric int8 + fp16 scales (`q8_0`, 17.0 KiB/tok
    across all 8 global visits; bit-compatible with CUDA `q8_0`).
  - `gqa_relpos_sdpa_q8`: tiled `simdgroup_half8x8` FlashAttention-2 prefill + Split-K decode/tree verify
    over exact `q8_0` KV buffers, plus `gqa_relpos_flash_sdpa_q8_online_step` for slab-streamed NVMe prefill.
  - `gqa_k2v1_twotier_sdpa_fast`: Mac Unified-Memory single-pass interleaved Split-K evict-to-tail `K2V1`
    scan + zero-copy exact `Q8_0` refinement (zero CPU sync, zero subtraction cancellation, zero double
    counting; supports both `T=1` decode and `T=2..8` speculative linear/tree verify).
  - `k2_lookahead_prob_score_fast` & `gqa_k2v1_lru_sdpa_fast`: 2-layer-ahead softmax-probability top-K
    scorer and exact-LRU (`Q8_0`) + compressed-tail (`K2V1`) attention for 16-24 GB Mac `k2v1_disk` mode.
"""
from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

import mlx.core as mx

from .fast_kernels import (
    _H128_HEADER,
    _LM_KV_HEADER,
    _build_gqa_fused_sdpa_kernel,
    _build_gqa_relpos_flash_sdpa_kernel,
    _make_gqa_splitk_reduce_kernel,
    _u32,
    rht128_rows_f32,
)

# ----------------------------------------------------------------------------- Q8_0 quantize / dequantize


@lru_cache(maxsize=1)
def _make_kv_q8_quantize_kernel():
    src = """
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const float4 v = float4(*((const device half4*)(x + (ulong)row * 128u) + lane));
    float am = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    am = max(am, simd_shuffle_xor(am, 1u));
    am = max(am, simd_shuffle_xor(am, 2u));
    am = max(am, simd_shuffle_xor(am, 4u));
    const half sc_h = half(max(am * (1.0f / 127.0f), 1e-6f));
    const float inv_sc = 1.0f / float(sc_h);
    const int4 q = clamp(int4(metal::rint(v * inv_sc)), -127, 127);
    *((device char4*)(q_out + (ulong)row * 128u) + lane) = char4(q);
    if ((lane & 7u) == 0u) {
        sc_out[(ulong)row * 4u + (lane >> 3)] = sc_h;
    }
    """
    return mx.fast.metal_kernel(
        name="ink_kv_q8_quantize",
        input_names=["x"],
        output_names=["q_out", "sc_out"],
        source=src,
    )


@lru_cache(maxsize=1)
def _make_kv_q8_dequantize_kernel():
    src = """
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const char4 q = *((const device char4*)(q_in + (ulong)row * 128u) + lane);
    const float sc = float(sc_in[(ulong)row * 4u + (lane >> 3)]);
    *((device half4*)(out + (ulong)row * 128u) + lane) = half4(float4(q) * sc);
    """
    return mx.fast.metal_kernel(
        name="ink_kv_q8_dequantize",
        input_names=["q_in", "sc_in"],
        output_names=["out"],
        source=src,
    )


def kv_q8_quantize(x_f16: mx.array) -> tuple[mx.array, mx.array]:
    """Block-32 symmetric int8 (`q8_0`) quantization for `(..., 128)` float16 K/V tensors."""
    xc = mx.contiguous(x_f16.astype(mx.float16))
    assert xc.shape[-1] == 128
    prefix = xc.shape[:-1]
    n_rows = xc.size // 128
    if n_rows == 0:
        return mx.zeros((*prefix, 128), dtype=mx.int8), mx.zeros((*prefix, 4), dtype=mx.float16)
    return _make_kv_q8_quantize_kernel()(
        inputs=[xc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*prefix, 128), (*prefix, 4)],
        output_dtypes=[mx.int8, mx.float16],
    )


def kv_q8_dequantize(q_i8: mx.array, sc_f16: mx.array) -> mx.array:
    """Exact dequantization of `q8_0` `(..., 128)` int8 + `(..., 4)` float16 scales."""
    qc = mx.contiguous(q_i8.astype(mx.int8))
    sc = mx.contiguous(sc_f16.astype(mx.float16))
    assert qc.shape[-1] == 128 and sc.shape == (*qc.shape[:-1], 4)
    prefix = qc.shape[:-1]
    n_rows = qc.size // 128
    if n_rows == 0:
        return mx.zeros((*prefix, 128), dtype=mx.float16)
    return _make_kv_q8_dequantize_kernel()(
        inputs=[qc.reshape(-1), sc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*prefix, 128)],
        output_dtypes=[mx.float16],
    )[0]


# ----------------------------------------------------------------------------- Exact Q8_0 Flash Prefill & Split-K Decode


@lru_cache(maxsize=2)
def _make_gqa_relpos_flash_sdpa_q8_kernel():
    kv_decls = (
        "const device int8_t* Kp = KV + (ulong)kvh * kv_cap * 128u;\n"
        "    const device int8_t* Vp = KV + (ulong)(8u + kvh) * kv_cap * 128u;\n"
        "    const device half* Ksp = KV_sc + (ulong)kvh * kv_cap * 4u;\n"
        "    const device half* Vsp = KV_sc + (ulong)(8u + kvh) * kv_cap * 4u;"
    )
    load_k4 = (
        "{ half4 hk = half4(0.0h); if (kj < k_hi) { "
        "const char4 q4 = *(const device char4*)(Kp + (ulong)kj * 128u + d4 * 4u); "
        "const half sc = Ksp[(ulong)kj * 4u + (d4 >> 3)]; "
        "hk = half4(float4(q4) * float(sc)); } "
        "*(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hk; }"
    )
    load_v4 = (
        "{ half4 hv = half4(0.0h); if (kj < k_hi) { "
        "const char4 q4 = *(const device char4*)(Vp + (ulong)kj * 128u + d4 * 4u); "
        "const half sc = Vsp[(ulong)kj * 4u + (d4 >> 3)]; "
        "hv = half4(float4(q4) * float(sc)); } "
        "*(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hv; }"
    )
    return _build_gqa_relpos_flash_sdpa_kernel(
        name="ink_gqa_relpos_flash_sdpa_bk64_q8",
        in_names=["q", "KV", "KV_sc", "rel_st", "rel_proj_t", "sinks", "meta"],
        extra_header="",
        kv_decls=kv_decls,
        load_k4=load_k4,
        load_v4=load_v4,
    )


@lru_cache(maxsize=12)
def _make_gqa_fused_sdpa_q8_kernel(tree_mode: bool = False, t_cap: int = 4, split_k: bool = False):
    in_names = ["q", "KV", "KV_sc", "rel_st", "rel_proj_t"]
    if not split_k:
        in_names.extend(["q_in", "sink_w"])
    in_names.append("meta")
    if tree_mode:
        in_names.extend(["tree_depth", "tree_mask"])
    kv_decls = (
        "const device int8_t* Kp = KV + (ulong)kvh * kv_cap * 128u;\n"
        "    const device int8_t* Vp = KV + (ulong)(8u + kvh) * kv_cap * 128u;\n"
        "    const device half* Ksp = KV_sc + (ulong)kvh * kv_cap * 4u;\n"
        "    const device half* Vsp = KV_sc + (ulong)(8u + kvh) * kv_cap * 4u;"
    )

    def load_kv_expr(j_expr: str) -> str:
        return (
            f"const uint j_q8 = ({j_expr}); "
            "const char4 kq = *((const device char4*)(Kp + (ulong)j_q8 * 128u) + lane); "
            "const half ksc = Ksp[(ulong)j_q8 * 4u + (lane >> 3)]; "
            "const char4 vq = *((const device char4*)(Vp + (ulong)j_q8 * 128u) + lane); "
            "const half vsc = Vsp[(ulong)j_q8 * 4u + (lane >> 3)]; "
            "tg_k[r * 32u + lane] = half4(float4(kq) * float(ksc)); "
            "tg_v[r * 32u + lane] = half4(float4(vq) * float(vsc));"
        )

    return _build_gqa_fused_sdpa_kernel(
        name=f"ink_gqa_fused_sdpa_q8_tc{t_cap}_tr{int(tree_mode)}_sp{int(split_k)}",
        in_names=in_names,
        header="#define LOG2E 1.4426950408889634f\n",
        kv_decls=kv_decls,
        load_kv_expr=load_kv_expr,
        q_rot="",
        q_rot_k="",
        unrot_expr="a_out",
        tree_mode=tree_mode,
        t_cap=t_cap,
        split_k=split_k,
    )


def gqa_relpos_sdpa_q8(
    q: mx.array,
    kv_i8: mx.array,
    kv_sc: mx.array,
    rel_st: mx.array,
    rel_proj_t_f16: mx.array,
    q_in: mx.array,
    sink_w_f16: mx.array,
    T: int,
    kv_len: int,
    kv_start: int,
    q_pos0: int,
    kv_cap: int,
    tree_depth: mx.array | None = None,
    tree_mask: mx.array | None = None,
) -> mx.array:
    """Exact `q8_0` global GQA+RelPos+Sinks attention (FA2 prefill for T>8, Split-K decode for T<=8)."""
    tree_mode = tree_depth is not None and tree_mask is not None
    if not tree_mode and T > 8:
        sinks = (q_in.reshape(T, 2304).astype(mx.float16) @ sink_w_f16.reshape(24, 2304).T).astype(mx.float32)
        nqb = (T + 31) // 32
        meta = _u32(T, kv_len, kv_start, q_pos0, kv_cap, 0, nqb)
        return _make_gqa_relpos_flash_sdpa_q8_kernel()(
            inputs=[
                q.reshape(-1), kv_i8.reshape(-1), kv_sc.reshape(-1),
                rel_st.reshape(-1), rel_proj_t_f16.reshape(-1), sinks.reshape(-1), meta,
            ],
            grid=(128, 24 * nqb, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, 3072)],
            output_dtypes=[mx.float32],
        )[0]
    t_cap = 1 if T == 1 else (4 if T <= 4 else 8)
    if kv_len < 256:
        n_splits = 1
    elif kv_len < 2048:
        n_splits = 4
    elif kv_len < 8192:
        n_splits = 8
    elif kv_len < 32768:
        n_splits = 16
    elif kv_len < 131072:
        n_splits = 32
    else:
        n_splits = 64
    split_k = n_splits > 1
    kern = _make_gqa_fused_sdpa_q8_kernel(tree_mode=tree_mode, t_cap=t_cap, split_k=split_k)
    ins = [q.reshape(-1), kv_i8.reshape(-1), kv_sc.reshape(-1), rel_st.reshape(-1), rel_proj_t_f16.reshape(-1)]
    if not split_k:
        ins.extend([q_in.reshape(-1), sink_w_f16.reshape(-1), _u32(T, kv_len, kv_start, q_pos0, kv_cap, 0)])
        if tree_mode:
            ins.extend([tree_depth, tree_mask])
        return kern(
            inputs=ins,
            grid=(128, 8, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, 3072)],
            output_dtypes=[mx.float32],
        )[0]
    ins.append(_u32(T, kv_len, kv_start, q_pos0, kv_cap, 0, n_splits))
    if tree_mode:
        ins.extend([tree_depth, tree_mask])
    pm, pl, po = kern(
        inputs=ins,
        grid=(128, 8 * n_splits, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_splits, T, 24), (n_splits, T, 24), (n_splits, T, 24, 128)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return _make_gqa_splitk_reduce_kernel(apply_h128=False, apply_rht_inv=False)(
        inputs=[pm.reshape(-1), pl.reshape(-1), po.reshape(-1), q_in.reshape(-1), sink_w_f16.reshape(-1), _u32(T, n_splits)],
        grid=(128, 24 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[mx.float32],
    )[0]


# ----------------------------------------------------------------------------- Online Slab Q8_0 Prefill (for NVMe k2v1_disk)


@lru_cache(maxsize=1)
def _make_gqa_flash_sdpa_q8_slab_kernel():
    """FA2 `simdgroup_half8x8` over ONE `q8_0` slab `[2, 8, slab_cap, 128]` returning unnormalized `(m, l, o)`."""
    header = """
    #include <metal_simdgroup_matrix>
    #define ELEMS_H2 reinterpret_cast<thread half2&>
    #define ELEMS_F2 reinterpret_cast<thread float2&>
    """
    src = """
    const uint bh = threadgroup_position_in_grid.y;
    const uint n_qblocks = meta[5];
    const uint h = bh / n_qblocks;
    const uint qb = bh - h * n_qblocks;
    const uint q0 = qb * 32u;
    const uint kvh = h / 3u;

    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = simd * 32u + lane;

    const uint T = meta[0];
    const uint slab_len = meta[1];
    const uint slab_start = meta[2];
    const uint q_pos0 = meta[3];
    const uint slab_cap = meta[4];

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint q_t = q0 + simd * 8u + fm;
    const uint q_pos = q_pos0 + q_t;

    threadgroup half tg_kv[64 * 136];
    threadgroup half tg_rp[96 * 16];

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float Q_SCALE = LOG2E / 11.313708498984761f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        const uint idx = tid + i * 128u;
        const uint qt_l = idx >> 5, d4 = idx & 31u;
        half4 qh = half4(0.0h);
        if (q0 + qt_l < T) {
            const float4 qf = *(const device float4*)(q + ((ulong)(q0 + qt_l) * 24u + h) * 128u + d4 * 4u);
            qh = half4(qf * Q_SCALE);
        }
        *(threadgroup half4*)(tg_kv + qt_l * 136u + d4 * 4u) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 Qm[16];
    #pragma unroll
    for (uint d8 = 0; d8 < 16u; d8++) {
        simdgroup_load(Qm[d8], tg_kv + (simd * 8u) * 136u + d8 * 8u, 136u, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 rs0 = float4(0.0f), rs1 = float4(0.0f), rs2 = float4(0.0f), rs3 = float4(0.0f);
    if (q_t < T) {
        const device float4* rsp = (const device float4*)(rel_st + ((ulong)q_t * 24u + h) * 16u);
        rs0 = rsp[0] * LOG2E; rs1 = rsp[1] * LOG2E; rs2 = rsp[2] * LOG2E; rs3 = rsp[3] * LOG2E;
    }

    float m_row = -1e30f;
    float l_row = 0.0f;
    simdgroup_float8x8 O[16];
    #pragma unroll
    for (uint d8 = 0; d8 < 16u; d8++) O[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // RAM can address a slab in place. Disk reads start at row zero.
    const ulong row = (ulong)kvh * slab_cap + meta[6];
    const device int8_t* Kp = KV + row * 128u;
    const device int8_t* Vp = KV + (row + 8ul * slab_cap) * 128u;
    const device half* Ksp = KV_sc + row * 4u;
    const device half* Vsp = KV_sc + (row + 8ul * slab_cap) * 4u;

    const uint q_pos_min = q_pos0 + q0;
    const uint q_pos_max = q_pos0 + min(q0 + 31u, T - 1u);
    const uint k_hi = (q_pos_max >= slab_start) ? min(slab_len, q_pos_max - slab_start + 1u) : 0u;

    for (uint k0 = 0u; k0 < k_hi; k0 += 64u) {
        #pragma unroll
        for (uint i = 0; i < 16u; i++) {
            const uint idx = tid + i * 128u;
            const uint kt_l = idx >> 5, d4 = idx & 31u;
            const uint kj = k0 + kt_l;
            half4 hk = half4(0.0h);
            if (kj < k_hi) {
                const char4 q4 = *(const device char4*)(Kp + (ulong)kj * 128u + d4 * 4u);
                const half sc = Ksp[(ulong)kj * 4u + (d4 >> 3)];
                hk = half4(float4(q4) * float(sc));
            }
            *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hk;
        }
        const int d_min = (int)q_pos_min - (int)(slab_start + k0 + 63u);
        const bool need_rel = (d_min < 1024) && ((d_min + 95) >= 0);
        if (need_rel) {
            #pragma unroll
            for (uint i = 0; i < 3u; i++) {
                const uint idx = tid + i * 128u;
                const uint row = idx >> 2, c4 = idx & 3u;
                const int d = d_min + (int)row;
                *(threadgroup half4*)(tg_rp + row * 16u + c4 * 4u) = (d >= 0 && d < 1024)
                    ? *(const device half4*)(rel_proj_t + (ulong)d * 16u + c4 * 4u)
                    : half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[8];
        #pragma unroll
        for (uint kb = 0; kb < 8u; kb++) S[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d8 = 0; d8 < 16u; d8++) {
            #pragma unroll
            for (uint kb = 0; kb < 8u; kb++) {
                simdgroup_half8x8 Km;
                simdgroup_load(Km, tg_kv + (kb * 8u) * 136u + d8 * 8u, 136u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[kb], Qm[d8], Km, S[kb]);
            }
        }

        float m_tile = -1e30f;
        float2 sv[8];
        #pragma unroll
        for (uint kb = 0; kb < 8u; kb++) {
            float2 s2 = ELEMS_F2(S[kb].thread_elements());
            const uint k_a = k0 + kb * 8u + fn, k_b = k_a + 1u;
            const int da = (int)q_pos - (int)(slab_start + k_a), db = da - 1;
            if ((q_t < T) && (k_a < k_hi) && (da >= 0)) {
                if (need_rel && da < 1024) {
                    const threadgroup half4* rp = (const threadgroup half4*)(tg_rp + (uint)(da - d_min) * 16u);
                    s2.x += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
                }
            } else s2.x = -1e30f;
            if ((q_t < T) && (k_b < k_hi) && (db >= 0)) {
                if (need_rel && db < 1024) {
                    const threadgroup half4* rp = (const threadgroup half4*)(tg_rp + (uint)(db - d_min) * 16u);
                    s2.y += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
                }
            } else s2.y = -1e30f;
            sv[kb] = s2;
            m_tile = max(m_tile, max(s2.x, s2.y));
        }
        m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
        m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u));

        const float m_new = max(m_row, m_tile);
        const float alpha = (l_row > 0.0f) ? exp2(m_row - m_new) : 0.0f;
        l_row *= alpha;
        #pragma unroll
        for (uint d8 = 0; d8 < 16u; d8++) ELEMS_F2(O[d8].thread_elements()) *= alpha;

        float l_tile = 0.0f;
        simdgroup_half8x8 Pm[8];
        #pragma unroll
        for (uint kb = 0; kb < 8u; kb++) {
            const float px = (sv[kb].x > -1e20f) ? exp2(sv[kb].x - m_new) : 0.0f;
            const float py = (sv[kb].y > -1e20f) ? exp2(sv[kb].y - m_new) : 0.0f;
            l_tile += px + py;
            ELEMS_H2(Pm[kb].thread_elements()) = half2((half)px, (half)py);
        }
        l_tile += simd_shuffle_xor(l_tile, 1u);
        l_tile += simd_shuffle_xor(l_tile, 8u);
        l_row += l_tile;
        m_row = m_new;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16u; i++) {
            const uint idx = tid + i * 128u;
            const uint kt_l = idx >> 5, d4 = idx & 31u;
            const uint kj = k0 + kt_l;
            half4 hv = half4(0.0h);
            if (kj < k_hi) {
                const char4 q4 = *(const device char4*)(Vp + (ulong)kj * 128u + d4 * 4u);
                const half sc = Vsp[(ulong)kj * 4u + (d4 >> 3)];
                hv = half4(float4(q4) * float(sc));
            }
            *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0; kb < 8u; kb++) {
            #pragma unroll
            for (uint d8 = 0; d8 < 16u; d8++) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, tg_kv + (kb * 8u) * 136u + d8 * 8u, 136u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(O[d8], Pm[kb], Vm, O[d8]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_t < T) {
        const ulong row_idx = (ulong)q_t * 24u + h;
        if (fn == 0u) {
            out_m[row_idx] = m_row;
            out_l[row_idx] = l_row;
        }
        device float* op = out_o + row_idx * 128u;
        #pragma unroll
        for (uint d8 = 0; d8 < 16u; d8++) {
            const float2 ov = ELEMS_F2(O[d8].thread_elements());
            op[d8 * 8u + fn] = ov.x;
            op[d8 * 8u + fn + 1u] = ov.y;
        }
    }
    """
    return mx.fast.metal_kernel(
        name="ink_gqa_flash_sdpa_q8_slab",
        input_names=["q", "KV", "KV_sc", "rel_st", "rel_proj_t", "meta"],
        output_names=["out_m", "out_l", "out_o"],
        header=header,
        source=src,
    )


def gqa_flash_sdpa_q8_slab(
    q: mx.array,
    slab_i8: mx.array,
    slab_sc: mx.array,
    rel_st: mx.array,
    rel_proj_t_f16: mx.array,
    T: int,
    slab_len: int,
    slab_start: int,
    q_pos0: int,
    slab_cap: int,
    *, row_offset: int = 0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Run exact `q8_0` FA2 over one slab `[slab_start, slab_start + slab_len)`, returning `(m, l, o)`."""
    nqb = (T + 31) // 32
    meta = _u32(T, slab_len, slab_start, q_pos0, slab_cap, nqb, row_offset)
    return _make_gqa_flash_sdpa_q8_slab_kernel()(
        inputs=[
            q.reshape(-1), slab_i8.reshape(-1), slab_sc.reshape(-1),
            rel_st.reshape(-1), rel_proj_t_f16.reshape(-1), meta,
        ],
        grid=(128, 24 * nqb, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 24), (T, 24), (T, 24, 128)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )


def merge_q8_prefill_slabs(
    slabs: Iterable[tuple[mx.array, mx.array, mx.array]],
    q_in: mx.array,
    sink_w_f16: mx.array,
    T: int,
) -> mx.array:
    """Merge online `(m, l, o)` outputs from multiple `q8_0` prefill slabs with learned sinks."""
    ln2 = 0.6931471805599453
    log2e = 1.4426950408889634
    sinks = (q_in.reshape(T, 2304).astype(mx.float16) @ sink_w_f16.reshape(24, 2304).T).astype(mx.float32) * log2e
    m_all = sinks
    l_all = mx.ones_like(sinks)
    o_all = mx.zeros((T, 24, 128), dtype=mx.float32)
    for ms, ls, os_arr in slabs:
        new_max = mx.maximum(m_all, mx.where(ls > 0.0, ms, -1e30))
        old = mx.exp((m_all - new_max) * ln2)
        sc = mx.where(ls > 0.0, mx.exp((ms - new_max) * ln2), 0.0)
        l_all = l_all * old + ls * sc
        o_all = o_all * old[:, :, None] + os_arr * sc[:, :, None]
        m_all = new_max
        # Retire the input records and partial output before reading another slab.
        mx.eval(m_all, l_all, o_all)
    return (o_all / l_all[:, :, None]).reshape(T, 3072)


# ----------------------------------------------------------------------------- Mac Unified-Memory Single-Pass Interleaved K2V1 + Exact Q8


@lru_cache(maxsize=8)
def _make_gqa_k2v1_interl_scan_t1_kernel(k_buf: int = 8):
    """Single-pass interleaved 4-token-tile Split-K `K2V1` evict-to-tail scan for T=1 decode.

    Each threadgroup handles 1 KV head x 4 independent interleaved sub-splits (zero TG barriers in loop!).
    Every position `j` in `[scan_lo, scan_hi)` ends up in EXACTLY ONE of:
      - `hot_idx[sub_sp, h, 0..k_buf-1]` (top-`k_buf` peaks held out for exact `Q8_0` refinement), OR
      - `(part_m, part_l, part_o)` (compressed `K2V1` tail in RHT-128 space).
    """
    src = f"""
    const uint kvh_tg = threadgroup_position_in_grid.y;
    const uint n_tg_splits = meta[5];
    const uint kvh = kvh_tg / n_tg_splits;
    const uint tg_sp = kvh_tg - kvh * n_tg_splits;
    const uint simd = simdgroup_index_in_threadgroup; // 0..3
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sub_sp = tg_sp * 4u + simd;
    const uint n_sub = n_tg_splits * 4u;

    const uint kv_cap = meta[0];
    const uint scan_lo = meta[1];
    const uint scan_hi = meta[2];
    const uint q_pos = meta[3];
    const uint kv_start = meta[4];

    const device uchar* Kp = K2_buf + (ulong)kvh * kv_cap * 32u;
    const device half* Ksp = K2_sc + (ulong)kvh * kv_cap;
    const device uchar* Vp = V1_buf + (ulong)kvh * kv_cap * 16u;
    const device half* Vsp = V1_sc + (ulong)kvh * kv_cap;

    float4 qv[3], rs0[3], rs1[3], rs2[3], rs3[3];
    float m_loc[3], l_loc[3];
    float4 acc[3];
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        qv[g] = rht128_vec(*((const device float4*)(q + (ulong)h * 128u) + lane) * (LOG2E / 11.313708498984761f), lane);
        const device float4* rsp = (const device float4*)(rel_st + (ulong)h * 16u);
        rs0[g] = rsp[0] * LOG2E; rs1[g] = rsp[1] * LOG2E; rs2[g] = rsp[2] * LOG2E; rs3[g] = rsp[3] * LOG2E;
        m_loc[g] = -1e30f; l_loc[g] = 0.0f; acc[g] = float4(0.0f);
    }}

    // Tiny per-simd top-{k_buf} held-out buffer (lane-broadcast via TG mem, zero barriers!)
    threadgroup uint tg_idx[4][3][{k_buf}];
    threadgroup float tg_sc[4][3][{k_buf}];
    if (lane < {k_buf}u) {{
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {{
            tg_idx[simd][g][lane] = 0xFFFFFFFFu;
            tg_sc[simd][g][lane] = -1e30f;
        }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float min_sc[3] = {{-1e30f, -1e30f, -1e30f}};
    uint min_slot[3] = {{0u, 0u, 0u}};

    const uint span = (scan_hi > scan_lo) ? (scan_hi - scan_lo) : 0u;
    const uint n_tiles = (span + 3u) >> 2;

    for (uint tile = sub_sp; tile < n_tiles; tile += n_sub) {{
        const uint j0 = scan_lo + (tile << 2);
        const uint j_end = min(scan_hi, j0 + 4u);
        for (uint j = j0; j < j_end; j++) {{
            const float4 kf = lm_deq4_f32_b2(Kp + (ulong)j * 32u, lane, Ksp[j]);
            const uint dist = q_pos - (kv_start + j);
            const bool has_rel = dist < 1024u;
            float4 rp0 = float4(0.0f), rp1 = float4(0.0f), rp2 = float4(0.0f), rp3 = float4(0.0f);
            if (has_rel) {{
                const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
                rp0 = float4(rp[0]); rp1 = float4(rp[1]); rp2 = float4(rp[2]); rp3 = float4(rp[3]);
            }}
            float s_cur[3];
            bool direct_tail[3];
            bool need_cur_v = false;
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                float s = simd_sum(dot(qv[g], kf));
                if (has_rel) {{
                    s += dot(rs0[g], rp0) + dot(rs1[g], rp1) + dot(rs2[g], rp2) + dot(rs3[g], rp3);
                }}
                s_cur[g] = s;
                direct_tail[g] = (s <= min_sc[g]);
                need_cur_v = need_cur_v || direct_tail[g];
            }}
            if (need_cur_v) {{
                const float4 vf = lm_deq4_f32_b1(Vp + (ulong)j * 16u, lane, Vsp[j]);
                #pragma unroll
                for (uint g = 0u; g < 3u; g++) {{
                    if (direct_tail[g]) {{
                        const float s = s_cur[g];
                        const float m_new = max(m_loc[g], s);
                        const float alpha = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - m_new) : 0.0f;
                        const float p_w = exp2(s - m_new);
                        l_loc[g] = l_loc[g] * alpha + p_w;
                        acc[g] = acc[g] * alpha + p_w * vf;
                        m_loc[g] = m_new;
                    }}
                }}
            }}
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                if (!direct_tail[g]) {{
                    const uint ms = min_slot[g];
                    const uint ev_j = tg_idx[simd][g][ms];
                    const float ev_s = tg_sc[simd][g][ms];
                    if (lane == 0u) {{
                        tg_idx[simd][g][ms] = j;
                        tg_sc[simd][g][ms] = s_cur[g];
                    }}
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (ev_j != 0xFFFFFFFFu) {{
                        const float4 vf_ev = lm_deq4_f32_b1(Vp + (ulong)ev_j * 16u, lane, Vsp[ev_j]);
                        const float m_new = max(m_loc[g], ev_s);
                        const float alpha = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - m_new) : 0.0f;
                        const float p_w = exp2(ev_s - m_new);
                        l_loc[g] = l_loc[g] * alpha + p_w;
                        acc[g] = acc[g] * alpha + p_w * vf_ev;
                        m_loc[g] = m_new;
                    }}
                    // Recompute min slot across the {k_buf} entries (unrolled, 8 compares)
                    float mn = tg_sc[simd][g][0];
                    uint mslot = 0u;
                    #pragma unroll
                    for (uint k = 1u; k < {k_buf}u; k++) {{
                        const float sck = tg_sc[simd][g][k];
                        if (sck < mn) {{ mn = sck; mslot = k; }}
                    }}
                    min_sc[g] = mn;
                    min_slot[g] = mslot;
                }}
            }}
        }}
    }}

    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        const ulong idx_h = (ulong)sub_sp * 24u + h;
        if (lane == 0u) {{
            part_m[idx_h] = m_loc[g];
            part_l[idx_h] = l_loc[g];
        }}
        *((device float4*)(part_o + idx_h * 128u) + lane) = acc[g];
        if (lane < {k_buf}u) {{
            hot_idx[idx_h * {k_buf}u + lane] = tg_idx[simd][g][lane];
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_k2v1_interl_scan_t1_k{k_buf}",
        input_names=["q", "K2_buf", "K2_sc", "V1_buf", "V1_sc", "rel_st", "rel_proj_t", "meta"],
        output_names=["part_m", "part_l", "part_o", "hot_idx"],
        header="#define LOG2E 1.4426950408889634f\n" + _LM_KV_HEADER,
        source=src,
    )


@lru_cache(maxsize=8)
def _make_gqa_k2v1_interl_scan_multi_kernel(k_buf: int = 8):
    """Single-pass interleaved Split-K `K2V1` evict-to-tail scan for `T >= 2` (grid over `t`, shared exact partition)."""
    # For T=2..8 speculative verify, each (t, kvh, tg_sp) runs the exact same zero-barrier T=1 kernel over its own q[t]!
    # That guarantees exact per-token top-K without any cross-t approximation and zero extra TG memory.
    src = f"""
    const uint kvh_tg_t = threadgroup_position_in_grid.y;
    const uint n_tg_splits = meta[5];
    const uint T = meta[6];
    const uint kvh_tg = kvh_tg_t / T;
    const uint t = kvh_tg_t - kvh_tg * T;
    const uint kvh = kvh_tg / n_tg_splits;
    const uint tg_sp = kvh_tg - kvh * n_tg_splits;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_sp = tg_sp * 4u + simd;
    const uint n_sub = n_tg_splits * 4u;

    const uint kv_cap = meta[0];
    const uint scan_lo = meta[1];
    const uint scan_hi = meta[2];
    const uint q_pos = meta[3] + (meta[7] ? tree_depth[t] : t);
    const uint kv_start = meta[4];

    const device uchar* Kp = K2_buf + (ulong)kvh * kv_cap * 32u;
    const device half* Ksp = K2_sc + (ulong)kvh * kv_cap;
    const device uchar* Vp = V1_buf + (ulong)kvh * kv_cap * 16u;
    const device half* Vsp = V1_sc + (ulong)kvh * kv_cap;

    float4 qv[3], rs0[3], rs1[3], rs2[3], rs3[3];
    float m_loc[3], l_loc[3];
    float4 acc[3];
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        qv[g] = rht128_vec(*((const device float4*)(q + ((ulong)t * 24u + h) * 128u) + lane) * (LOG2E / 11.313708498984761f), lane);
        const device float4* rsp = (const device float4*)(rel_st + ((ulong)t * 24u + h) * 16u);
        rs0[g] = rsp[0] * LOG2E; rs1[g] = rsp[1] * LOG2E; rs2[g] = rsp[2] * LOG2E; rs3[g] = rsp[3] * LOG2E;
        m_loc[g] = -1e30f; l_loc[g] = 0.0f; acc[g] = float4(0.0f);
    }}

    threadgroup uint tg_idx[4][3][{k_buf}];
    threadgroup float tg_sc[4][3][{k_buf}];
    if (lane < {k_buf}u) {{
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {{
            tg_idx[simd][g][lane] = 0xFFFFFFFFu;
            tg_sc[simd][g][lane] = -1e30f;
        }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float min_sc[3] = {{-1e30f, -1e30f, -1e30f}};
    uint min_slot[3] = {{0u, 0u, 0u}};

    const uint span = (scan_hi > scan_lo) ? (scan_hi - scan_lo) : 0u;
    const uint n_tiles = (span + 3u) >> 2;

    for (uint tile = sub_sp; tile < n_tiles; tile += n_sub) {{
        const uint j0 = scan_lo + (tile << 2);
        const uint j_end = min(scan_hi, j0 + 4u);
        for (uint j = j0; j < j_end; j++) {{
            const float4 kf = lm_deq4_f32_b2(Kp + (ulong)j * 32u, lane, Ksp[j]);
            const uint dist = q_pos - (kv_start + j);
            const bool has_rel = dist < 1024u;
            float4 rp0 = float4(0.0f), rp1 = float4(0.0f), rp2 = float4(0.0f), rp3 = float4(0.0f);
            if (has_rel) {{
                const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
                rp0 = float4(rp[0]); rp1 = float4(rp[1]); rp2 = float4(rp[2]); rp3 = float4(rp[3]);
            }}
            float s_cur[3];
            bool direct_tail[3];
            bool need_cur_v = false;
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                float s = simd_sum(dot(qv[g], kf));
                if (has_rel) {{
                    s += dot(rs0[g], rp0) + dot(rs1[g], rp1) + dot(rs2[g], rp2) + dot(rs3[g], rp3);
                }}
                s_cur[g] = s;
                direct_tail[g] = (s <= min_sc[g]);
                need_cur_v = need_cur_v || direct_tail[g];
            }}
            if (need_cur_v) {{
                const float4 vf = lm_deq4_f32_b1(Vp + (ulong)j * 16u, lane, Vsp[j]);
                #pragma unroll
                for (uint g = 0u; g < 3u; g++) {{
                    if (direct_tail[g]) {{
                        const float s = s_cur[g];
                        const float m_new = max(m_loc[g], s);
                        const float alpha = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - m_new) : 0.0f;
                        const float p_w = exp2(s - m_new);
                        l_loc[g] = l_loc[g] * alpha + p_w;
                        acc[g] = acc[g] * alpha + p_w * vf;
                        m_loc[g] = m_new;
                    }}
                }}
            }}
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                if (!direct_tail[g]) {{
                    const uint ms = min_slot[g];
                    const uint ev_j = tg_idx[simd][g][ms];
                    const float ev_s = tg_sc[simd][g][ms];
                    if (lane == 0u) {{
                        tg_idx[simd][g][ms] = j;
                        tg_sc[simd][g][ms] = s_cur[g];
                    }}
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (ev_j != 0xFFFFFFFFu) {{
                        const float4 vf_ev = lm_deq4_f32_b1(Vp + (ulong)ev_j * 16u, lane, Vsp[ev_j]);
                        const float m_new = max(m_loc[g], ev_s);
                        const float alpha = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - m_new) : 0.0f;
                        const float p_w = exp2(ev_s - m_new);
                        l_loc[g] = l_loc[g] * alpha + p_w;
                        acc[g] = acc[g] * alpha + p_w * vf_ev;
                        m_loc[g] = m_new;
                    }}
                    float mn = tg_sc[simd][g][0];
                    uint mslot = 0u;
                    #pragma unroll
                    for (uint k = 1u; k < {k_buf}u; k++) {{
                        const float sck = tg_sc[simd][g][k];
                        if (sck < mn) {{ mn = sck; mslot = k; }}
                    }}
                    min_sc[g] = mn;
                    min_slot[g] = mslot;
                }}
            }}
        }}
    }}

    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        const ulong idx_h = ((ulong)sub_sp * T + t) * 24u + h;
        if (lane == 0u) {{
            part_m[idx_h] = m_loc[g];
            part_l[idx_h] = l_loc[g];
        }}
        *((device float4*)(part_o + idx_h * 128u) + lane) = acc[g];
        if (lane < {k_buf}u) {{
            hot_idx[idx_h * {k_buf}u + lane] = tg_idx[simd][g][lane];
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_k2v1_interl_scan_multi_k{k_buf}",
        input_names=["q", "K2_buf", "K2_sc", "V1_buf", "V1_sc", "rel_st", "rel_proj_t", "tree_depth", "meta"],
        output_names=["part_m", "part_l", "part_o", "hot_idx"],
        header="#define LOG2E 1.4426950408889634f\n" + _LM_KV_HEADER,
        source=src,
    )


@lru_cache(maxsize=8)
def _make_gqa_k2v1_refine_q8_kernel(tree_mode: bool = False, k_buf: int = 8):
    """Merge K2V1 tails (single irht128!) + exact Q8_0 gather on sinks + hot_idx + recent window + inline sink."""
    in_names = [
        "q", "Q8_kv", "Q8_sc", "part_m", "part_l", "part_o", "hot_idx",
        "rel_st", "rel_proj_t", "q_in", "sink_w", "meta",
    ] + (["tree_depth", "tree_mask"] if tree_mode else [])
    if tree_mode:
        qpos_decl = "const uint q_pos = meta[3] + tree_depth[t]; const uint kv_base = kv_len - T; const uint my_mask = tree_mask[t];"
        rec_hi_decl = "const uint rec_hi = kv_len;"
        rec_valid_dist = """
        uint dist;
        if (j >= kv_base) {
            const uint u = j - kv_base;
            if (((my_mask >> u) & 1u) == 0u) continue;
            dist = tree_depth[t] - tree_depth[u];
        } else {
            dist = q_pos - (kv_start + j);
        }
        """
    else:
        qpos_decl = "const uint q_pos = meta[3] + t;"
        rec_hi_decl = "const uint rec_hi = min(kv_len, (q_pos >= kv_start) ? (q_pos - kv_start + 1u) : 0u);"
        rec_valid_dist = "const uint dist = q_pos - (kv_start + j);"

    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint T = meta[0];
    const uint kv_len = meta[1];
    const uint kv_start = meta[2];
    const uint kv_cap = meta[4];
    const uint n_sub = meta[5];
    const uint scan_lo = meta[6];
    const uint scan_hi = meta[7];
    const uint t = ht / 24u;
    const uint h = ht - t * 24u;
    const uint kvh = h / 3u;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = simd * 32u + lane;

    {qpos_decl}

    // 1. Inline sink logit
    const device float2* qin2 = (const device float2*)(q_in + (ulong)t * 2304u);
    const device half2* sw2 = (const device half2*)(sink_w + (ulong)h * 2304u);
    float sk_part = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 9u; i++) {{
        const uint idx = tid + i * 128u;
        sk_part += dot(qin2[idx], float2(sw2[idx]));
    }}
    sk_part = simd_sum(sk_part) * LOG2E;

    // 2. Merge K2V1 tail splits (still in RHT-128 space!)
    float mt_s = -1e30f;
    float lt_s = 0.0f;
    float4 at_s = float4(0.0f);
    for (uint s = simd; s < n_sub; s += 4u) {{
        const ulong idx_h = ((ulong)s * T + t) * 24u + h;
        const float ms = part_m[idx_h];
        const float ls = part_l[idx_h];
        if (ls > 0.0f) {{
            const float4 as = *((const device float4*)(part_o + idx_h * 128u) + lane);
            const float m_new = max(mt_s, ms);
            const float al = (lt_s > 0.0f) ? exp2(mt_s - m_new) : 0.0f;
            const float be = exp2(ms - m_new);
            lt_s = lt_s * al + ls * be;
            at_s = at_s * al + as * be;
            mt_s = m_new;
        }}
    }}

    // 3. Exact Q8_0 attention over: [0, scan_lo) sinks + hot_idx[0..n_sub*k_buf) + [scan_hi, rec_hi) recent
    const float4 qv = *((const device float4*)(q + ((ulong)t * 24u + h) * 128u) + lane) * (LOG2E / 11.313708498984761f);
    const device float4* rsp = (const device float4*)(rel_st + ((ulong)t * 24u + h) * 16u);
    const float4 rs0 = rsp[0] * LOG2E, rs1 = rsp[1] * LOG2E, rs2 = rsp[2] * LOG2E, rs3 = rsp[3] * LOG2E;

    const device int8_t* Kp = Q8_kv + (ulong)kvh * kv_cap * 128u;
    const device int8_t* Vp = Q8_kv + (ulong)(8u + kvh) * kv_cap * 128u;
    const device half* Ksp = Q8_sc + (ulong)kvh * kv_cap * 4u;
    const device half* Vsp = Q8_sc + (ulong)(8u + kvh) * kv_cap * 4u;

    float me_s = -1e30f;
    float le_s = 0.0f;
    float4 ae_s = float4(0.0f);

    // 3a. Pinned sinks [0, scan_lo)
    for (uint j = simd; j < scan_lo; j += 4u) {{
        const uint dist = q_pos - (kv_start + j);
        const char4 kq = *((const device char4*)(Kp + (ulong)j * 128u) + lane);
        const float4 kf = float4(kq) * float(Ksp[(ulong)j * 4u + (lane >> 3)]);
        float score = simd_sum(dot(qv, kf));
        if (dist < 1024u) {{
            const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
            score += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
        }}
        const char4 vq = *((const device char4*)(Vp + (ulong)j * 128u) + lane);
        const float4 vf = float4(vq) * float(Vsp[(ulong)j * 4u + (lane >> 3)]);
        const float m_new = max(me_s, score);
        const float al = (le_s > 0.0f) ? exp2(me_s - m_new) : 0.0f;
        const float pw = exp2(score - m_new);
        le_s = le_s * al + pw;
        ae_s = ae_s * al + pw * vf;
        me_s = m_new;
    }}

    // 3b. Held-out top-K peaks from K2V1 scan
    const uint n_hot = n_sub * {k_buf}u;
    for (uint hi = simd; hi < n_hot; hi += 4u) {{
        const uint sp = hi / {k_buf}u;
        const uint kk = hi - sp * {k_buf}u;
        const ulong idx_h = ((ulong)sp * T + t) * 24u + h;
        const uint j = hot_idx[idx_h * {k_buf}u + kk];
        if (j == 0xFFFFFFFFu) continue;
        const uint dist = q_pos - (kv_start + j);
        const char4 kq = *((const device char4*)(Kp + (ulong)j * 128u) + lane);
        const float4 kf = float4(kq) * float(Ksp[(ulong)j * 4u + (lane >> 3)]);
        float score = simd_sum(dot(qv, kf));
        if (dist < 1024u) {{
            const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
            score += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
        }}
        const char4 vq = *((const device char4*)(Vp + (ulong)j * 128u) + lane);
        const float4 vf = float4(vq) * float(Vsp[(ulong)j * 4u + (lane >> 3)]);
        const float m_new = max(me_s, score);
        const float al = (le_s > 0.0f) ? exp2(me_s - m_new) : 0.0f;
        const float pw = exp2(score - m_new);
        le_s = le_s * al + pw;
        ae_s = ae_s * al + pw * vf;
        me_s = m_new;
    }}

    // 3c. Recent exact window [scan_hi, rec_hi) (with tree mask if tree_mode)
    {rec_hi_decl}
    for (uint j = scan_hi + simd; j < rec_hi; j += 4u) {{
        {rec_valid_dist}
        const char4 kq = *((const device char4*)(Kp + (ulong)j * 128u) + lane);
        const float4 kf = float4(kq) * float(Ksp[(ulong)j * 4u + (lane >> 3)]);
        float score = simd_sum(dot(qv, kf));
        if (dist < 1024u) {{
            const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
            score += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
        }}
        const char4 vq = *((const device char4*)(Vp + (ulong)j * 128u) + lane);
        const float4 vf = float4(vq) * float(Vsp[(ulong)j * 4u + (lane >> 3)]);
        const float m_new = max(me_s, score);
        const float al = (le_s > 0.0f) ? exp2(me_s - m_new) : 0.0f;
        const float pw = exp2(score - m_new);
        le_s = le_s * al + pw;
        ae_s = ae_s * al + pw * vf;
        me_s = m_new;
    }}

    threadgroup float tg_mt[4], tg_lt[4], tg_me[4], tg_le[4], tg_sk[4];
    threadgroup float4 tg_at[4][32], tg_ae[4][32];
    if (lane == 0u) {{
        tg_mt[simd] = mt_s; tg_lt[simd] = lt_s;
        tg_me[simd] = me_s; tg_le[simd] = le_s;
        tg_sk[simd] = sk_part;
    }}
    tg_at[simd][lane] = at_s;
    tg_ae[simd][lane] = ae_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {{
        // Merge rotated tail across 4 simds, then ONE inverse RHT-128!
        float mt_all = -1e30f;
        for (uint s = 0u; s < 4u; s++) if (tg_lt[s] > 0.0f) mt_all = max(mt_all, tg_mt[s]);
        float lt_all = 0.0f;
        float4 at_rot = float4(0.0f);
        for (uint s = 0u; s < 4u; s++) {{
            if (tg_lt[s] > 0.0f) {{
                const float sc = exp2(tg_mt[s] - mt_all);
                lt_all += tg_lt[s] * sc;
                at_rot += tg_at[s][lane] * sc;
            }}
        }}
        const float4 at_unrot = (lt_all > 0.0f) ? irht128_vec(at_rot, lane) : float4(0.0f);

        // Merge exact Q8 + unrotated K2V1 tail + learned sink
        const float sk = tg_sk[0] + tg_sk[1] + tg_sk[2] + tg_sk[3];
        float m_all = sk;
        if (lt_all > 0.0f) m_all = max(m_all, mt_all);
        for (uint s = 0u; s < 4u; s++) if (tg_le[s] > 0.0f) m_all = max(m_all, tg_me[s]);

        float l_all = exp2(sk - m_all);
        float4 a_all = float4(0.0f);
        if (lt_all > 0.0f) {{
            const float sc = exp2(mt_all - m_all);
            l_all += lt_all * sc;
            a_all += at_unrot * sc;
        }}
        for (uint s = 0u; s < 4u; s++) {{
            if (tg_le[s] > 0.0f) {{
                const float sc = exp2(tg_me[s] - m_all);
                l_all += tg_le[s] * sc;
                a_all += tg_ae[s][lane] * sc;
            }}
        }}
        *((device float4*)(out + ((ulong)t * 24u + h) * 128u) + lane) = a_all * (1.0f / l_all);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_k2v1_refine_q8_tr{int(tree_mode)}_k{k_buf}",
        input_names=in_names,
        output_names=["out"],
        header="#define LOG2E 1.4426950408889634f\n" + _H128_HEADER,
        source=src,
    )


@lru_cache(maxsize=4)
def _make_gqa_k2v1_interl_scan_8t_kernel(multi: bool = False, pair_reduce: bool = False):
    """High-throughput `8 threads/token` (`16 tokens/TG`, `uint` K2 + lazy `ushort` V1) K2V1 scan.

    - 16 parallel tokens per TG with coalesced 128-byte `uint` K2 loads (3 `simd_shuffle_xor`, zero LUT stalls).
    - `1024`-token interleaved blocks across TGs + stride-16 interleaving inside each block -> full L2 prefetch
      AND 512-way de-clustering of spatially adjacent attention peaks.
    - Exact partition: every `j in [scan_lo, scan_hi)` goes to EITHER `hot_idx` (exact Q8_0) OR `(part_m, part_l, part_o)`.
    - When `pair_reduce=False` (`n_tg_splits=32`): emits `16` peaks/TG (`512` total) + `1` TG-merged tail.
    - When `pair_reduce=True`  (`n_tg_splits=64`): merges pairs `(2k, 2k+1)` at exit -> `8` peaks/TG (`512` total),
      folding the weaker half cleanly into the TG's `K2V1` tail!
    """
    k_out = 8 if pair_reduce else 16
    if multi:
        in_names = ["q", "K2_buf", "K2_sc", "V1_buf", "V1_sc", "rel_st", "rel_proj_t", "tree_depth", "meta"]
        grid_setup = """
    const uint kvh_tg_t = threadgroup_position_in_grid.y;
    const uint n_tg_splits = meta[5];
    const uint T = meta[6];
    const uint kvh_tg = kvh_tg_t / T;
    const uint t = kvh_tg_t - kvh_tg * T;
    const uint kvh = kvh_tg / n_tg_splits;
    const uint tg_sp = kvh_tg - kvh * n_tg_splits;
    const uint q_pos = meta[3] + (meta[7] ? tree_depth[t] : t);
    const ulong q_row_base = (ulong)t * 24u;
    const ulong out_tg_base = ((ulong)tg_sp * T + t) * 24u;
"""
    else:
        in_names = ["q", "K2_buf", "K2_sc", "V1_buf", "V1_sc", "rel_st", "rel_proj_t", "meta"]
        grid_setup = """
    const uint kvh_tg = threadgroup_position_in_grid.y;
    const uint n_tg_splits = meta[5];
    const uint kvh = kvh_tg / n_tg_splits;
    const uint tg_sp = kvh_tg - kvh * n_tg_splits;
    const uint q_pos = meta[3];
    const ulong q_row_base = 0ul;
    const ulong out_tg_base = (ulong)tg_sp * 24u;
"""
    pair_block = (
        """
    // Merge adjacent pairs (sub 2k, 2k+1): keep stronger peak in hot_idx[k], fold weaker into tail!
    threadgroup uint tg_bj[16][3];
    threadgroup float tg_bs[16][3];
    if (d8 == 0u) {
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {
            tg_bj[sub][g] = best_j[g];
            tg_bs[sub][g] = best_s[g];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {
        const uint mate = sub ^ 1u;
        const float ms = tg_bs[mate][g];
        const uint mj = tg_bj[mate][g];
        const bool lose = (best_s[g] < ms) || ((best_s[g] == ms) && ((sub & 1u) != 0u));
        if (lose) {
            if (best_j[g] != 0xFFFFFFFFu && best_s[g] > m_loc[g] - 24.0f) {
                const uint ev_b = (uint)Vp[(ulong)best_j[g] * 8u + d8];
                const Acc ev_vs = Vsp[best_j[g]];
                const float ev_s = best_s[g];
                if (ev_s > m_loc[g]) {
                    const float al = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - ev_s) : 0.0f;
                    const Acc alh = Acc(al);
                    l_loc[g] = l_loc[g] * al + 1.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; i++) acc[g][i] = fma(acc[g][i], alh, ((ev_b >> i) & 1u) ? ev_vs : -ev_vs);
                    m_loc[g] = ev_s;
                } else {
                    const float p = exp2(ev_s - m_loc[g]);
                    const Acc pwh = Acc(p) * ev_vs;
                    l_loc[g] += p;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; i++) acc[g][i] += ((ev_b >> i) & 1u) ? pwh : -pwh;
                }
            }
        } else if (d8 == 0u) {
            const uint h = kvh * 3u + g;
            hot_idx[(out_tg_base + h) * 8u + (sub >> 1)] = best_j[g];
        }
        (void)mj;
    }
    """
        if pair_reduce
        else """
    if (d8 == 0u) {
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {
            const uint h = kvh * 3u + g;
            hot_idx[(out_tg_base + h) * 16u + sub] = best_j[g];
        }
    }
    """
    )
    src = f"""
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint simd = tid >> 5;
    const uint lane = tid & 31u;
    const uint sub = tid >> 3;   // 0..15 (16 tokens in parallel!)
    const uint d8 = tid & 7u;    // 0..7  (16 dims per lane!)

    const uint kv_cap = meta[0];
    const uint scan_lo = meta[1];
    const uint scan_hi = meta[2];
    const uint kv_start = meta[4];
    {grid_setup}

    threadgroup half tg_q[3][128];
    if (simd < 3u) {{
        const uint h = kvh * 3u + simd;
        const float4 qr = rht128_vec(*((const device float4*)(q + (q_row_base + h) * 128u) + lane) * (LOG2E / 11.313708498984761f), lane);
        *((threadgroup half4*)(tg_q[simd]) + lane) = half4(qr);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half q0[16], q1[16], q2[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; i++) {{
        const uint d = d8 * 16u + i;
        q0[i] = tg_q[0][d]; q1[i] = tg_q[1][d]; q2[i] = tg_q[2][d];
    }}

    float4 rs0[3], rs1[3], rs2[3], rs3[3];
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        const device float4* rsp = (const device float4*)(rel_st + (q_row_base + h) * 16u);
        rs0[g] = rsp[0] * LOG2E; rs1[g] = rsp[1] * LOG2E; rs2[g] = rsp[2] * LOG2E; rs3[g] = rsp[3] * LOG2E;
    }}

    const device uint* Kp = (const device uint*)(K2_buf + (ulong)kvh * kv_cap * 32u);
    const device half* Ksp = K2_sc + (ulong)kvh * kv_cap;
    const device ushort* Vp = (const device ushort*)(V1_buf + (ulong)kvh * kv_cap * 16u);
    const device half* Vsp = V1_sc + (ulong)kvh * kv_cap;

    float m_loc[3] = {{-1e30f, -1e30f, -1e30f}};
    float l_loc[3] = {{0.0f, 0.0f, 0.0f}};
    // Long scans can accumulate hundreds of correlated terms per lane.
    typedef {"float" if pair_reduce else "half"} Acc;
    Acc acc[3][16];
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {{
        #pragma unroll
        for (uint i = 0u; i < 16u; i++) acc[g][i] = 0.0h;
    }}
    uint best_j[3] = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
    float best_s[3] = {{-1e30f, -1e30f, -1e30f}};

    constexpr half LUT2[4] = {{-1.5104176h, -0.4527800h, 0.4527800h, 1.5104176h}};
    const uint span = (scan_hi > scan_lo) ? (scan_hi - scan_lo) : 0u;
    const uint n_blks = (span + 1023u) >> 10;

    for (uint b = tg_sp; b < n_blks; b += n_tg_splits) {{
        const uint b0 = scan_lo + (b << 10);
        const uint b_end = min(scan_hi, b0 + 1024u);
        for (uint j = b0 + sub; j < b_end; j += 16u) {{
            const uint w = Kp[(ulong)j * 8u + d8];
            const half ksc = Ksp[j];
            half h0 = 0.0h, h1 = 0.0h, h2 = 0.0h;
            #pragma unroll
            for (uint k = 0u; k < 16u; k++) {{
                const half kv = LUT2[(w >> (k * 2u)) & 3u];
                h0 = fma(q0[k], kv, h0);
                h1 = fma(q1[k], kv, h1);
                h2 = fma(q2[k], kv, h2);
            }}
            float sc[3] = {{float(h0 * ksc), float(h1 * ksc), float(h2 * ksc)}};
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                sc[g] += simd_shuffle_xor(sc[g], 1u);
                sc[g] += simd_shuffle_xor(sc[g], 2u);
                sc[g] += simd_shuffle_xor(sc[g], 4u);
            }}
            const uint dist = q_pos - (kv_start + j);
            if (dist < 1024u) {{
                const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
                const float4 rp0 = float4(rp[0]), rp1 = float4(rp[1]), rp2 = float4(rp[2]), rp3 = float4(rp[3]);
                #pragma unroll
                for (uint g = 0u; g < 3u; g++) {{
                    sc[g] += dot(rs0[g], rp0) + dot(rs1[g], rp1) + dot(rs2[g], rp2) + dot(rs3[g], rp3);
                }}
            }}
            bool v_loaded = false;
            uint vbits = 0u;
            Acc vsc = 0.0h;
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                const float s = sc[g];
                if (s > best_s[g]) {{
                    const uint ev_j = best_j[g];
                    const float ev_s = best_s[g];
                    best_j[g] = j;
                    best_s[g] = s;
                    if (ev_j != 0xFFFFFFFFu && ev_s > m_loc[g] - 24.0f) {{
                        const uint ev_b = (uint)Vp[(ulong)ev_j * 8u + d8];
                        const Acc ev_vs = Vsp[ev_j];
                        if (ev_s > m_loc[g]) {{
                            const float al = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - ev_s) : 0.0f;
                            const Acc alh = Acc(al);
                            l_loc[g] = l_loc[g] * al + 1.0f;
                            #pragma unroll
                            for (uint i = 0u; i < 16u; i++) acc[g][i] = fma(acc[g][i], alh, ((ev_b >> i) & 1u) ? ev_vs : -ev_vs);
                            m_loc[g] = ev_s;
                        }} else {{
                            const float p = exp2(ev_s - m_loc[g]);
                            const Acc pwh = Acc(p) * ev_vs;
                            l_loc[g] += p;
                            #pragma unroll
                            for (uint i = 0u; i < 16u; i++) acc[g][i] += ((ev_b >> i) & 1u) ? pwh : -pwh;
                        }}
                    }}
                }} else if (s > m_loc[g] - 24.0f) {{
                    if (!v_loaded) {{
                        vbits = (uint)Vp[(ulong)j * 8u + d8];
                        vsc = Vsp[j];
                        v_loaded = true;
                    }}
                    if (s > m_loc[g]) {{
                        const float al = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - s) : 0.0f;
                        const Acc alh = Acc(al);
                        l_loc[g] = l_loc[g] * al + 1.0f;
                        #pragma unroll
                        for (uint i = 0u; i < 16u; i++) acc[g][i] = fma(acc[g][i], alh, ((vbits >> i) & 1u) ? vsc : -vsc);
                        m_loc[g] = s;
                    }} else {{
                        const float p = exp2(s - m_loc[g]);
                        const Acc pwh = Acc(p) * vsc;
                        l_loc[g] += p;
                        #pragma unroll
                        for (uint i = 0u; i < 16u; i++) acc[g][i] += ((vbits >> i) & 1u) ? pwh : -pwh;
                    }}
                }}
            }}
        }}
    }}

    {pair_block}

    // Merge all 16 sub-splits' K2V1 tails in float32 inside TG -> 1 clean output per TG!
    threadgroup float tg_m[16];
    threadgroup float tg_l[16];
    threadgroup Acc tg_a[16][128];
    for (uint g = 0u; g < 3u; g++) {{
        if (d8 == 0u) {{
            tg_m[sub] = m_loc[g];
            tg_l[sub] = l_loc[g];
        }}
        #pragma unroll
        for (uint i = 0u; i < 16u; i++) tg_a[sub][d8 * 16u + i] = acc[g][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 128 threads = 128 dims! Each thread reduces dim `tid` across 16 subs in float32!
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) if (tg_l[s] > 0.0f) ma = max(ma, tg_m[s]);
        float la = 0.0f;
        float aval = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) {{
            if (tg_l[s] > 0.0f) {{
                const float sc = exp2(tg_m[s] - ma);
                la += tg_l[s] * sc;
                aval += float(tg_a[s][tid]) * sc;
            }}
        }}
        const uint h = kvh * 3u + g;
        const ulong idx_h = out_tg_base + h;
        if (tid == 0u) {{
            part_m[idx_h] = ma;
            part_l[idx_h] = la;
        }}
        part_o[idx_h * 128u + tid] = aval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_k2v1_interl_scan_8t_m{int(multi)}_pr{int(pair_reduce)}",
        input_names=in_names,
        output_names=["part_m", "part_l", "part_o", "hot_idx"],
        header="#define LOG2E 1.4426950408889634f\n" + _LM_KV_HEADER,
        source=src,
    )


def gqa_k2v1_twotier_sdpa_fast(
    q: mx.array,
    k2_u8: mx.array,
    k2_sc: mx.array,
    v1_u8: mx.array,
    v1_sc: mx.array,
    q8_kv: mx.array,
    q8_sc: mx.array,
    rel_st: mx.array,
    rel_proj_t_f16: mx.array,
    q_in: mx.array,
    sink_w_f16: mx.array,
    T: int,
    kv_len: int,
    kv_start: int,
    q_pos0: int,
    kv_cap: int,
    tree_depth: mx.array | None = None,
    tree_mask: mx.array | None = None,
    *,
    n_sinks: int = 4,
    recent_exact: int = 64,
    exact_threshold: int = 1024,
) -> mx.array:
    """Mac Unified-Memory Two-Tier `K2V1 + Q8_0` attention (exact Q8 prefill, single-pass 8t/tok interleaved decode)."""
    tree_mode = tree_depth is not None and tree_mask is not None
    if (not tree_mode and T > 8) or kv_len <= max(exact_threshold, n_sinks + recent_exact + 64):
        return gqa_relpos_sdpa_q8(
            q, q8_kv, q8_sc, rel_st, rel_proj_t_f16, q_in, sink_w_f16,
            T, kv_len, kv_start, q_pos0, kv_cap,
            tree_depth=tree_depth, tree_mask=tree_mask,
        )
    eff_recent = max(recent_exact, T)
    scan_lo = min(n_sinks, kv_len)
    scan_hi = max(scan_lo, kv_len - eff_recent)
    span = scan_hi - scan_lo
    # 32 TGs/kvh (16 peaks/TG) below 64K, 64 TGs/kvh (pair-reduced 8 peaks/TG) at >=64K -> always 512 exact Q8 rows/head!
    pair_reduce = span >= 65536
    n_tg_splits = 64 if pair_reduce else 32
    k_buf = 8 if pair_reduce else 16
    n_sub = n_tg_splits  # TG-merged tails!

    if T == 1 and not tree_mode:
        meta1 = _u32(kv_cap, scan_lo, scan_hi, q_pos0, kv_start, n_tg_splits)
        pm, pl, po, hot_idx = _make_gqa_k2v1_interl_scan_8t_kernel(multi=False, pair_reduce=pair_reduce)(
            inputs=[
                q.reshape(-1), k2_u8.reshape(-1), k2_sc.reshape(-1),
                v1_u8.reshape(-1), v1_sc.reshape(-1),
                rel_st.reshape(-1), rel_proj_t_f16.reshape(-1), meta1,
            ],
            grid=(128, 8 * n_tg_splits, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_sub, 1, 24), (n_sub, 1, 24), (n_sub, 1, 24, 128), (n_sub, 1, 24, k_buf)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    else:
        td_arg = tree_depth if tree_mode else _u32(*range(T))
        meta1 = _u32(kv_cap, scan_lo, scan_hi, q_pos0, kv_start, n_tg_splits, T, int(tree_mode))
        pm, pl, po, hot_idx = _make_gqa_k2v1_interl_scan_8t_kernel(multi=True, pair_reduce=pair_reduce)(
            inputs=[
                q.reshape(-1), k2_u8.reshape(-1), k2_sc.reshape(-1),
                v1_u8.reshape(-1), v1_sc.reshape(-1),
                rel_st.reshape(-1), rel_proj_t_f16.reshape(-1), td_arg, meta1,
            ],
            grid=(128, 8 * n_tg_splits * T, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_sub, T, 24), (n_sub, T, 24), (n_sub, T, 24, 128), (n_sub, T, 24, k_buf)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.uint32],
        )

    meta2 = _u32(T, kv_len, kv_start, q_pos0, kv_cap, n_sub, scan_lo, scan_hi)
    ins2 = [
        q.reshape(-1), q8_kv.reshape(-1), q8_sc.reshape(-1),
        pm.reshape(-1), pl.reshape(-1), po.reshape(-1), hot_idx.reshape(-1),
        rel_st.reshape(-1), rel_proj_t_f16.reshape(-1),
        q_in.reshape(-1), sink_w_f16.reshape(-1), meta2,
    ]
    if tree_mode:
        ins2.extend([tree_depth, tree_mask])
    return _make_gqa_k2v1_refine_q8_kernel(tree_mode=tree_mode, k_buf=k_buf)(
        inputs=ins2,
        grid=(128, 24 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[mx.float32],
    )[0]


# ----------------------------------------------------------------------------- Lookahead K2 Scorer + LRU-Q8 + K2V1-Tail (for 16-24 GB Mac k2v1_disk)


@lru_cache(maxsize=1)
def _make_k2_head_stats_kernel():
    """Fast `8t/tok` Split-K pass 1 over `K2`: per-head `(m_h, l_h)` for softmax-probability lookahead."""
    src = """
    const uint kvh_sp = threadgroup_position_in_grid.y;
    const uint n_splits = meta[2];
    const uint kvh = kvh_sp / n_splits;
    const uint sp = kvh_sp - kvh * n_splits;
    const uint tid = thread_position_in_threadgroup.x;
    const uint simd = tid >> 5;
    const uint lane = tid & 31u;
    const uint sub = tid >> 3;  // 0..15 (16 tokens in parallel!)
    const uint d8 = tid & 7u;   // 0..7  (16 dims/lane!)

    const uint kv_len = meta[0];
    const uint kv_cap = meta[1];
    const uint chunk = (kv_len + n_splits - 1u) / n_splits;
    const uint sbeg = min(kv_len, sp * chunk);
    const uint send = min(kv_len, sbeg + chunk);

    threadgroup half tg_q[3][128];
    if (simd < 3u) {
        const uint h = kvh * 3u + simd;
        const float4 qr = rht128_vec(*((const device float4*)(q + (ulong)h * 128u) + lane) * (LOG2E / 11.313708498984761f), lane);
        *((threadgroup half4*)(tg_q[simd]) + lane) = half4(qr);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half q0[16], q1[16], q2[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; i++) {
        const uint d = d8 * 16u + i;
        q0[i] = tg_q[0][d]; q1[i] = tg_q[1][d]; q2[i] = tg_q[2][d];
    }

    const device uint* Kp = (const device uint*)(K2_buf + (ulong)kvh * kv_cap * 32u);
    const device half* Ksp = K2_sc + (ulong)kvh * kv_cap;

    float m_loc[3] = {-1e30f, -1e30f, -1e30f};
    float l_loc[3] = {0.0f, 0.0f, 0.0f};
    constexpr half LUT2[4] = {-1.5104176h, -0.4527800h, 0.4527800h, 1.5104176h};

    for (uint j = sbeg + sub; j < send; j += 16u) {
        const uint w = Kp[(ulong)j * 8u + d8];
        const half ksc = Ksp[j];
        half h0 = 0.0h, h1 = 0.0h, h2 = 0.0h;
        #pragma unroll
        for (uint k = 0u; k < 16u; k++) {
            const half kv = LUT2[(w >> (k * 2u)) & 3u];
            h0 = fma(q0[k], kv, h0);
            h1 = fma(q1[k], kv, h1);
            h2 = fma(q2[k], kv, h2);
        }
        float sc[3] = {float(h0 * ksc), float(h1 * ksc), float(h2 * ksc)};
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {
            sc[g] += simd_shuffle_xor(sc[g], 1u);
            sc[g] += simd_shuffle_xor(sc[g], 2u);
            sc[g] += simd_shuffle_xor(sc[g], 4u);
            const float s = sc[g];
            if (s > m_loc[g]) {
                l_loc[g] = l_loc[g] * ((l_loc[g] > 0.0f) ? exp2(m_loc[g] - s) : 0.0f) + 1.0f;
                m_loc[g] = s;
            } else if (s > m_loc[g] - 24.0f) {
                l_loc[g] += exp2(s - m_loc[g]);
            }
        }
    }

    threadgroup float tg_m[16][3], tg_l[16][3];
    if (d8 == 0u) {
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {
            tg_m[sub][g] = m_loc[g];
            tg_l[sub][g] = l_loc[g];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {
            float ma = -1e30f;
            for (uint s = 0u; s < 16u; s++) if (tg_l[s][g] > 0.0f) ma = max(ma, tg_m[s][g]);
            float la = 0.0f;
            for (uint s = 0u; s < 16u; s++) if (tg_l[s][g] > 0.0f) la += tg_l[s][g] * exp2(tg_m[s][g] - ma);
            const uint h = kvh * 3u + g;
            part_m[(ulong)sp * 24u + h] = ma;
            part_l[(ulong)sp * 24u + h] = la;
        }
    }
    """
    return mx.fast.metal_kernel(
        name="ink_k2_lookahead_head_stats_8t",
        input_names=["q", "K2_buf", "K2_sc", "meta"],
        output_names=["part_m", "part_l"],
        header="#define LOG2E 1.4426950408889634f\n" + _LM_KV_HEADER,
        source=src,
    )


@lru_cache(maxsize=1)
def _make_k2_pos_prob_kernel():
    """Fast `8t/tok` Pass 2 over `K2`: tiled `256`-token/TG kernel (`16` tokens in parallel per TG!)."""
    src = """
    const uint blk = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sub = tid >> 3;  // 0..15 (16 tokens in parallel)
    const uint d8 = tid & 7u;   // 0..7  (16 dims/lane)
    const uint kv_len = meta[0];
    const uint kv_cap = meta[1];
    const uint tile_base = blk * 256u;
    if (tile_base >= kv_len) return;
    const uint n_tok = min(256u, kv_len - tile_base);

    threadgroup float tg_best[256];
    for (uint i = tid; i < n_tok; i += 128u) tg_best[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr half LUT2[4] = {-1.5104176h, -0.4527800h, 0.4527800h, 1.5104176h};
    for (uint kvh = 0u; kvh < 8u; kvh++) {
        half q0[16], q1[16], q2[16];
        float hm[3], hil[3];
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {
            const uint h = kvh * 3u + g;
            hm[g] = head_m[h];
            hil[g] = head_inv_l[h];
        }
        #pragma unroll
        for (uint i = 0u; i < 16u; i++) {
            const uint d = d8 * 16u + i;
            q0[i] = half(q_rot[(ulong)(kvh * 3u + 0u) * 128u + d]);
            q1[i] = half(q_rot[(ulong)(kvh * 3u + 1u) * 128u + d]);
            q2[i] = half(q_rot[(ulong)(kvh * 3u + 2u) * 128u + d]);
        }
        const device uint* Kp = (const device uint*)(K2_buf + (ulong)kvh * kv_cap * 32u);
        const device half* Ksp = K2_sc + (ulong)kvh * kv_cap;
        for (uint i = sub; i < n_tok; i += 16u) {
            const uint j = tile_base + i;
            const uint w = Kp[(ulong)j * 8u + d8];
            const half ksc = Ksp[j];
            half h0 = 0.0h, h1 = 0.0h, h2 = 0.0h;
            #pragma unroll
            for (uint k = 0u; k < 16u; k++) {
                const half kv = LUT2[(w >> (k * 2u)) & 3u];
                h0 = fma(q0[k], kv, h0);
                h1 = fma(q1[k], kv, h1);
                h2 = fma(q2[k], kv, h2);
            }
            float sc[3] = {float(h0 * ksc), float(h1 * ksc), float(h2 * ksc)};
            float bp = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {
                sc[g] += simd_shuffle_xor(sc[g], 1u);
                sc[g] += simd_shuffle_xor(sc[g], 2u);
                sc[g] += simd_shuffle_xor(sc[g], 4u);
                if (sc[g] > hm[g] - 18.0f) {
                    bp = max(bp, exp2(sc[g] - hm[g]) * hil[g]);
                }
            }
            if (d8 == 0u && bp > tg_best[i]) tg_best[i] = bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < n_tok; i += 128u) {
        pos_prob[tile_base + i] = tg_best[i];
    }
    """
    return mx.fast.metal_kernel(
        name="ink_k2_lookahead_pos_prob_8t",
        input_names=["q_rot", "K2_buf", "K2_sc", "head_m", "head_inv_l", "meta"],
        output_names=["pos_prob"],
        header=_LM_KV_HEADER,
        source=src,
    )


def k2_lookahead_prob_score_fast(
    q_approx: mx.array,
    k2_u8: mx.array,
    k2_sc: mx.array,
    kv_len: int,
    kv_cap: int,
) -> mx.array:
    """Fast `K2`-only lookahead scoring returning `float32[kv_len]` max-over-heads attention probability."""
    if kv_len <= 0:
        return mx.zeros((0,), dtype=mx.float32)
    n_splits = 4 if kv_len < 2048 else (16 if kv_len < 16384 else (64 if kv_len < 131072 else 128))
    pm, pl = _make_k2_head_stats_kernel()(
        inputs=[q_approx.reshape(-1), k2_u8.reshape(-1), k2_sc.reshape(-1), _u32(kv_len, kv_cap, n_splits)],
        grid=(128, 8 * n_splits, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_splits, 24), (n_splits, 24)],
        output_dtypes=[mx.float32, mx.float32],
    )
    valid = pl > 0.0
    m_all = mx.max(mx.where(valid, pm, -1e30), axis=0)
    l_all = mx.sum(mx.where(valid, pl * mx.exp((pm - m_all[None, :]) * 0.6931471805599453), 0.0), axis=0)
    inv_l = 1.0 / mx.maximum(l_all, 1e-30)
    q_rot = rht128_rows_f32(q_approx.reshape(24, 128)) * (1.4426950408889634 / 11.313708498984761)
    n_blks = (kv_len + 255) // 256
    return _make_k2_pos_prob_kernel()(
        inputs=[q_rot.reshape(-1), k2_u8.reshape(-1), k2_sc.reshape(-1), m_all, inv_l, _u32(kv_len, kv_cap)],
        grid=(128, n_blks, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(kv_len,)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=8)
def _make_gqa_k2v1_lru_tail_kernel(tree_mode: bool = False, long_context: bool = False):
    """Split-K `K2V1` compressed tail scan over `[0, kv_len)` skipping positions resident in LRU (`pos_to_lru[j] >= 0`)."""
    in_names = [
        "q", "K2_buf", "K2_sc", "V1_buf", "V1_sc", "pos_to_lru",
        "rel_st", "rel_proj_t", "meta",
    ] + (["tree_depth", "tree_mask"] if tree_mode else [])
    if tree_mode:
        qpos_decl = "const uint q_pos = meta[3] + tree_depth[t]; const uint kv_base = kv_len - T; const uint my_mask = tree_mask[t];"
        jhi_decl = "const uint j_hi = kv_len;"
        dist_check = """
        uint dist;
        if (j >= kv_base) {
            const uint u = j - kv_base;
            if (((my_mask >> u) & 1u) == 0u) continue;
            dist = tree_depth[t] - tree_depth[u];
        } else {
            dist = q_pos - (kv_start + j);
        }
        """
    else:
        qpos_decl = "const uint q_pos = meta[3] + t;"
        jhi_decl = "const uint j_hi = min(kv_len, (q_pos >= kv_start) ? (q_pos - kv_start + 1u) : 0u);"
        dist_check = "const uint dist = q_pos - (kv_start + j);"

    src = f"""
    const uint kvh_sp_t = threadgroup_position_in_grid.y;
    const uint T = meta[0];
    const uint kv_len = meta[1];
    const uint kv_start = meta[2];
    const uint kv_cap = meta[4];
    const uint n_splits = meta[5];
    const uint kvh_sp = kvh_sp_t / T;
    const uint t = kvh_sp_t - kvh_sp * T;
    const uint kvh = kvh_sp / n_splits;
    const uint sp = kvh_sp - kvh * n_splits;
    const uint tid = thread_position_in_threadgroup.x;
    const uint simd = tid >> 5;
    const uint lane = tid & 31u;
    const uint sub = tid >> 3;  // 0..15 (16 tokens in parallel!)
    const uint d8 = tid & 7u;   // 0..7  (16 dims/lane!)

    {qpos_decl}
    {jhi_decl}
    const uint chunk = (j_hi + n_splits - 1u) / n_splits;
    const uint sbeg = min(j_hi, sp * chunk);
    const uint send = min(j_hi, sbeg + chunk);

    threadgroup half tg_q[3][128];
    if (simd < 3u) {{
        const uint h = kvh * 3u + simd;
        const float4 qr = rht128_vec(*((const device float4*)(q + ((ulong)t * 24u + h) * 128u) + lane) * (LOG2E / 11.313708498984761f), lane);
        *((threadgroup half4*)(tg_q[simd]) + lane) = half4(qr);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half q0[16], q1[16], q2[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; i++) {{
        const uint d = d8 * 16u + i;
        q0[i] = tg_q[0][d]; q1[i] = tg_q[1][d]; q2[i] = tg_q[2][d];
    }}
    float4 rs0[3], rs1[3], rs2[3], rs3[3];
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        const device float4* rsp = (const device float4*)(rel_st + ((ulong)t * 24u + h) * 16u);
        rs0[g] = rsp[0] * LOG2E; rs1[g] = rsp[1] * LOG2E; rs2[g] = rsp[2] * LOG2E; rs3[g] = rsp[3] * LOG2E;
    }}

    const device uint* Kp = (const device uint*)(K2_buf + (ulong)kvh * kv_cap * 32u);
    const device half* Ksp = K2_sc + (ulong)kvh * kv_cap;
    const device ushort* Vp = (const device ushort*)(V1_buf + (ulong)kvh * kv_cap * 16u);
    const device half* Vsp = V1_sc + (ulong)kvh * kv_cap;

    float m_loc[3] = {{-1e30f, -1e30f, -1e30f}};
    float l_loc[3] = {{0.0f, 0.0f, 0.0f}};
    // Long scans can accumulate hundreds of correlated terms per lane.
    typedef {"float" if long_context else "half"} Acc;
    Acc acc[3][16];
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) for (uint i = 0u; i < 16u; i++) acc[g][i] = 0.0h;

    constexpr half LUT2[4] = {{-1.5104176h, -0.4527800h, 0.4527800h, 1.5104176h}};
    for (uint j = sbeg + sub; j < send; j += 16u) {{
        if (pos_to_lru[j] >= 0) continue;
        {dist_check}
        const uint w = Kp[(ulong)j * 8u + d8];
        const half ksc = Ksp[j];
        half h0 = 0.0h, h1 = 0.0h, h2 = 0.0h;
        #pragma unroll
        for (uint k = 0u; k < 16u; k++) {{
            const half kv = LUT2[(w >> (k * 2u)) & 3u];
            h0 = fma(q0[k], kv, h0);
            h1 = fma(q1[k], kv, h1);
            h2 = fma(q2[k], kv, h2);
        }}
        float sc[3] = {{float(h0 * ksc), float(h1 * ksc), float(h2 * ksc)}};
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {{
            sc[g] += simd_shuffle_xor(sc[g], 1u);
            sc[g] += simd_shuffle_xor(sc[g], 2u);
            sc[g] += simd_shuffle_xor(sc[g], 4u);
        }}
        if (dist < 1024u) {{
            const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
            const float4 rp0 = float4(rp[0]), rp1 = float4(rp[1]), rp2 = float4(rp[2]), rp3 = float4(rp[3]);
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                sc[g] += dot(rs0[g], rp0) + dot(rs1[g], rp1) + dot(rs2[g], rp2) + dot(rs3[g], rp3);
            }}
        }}
        bool v_loaded = false;
        uint vbits = 0u;
        Acc vsc = 0.0h;
        #pragma unroll
        for (uint g = 0u; g < 3u; g++) {{
            const float s = sc[g];
            if (s > m_loc[g] - 24.0f) {{
                if (!v_loaded) {{
                    vbits = (uint)Vp[(ulong)j * 8u + d8];
                    vsc = Vsp[j];
                    v_loaded = true;
                }}
                if (s > m_loc[g]) {{
                    const float al = (l_loc[g] > 0.0f) ? exp2(m_loc[g] - s) : 0.0f;
                    const Acc alh = Acc(al);
                    l_loc[g] = l_loc[g] * al + 1.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; i++) acc[g][i] = fma(acc[g][i], alh, ((vbits >> i) & 1u) ? vsc : -vsc);
                    m_loc[g] = s;
                }} else {{
                    const float p = exp2(s - m_loc[g]);
                    const Acc pwh = Acc(p) * vsc;
                    l_loc[g] += p;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; i++) acc[g][i] += ((vbits >> i) & 1u) ? pwh : -pwh;
                }}
            }}
        }}
    }}

    threadgroup float tg_m[16];
    threadgroup float tg_l[16];
    threadgroup Acc tg_a[16][128];
    for (uint g = 0u; g < 3u; g++) {{
        if (d8 == 0u) {{ tg_m[sub] = m_loc[g]; tg_l[sub] = l_loc[g]; }}
        #pragma unroll
        for (uint i = 0u; i < 16u; i++) tg_a[sub][d8 * 16u + i] = acc[g][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) if (tg_l[s] > 0.0f) ma = max(ma, tg_m[s]);
        float la = 0.0f;
        float aval = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) {{
            if (tg_l[s] > 0.0f) {{
                const float sc = exp2(tg_m[s] - ma);
                la += tg_l[s] * sc;
                aval += float(tg_a[s][tid]) * sc;
            }}
        }}
        const uint h = kvh * 3u + g;
        const ulong idx_h = ((ulong)sp * T + t) * 24u + h;
        if (tid == 0u) {{ part_m[idx_h] = ma; part_l[idx_h] = la; }}
        part_o[idx_h * 128u + tid] = aval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_k2v1_lru_tail_8t_tr{int(tree_mode)}_long{int(long_context)}",
        input_names=in_names,
        output_names=["part_m", "part_l", "part_o"],
        header="#define LOG2E 1.4426950408889634f\n" + _LM_KV_HEADER,
        source=src,
    )


@lru_cache(maxsize=8)
def _make_gqa_k2v1_lru_exact_merge_kernel(tree_mode: bool = False):
    """Exact `Q8_0` attention over resident LRU slots merged with K2V1 tail splits (single irht128!) + inline sink."""
    in_names = [
        "q", "lru_kv", "lru_sc", "lru_pos",
        "part_m", "part_l", "part_o",
        "rel_st", "rel_proj_t", "q_in", "sink_w", "meta",
    ] + (["tree_depth", "tree_mask"] if tree_mode else [])
    if tree_mode:
        qpos_decl = "const uint q_pos = meta[3] + tree_depth[t]; const uint kv_base = kv_len - T; const uint my_mask = tree_mask[t];"
        pos_check = """
        if (pos < 0 || (uint)pos >= kv_len) continue;
        const uint j = (uint)pos;
        uint dist;
        if (j >= kv_base) {
            const uint u = j - kv_base;
            if (((my_mask >> u) & 1u) == 0u) continue;
            dist = tree_depth[t] - tree_depth[u];
        } else {
            dist = q_pos - (kv_start + j);
        }
        """
    else:
        qpos_decl = "const uint q_pos = meta[3] + t;"
        pos_check = """
        if (pos < 0 || (uint)pos >= kv_len) continue;
        const uint j = (uint)pos;
        if (kv_start + j > q_pos) continue;
        const uint dist = q_pos - (kv_start + j);
        """

    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint T = meta[0];
    const uint kv_len = meta[1];
    const uint kv_start = meta[2];
    const uint n_lru = meta[4];
    const uint lru_cap = meta[5];
    const uint n_splits = meta[6];
    const uint t = ht / 24u;
    const uint h = ht - t * 24u;
    const uint kvh = h / 3u;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = simd * 32u + lane;

    {qpos_decl}

    const device float2* qin2 = (const device float2*)(q_in + (ulong)t * 2304u);
    const device half2* sw2 = (const device half2*)(sink_w + (ulong)h * 2304u);
    float sk_part = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 9u; i++) {{
        const uint idx = tid + i * 128u;
        sk_part += dot(qin2[idx], float2(sw2[idx]));
    }}
    sk_part = simd_sum(sk_part) * LOG2E;

    // Merge K2V1 tail splits
    float mt_s = -1e30f, lt_s = 0.0f;
    float4 at_s = float4(0.0f);
    for (uint s = simd; s < n_splits; s += 4u) {{
        const ulong idx_h = ((ulong)s * T + t) * 24u + h;
        const float ms = part_m[idx_h];
        const float ls = part_l[idx_h];
        if (ls > 0.0f) {{
            const float4 as = *((const device float4*)(part_o + idx_h * 128u) + lane);
            const float m_new = max(mt_s, ms);
            const float al = (lt_s > 0.0f) ? exp2(mt_s - m_new) : 0.0f;
            const float be = exp2(ms - m_new);
            lt_s = lt_s * al + ls * be;
            at_s = at_s * al + as * be;
            mt_s = m_new;
        }}
    }}

    // Exact Q8_0 scan over resident LRU slots [0, n_lru)
    const float4 qv = *((const device float4*)(q + ((ulong)t * 24u + h) * 128u) + lane) * (LOG2E / 11.313708498984761f);
    const device float4* rsp = (const device float4*)(rel_st + ((ulong)t * 24u + h) * 16u);
    const float4 rs0 = rsp[0] * LOG2E, rs1 = rsp[1] * LOG2E, rs2 = rsp[2] * LOG2E, rs3 = rsp[3] * LOG2E;

    const device int8_t* Kp = lru_kv + (ulong)kvh * lru_cap * 128u;
    const device int8_t* Vp = lru_kv + (ulong)(8u + kvh) * lru_cap * 128u;
    const device half* Ksp = lru_sc + (ulong)kvh * lru_cap * 4u;
    const device half* Vsp = lru_sc + (ulong)(8u + kvh) * lru_cap * 4u;

    float me_s = -1e30f, le_s = 0.0f;
    float4 ae_s = float4(0.0f);
    for (uint s = simd; s < n_lru; s += 4u) {{
        const int pos = lru_pos[s];
        {pos_check}
        const char4 kq = *((const device char4*)(Kp + (ulong)s * 128u) + lane);
        const float4 kf = float4(kq) * float(Ksp[(ulong)s * 4u + (lane >> 3)]);
        float score = simd_sum(dot(qv, kf));
        if (dist < 1024u) {{
            const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
            score += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
        }}
        const char4 vq = *((const device char4*)(Vp + (ulong)s * 128u) + lane);
        const float4 vf = float4(vq) * float(Vsp[(ulong)s * 4u + (lane >> 3)]);
        const float m_new = max(me_s, score);
        const float al = (le_s > 0.0f) ? exp2(me_s - m_new) : 0.0f;
        const float pw = exp2(score - m_new);
        le_s = le_s * al + pw;
        ae_s = ae_s * al + pw * vf;
        me_s = m_new;
    }}

    threadgroup float tg_mt[4], tg_lt[4], tg_me[4], tg_le[4], tg_sk[4];
    threadgroup float4 tg_at[4][32], tg_ae[4][32];
    if (lane == 0u) {{
        tg_mt[simd] = mt_s; tg_lt[simd] = lt_s;
        tg_me[simd] = me_s; tg_le[simd] = le_s;
        tg_sk[simd] = sk_part;
    }}
    tg_at[simd][lane] = at_s;
    tg_ae[simd][lane] = ae_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {{
        float mt_all = -1e30f;
        for (uint s = 0u; s < 4u; s++) if (tg_lt[s] > 0.0f) mt_all = max(mt_all, tg_mt[s]);
        float lt_all = 0.0f;
        float4 at_rot = float4(0.0f);
        for (uint s = 0u; s < 4u; s++) {{
            if (tg_lt[s] > 0.0f) {{
                const float sc = exp2(tg_mt[s] - mt_all);
                lt_all += tg_lt[s] * sc;
                at_rot += tg_at[s][lane] * sc;
            }}
        }}
        const float4 at_unrot = (lt_all > 0.0f) ? irht128_vec(at_rot, lane) : float4(0.0f);

        const float sk = tg_sk[0] + tg_sk[1] + tg_sk[2] + tg_sk[3];
        float m_all = sk;
        if (lt_all > 0.0f) m_all = max(m_all, mt_all);
        for (uint s = 0u; s < 4u; s++) if (tg_le[s] > 0.0f) m_all = max(m_all, tg_me[s]);

        float l_all = exp2(sk - m_all);
        float4 a_all = float4(0.0f);
        if (lt_all > 0.0f) {{
            const float sc = exp2(mt_all - m_all);
            l_all += lt_all * sc;
            a_all += at_unrot * sc;
        }}
        for (uint s = 0u; s < 4u; s++) {{
            if (tg_le[s] > 0.0f) {{
                const float sc = exp2(tg_me[s] - m_all);
                l_all += tg_le[s] * sc;
                a_all += tg_ae[s][lane] * sc;
            }}
        }}
        *((device float4*)(out + ((ulong)t * 24u + h) * 128u) + lane) = a_all * (1.0f / l_all);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_k2v1_lru_exact_merge_tr{int(tree_mode)}",
        input_names=in_names,
        output_names=["out"],
        header="#define LOG2E 1.4426950408889634f\n" + _H128_HEADER,
        source=src,
    )


def gqa_k2v1_lru_sdpa_fast(
    q: mx.array,
    k2_u8: mx.array,
    k2_sc: mx.array,
    v1_u8: mx.array,
    v1_sc: mx.array,
    lru_kv: mx.array,
    lru_sc: mx.array,
    lru_pos: mx.array,
    n_lru: int,
    pos_to_lru: mx.array,
    rel_st: mx.array,
    rel_proj_t_f16: mx.array,
    q_in: mx.array,
    sink_w_f16: mx.array,
    T: int,
    kv_len: int,
    kv_start: int,
    q_pos0: int,
    kv_cap: int,
    lru_cap: int,
    tree_depth: mx.array | None = None,
    tree_mask: mx.array | None = None,
) -> mx.array:
    """Exact-LRU `Q8_0` + `K2V1`-tail attention for `k2v1_disk` (zero double count via `pos_to_lru`)."""
    tree_mode = tree_depth is not None and tree_mask is not None
    need_tail = kv_len > n_lru
    if need_tail:
        n_splits = 4 if kv_len < 4096 else (16 if kv_len < 16384 else (64 if kv_len < 131072 else 128))
        ins_t = [
            q.reshape(-1), k2_u8.reshape(-1), k2_sc.reshape(-1),
            v1_u8.reshape(-1), v1_sc.reshape(-1), pos_to_lru.reshape(-1),
            rel_st.reshape(-1), rel_proj_t_f16.reshape(-1),
            _u32(T, kv_len, kv_start, q_pos0, kv_cap, n_splits),
        ]
        if tree_mode:
            ins_t.extend([tree_depth, tree_mask])
        pm, pl, po = _make_gqa_k2v1_lru_tail_kernel(tree_mode, kv_len >= 65536)(
            inputs=ins_t,
            grid=(128, 8 * n_splits * T, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_splits, T, 24), (n_splits, T, 24), (n_splits, T, 24, 128)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        n_splits = 0
        pm = mx.zeros((1, T, 24), dtype=mx.float32)
        pl = mx.zeros((1, T, 24), dtype=mx.float32)
        po = mx.zeros((1, T, 24, 128), dtype=mx.float32)

    ins_m = [
        q.reshape(-1), lru_kv.reshape(-1), lru_sc.reshape(-1), lru_pos.reshape(-1),
        pm.reshape(-1), pl.reshape(-1), po.reshape(-1),
        rel_st.reshape(-1), rel_proj_t_f16.reshape(-1),
        q_in.reshape(-1), sink_w_f16.reshape(-1),
        _u32(T, kv_len, kv_start, q_pos0, n_lru, lru_cap, n_splits),
    ]
    if tree_mode:
        ins_m.extend([tree_depth, tree_mask])
    return _make_gqa_k2v1_lru_exact_merge_kernel(tree_mode)(
        inputs=ins_m,
        grid=(128, 24 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[mx.float32],
    )[0]
