"""Sub1RowTrellis2D codec and 16-lane Metal matrix-vector product."""

from functools import lru_cache

import mlx.core as mx
import numpy as np


def pack_rtr0p5(states_u16):
    """Encode forward [rows, pairs] states. Only paths starting from zero are valid."""
    states = np.asarray(states_u16)
    assert states.ndim == 2 and states.shape[1] > 0 and states.shape[1] % 32 == 0
    assert states.dtype.kind in "iu" and np.all((states >= 0) & (states < 1024))
    states = states.astype(np.uint16, copy=False)
    assert np.all(states[:, 0] <= 1), "nonzero initial state"
    assert np.array_equal(states[:, 1:] >> 1, states[:, :-1] & 511), "invalid 10-bit path"
    bits = (states[:, ::-1] & 1).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little").view("<u4")


def unpack_rtr0p5(codes_u32, n_cols):
    """Decode independent rows, using zero fill at the high end of each bitstream."""
    codes = np.asarray(codes_u32, dtype="<u4", order="C")
    assert n_cols > 0 and n_cols % 64 == 0
    assert codes.ndim == 2 and codes.shape[1] == n_cols // 64
    bits = np.unpackbits(codes.view(np.uint8), axis=1, bitorder="little")[:, ::-1]
    states = bits.astype(np.uint16)
    for lag in range(1, 10):
        states[:, lag:] |= bits[:, :-lag].astype(np.uint16) << lag
    return states


_SG, _RPS = 8, 4


@lru_cache(maxsize=32)
def make_halfwarp_rtr0p5_kernel(n: int, sg: int = _SG, rps: int = _RPS):
    if n <= 0 or n % 64 or sg <= 0 or rps <= 0:
        raise ValueError("positive n divisible by 64 and positive sg/rps required")
    pairs = n // 2
    chunk = 8 if pairs % 128 == 0 else (4 if pairs % 64 == 0 else 2)
    # The first state spans at most two words. Align the whole chunk once,
    # leaving (chunk - 1) + 10 <= 17 significant bits for all its states.
    source = f"""
    constexpr uint R = {rps}u, C = {chunk}u, W = {pairs // 32}u;
    constexpr uint blocks = {sg * 2}u;
    const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint hl = lane & 15u, tid = simd * 32u + lane;
    threadgroup half2 tg_lut[1024];
    for (uint i = tid; i < 1024u; i += {sg * 32}u)
        tg_lut[i] = half2(lut[2*i], lut[2*i+1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = meta[0], slots = meta[1], x_div = meta[2], ntg = meta[3];
    const uint bps = (m + R - 1u) / R;
    const uint start = threadgroup_position_in_grid.x * blocks + simd * 2u + (lane >> 4);
    for (uint b = start; b < slots * bps; b += ntg * blocks) {{
        const uint slot = b / bps, r0 = (b % bps) * R;
        const uint eid = expert_ids[slot];
        const ulong dst = (ulong)slot * m + r0;
        if (eid == 0xffffffffu) {{
            if (hl == 0u)
                for (uint r = 0; r < R && r0+r < m; ++r) y[dst+r] = 0.0f;
            continue;
        }}
        const device float* xs = x + (ulong)(slot / x_div) * {n}u;
        const ulong row0 = (ulong)eid * m + r0;
        float acc[R] = {{0}};
        for (uint it = 0; it < {pairs // (16 * chunk)}u; ++it) {{
            const uint c = hl + 16u * it;
            float xr[2*C];
            #pragma unroll
            for (uint i = 0; i < 2*C; ++i) xr[i] = xs[c * (2*C) + i];
            const uint B = {pairs}u - C * (c+1), w0 = B >> 5, o = B & 31u;
            #pragma unroll
            for (uint r = 0; r < R; ++r) {{
                const device uint* p = codes + (row0 + min(r, m-r0-1u)) * W + w0;
                const uint hi = w0+1u < W ? p[1] : 0u;
                const uint window = (p[0] >> o) | (o == 0u ? 0u : hi << (32u-o));
                float sum = 0.0f;
                #pragma unroll
                for (uint i = 0; i < C; ++i) {{
                    const uint s = (window >> (C-1u-i)) & 1023u;
                    const half2 v = tg_lut[s];
                    sum += float(v.x)*xr[2*i] + float(v.y)*xr[2*i+1];
                }}
                acc[r] += sum;
            }}
        }}
        #pragma unroll
        for (uint r = 0; r < R; ++r) {{
            float s = acc[r];
            s += simd_shuffle_xor(s, 8u);
            s += simd_shuffle_xor(s, 4u);
            s += simd_shuffle_xor(s, 2u);
            s += simd_shuffle_xor(s, 1u);
            if (hl == 0u && r0+r < m) y[dst+r] = s * float(scales[row0+r]);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"hw_rtr0p5_n{n}_s{sg}_r{rps}",
        input_names=["x", "codes", "scales", "lut", "expert_ids", "meta"],
        output_names=["y"],
        source=source,
    )


def rtr0p5_matvec(x_rot, codes, scales_f16, lut_f16, expert_ids, m, n, shared_x=False, x_div=None):
    """Return [slots, m] FP32. Slot i uses input i // x_div and expert_ids[i]."""
    kernel = make_halfwarp_rtr0p5_kernel(n)
    slots = expert_ids.size
    if not slots:
        return mx.zeros((0, m), mx.float32)
    div = x_div if x_div is not None else (slots if shared_x else 1)
    if div < 1 or (slots - 1) // div >= x_rot.size // n or m < 1:
        raise ValueError("invalid input stride or shape")
    if (
        codes.dtype != mx.uint32
        or scales_f16.dtype != mx.float16
        or lut_f16.dtype != mx.float16
        or lut_f16.size != 2048
        or codes.size != scales_f16.size * (n // 64)
        or scales_f16.size % m
    ):
        raise ValueError("invalid rtr0p5 slab or LUT")
    blocks = slots * ((m + _RPS - 1) // _RPS)
    ntg = min(160, (blocks + 2 * _SG - 1) // (2 * _SG))
    return kernel(
        inputs=[
            x_rot.astype(mx.float32).reshape(-1),
            codes.reshape(-1),
            scales_f16.reshape(-1),
            lut_f16.reshape(-1),
            expert_ids.astype(mx.uint32).reshape(-1),
            mx.array([m, slots, div, ntg], mx.uint32),
        ],
        grid=(ntg * _SG * 32, 1, 1),
        threadgroup=(_SG * 32, 1, 1),
        output_shapes=[(slots, m)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=32)
def _decode_f16_kernel(m, n, code_off, scale_off, residual, scaled):
    # Decode a whole 16-column word at a time. Adjacent threads write
    # adjacent half vectors, with a zero context at each reversed row end.
    read = """
        const device uint *rp = codes + row * width + w;
        const uint lo = rp[0], hi = w + 1 < width ? rp[1] : 0;
        const uint top = (lo >> 16) | (hi << 16);
    """ if residual else """
        const uint bw = w >> 2, shift = (w & 3u) * 8u;
        const device uint *bp = codes + row * (width / 4) + bw;
        const uint hi = bw + 1 < width / 4 ? bp[1] : 0;
        const uint bits = (bp[0] >> shift) | ((hi << (31 - shift)) << 1);
    """
    source = "arena + (ulong)d[3]" if residual else "(d[0] ? arena : pinned) + (ulong)d[1]"
    state = "((p < 4 ? top : lo) >> (12 - 4 * (p & 3))) & 16383" if residual else "(bits >> (7 - p)) & 1023"
    return mx.fast.metal_kernel(
        name=f"stacked_decode_{int(residual)}_{int(scaled)}_{m}_{n}_{code_off}_{scale_off}",
        input_names=["pinned", "arena", "desc", "lut"],
        output_names=["weight", "scales"],
        source=f"""
        constexpr uint width = {n // 16};
        const uint c = thread_position_in_grid.x;
        const uint row = c / width, w = width - 1 - c % width;
        const auto d = desc;
        const device uint *record = {source};
        const device uint *codes = record + {code_off // 4};
        const half scale = ((const device half *)record)[{scale_off // 2} + row];
        if (c % width == 0) scales[row] = scale;
        {read}
        device half2 *dst = (device half2 *)weight + c * 8;
        #pragma unroll
        for (uint p = 0; p < 8; ++p) {{
            const uint idx = {state};
            dst[p] = ((const device half2 *)lut)[idx]{" * scale" if scaled else ""};
        }}
        """,
    )


def decode_expert_f16(pinned, arena, desc, lut, m, n, offsets, residual, *, scaled=True):
    """Return a single FP16 matrix and its row scales, optionally folded into the matrix."""
    code, scale = offsets[2:] if residual else offsets[:2]
    if m <= 0 or n <= 0 or n % 64 or code % 4 or scale % 2 or desc.shape != (1, 4):
        raise ValueError("invalid stacked FP16 projection layout")
    if residual and lut.size == 4096:
        from runtime_mlx.inkling.fast_kernels import build_rtr_multitable

        lut = build_rtr_multitable(lut, 2, 2)
    weight, scales = _decode_f16_kernel(m, n, code, scale, residual, scaled)(
        inputs=[pinned, arena, desc, lut],
        grid=(m * n // 16, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, n), (m,)],
        output_dtypes=[mx.float16, mx.float16],
    )
    return weight, scales


def decode_rtr0p5_f16(buf, word_offset, code_off, scale_off, lut_base, m, n):
    desc = mx.array([[0, word_offset, 0, 0]], mx.uint32)
    return decode_expert_f16(buf, buf, desc, lut_base, m, n, (code_off, scale_off, 0, 0), False)[0]


def decode_rtr2_f16(buf, word_offset, code_off, scale_off, lut_res, m, n):
    desc = mx.array([[0, 0, 1, word_offset]], mx.uint32)
    return decode_expert_f16(buf, buf, desc, lut_res, m, n, (0, 0, code_off, scale_off), True)[0]


@lru_cache(maxsize=64)
def _stacked_kernel(n, m, offsets, x_div, lanes, rows, sg):
    # Each lane consumes 16 columns, i.e. eight one-bit pairs and one whole
    # residual word. The streams run backwards and reset at *each* row.
    bc, bs, rc, rs = offsets
    src = f"""
    constexpr uint N = {n}, M = {m}, L = {lanes}, R = {rows};
    constexpr uint BW = N / 64, RW = N / 16;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid % L, slot = threadgroup_position_in_grid.y;
    const uint row = (thread_position_in_grid.x / L) * R;
    const auto d = desc + slot * 4;
    const bool expand = d[2] != 0;
    const device uint *b = (d[0] ? arena : pinned) + (ulong)d[1];
    const device uint *r = arena + (ulong)d[3];
    threadgroup half2 table[1024];

    for (uint i = tid; i < 1024; i += {sg * 32})
        table[i] = ((const device half2 *)lut_b)[i];

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= M) return;

    float base[R] = {{0}}, res[R] = {{0}};
    for (uint c = lane; c < RW; c += L) {{
        const uint x = (slot / {x_div}u) * N + c * 16;
        const uint w = RW - 1 - c, bw = w >> 2, shift = (w & 3) * 8;
        #pragma unroll
        for (uint j = 0; j < R; ++j) {{
            const uint i = min(row + j, M - 1);
            const device uint *bp = b + {bc // 4} + i * BW + bw;
            const uint high = bw + 1 < BW ? bp[1] : 0;
            const uint bits = (bp[0] >> shift) | ((high << (31 - shift)) << 1);
            float2 a = 0;
            #pragma unroll
            for (uint p = 0; p < 8; ++p) {{
                const half2 v = table[(bits >> (7 - p)) & 1023];
                a += float2(v) * float2(xb[x+2*p], xb[x+2*p+1]);
            }}
            base[j] += a.x + a.y;
            if (expand) {{
                const device uint *rp = r + {rc // 4} + i * RW + w;
                const uint lo = rp[0], hi = w + 1 < RW ? rp[1] : 0;
                const uint top = (lo >> 16) | (hi << 16);
                float2 z = 0;
                #pragma unroll
                for (uint p = 0; p < 8; ++p) {{
                    const uint window = p < 4 ? top : lo;
                    const uint s = window >> (12 - 4 * (p & 3));
                    const half2 v = ((const device half2*)lut_r)[s & 16383];
                    z += float2(v) * float2(xr[x+2*p], xr[x+2*p+1]);
                }}
                res[j] += z.x + z.y;
            }}
        }}
    }}
    #pragma unroll
    for (uint j = 0; j < R; ++j) {{
        float2 v = float2(base[j], res[j]);
        #pragma unroll
        for (uint k = L / 2; k; k >>= 1)
            v += simd_shuffle_xor(v, k);
        if (lane == 0 && row + j < M) {{
            const uint i = row + j;
            float out = v.x * float(((const device half *)b)[{bs // 2} + i]);
            if (expand) out += v.y * float(((const device half *)r)[{rs // 2} + i]);
            y[slot * M + i] = out;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"stacked_moe_{n}_{m}_{x_div}_{lanes}_{rows}_{sg}",
        input_names=["xb", "xr", "pinned", "arena", "desc", "lut_b", "lut_r"],
        output_names=["y"],
        source=src,
    )


def stacked_moe_matvec(x_base, x_res, pinned, arena, desc, lut_base, lut_res, m, offsets, x_div=1):
    """Project one side of the stacked experts. Record offsets are words, field offsets bytes."""
    slots, n = desc.shape[0], x_base.shape[-1]
    if (
        desc.shape != (slots, 4)
        or desc.dtype not in (mx.uint32, mx.uint64)
        or pinned.dtype != mx.uint32
        or arena.dtype != mx.uint32
        or n % 64
        or x_div < 1
        or x_base.size * x_div < slots * n
        or x_base.shape != x_res.shape
        or lut_base.size != 2048
        or lut_res.size not in (4096, 32768)
        or lut_base.dtype != mx.float16
        or lut_res.dtype != mx.float16
        or any(o % a for o, a in zip(offsets, (4, 2, 4, 2), strict=True))
    ):
        raise ValueError("invalid stacked projection layout")
    if lut_res.size == 4096:
        # Standalone callers may pass a scalar trellis. The model supplies
        # the shared pre-expanded table, indexed by a 14-bit window.
        from runtime_mlx.inkling.fast_kernels import build_rtr_multitable

        lut_res = build_rtr_multitable(lut_res, 2, 2)
    lanes, rows, sg = 8, 2, 4
    kernel = _stacked_kernel(n, m, tuple(offsets), x_div, lanes, rows, sg)
    tile = rows * sg * 32 // lanes
    return kernel(
        inputs=[x_base, x_res, pinned, arena, desc, lut_base, lut_res],
        grid=(((m + tile - 1) // tile) * sg * 32, slots, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(slots, m)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=16)
def _mpp_kernel(m, n, offsets, tile, decoded):
    """Decode directly into Metal's matrix tiles. Apply scales to FP32 accumulators."""
    bc, bs, rc, rs = offsets
    return mx.fast.metal_kernel(
        name=f"stacked_mpp_{m}_{n}_{tile}_{int(decoded)}",
        input_names=["xb", "xr", "pinned", "arena", "desc", "lut_b", "lut_r", "units"],
        output_names=["y"],
        header="""#include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;""",
        source=f"""
        constexpr uint M = {m}, N = {n}, T = {tile}, width = N / 16;
        const uint tid = thread_position_in_threadgroup.x;
        const uint first = threadgroup_position_in_grid.x * 64;
        const auto u = units + 4 * threadgroup_position_in_grid.y;
        const auto d = desc + 4 * u[0];
        const uint start = u[1], row = first + tid / 2;
        threadgroup half weights[64 * 32], inputs[T * 32];
        constexpr auto spec = matmul2d_descriptor(64, T, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<spec, execution_simdgroups<4>> op;
        using W = metal::extents<int, 32, 64>;
        using X = metal::extents<int, 32, T>;
        auto w = metal::tensor<threadgroup half, W, metal::tensor_inline>(weights, W());
        auto x = metal::tensor<threadgroup half, X, metal::tensor_inline>(inputs, X());
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {{
            const uint count = u[2+r];
            if (!count) break;
            const device uint *record = r ? arena + (ulong)d[3] : (d[0] ? arena : pinned) + (ulong)d[1];
            const device uint *codes = record + (r ? {rc // 4} : {bc // 4});
            const device half *scale = ((const device half *)record) + (r ? {rs // 2} : {bs // 2});
            const device half *in = r ? xr : xb;
            const device half2 *lut = (const device half2 *)(r ? lut_r : lut_b);
            auto acc = op.get_destination_cooperative_tensor<decltype(w), decltype(x), float>();
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) acc[i] = 0;
            for (uint k = 0; k < N; k += 32) {{
                if ({int(decoded)}) {{
                    const uint col = k + 16 * (tid & 1);
                    const auto data = (const device half *)lut + row * N + col;
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        ((threadgroup half4 *)weights)[tid * 4 + j] = ((const device half4 *)data)[j];
                }} else {{
                    const uint rev = width - 1 - k / 16 - (tid & 1);
                    const uint col = r ? rev : rev / 4;
                    const uint stride = r ? width : width / 4;
                    const device uint *p = codes + row * stride + col;
                    const uint lo = p[0], hi = col + 1 < stride ? p[1] : 0;
                    const uint shift = (rev & 3) * 8;
                    const uint bits = (lo >> shift) | ((hi << (31 - shift)) << 1);
                    const uint top = (lo >> 16) | (hi << 16);
                    #pragma unroll
                    for (uint j = 0; j < 8; ++j) {{
                        const uint state = r ? (((j < 4 ? top : lo) >> (12 - 4 * (j & 3))) & 16383)
                                             : ((bits >> (7 - j)) & 1023);
                        ((threadgroup half2 *)weights)[tid * 8 + j] = lut[state];
                    }}
                }}
                #pragma unroll
                for (uint j = tid; j < T * 8; j += 128) {{
                    const auto v = in + (start + j / 8) * N + k + (j % 8) * 4;
                    ((threadgroup half4 *)inputs)[j] = j / 8 < count ? *(const device half4 *)v : half4(0);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(w, x, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i) {{
                if (!acc.is_valid_element(i)) continue;
                const auto index = acc.get_multidimensional_index(i);
                const uint t = index[0], output = first + index[1];
                if (t < count) {{
                    const uint dst = (start + t) * M + output;
                    y[dst] = (r ? y[dst] : 0.0f) + acc[i] * float(scale[output]);
                }}
            }}
        }}
        """,
    )


def stacked_moe_matmul(xb, xr, pinned, arena, desc, lut_b, lut_r, units, tile, m, offsets, *, decoded=False):
    kernel = _mpp_kernel(m, xb.shape[-1], tuple(offsets), tile, decoded)
    return kernel(
        inputs=[xb.astype(mx.float16), xr.astype(mx.float16), pinned, arena, desc, lut_b, lut_r, units],
        grid=(128 * (m // 64), len(units), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(len(xb), m)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=1)
def _dual_swiglu_kernel():
    # Apply the common nonlinearity once. A float2 carries both independent
    # sign patterns through the same 16 x 72 Hadamard factorization.
    return mx.fast.metal_kernel(
        name="stacked_dual_swiglu_rht",
        input_names=["gu", "base", "res", "B", "caps"],
        output_names=["xb", "xr"],
        source="""
        const uint slot = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint h = tid & 15, c0 = (tid >> 4) * 9;
        const uint row = slot * 2304;
        threadgroup float2 z[1152];
        #pragma unroll
        for (uint j = 0; j < 9; ++j) {
            const uint i = h * 72 + c0 + j;
            const float g = gu[row+i], u = gu[row+1152+i];
            const float act = metal::precise::tanh(g * caps[1]) * caps[0]
                            / (1.0f + metal::precise::exp(-g))
                            * metal::precise::tanh(u * caps[3]) * caps[2];
            float2 v = act * float2(base[i], res[i]);
            #pragma unroll
            for (uint k = 1; k < 16; k <<= 1) {
                const float2 other = simd_shuffle_xor(v, k);
                v = (h & k) ? other - v : other + v;
            }
            z[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 9; ++j) {
            const uint c = c0+j;
            float2 sum = 0;
            #pragma unroll
            for (uint k = 0; k < 72; k++)
                sum += z[h*72+k] * B[c*72+k];
            const uint i = slot*1152 + h*72+c;
            sum *= 0.02946278254943948f;
            xb[i] = sum.x;
            xr[i] = sum.y;
        }
        """,
    )


def dual_swiglu_rht(gu, base_signs, res_signs, caps):
    from runtime_mlx.inkling.kernels import hadamard_factors_mx

    shape = (gu.shape[0], 1152)
    return _dual_swiglu_kernel()(
        inputs=[gu, base_signs, res_signs, hadamard_factors_mx(1152)[2], caps],
        grid=(128, shape[0], 1),
        threadgroup=(128, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[mx.float16, mx.float16],
    )


@lru_cache(maxsize=3)
def _router_kernel(resident, paired):
    # Selection uses the correction bias. Expansion and final weights use
    # *unbiased* scores, sorted a second time with stable tie breaking.
    output = (
        """
            ids[4*i] = 0;
            ids[4*i+1] = winner * uint(params[3]);
            ids[4*i+2] = uint(enabled);
            ids[4*i+3] = (uint(params[5]) + winner) * uint(params[4]);
    """
        if resident
        else "ids[i] = winner;"
    )
    # Two simdgroups can select the current and predicted experts in one
    # dispatch. Each uses its own correction bias and the same gate settings.
    suffix = "_resident" if resident else "_paired" if paired else ""
    return mx.fast.metal_kernel(
        name="stacked_route8" + suffix,
        input_names=["logits", "bias", "params"] + (["predicted", "next_bias"] if paired else []),
        output_names=["ids", "weights", "expand"],
        source="""
        const uint t = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
        float score[4], corrected[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint e = lane + 32*j;
            score[j] = 1.0f / (1.0f + metal::precise::exp(-float(LOGIT)));
            corrected[j] = score[j] + CORRECTION;
        }
        uint winner = 0;
        float s = 0, total = 0;
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            uint j = 0;
            #pragma unroll
            for (uint p = 1; p < 4; ++p)
                if (corrected[p] > corrected[j]) j = p;
            const float best = simd_max(corrected[j]);
            const uint e = simd_min(best == corrected[j] ? lane + 32*j : 128u);
            const float v = simd_broadcast(score[e >> 5], e & 31);
            if (lane == (e & 31)) corrected[e >> 5] = -INFINITY;
            if (lane == k) { winner = e; s = v; }
            total += v;
        }
        const float w = s / (total + 1e-20f) * params[0];
        uint rank = 0;
        float before = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const float other = simd_broadcast(w, j);
            if (other > w || (other == w && j < lane)) {
                ++rank;
                before += other * other;
            }
        }
        const float target = params[2] * simd_sum(w*w);
        if (lane < 8) {
            const uint i = 8*t + rank;
            weights[i] = w;
            const bool enabled = params[1] == 0 ? w > params[2] :
                        params[1] == 1 ? rank == 0 || (rank < 6 && before < target) :
                        rank < params[2];
            expand[i] = enabled;
            WRITE_IDS
        }
        """.replace("WRITE_IDS", output)
        .replace("LOGIT", "(t ? predicted[e] : logits[e])" if paired else "logits[128*t+e]")
        .replace("CORRECTION", "(t ? next_bias[e] : bias[e])" if paired else "bias[e]"),
    )


def route_top8(logits, bias, params, resident=False, *, lookahead=None):
    paired = lookahead is not None
    if paired and (resident or logits.shape != (1, 128)):
        raise ValueError("paired routing requires a single streaming token")
    t = 2 if paired else logits.shape[0]
    return _router_kernel(resident, paired)(
        inputs=[logits, bias, params, *(lookahead or ())],
        grid=(32, t, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(8 * t, 4) if resident else (t, 8), (t, 8), (t, 8)],
        output_dtypes=[mx.uint32, mx.float32, mx.bool_],
    )
