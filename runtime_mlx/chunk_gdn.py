"""Differentiable chunkwise gated delta rule (Yang et al., arXiv:2412.06464, §3)."""

import math

import mlx.core as mx

CHUNK_SIZE = 64


@mx.custom_function
def _mm(a, b):
    # On M5 regular float32 matmul rounds inputs to TF32. The indexed GPU
    # kernel keeps full precision in both directions without changing global
    # MLX settings. Pair corresponding matrices in the leading dimensions.
    batch = a.shape[:-2]
    indices = mx.arange(math.prod(batch), dtype=mx.uint32).reshape(batch)
    return mx.gather_mm(a, b, lhs_indices=indices, rhs_indices=indices)


@_mm.vjp
def _mm_backward(inputs, grad, _):
    # The batches are one-to-one, so no scatter-add is needed.
    a, b = inputs
    return _mm(grad, b.swapaxes(-1, -2)), _mm(a.swapaxes(-1, -2), grad)


@mx.custom_function
def _invert_unit_lower_tri(matrix):
    """Invert batches of power-of-two unit lower triangles on the current device."""
    n = matrix.shape[-1]
    if n < 1 or n & (n - 1) or matrix.shape[-2] != n:
        raise ValueError("Expected square triangles of power-of-two size")

    # The trailing batch dimension indexes consecutive diagonal blocks. At each
    # level merge adjacent inverses using [[A, 0], [-D @ C @ A, D]], where A
    # and D already denote inverses and C is from the original matrix.
    inv = mx.ones((*matrix.shape[:-2], n, 1, 1), dtype=matrix.dtype)
    h = 1
    while h < n:
        m = 2 * h
        blocks = matrix.reshape(*matrix.shape[:-2], n // m, m, n // m, m)
        c = mx.moveaxis(mx.diagonal(blocks, axis1=-4, axis2=-2), -1, -3)[..., h:, :h]
        a, d = inv[..., ::2, :, :], inv[..., 1::2, :, :]
        lower = -c if h == 1 else -_mm(_mm(d, c), a)
        inv = mx.concatenate([mx.concatenate([a, mx.zeros_like(a)], -1), mx.concatenate([lower, d], -1)], -2)
        h = m
    return inv.squeeze(-3)


@_invert_unit_lower_tri.vjp
def _inverse_backward(matrix, grad, inverse):
    # d(M^-1) = -M^-1 dM M^-1. Only the strict lower triangle can vary.
    it = inverse.swapaxes(-1, -2)
    return (-mx.tril(_mm(_mm(it, grad), it), -1),)


def chunk_gated_delta_mlx(
    q, k, v, g, beta, state=None, mask=None, chunk_size=CHUNK_SIZE, allow_neg_eigval=False
):
    """Return outputs and state for scalar gates, with no extra q/k normalization.

    q and k are [batch, time, key heads, key width], v is [batch, time,
    value heads, value width]. The caller folds key_width**-0.5 into q.
    g is the nonpositive *log* decay and beta is sigmoid(b), both [B,T,Hv].
    The state uses mlx-lm's [B,Hv,Dv,Dk] layout. A false mask entry skips
    the state write but still reads out the candidate update, as in gated_delta_ops.
    """
    b, t, hk, dk = q.shape
    hv, dv = v.shape[-2:]
    if chunk_size < 1 or chunk_size & (chunk_size - 1):
        raise ValueError("chunk_size must be a positive power of two")
    if hv % hk or g.shape != (b, t, hv) or beta.shape != g.shape:
        raise ValueError(
            "Expected scalar gates per value head and a whole number of value heads per key head"
        )
    if state is None:
        state = mx.zeros((b, hv, dv, dk), dtype=mx.float32)
    if t == 0:
        return v.astype(q.dtype), state
    if hv != hk:
        q, k = (mx.repeat(x, hv // hk, axis=2) for x in (q, k))

    # Put the chunk index first so splitting/concatenating recurrent steps
    # only needs contiguous views. Zero-padded steps leave the state intact.
    c = chunk_size
    count = (t + c - 1) // c
    pad = count * c - t

    def chunks(x):
        if pad:
            x = mx.pad(x, [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2))
        x = x.reshape(b, count, c, *x.shape[2:])
        return x.transpose(1, 0, 3, 2, *range(4, x.ndim))

    dtype = q.dtype
    q, k, v, g, beta = (chunks(x.astype(mx.float32)) for x in (q, k, v, g, beta))
    beta = beta[..., None] * (2.0 if allow_neg_eigval else 1.0)
    idx = mx.arange(c)
    strict = idx[:, None] > idx[None, :]
    if mask is None:
        prefix = read = mx.cumsum(g, axis=-1)
    else:
        valid = chunks(mask[..., None])
        saved = mx.where(valid, g, 0.0)
        prefix = mx.cumsum(saved, axis=-1)
        read = prefix + mx.where(valid, 0.0, g)
        strict = strict & valid[..., None, :]

    # Exclude future tokens *before* exponentiating. For strong decay the
    # reversed ratios can overflow even when their final coefficient is zero.
    eye = mx.eye(c)
    diff = read[..., :, None] - prefix[..., None, :]
    decay = mx.exp(mx.where(strict, diff, -mx.inf))
    start = mx.exp(read)[..., None]
    end = mx.exp(prefix[..., -1:])
    tail = mx.exp(prefix[..., -1:] - prefix)
    if mask is not None:
        tail = mx.where(valid, tail, 0.0)

    # WY representation. The triangular solve eliminates all within-chunk
    # dependencies between the value residuals before the recurrent scan.
    kt = k.swapaxes(-1, -2)
    inverse = _invert_unit_lower_tri(eye + beta * _mm(k, kt) * decay)
    u = _mm(inverse, v * beta)
    w = _mm(inverse, k * beta * start)
    attn = _mm(q, kt) * (decay + eye)

    s = state.astype(mx.float32).swapaxes(-1, -2)[None]
    out = []
    parts = [mx.split(x, count, axis=0) for x in (u, w, q * start, attn, k * tail[..., None], end)]
    for ui, wi, qi, ai, ki, ei in zip(*parts):
        delta = ui - _mm(wi, s)
        out.append(_mm(qi, s) + _mm(ai, delta))
        s = ei[..., None] * s + _mm(ki.swapaxes(-1, -2), delta)

    y = mx.concatenate(out, axis=3)[0].swapaxes(1, 2)[:, :t]
    return y.astype(dtype), s[0].swapaxes(-1, -2)
