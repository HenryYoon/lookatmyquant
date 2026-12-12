"""Check state, token outputs and all input gradients independently of model weights."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx_lm.models.gated_delta import gated_delta_ops, normalize_qk

from runtime_mlx.chunk_gdn import _invert_unit_lower_tri, chunk_gated_delta_mlx


def _qwen4(q, k, v, g, beta, state=None):
    # The sequential _run_gdn path used when recording speculative history.
    b, t, hv, dv = v.shape
    if state is None:
        state = mx.zeros((b, hv, dv, k.shape[-1]))
    q, k = (mx.repeat(x, hv // x.shape[2], 2) for x in (q, k))
    out = []
    for i in range(t):
        kt = k[:, i]
        state = state * mx.exp(g[:, i, :, None, None])
        pred = (state @ kt[..., None]).squeeze(-1)
        delta = (v[:, i] - pred) * beta[:, i, :, None]
        state = state + delta[..., None] * kt[..., None, :]
        out.append((state @ q[:, i, ..., None]).squeeze(-1))
    return mx.stack(out, axis=1), state


@pytest.mark.parametrize("length", [1, 7, 32, 33, 64, 100, 128])
@pytest.mark.parametrize(
    "batch,repeat,initial,masked,double,chunk",
    [
        (1, 1, False, False, False, 32),
        (2, 2, True, False, False, 64),
        (2, 2, True, True, True, 32),
        (1, 2, False, True, False, 64),
    ],
)
@pytest.mark.parametrize("extreme", [False, True])
def test_chunk_gradients(length, batch, repeat, initial, masked, double, chunk, extreme):
    mx.random.seed(412 + length)
    hk, hv, dk, dv = 2, 2 * repeat, 16, 8
    dims = (batch, length, hv)
    q, k = normalize_qk(
        *(mx.random.normal((batch, length, hk, dk)) for _ in range(2)), inv_scale=dk**-0.5, eps=1e-6
    )
    v = mx.random.normal((*dims, dv))
    g = mx.full(dims, -20.0) if extreme else -mx.abs(mx.random.normal(dims))
    args = [q, k, v, g, mx.sigmoid(mx.random.normal(dims))]
    if initial:
        args.append(mx.random.normal((batch, hv, dv, dk)) * 0.25)
    mask = None
    if masked:
        mask = (mx.random.uniform(shape=dims[:2]) > 0.2) & (mx.arange(length) < length - 1)
    cotangents = (mx.random.normal(v.shape), mx.random.normal((batch, hv, dv, dk)))

    def evaluate(fn):
        def loss(*args):
            y, s = fn(*args)
            return (y * cotangents[0]).sum() + (s * cotangents[1]).sum()

        y, s = fn(*args)
        _, grads = mx.value_and_grad(loss, argnums=list(range(len(args))))(*args)
        values = [y, s, *grads]
        mx.eval(values)
        return [np.asarray(x) for x in values]

    actual = evaluate(
        lambda *a: chunk_gated_delta_mlx(*a, mask=mask, chunk_size=chunk, allow_neg_eigval=double)
    )
    for value in actual:
        assert np.isfinite(value).all()
    reference = evaluate(
        lambda q, k, v, g, beta, *s: gated_delta_ops(
            q, k, v, mx.exp(g), beta * (2 if double else 1), *s, mask=mask
        )
    )
    for x, expected in zip(actual, reference, strict=True):
        np.testing.assert_allclose(x, expected, atol=1e-4, rtol=0)
    if not masked:
        # On M5 the backward of plain matvec uses TF32 outer products.
        # Evaluate only the independent loop oracle in full CPU float32.
        with mx.stream(mx.cpu):
            expected_q4 = evaluate(_qwen4)
        for x, expected in zip(actual, expected_q4, strict=True):
            np.testing.assert_allclose(x, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("size", [1, 2, 4, 8, 16, 32, 64])
def test_batched_triangular_inverse(size):
    mx.random.seed(93)
    x = mx.eye(size) + mx.tril(mx.random.normal((2, 3, size, size)) * 0.1, -1)
    np.testing.assert_allclose(_invert_unit_lower_tri(x), np.linalg.inv(np.asarray(x)), atol=1e-6)


def test_instance_local_training_and_cache(monkeypatch):
    import mlx.nn as nn
    from mlx_lm.models import qwen3_5
    from mlx_lm.models.cache import ArraysCache
    from runtime_mlx import lora

    args = qwen3_5.TextModelArgs(
        hidden_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    model = nn.Module()
    model.layers = [qwen3_5.GatedDeltaNet(args)]
    module = model.layers[0]
    other = qwen3_5.GatedDeltaNet(args)
    other.update(module.parameters())
    x = mx.random.normal((2, 17, 64))
    mask = mx.arange(17)[None, :] < mx.array([14, 17])[:, None]
    calls = []

    def traced(*args, **kwargs):
        calls.append(args[0].shape)
        return chunk_gated_delta_mlx(*args, **kwargs)

    monkeypatch.setattr(lora, "chunk_gated_delta_mlx", traced)
    update = qwen3_5.gated_delta_update
    lora._prepare_layers(model, 0)
    model.train()
    got = module(x, mask)
    np.testing.assert_allclose(got, other(x, mask), atol=1e-4, rtol=0)
    assert calls == [(2, 17, 2, 32)]
    assert qwen3_5.gated_delta_update is update
    assert type(other) is qwen3_5.GatedDeltaNet
    cache = ArraysCache(2)
    mx.eval(module(x, cache=cache))
    assert cache[1].shape == (2, 4, 32, 32)
    model.eval()
    mx.eval(module(x))
    assert len(calls) == 1


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_mixed_precision(dtype):
    mx.random.seed(991)
    q, k = normalize_qk(*(mx.random.normal((2, 33, 2, 32)) for _ in range(2)), inv_scale=32**-0.5, eps=1e-6)
    q, k = q.astype(dtype), k.astype(dtype)
    v = mx.random.normal((2, 33, 4, 8)).astype(dtype)
    g = -mx.abs(mx.random.normal((2, 33, 4)))
    beta = mx.sigmoid(mx.random.normal(g.shape))
    args = [q, k, v, g, beta]
    cot = [mx.full(v.shape, 0.01, dtype=dtype), mx.full((2, 4, 8, 32), 0.01)]
    y, grads = mx.vjp(chunk_gated_delta_mlx, args, cot)
    ref, expected = mx.vjp(lambda q, k, v, g, b: gated_delta_ops(q, k, v, mx.exp(g), b), args, cot)
    for x, target in zip(y + grads, ref + expected, strict=True):
        assert x.dtype == target.dtype
        np.testing.assert_allclose(x.astype(mx.float32), target.astype(mx.float32), atol=1e-3, rtol=0)
