"""Metal integration tests with independently decoded dense weight references."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

from runtime_mlx.inkling.kernels import hadamard_factors_mx, rht_apply_in
from runtime_mlx.inkling.model import Inkling2Config

from .inkling.stacked.rtr0p5_metal import pack_rtr0p5, rtr0p5_matvec, unpack_rtr0p5
from .inkling.stacked.stacked_components import (
    StackedConditionalMoE,
    StackedConditionalStore,
    StackedInt4Embed,
    StackedTwoStageLMHead,
    expand_mask,
)


def _rotation_atol(reduced=5e-3):
    # M5 can round float32 matmul inputs to TF32. Keep the original tolerance
    # on full-precision devices and when running with MLX_ENABLE_TF32=0.
    from .test_inkling_v080_periodic import _uses_reduced_matmul_precision

    return reduced if _uses_reduced_matmul_precision() else 1e-3


def _states(codes, n, bits, mask=4095):
    stream = np.unpackbits(codes.view("u1"), axis=-1, bitorder="little")
    symbols = (stream.reshape(len(codes), n, bits) @ (1 << np.arange(bits)))[:, ::-1]
    states = np.empty_like(symbols, dtype="<u2")
    prev = 0
    for i in range(n):
        prev = states[:, i] = ((prev << bits) | symbols[:, i]) & mask
    return states


def _rotation(signs):
    a, _, b, _, _ = hadamard_factors_mx(len(signs))
    return np.kron(np.asarray(a), np.asarray(b)) * signs / np.sqrt(len(signs))


def _codes(rng, rows, words):
    return rng.integers(0, 1 << 32, (rows, words), dtype="<u4")


def _signs(rng, n):
    return rng.choice([-1, 1], n).astype("i1")


def _scales(rng, m, n):
    return (rng.uniform(0.35, 1.2, m) / np.sqrt(n)).astype("<f2")


def _save(path, tensors):
    mx.save_safetensors(str(path), {k: mx.array(v) for k, v in tensors.items()})


@pytest.fixture
def rng():
    return np.random.default_rng(7018)


def _tables(rng):
    return {
        **{f"rtr{k}": rng.standard_normal(4096).astype("e") for k in range(1, 5)},
        "rtr0p5": rng.standard_normal((1024, 2)).astype("e"),
        **{f"lm{k}": rng.standard_normal(1 << k).astype("f") for k in (6, 8)},
    }


@pytest.fixture
def luts(rng):
    return {k: mx.array(v) for k, v in _tables(rng).items()}


def test_wire(rng):
    codes = _codes(rng, 27, 36)
    states = _states(codes, 1152, 1, 1023)
    np.testing.assert_array_equal(pack_rtr0p5(states), codes)
    np.testing.assert_array_equal(unpack_rtr0p5(codes, 2304), states)
    for i, bad in [(0, 2), (55, int(states[0, 55]) ^ 2), (-1, 1024)]:
        corrupt = states.copy()
        corrupt[0, i] = bad
        with pytest.raises(AssertionError):
            pack_rtr0p5(corrupt)
    with pytest.raises(AssertionError):
        unpack_rtr0p5(codes, 1152)


@pytest.mark.parametrize("n", [64, 128, 256, 1152, 2304])
def test_metal(rng, n):
    assert mx.default_device() == mx.gpu
    m = 67
    codes = _codes(rng, 3 * m, n // 64)
    states = _states(codes, n // 2, 1, 1023)
    scales = rng.uniform(0.25, 1.5, 3 * m).astype("e")
    lut = rng.standard_normal((1024, 2)).astype("e")
    dense = lut[states].astype("d").reshape(3 * m, n) * scales[:, None]
    dense = dense.reshape(3, m, n)
    x = rng.standard_normal((3, n)).astype("f")
    ids = [1, 0xFFFFFFFF, 0, 2, 1, 0, 0xFFFFFFFF]

    def run(ids, **kwargs):
        return np.asarray(
            rtr0p5_matvec(
                mx.array(x),
                mx.array(codes),
                mx.array(scales),
                mx.array(lut),
                mx.array(ids, mx.uint32),
                m,
                n,
                **kwargs,
            )
        )

    ref = np.stack([dense[eid] @ x[i // 3] if eid < 3 else np.zeros(m) for i, eid in enumerate(ids)])
    error = np.abs(run(ids, x_div=3) - ref).max()
    print(f"rtr0p5 n={n} max_abs_err={error:.8g}")
    assert error < 1e-3
    np.testing.assert_allclose(run([0, 2], shared_x=True), dense[[0, 2]] @ x[0], atol=1e-3, rtol=0)
    assert not run([0xFFFFFFFF] * 3).any()


@pytest.mark.parametrize("n", [128, 1152, 2304])
def test_rotated(rng, n):
    m = 7
    x = rng.standard_normal((2, n)).astype("f")
    codes = _codes(rng, m, n // 64)
    scales = _scales(rng, m, n)
    signs = _signs(rng, n)
    lut = rng.standard_normal((1024, 2)).astype("e")
    w = lut[_states(codes, n // 2, 1, 1023)].reshape(m, n).astype("d") * scales[:, None]
    xr = rht_apply_in(mx.array(x), mx.array(signs, mx.float32))
    y = rtr0p5_matvec(xr, mx.array(codes), mx.array(scales), mx.array(lut), mx.zeros(2, mx.uint32), m, n)
    np.testing.assert_allclose(np.asarray(y), x @ (w @ _rotation(signs)).T, atol=_rotation_atol(), rtol=0)


def _write_embed(root, rng, rows, n, group_size=None):
    q = rng.integers(-8, 8, (rows, n), dtype=np.int8)
    b = (q + 8).astype(np.uint8)
    packed = b[:, ::2] | (b[:, 1::2] << 4)
    info = {"file": "embed_int4.bin", "rows": rows, "dim": n, "scales_offset": packed.nbytes}
    if group_size is not None:
        info["group_size"] = group_size
    width = group_size or n
    scale = _scales(rng, (rows, n // width), n)
    (root / "embed_int4.bin").write_bytes(packed.tobytes() + scale.tobytes())
    return info, q.astype("f") * np.repeat(scale, width, axis=1)


@pytest.mark.parametrize("override", [{}, {"group_size": None}])
def test_embed(tmp_path, rng, override):
    info, w = _write_embed(tmp_path, rng, 1024, 2304)
    info.update(override)
    norm = rng.uniform(0.5, 1.5, 2304).astype("f")
    emb = StackedInt4Embed(tmp_path, info, mx.array(norm))
    assert emb.unique_pages == emb.lookups == emb.bytes_requested == 0
    ids = [0, 3, 3, 1023]
    ref = w[ids] / np.sqrt((w[ids] ** 2).mean(axis=1, keepdims=True) + 1e-6) * norm
    np.testing.assert_allclose(np.asarray(emb(ids))[0], ref, atol=1e-6)
    assert emb.pages == {0, 1, 287, 288}
    assert emb.lookups == 4 and emb.bytes_requested == 4 * 1154
    emb([3])
    assert emb.cold_bytes == 4 * 4096
    with pytest.raises(ValueError):
        emb([-1])
    emb.close()
    assert emb.mapping.closed


def test_embed_group64(tmp_path, rng):
    info, w = _write_embed(tmp_path, rng, 1024, 2304, group_size=64)
    norm = rng.uniform(0.5, 1.5, 2304).astype("f")
    emb = StackedInt4Embed(tmp_path, info, mx.array(norm))
    # Row 56 straddles a 4 KiB boundary in both the nibble and scale tables.
    ids = [56, 56, 1023]
    ref = w[ids] / np.sqrt((w[ids] ** 2).mean(axis=1, keepdims=True) + 1e-6) * norm
    error = np.abs(np.asarray(emb(ids))[0] - ref).max()
    print(f"group-64 embedding max_abs_err={error:.8g}")
    assert error < 1e-6
    assert emb.pages == {15, 16, 287, 288, 289, 305}
    assert emb.lookups == 3 and emb.bytes_requested == 3 * (1152 + 72)
    emb([56])
    assert emb.cold_bytes == 6 * 4096
    emb.close()
    with pytest.raises(ValueError, match="group_size"):
        StackedInt4Embed(tmp_path, {**info, "group_size": 65}, mx.array(norm))
    with (tmp_path / info["file"]).open("r+b") as f:
        f.truncate(info["scales_offset"] + 1024 * 72 - 1)
    with pytest.raises(ValueError, match="layout"):
        StackedInt4Embed(tmp_path, info, mx.array(norm))


def _write_head(root, rng, v, n, k):
    base, hot, res = "lm_head_rtr1.safetensors", "lm_head_hot_rtr3.safetensors", "lm_head_rtr3_res.bin"
    b = {"codes": _codes(rng, v, n // 32), "scales": _scales(rng, v, n), "signs_in": _signs(rng, n)}
    r = {"codes": _codes(rng, v, n * 3 // 32), "scales": _scales(rng, v, n), "signs_in": _signs(rng, n)}
    _save(root / base, b)
    ids = rng.permutation(v)[: v // 2].astype("i4")
    _save(
        root / hot,
        {"hot_ids": ids, "codes": r["codes"][ids], "scales": r["scales"][ids], "signs_in": r["signs_in"]},
    )
    records = np.zeros((v, 3 * n // 8 + 4), "u1")
    records[:, :-4] = r["codes"].view("u1")
    records[:, -4:-2] = r["scales"][:, None].view("u1")
    records.tofile(root / res)
    return {
        "base_file": base,
        "hot_file": hot,
        "res_file": res,
        "res_wpr": 3 * n // 32,
        "res_row_bytes": records.shape[1],
        "topk": k,
    }, (b, r, ids)


def _dense(p, bits, lut):
    n = len(p["signs_in"])
    states = _states(p["codes"], n, bits) if bits else _states(p["codes"], n // 2, 1, 1023)
    core = np.asarray(lut)[states].astype("d").reshape(-1, n) * p["scales"][:, None]
    return core @ _rotation(p["signs_in"])


@pytest.mark.parametrize("n,k", [(128, 64), (256, 37), (2304, 32)])
def test_head(tmp_path, rng, luts, n, k):
    info, (b, r, hot) = _write_head(tmp_path, rng, 64, n, k)
    # Keep this streaming test below the full-file preload threshold.
    head = StackedTwoStageLMHead(tmp_path, info, luts, cache_bytes=len(hot) * info["res_row_bytes"])
    x = rng.standard_normal((2, n)).astype("f") * 8
    ref = x @ _dense(b, 1, luts["rtr1"]).T
    res = x @ _dense(r, 3, luts["rtr3"]).T
    sel = np.argsort(-ref, axis=1)[:, :k]
    rows = np.arange(2)[:, None]
    ref[rows, sel] += res[rows, sel]
    ref = 30 * np.tanh(ref / 30)
    for _ in range(2):
        y = np.asarray(head(mx.array(x)))
        np.testing.assert_allclose(y, ref, rtol=0, atol=_rotation_atol(2e-2))
    hits = np.isin(sel, hot)
    assert 0 < head.hot_hits == 2 * hits.sum() < k * 4
    assert head.disk_reads == len(np.unique(sel[~hits]))
    assert head.lru_hits == 4 * k - head.hot_hits - head.disk_reads > 0
    assert head.tokens == 4 and head.bytes_read == info["res_row_bytes"] * head.disk_reads
    if n == 2304:
        assert info["res_row_bytes"] == 868
    head.close()


def _write_experts(root, rng, cfg, steering):
    h, d, e = cfg.hidden_size, cfg.intermediate_size, cfg.n_routed_experts
    prefix = "model.layers.{}.mlp.gate."
    info = {
        "layers": [],
        "base_fmt": "rtr0p5",
        "res_fmt": "rtr2",
        "page": 4096,
        "expert_energy": np.ones((cfg.num_hidden_layers, e)).tolist(),
        "thresholds": {"4": 1.0},
    }
    weights = {}
    for i in range(cfg.num_hidden_layers):
        steering[prefix.format(i) + "weight"] = rng.standard_normal((e, h)).astype("f") / h**0.5
        steering[prefix.format(i) + "e_score_correction_bias"] = rng.uniform(-0.2, 0.2, e).astype("f")
        layer = {"layer_idx": i}
        for part, divisor in (("base", 64), ("res", 16)):
            name = f"experts_{part}_L{i:02}.bin"
            layer[part + "_file"] = name
            layout = {}
            with (root / name).open("wb") as file:
                for j in range(e):
                    for side, m, n in (("gu", 2 * d, h), ("dn", h, d)):
                        key = f"experts_{part}_{side}_signs_in"
                        if key not in steering:
                            steering[key] = _signs(rng, n)
                        codes, scales = _codes(rng, m, n // divisor), _scales(rng, m, n)
                        weights[i, j, part, side] = {
                            "codes": codes,
                            "scales": scales,
                            "signs_in": steering[key],
                        }
                        for field, data in (("codes", codes), ("scales", scales)):
                            if j == 0:
                                layout[side + "_" + field] = {"offset": file.tell(), "nbytes": data.nbytes}
                            file.write(data.tobytes())
                    file.write(bytes(-file.tell() % 4096))
                info[part + "_layout"] = {**layout, "record_bytes": file.tell() // e}
        info["layers"].append(layer)
    return info, weights


def _moe_reference(x, layer, st, dense, cfg, kind, value):
    p = f"model.layers.{layer}.mlp.gate."
    sigmoid = lambda x: 1 / (1 + np.exp(-x))
    scores = sigmoid(x @ st[p + "weight"].T)
    ids = np.argsort(-(scores + st[p + "e_score_correction_bias"]), axis=1)[:, : cfg.num_experts_per_tok]
    w = np.take_along_axis(scores, ids, axis=1)
    w = w / w.sum(1, keepdims=True) * cfg.route_scale
    order = np.argsort(-w, axis=1)
    w, ids = (np.take_along_axis(a, order, axis=1) for a in (w, ids))
    e = w * w
    rank = np.arange(w.shape[1])
    mask = {
        "energy": ((np.cumsum(e, 1) - e) < value * e.sum(1, keepdims=True)) & (rank < 6),
        "base_only": np.zeros_like(w, bool),
        "threshold": w > value,
        "fixed": np.broadcast_to(rank < int(value), w.shape),
    }[kind]
    out = np.zeros_like(x, dtype="d")
    for i in range(len(x)):
        for j, jid in enumerate(ids[i]):

            def matrix(side, jid=jid, enabled=mask[i, j]):
                base = dense[layer, jid, "base", side]
                return base + dense[layer, jid, "res", side] if enabled else base

            g, u = np.split(matrix("gu") @ x[i], 2)
            mid = np.tanh(g / 4) * 4 * sigmoid(g) * np.tanh(u / 25) * 25
            out[i] += w[i, j] * (matrix("dn") @ mid)
    return out, ids, mask


@pytest.fixture(scope="module")
def experts(tmp_path_factory):
    root = tmp_path_factory.mktemp("experts")
    rng = np.random.default_rng(303)
    cfg = Inkling2Config(
        hidden_size=256,
        intermediate_size=128,
        n_routed_experts=10,
        num_experts_per_tok=8,
        num_hidden_layers=2,
    )
    st = {}
    info, weights = _write_experts(root, rng, cfg, st)
    luts = {k: mx.array(v) for k, v in _tables(rng).items()}
    dense = {
        key: _dense(p, 2 if key[2] == "res" else 0, luts["rtr2" if key[2] == "res" else "rtr0p5"])
        for key, p in weights.items()
    }
    return root, cfg, st, info, luts, dense


@pytest.mark.parametrize(
    "kind,value", [("base_only", 0), ("threshold", 1.0), ("energy", 0.9), ("fixed", 4)]
)
@pytest.mark.parametrize("fraction", [0.25, 0.5, 1.0])
def test_moe(experts, rng, kind, value, fraction):
    root, cfg, st, info, luts, dense = experts
    x = rng.standard_normal((3, cfg.hidden_size)).astype("f") * 1.5
    expected, ids, mask = _moe_reference(x, 0, st, dense, cfg, kind, value)
    store = StackedConditionalStore(root, info, cfg, fraction, 2_000_000)
    assert np.array_equal(store.hot.flatten(), np.arange(20) < round(20 * fraction))
    mlp = StackedConditionalMoE(0, cfg, store, {k: mx.array(v) for k, v in st.items()}, luts, kind, value)
    np.testing.assert_allclose(np.asarray(mlp(mx.array(x))), expected, atol=_rotation_atol(5e-2), rtol=0)
    assert store.base_pinned_hits == store.hot[0, ids].sum()
    assert store.res_disk_reads == (0 if store.resident else len(np.unique(ids[mask])))
    assert store.base_disk_reads == len(np.unique(ids[~store.hot[0, ids]]))
    assert store.mean_expanded == mask.sum() / len(x)
    before = store.bytes_read
    np.testing.assert_allclose(np.asarray(mlp(mx.array(x[:1]))), expected[:1], atol=_rotation_atol(5e-2), rtol=0)
    assert store.bytes_read == before
    store.close()


def test_eviction(experts):
    root, cfg, _, info, _, _ = experts
    base, res = (info[k + "_layout"]["record_bytes"] for k in ("base", "res"))
    store = StackedConditionalStore(root, info, cfg, 0, base + res)
    for key in [(0, 0, 1), (1, 0, 1), (0, 0, 1), (0, 1, 1), (1, 0, 1)]:
        store.fetch(*key)
    assert (store.base_lru_hits, store.res_lru_hits, store.res_disk_reads) == (1, 0, 2)
    assert store.bytes_read == 2 * (base + res)
    assert store.pool.evictions == 2
    assert store.cache_cur_bytes == store.cache_peak_bytes == store.cache_limit
    store.close()


def test_gate_boundaries():
    w = mx.ones((1, 8))
    assert not np.asarray(expand_mask(w, "threshold", 1)).any()
    assert np.asarray(expand_mask(w, "energy", 0.9)).sum() == 6
    assert np.asarray(expand_mask(w, "energy", 0.125)).sum() == 1


def _linear(rng, fmt, m, n, luts, rot=False):
    if fmt == "fp16":
        w = (rng.standard_normal((m, n)) * 0.4 / np.sqrt(n)).astype("e")
        return {"weight": w}, w.astype("f")
    p = {"signs_in": _signs(rng, n), "scales": _scales(rng, m, n)}
    k = int(fmt[-1])
    if fmt.startswith("rtr"):
        p["codes"] = _codes(rng, m, n * k // 32)
        w = _dense(p, k, luts[fmt])
    else:
        idx = rng.integers(0, 1 << k, (m, n), dtype="u1")
        if k == 6:
            bits = ((idx[..., None] >> np.arange(6)) & 1).astype("u1")
            p["codes"] = np.packbits(bits.reshape(m, -1), axis=-1, bitorder="little")
        else:
            p["codes"] = idx
        w = (np.asarray(luts[fmt])[idx].astype("d") * p["scales"][:, None]) @ _rotation(p["signs_in"])
    if rot:
        p["signs_out"] = _signs(rng, m)
        w = _rotation(p["signs_out"]).T @ w
    return p, w.astype("f")


@pytest.mark.parametrize("fmt", ["rtr1", "rtr2", "rtr3", "rtr4", "lm6", "lm8", "fp16"])
@pytest.mark.parametrize("n", [64, 256])
def test_spine(rng, luts, fmt, n):
    from .inkling.stacked.model import StackedLinear

    rot = fmt != "fp16"
    params, w = _linear(rng, fmt, 128, n, luts, rot)
    lin = StackedLinear(
        "a",
        {"fmt": fmt, "shape": [128, n], "out_rot": rot},
        {"a." + k: mx.array(v) for k, v in params.items()},
        luts,
    )
    for t in (1, 4):
        x = rng.standard_normal((1, t, n)).astype("f")
        np.testing.assert_allclose(np.asarray(lin(mx.array(x))), x @ w.T, rtol=0, atol=_rotation_atol(1e-2))


def _tiny_bundle(root, rng):
    from dataclasses import asdict

    h, d, e, v = 256, 128, 8, 512
    cfg = Inkling2Config(
        hidden_size=h,
        intermediate_size=d,
        n_routed_experts=e,
        num_experts_per_tok=2,
        route_scale=2.0,
        num_hidden_layers=4,
        loop_start=1,
        loop_end=3,
        loop_passes=2,
        loop_gate_rank=64,
        n_layers_per_attn_res_block=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        d_rel=16,
        rel_extent=16,
        log_scaling_n_floor=4,
        local_layer_ids=(0, 1),
        sliding_window_size=4,
        vocab_size=v,
        unpadded_vocab_size=v,
    )

    def normal(*shape):
        return rng.standard_normal(shape).astype("f") * 0.15

    st = {
        "model.embed_tokens.embed_norm.weight": np.ones(h, "f"),
        "model.norm.weight": np.ones(h, "f"),
        "model.final_input.query": normal(h),
        "model.message_input.query": normal(2, 4, h),
    }
    luts = _tables(rng)
    info, weights = _write_experts(root, rng, cfg, st)
    embed, ew = _write_embed(root, rng, v, h, group_size=64)
    head, (base, res, _) = _write_head(root, rng, v, h, 64)
    linears, arrays, dense = {}, {}, {}

    def linear(key, fmt, m, n=h, rot=False):
        p, w = _linear(rng, fmt, m, n, luts, rot)
        linears[key] = {"fmt": fmt, "shape": [m, n], "out_rot": rot}
        arrays.update({key + "." + k: v for k, v in p.items()})
        dense[key] = w

    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        local = i in cfg.local_layer_ids
        if i:
            st[p + "attention_input.query"] = normal(1 if local else 3, h)
        st[p + "mlp_input.query"] = normal(h)
        for s in [""] if local else ["q_", "k_", "v_"]:
            st[p + s + "input_layernorm.weight"] = np.ones(h, "f")
        st[p + "post_attention_layernorm.weight"] = np.ones(h, "f")
        for side in ("attention", "mlp"):
            st[p + "post_" + side + "_convolution.conv1d.weight"] = normal(h, 1, 4)
        if i in (1, 2):
            for name in ("q", "k", "v", "mlp"):
                g = p + name + "_message_gate."
                linear(g + "down_proj", "rtr3", 64, 2 * h)
                linear(g + "forget_gate_proj", "lm6", h, 64)
                linear(g + "message_gate_proj", "fp16", h, 64)
        p += "self_attn."
        st[p + "q_proj.norm.scale"] = np.ones((4, 64), "f")
        st[p + "relative_position_bias.norm.scale"] = np.ones((4, 16), "f")
        st[p + "relative_position_bias.proj"] = normal(16, 16)
        st[p + "sink_proj.weight"] = normal(4, h)
        for side in "kv":
            key = p + side + "_proj.sconv."
            if local:
                st[key + "conv1d.weight"] = normal(128, 1, 4)
            else:
                st[key + "static_weight"] = normal(4, 128)
                linear(key + "weight_proj", "lm8", 8)
        linear(p + "q_proj.linear", "rtr2", h, rot=True)
        linear(p + "k_proj.linear", "rtr1", 128)
        linear(p + "v_proj.linear", "rtr4", 128)
        linear(p + "relative_position_bias.linear", "lm6", 64)
        linear(p + "o_proj.gate_proj", "lm8", h)
        linear(p + "o_proj.linear", "fp16", h)
    _save(root / "steering.safetensors", dict(st, **{"vision_tower.unused": np.ones(32768, "e")}))
    _save(root / "attn_packed.safetensors", arrays)
    _save(root / "luts.safetensors", luts)
    tc = asdict(cfg)
    tc["loop_config"] = {
        "core_start": tc.pop("loop_start"),
        "core_end": tc.pop("loop_end"),
        "num_passes": tc.pop("loop_passes"),
    }
    manifest = {
        "format": "inkling-stacked-mac-v1",
        "model_config": {"text_config": tc},
        "luts_file": "luts.safetensors",
        "steering_file": "steering.safetensors",
        "attn_file": "attn_packed.safetensors",
        "non_expert": {"linears": linears},
        "experts": info,
        "embed": embed,
        "lm_head": head,
    }
    for key, p in weights.items():
        residual = key[2] == "res"
        dense[key] = _dense(p, 2 if residual else 0, luts["rtr2" if residual else "rtr0p5"]).astype("f")
    dense["head"] = _dense(base, 1, luts["rtr1"]).astype("f")
    dense["res"] = _dense(res, 3, luts["rtr3"]).astype("f")
    dense["embed"] = ew
    return manifest, st, dense, cfg


def _torch_check(prompt, st, dense, cfg, kind):
    """Independent eager PyTorch forward over the whole prompt, no MLX or caches."""
    import torch as th
    from torch.nn.functional import linear

    w = {k: th.from_numpy(a).float() for k, a in {**st, **dense}.items()}
    t = len(prompt)
    pos = th.arange(t)
    distance = pos[:, None] - pos[None, :]

    def rms(x):
        return x * th.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    def clip(x, limit):
        return x * (limit / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)

    def mix(q, blocks, h):
        z = rms(th.stack([*blocks, h], dim=1))
        score = (q.reshape(-1, 256) @ z.transpose(1, 2)) / 16
        return (score.softmax(-1) @ z).unbind(1)

    def conv(x, key):
        ctx = th.nn.functional.pad(x, (0, 0, 3, 0)).unfold(0, 4, 1)
        return (x + (ctx * w[key + ".conv1d.weight"][:, 0]).sum(-1)) / np.sqrt(5)

    def visit(i, h, blocks, msg=None):
        p = f"model.layers.{i}."
        a = p + "self_attn."
        local = i in cfg.local_layer_ids

        def blend(x, name, idx):
            if not msg:
                return x
            key = p + name + "_message_gate."
            z = linear(th.cat([rms(x), rms(msg[idx])], -1), w[key + "down_proj"])
            return (1 - linear(z, w[key + "forget_gate_proj"]).tanh()) * x + linear(
                z, w[key + "message_gate_proj"]
            ).tanh() * msg[idx]

        inputs = mix(w[p + "attention_input.query"], blocks, h) if i else (h,)
        qi, ki, vi = [
            rms(blend(inputs[0 if local else j], s, j))
            * w[p + ("" if local else s + "_") + "input_layernorm.weight"]
            for j, s in enumerate("qkv")
        ]
        factor = 1 if local else 1 + 0.1 * th.log(((pos.float() + 1) / 4).clamp(min=1))[:, None, None]
        q = linear(qi, w[a + "q_proj.linear"]).view(t, 4, 64) * w[a + "q_proj.norm.scale"]
        q = clip(q, cfg.qk_l2_clip_threshold) * factor
        rel = linear(qi, w[a + "relative_position_bias.linear"]).view(t, 4, 16)
        rel = clip(rel * w[a + "relative_position_bias.norm.scale"], 8) * factor
        bias = (rel @ w[a + "relative_position_bias.proj"]).transpose(0, 1)
        bias = bias[:, pos[:, None], distance.clamp(0, 15)] * (distance < 16)
        kv = []
        for s, x in (("k", ki), ("v", vi)):
            key = a + s + "_proj."
            z = linear(x, w[key + "linear"])
            if local:
                z = conv(z, key + "sconv")
            else:
                taps = w[key + "sconv.static_weight"].T.view(2, 64, 4)
                taps = taps + linear(x, w[key + "sconv.weight_proj"]).view(t, 2, 1, 4)
                ctx = th.nn.functional.pad(z, (0, 0, 3, 0)).unfold(0, 4, 1).flip(-1)
                z = (z + (ctx * taps.reshape(t, 128, 4)).sum(-1)) / 3
            kv.append(z.view(t, 2, 64))
        k, v = [
            x.half().float().repeat_interleave(2, 1).transpose(0, 1)
            for x in (clip(kv[0], cfg.qk_l2_clip_threshold), rms(kv[1]))
        ]
        scores = q.transpose(0, 1) @ k.transpose(1, 2) / 8 + bias
        scores.masked_fill_((distance < 0) | ((distance >= 4) & local), -th.inf)
        sink = linear(qi, w[a + "sink_proj.weight"]).T[:, :, None]
        prob = th.cat([scores, sink], -1).softmax(-1)[..., :-1]
        attn = (prob @ v).transpose(0, 1).reshape(t, 256)
        o = linear(attn * linear(qi, w[a + "o_proj.gate_proj"]).sigmoid(), w[a + "o_proj.linear"])
        residual = conv(o, p + "post_attention_convolution")
        blocks = [*blocks, h]
        x = mix(w[p + "mlp_input.query"], blocks, residual)[0]
        x = rms(blend(x, "mlp", 3)) * w[p + "post_attention_layernorm.weight"]
        s = linear(x, w[p + "mlp.gate.weight"]).sigmoid()
        ids = (s + w[p + "mlp.gate.e_score_correction_bias"]).topk(2).indices
        vals, order = s.gather(1, ids).sort(1, descending=True)
        ids = ids.gather(1, order)
        vals = vals / vals.sum(1, keepdim=True) * 2
        energy = vals.square()
        mask = {
            "base_only": th.zeros_like(ids, dtype=th.bool),
            "threshold_m4": vals > 1,
            "cover_90": energy.cumsum(1) - energy < 0.9 * energy.sum(1, keepdim=True),
        }[kind]
        out = th.zeros_like(x)
        for token in range(t):
            for rank in range(2):
                eid = int(ids[token, rank])

                def mat(side, eid=eid, enabled=mask[token, rank]):
                    z = w[i, eid, "base", side]
                    return z + w[i, eid, "res", side] if enabled else z

                g, u = (mat("gu") @ x[token]).chunk(2)
                mid = 4 * (g / 4).tanh() * g.sigmoid() * 25 * (u / 25).tanh()
                out[token] += vals[token, rank] * (mat("dn") @ mid)
        return residual + conv(out, p + "post_mlp_convolution"), blocks

    h = rms(w["embed"][prompt]) * w["model.embed_tokens.embed_norm.weight"]
    start, blocks = visit(0, h, [])
    h, b = visit(1, start, blocks)
    prev, b = visit(2, h, b)
    messages = [mix(q, b[2:], prev) for q in w["model.message_input.query"]]
    h, b = visit(1, start, blocks, messages[0])
    h, b = visit(2, h, b, messages[1])
    h, b = visit(3, h, b)
    h = (rms(mix(w["model.final_input.query"], b, h)[0]) * w["model.norm.weight"])[-1]
    scores = w["head"] @ h
    idx = scores.topk(64).indices
    scores[idx] += w["res"][idx] @ h
    logits = 30 * (scores / 30).tanh()
    vals, ids = logits.topk(10)
    return {
        "pytorch_top10_ids": ids.tolist(),
        "pytorch_top10_logits": vals.tolist(),
        "pytorch_last_hidden_norm": h.norm().item(),
    }


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from runtime_cuda.tests.stacked_fixture import write_tokenizer

    root = tmp_path_factory.mktemp("bundle")
    manifest, st, dense, cfg = _tiny_bundle(root, np.random.default_rng(701))
    prompt = [0, 1, 2, 3, 4, 5, 6]
    cases = {k: _torch_check(prompt, st, dense, cfg, k) for k in ("base_only", "cover_90", "threshold_m4")}
    manifest["parity_check"] = dict(prompt_ids=prompt, **cases, **cases["threshold_m4"])
    (root / "manifest.json").write_text(json.dumps(manifest))
    write_tokenizer(root, manifest, template="{{ messages[-1]['content'] }}")
    return root


@pytest.mark.parametrize("kv_mode", ["fp16", "k2v1", "k2v1_disk"])
def test_end_to_end(tiny, kv_mode):
    from .inkling.stacked.model import Inkling2StackedMLX

    with Inkling2StackedMLX(tiny, kv_mode=kv_mode, cache_bytes=150_000) as model:
        prompt = model.manifest["parity_check"]["prompt_ids"]
        cache = model.make_cache()
        y = np.asarray(model.prefill(prompt, cache))
        assert y.shape == (512,) and np.isfinite(y).all()
        token = int(y.argmax())
        after = np.asarray(model.decode_step(token, cache))
        assert cache.seq_len == 8 and cache.kv_len == [8] * 6
        assert cache.kv_f16[0].dtype == mx.float16
        report = model.memory_report(cache)
        assert report["kv_ram_mb"] > 0 and report["vision_mb"] == 0
        assert report["rss_mb"] > 0 and report["mlx_active_mb"] > 0
        assert 0 < report["lru_cache_peak_mb"] <= 0.15
        assert report["kv_disk_mb"] == (0 if kv_mode != "k2v1_disk" else 8 * 3 * 2176 / 1e6)
        assert sum(d is not None for d in cache.kv_disk_lru) == (0 if kv_mode != "k2v1_disk" else 3)
        cache.close()
        assert all(s is None or s._file is None for s in cache.kv_disk_lru)
        fresh = model.make_cache()
        together = np.asarray(model.prefill(prompt + [token], fresh))
        np.testing.assert_allclose(after, together, atol=_rotation_atol(1e-2), rtol=0)
        fresh.close()
        assert list(model.generate(prompt, 2)) == [token, int(after.argmax())]
        if kv_mode == "fp16":
            result = model.verify_parity()
            print("PyTorch vs Metal", result["max_logit_diff"], result["top5_overlap"])
            assert result["available"] and result["top1_match"] and result["top5_overlap"] == 5
            assert result["max_logit_diff"] < _rotation_atol(1e-2)
            assert set(result["by_mode"]) == {"base_only", "cover_90", "threshold_m4"}
            assert all(item["last_hidden_norm_diff"] < _rotation_atol(1e-2) for item in result["by_mode"].values())
            assert (model.gate_kind, model.gate_value) == ("energy", 0.9)
    assert model.embed.mapping.closed


@pytest.mark.parametrize("mode", ["fp16", "k2v1_disk"])
def test_full_size_attention(mode, tmp_path, monkeypatch, rng):
    """Exercise actual 24-query-head kernels, disk prefill and decode past eviction."""
    from .inkling.stacked.model import StackedCache

    monkeypatch.setenv("LAMQ_KV_DISK_DIR", str(tmp_path))
    monkeypatch.setenv("LAMQ_KV_LRU_SLOTS", "128")
    monkeypatch.setenv("LAMQ_KV_PREFETCH_TOPK", "64")
    monkeypatch.setenv("LAMQ_KV_PREFILL_SLAB", "1024")
    cfg = Inkling2Config(global_kv_mode=mode)
    cache = StackedCache(cfg)
    assert len(cache.kv_len) == 48

    def data(*shape):
        return mx.array(rng.standard_normal(shape).astype("f") * 0.2)

    proj, sink = data(16, 1024), data(24, 2304)

    def attend(slot, sliding, t):
        q, k, v = data(t, 24, 128), data(t, 8, 128), data(t, 8, 128)
        y = cache.attend(slot, sliding, q, k, v, data(t, 24, 16), proj, data(1, t, 2304), sink)
        assert y.shape == (1, t, 3072)
        assert np.isfinite(np.asarray(y)).all()
        return y

    try:
        # Fill a global slot past both the RAM LRU and a prefill slab.
        out = attend(5, False, 1033)
        assert np.max(np.abs(np.asarray(out))) > 0
        cache.seq_len = 1033
        attend(5, False, 1)
        if mode == "k2v1_disk":
            assert cache.kv_disk_bytes() == 1034 * 2176
            assert cache.slab_bytes_read == 1033 * 2176
            assert cache.kv_k_bits[5] == 2 and cache.kv_v_bits[5] == 1
            assert cache.kv_disk_lru[5].prefetch_misses > 0
            assert cache.kv_bytes() < 1034 * 4096
        else:
            assert cache.kv_disk_bytes() == 0 and cache.kv_bytes() >= 1034 * 4096
        # A sliding slot compacts at the first allocation boundary after W.
        cache.seq_len = 0
        attend(0, True, 1280)
        cache.seq_len = 1280
        attend(0, True, 1)
        assert cache.kv_start[0] == 256 and cache.kv_len[0] == 1025
        assert cache.kv_cap[0] == 1280 and cache.kv_disk_lru[0] is None
    finally:
        cache.close()


@pytest.mark.parametrize("layout", ["exporter", "flat", "nested"])
def test_parity_layout(tiny, tmp_path, layout):
    import shutil

    from .inkling.stacked import Inkling2StackedMLX

    bundle = shutil.copytree(tiny, tmp_path / "bundle")
    manifest = json.loads((bundle / "manifest.json").read_text())
    check = manifest["parity_check"]
    modes = {"base_only", "threshold_m4", "cover_90"}
    if layout == "flat":
        manifest["parity_check"] = {k: v for k, v in check.items() if k not in modes}
    elif layout == "nested":
        manifest["parity_check"] = {k: check[k] for k in modes | {"prompt_ids"}}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with Inkling2StackedMLX(bundle, cache_bytes=100_000) as model:
        parity = model.verify_parity()
    assert set(parity["by_mode"]) == ({"default"} if layout == "flat" else modes)
    threshold = parity["by_mode"]["default" if layout == "flat" else "threshold_m4"]
    assert (threshold["gate"], threshold["gate_value"]) == ("threshold", 1.0)
    assert parity["max_logit_diff"] < _rotation_atol(1e-2) and parity["top1_match"]


def test_parallel_head_lru(tmp_path, rng, luts, monkeypatch):
    """Race-independent admissions and exact row ordering under a tiny cap."""
    info, (_, res, hot) = _write_head(tmp_path, rng, 512, 256, 256)
    ids = np.setdiff1d(np.arange(512), hot)
    monkeypatch.setenv("LAMQ_STACKED_NOCACHE", "0")
    head = StackedTwoStageLMHead(tmp_path, info, luts, cache_bytes=2 * info["res_row_bytes"])
    assert not head.nocache
    for rows in (ids, ids[::-1]):
        codes, scales = head._gather(rows)
        np.testing.assert_array_equal(np.asarray(codes), res["codes"][rows])
        np.testing.assert_array_equal(np.asarray(scales), res["scales"][rows])
    assert head.lru_hits == 2 and head.disk_reads == 510
    assert head.cache_cur_bytes == 2 * info["res_row_bytes"]
    head.close()


def test_head_coalescing_preserves_demand_order(tmp_path, rng, luts, monkeypatch):
    from contextlib import closing

    from .inkling.stacked import stacked_components as components

    info, (_, res, _) = _write_head(tmp_path, rng, 64, 2304, 6)
    hot = np.arange(32, 64, dtype="i4")
    _save(
        tmp_path / info["hot_file"],
        {
            "hot_ids": hot,
            "codes": res["codes"][hot],
            "scales": res["scales"][hot],
            "signs_in": res["signs_in"],
        },
    )
    size = info["res_row_bytes"]
    calls = []
    read_into = components._read_into

    def observe(fd, address, length, offset):
        if fd == head.fd:
            calls.append((offset, length))
        return read_into(fd, address, length, offset)

    with closing(StackedTwoStageLMHead(tmp_path, info, luts, cache_bytes=3 * size)) as head:
        monkeypatch.setattr(components, "_read_into", observe)
        for ids, survivors in (
            ([13, 1, 63, 9, 2, 10], [9, 2, 10]),
            # Hit 2 first. Inserting 4 must then evict 9 before it is requested.
            ([2, 63, 4, 9, 10], [4, 9, 10]),
        ):
            codes, scales = head._gather(np.array(ids))
            np.testing.assert_array_equal(np.asarray(codes), res["codes"][ids])
            np.testing.assert_array_equal(np.asarray(scales), res["scales"][ids])
            assert list(head._lru) == survivors
            assert head.cache_cur_bytes == 3 * size
        assert sorted(calls) == [(size, 9 * size), (4 * size, 7 * size), (10 * size, 4 * size)]
        assert all(n <= 8192 for _, n in calls)
        assert (head.hot_hits, head.lru_hits, head.disk_reads) == (2, 1, 8)
        assert head.bytes_read == 8 * size
        assert (head.pread_calls, head.pread_bytes) == (3, 20 * size)


@pytest.mark.parametrize("resident", [False, True])
def test_resident_head(tmp_path, rng, luts, resident):
    from contextlib import closing

    info, (_, res, hot) = _write_head(tmp_path, rng, 64, 256, 64)
    file = tmp_path / info["res_file"]
    size = file.stat().st_size
    budget = 0 if resident else size
    with closing(StackedTwoStageLMHead(tmp_path, info, luts, cache_bytes=budget, resident=resident)) as head:
        assert head.resident and head.cache_cur_bytes == size
        # Prove both automatic and forced preloading survive loss of the backing data.
        file.write_bytes(b"")
        for _ in range(2):
            ids = rng.permutation(64)
            codes, scales = head._gather(ids)
            np.testing.assert_array_equal(np.asarray(codes), res["codes"][ids])
            np.testing.assert_array_equal(np.asarray(scales), res["scales"][ids])
        assert head.hot_hits == 2 * len(hot)
        assert head.lru_hits == 2 * (64 - len(hot))
        assert head.disk_reads == head.bytes_read == head.read_seconds == 0
        assert head.pread_calls == head.pread_bytes == 0 and not head._lru


def test_resident_expert_preload(experts):
    from contextlib import closing
    from types import SimpleNamespace

    root, cfg, _, info, _, _ = experts
    # Exercise the fully resident layout with small records, without running attention.
    layout = SimpleNamespace(**vars(cfg), use_fast_metal=True)
    expected = b"".join((root / layer["res_file"]).read_bytes() for layer in info["layers"])
    with closing(StackedConditionalStore(root, info, layout, 1.0, len(expected))) as store:
        assert store.resident
        assert memoryview(store.arena_u32).cast("B") == expected
        assert store.cache_cur_bytes == store.cache_peak_bytes == len(expected)
        assert store.bytes_read == store.res_disk_reads == 0


def test_long_prefill_and_empty_cache(tiny):
    from .inkling.stacked.model import Inkling2StackedMLX

    with Inkling2StackedMLX(
        tiny, hot_fraction=0, cache_bytes=0, head_cache_bytes=0, gate_kind="base_only"
    ) as model:
        cache = model.make_cache()
        ids = list(range(33))
        y = model.prefill(ids, cache)
        assert cache.seq_len == len(ids) and all(n == len(ids) for n in cache.kv_len)
        assert np.isfinite(np.asarray(y)).all()
        assert model.lm_head.tokens == 1 and model.embed.lookups == 33
        assert model.store.pinned_bytes == 0 and model.store.cache_peak_bytes == 0
        assert 0 < model.store.base_disk_reads <= model.cfg.n_routed_experts * model.cfg.total_visits
        assert model.store.res_disk_reads == 0 and model.lm_head.cache_cur_bytes == 0
        cache.close()


@pytest.mark.parametrize("n,shared", [(2304, True), (1152, False)])
def test_eight_expert_latency(n, shared):
    """Print reproducible warm GPU timing with pytest -s. No wall-clock assertions."""
    import time

    rng = np.random.default_rng(65)
    rows, experts = 2304, 8
    x = rng.standard_normal((1 if shared else experts, n), dtype="f")
    codes = _codes(rng, experts * rows, n // 64)
    scales = rng.uniform(0.01, 0.1, (experts, rows)).astype("e")
    lut = rng.standard_normal((1024, 2)).astype("e")
    args = tuple(mx.array(a) for a in (x, codes, scales, lut))
    ids = mx.arange(experts, dtype=mx.uint32)
    times = []
    for i in range(111):
        start = time.perf_counter_ns()
        y = rtr0p5_matvec(*args, ids, rows, n, shared_x=shared)
        mx.eval(y)
        if i >= 10:
            times.append((time.perf_counter_ns() - start) / 1e6)
    subset = [0, 128, 2047, 2303]
    sample = codes.reshape(experts, rows, -1)[:, subset].reshape(-1, n // 64)
    states = _states(sample, n // 2, 1, 1023)
    dense = lut[states].astype("d").reshape(experts, len(subset), n)
    ref = (dense * x[:, None, :]).sum(-1) * scales[:, subset]
    error = np.max(np.abs(np.asarray(y)[:, subset] - ref))
    assert error < 1e-3
    print(
        f"8 experts, {rows} x {n}, synchronized median {np.median(times):.4f} ms, sampled max_abs_err {error:.8g}"
    )


@pytest.mark.parametrize("n,shared", [(2304, True), (1152, False)])
def test_stacked_moe_matvec(n, shared, rng, luts):
    """Compare a mixed pinned/streamed visit against the two independent decoders."""
    from runtime_mlx.inkling.kernels import trellis_matvec

    from .inkling.stacked.rtr0p5_metal import stacked_moe_matvec

    m, k = 72, 8
    x, xr = (mx.array(rng.standard_normal((1 if shared else k, n)).astype("e")) for _ in range(2))
    buf = [bytearray(), bytearray()]
    desc = np.zeros((k, 4), "<u4")
    refs, offsets = [], []
    enabled = np.array([False, True, True, False, True, False, False, True])
    for kind, fmt, div in [(0, "rtr0p5", 64), (1, "rtr2", 16)]:
        codes = _codes(rng, k * m, n // div).reshape(k, m, -1)
        scales = _scales(rng, k * m, n).reshape(k, m)
        ids = mx.arange(k, dtype=mx.uint32)
        args = (mx.array(codes), mx.array(scales), luts[fmt], ids, m, n)
        if kind:
            y = trellis_matvec(xr.astype(mx.float32), *args, 2, 1, 4096, 0, shared_x=shared)
            refs.append(np.asarray(y) * enabled[:, None])
        else:
            refs.append(np.asarray(rtr0p5_matvec(x, *args, shared_x=shared)))
        offsets.extend([16, 16 + codes[0].nbytes])
        for i in range(k):
            if kind and not enabled[i]:
                continue
            target = int(kind or i % 2)
            dst = buf[target]
            desc[i, 2 * kind : 2 * kind + 2] = (target, len(dst) // 4)
            dst.extend(bytes(16) + codes[i].tobytes() + scales[i].tobytes())
    packed = [mx.array(np.frombuffer(b, "<u4")) for b in buf]
    out = stacked_moe_matvec(
        x, xr, *packed, mx.array(desc), luts["rtr0p5"], luts["rtr2"], m, offsets, k if shared else 1
    )
    assert np.max(np.abs(np.asarray(out) - sum(refs))) < 1e-3


def test_arena_compacts_live_base_slots():
    from .inkling.stacked.stacked_components import _ArenaPool

    # Three full blocks with one or two holes apiece after eviction.
    pool = _ArenaPool((64, 240), 12 * 64, 1, 12)
    keys = [(0, 0, i) for i in range(12)]
    assert pool.reserve(keys) == keys
    for key, pos in pool.slots.items():
        pool.data[pos * 64 : (pos + 1) * 64] = bytes([key[2] + 1]) * 64
    pool.discard([keys[i] for i in (0, 1, 4, 8)])
    assert pool.free_units == 4 and not pool.free_blocks
    live = dict(pool.slots)
    residual = (1, 0, 9)
    assert pool.reserve([residual]) == [residual]
    assert sum(pos != pool.slots[k] for k, pos in live.items()) == 2
    assert pool.free_units == 0 and pool.cur_bytes == 8 * 64 + 240
    for key in live:
        pos = pool.slots[key]
        assert pool.data[pos * 64 : (pos + 1) * 64].tobytes() == bytes([key[2] + 1]) * 64
    pool.discard(list(pool.slots))
    assert pool.free_units == 12 and len(pool.free_blocks) == 3
    assert not pool.lru and not pool.partial and pool.cur_bytes == 0


def test_rapid_slot_reuse(experts, rng):
    """The next GPU routing result fences the previous reader of the arena."""
    from contextlib import closing

    root, cfg, _, info, _, _ = experts
    budget = 2 * info["res_layout"]["record_bytes"]
    with closing(StackedConditionalStore(root, info, cfg, 0, budget)) as store:
        raw = {
            (kind, l): np.fromfile(root / layer[part + "_file"], "<u4").reshape(cfg.n_routed_experts, -1)
            for l, layer in enumerate(info["layers"])
            for kind, part in enumerate(("base", "res"))
        }
        prior = expected = None
        for step in range(80):
            layer = step % cfg.num_hidden_layers
            ids = mx.array(rng.permutation(cfg.n_routed_experts)[:8][None], mx.uint32)
            mask = rng.random((1, 8)) > 0.5
            if prior is not None:
                # Force a data dependency, like attention feeding the next router.
                ids = (ids + mx.sum(prior)) % cfg.n_routed_experts
                mx.eval(ids)
            _, arena, desc = store.descriptors(layer, np.asarray(ids), mask)
            if prior is not None:
                np.testing.assert_array_equal(np.asarray(prior), expected)
            pieces, cpu = [], []
            for kind in (0, 1):
                selected = np.flatnonzero(mask) if kind else np.arange(8)
                if len(selected):
                    matrix = raw[kind, layer]
                    offsets = desc[mx.array(selected, mx.uint32), 2 * kind + 1]
                    words = offsets[:, None] + mx.arange(matrix.shape[1], dtype=mx.uint32)
                    pieces.append(arena[words].reshape(-1))
                    cpu.append(matrix[np.asarray(ids).ravel()[selected]].ravel())
            prior, expected = mx.concatenate(pieces), np.concatenate(cpu)
            assert store.cache_cur_bytes <= budget
            assert store.pool.free_units + sum(4 if key[0] else 1 for key in store.pool.slots) == len(
                store.pool.owner
            )
        np.testing.assert_array_equal(np.asarray(prior), expected)
        assert store.pool.evictions > 64
        assert (
            store.bytes_read == store.base_disk_reads * store.sizes[0] + store.res_disk_reads * store.sizes[1]
        )


@pytest.mark.parametrize("mode", ["fp16", "k2v1_disk"])
def test_evolved_bundle(mode):
    from contextlib import closing

    from .inkling.stacked.model import Inkling2StackedMLX

    if not os.getenv("LAMQ_STACKED_BUNDLE"):
        pytest.skip("set LAMQ_STACKED_BUNDLE to test real weights")
    root = Path(os.environ["LAMQ_STACKED_BUNDLE"])
    with Inkling2StackedMLX(root, kv_mode=mode) as model:
        assert model._fast
        parity = model.verify_parity()
        assert set(parity["by_mode"]) == {"base_only", "threshold_m4", "cover_90"}
        # Routing can change near the gate threshold. Check rankings as well as
        # the maximum drift across the ten reference scores per gate.
        assert parity["top1_match"]
        if parity["max_logit_diff"] > 0.30:
            assert parity["top5_overlap"] == 5
            assert parity["max_logit_diff"] <= 0.02 * model.cfg.final_logit_softcapping
        prompt = model.manifest["parity_check"]["prompt_ids"]
        with closing(model.make_cache()) as cache:
            # The first chunk has no older history. The second must actually
            # stream slabs, then the one-token step reads the disk cache's LRU.
            logits = model.prefill(prompt * 2, cache, prefill_chunk=16)
            y = model.decode_step(mx.argmax(logits).item(), cache)
            assert np.isfinite(np.asarray(y)).all()
            assert cache.seq_len == 2 * len(prompt) + 1
            if mode == "k2v1_disk":
                assert cache.slab_bytes_read == 32 * 8 * 2176
                assert cache.kv_disk_bytes() == 33 * 8 * 2176
            else:
                assert cache.slab_bytes_read == cache.kv_disk_bytes() == 0


def test_router_expands_by_unbiased_weight(rng):
    from .inkling.stacked.rtr0p5_metal import route_top8

    logits = mx.array(rng.standard_normal((13, 128)), mx.float32)
    bias = mx.array(rng.uniform(-0.4, 0.4, 128), mx.float32)
    scores = mx.sigmoid(logits)
    ids = mx.argsort(-(scores + bias), axis=-1)[:, :8]
    raw = mx.take_along_axis(scores, ids, axis=-1)
    order = mx.argsort(-raw, axis=-1)
    expected = mx.take_along_axis(ids, order, axis=-1)
    weights = mx.take_along_axis(raw, order, axis=-1) * (8 / mx.sum(raw, axis=-1, keepdims=True))
    for mode, (gate, value) in enumerate(
        (("threshold", 0.904), ("energy", 0.9), ("fixed", 3), ("base_only", 0))
    ):
        params = mx.array([8, min(mode, 2), value, 80, 333, 128], mx.float32)
        got, w, mask = route_top8(logits, bias, params)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
        np.testing.assert_allclose(np.asarray(w), np.asarray(weights), atol=1e-6, rtol=0)
        np.testing.assert_array_equal(np.asarray(mask), np.asarray(expand_mask(weights, gate, value)))
        desc, _, _ = route_top8(logits, bias, params, resident=True)
        words = np.asarray(desc)
        np.testing.assert_array_equal(words[:, 0], np.zeros(got.size))
        np.testing.assert_array_equal(words[:, 1], (np.asarray(expected) * 80).ravel())
        np.testing.assert_array_equal(words[:, 2], np.asarray(mask).ravel())
        np.testing.assert_array_equal(words[:, 3], ((np.asarray(expected) + 128) * 333).ravel())


def test_failed_arena_read_does_not_admit(experts, monkeypatch):
    import errno
    from contextlib import closing

    from .inkling.stacked import stacked_components as components

    root, cfg, _, info, _, _ = experts
    size = info["base_layout"]["record_bytes"]
    with closing(StackedConditionalStore(root, info, cfg, 0, size)) as store:
        original = components._pread_into
        calls = 0

        def partial(fd, ptr, length, offset):
            nonlocal calls
            calls += 1
            if calls == 1:
                components.ctypes.set_errno(errno.EINTR)
                return -1
            if calls == 2:
                return original(fd, ptr, length // 2, offset)
            return 0

        monkeypatch.setattr(components, "_pread_into", partial)
        with pytest.raises(EOFError):
            store.fetch(0, 0, 0)
        assert calls == 3 and not store.pool.slots and store.cache_cur_bytes == 0
        monkeypatch.setattr(components, "_pread_into", None)
        first = store.fetch(0, 0, 0)
        store.fetch(0, 0, 1)
        expected = np.fromfile(root / info["layers"][0]["base_file"], store.dtypes[0], count=1)
        np.testing.assert_array_equal(np.asarray(first.gu_codes), expected[0]["gu_codes"])
        assert store.base_disk_reads == 2 and store.bytes_read == 2 * size


@pytest.mark.parametrize("topk", [1, 13, 128])
def test_head_override_and_direct_fill(tmp_path, rng, luts, topk):
    from contextlib import closing

    info, (base, res, _) = _write_head(tmp_path, rng, 96, 256, 64)
    with closing(
        StackedTwoStageLMHead(tmp_path, info, luts, cache_bytes=7 * info["res_row_bytes"], head_topk=topk)
    ) as head:
        k = min(topk, info["topk"])
        assert head.topk == k
        x = rng.standard_normal((3, 256)).astype("f")
        coarse = x @ _dense(base, 1, luts["rtr1"]).T
        refine = x @ _dense(res, 3, luts["rtr3"]).T
        chosen = np.argsort(-coarse, axis=1)[:, :k]
        row = np.arange(len(x))[:, None]
        coarse[row, chosen] += refine[row, chosen]
        expected = 30 * np.tanh(coarse / 30)
        np.testing.assert_allclose(np.asarray(head(mx.array(x))), expected, atol=_rotation_atol(), rtol=0)
        for _ in range(4):
            ids = rng.permutation(96)[:k]
            codes, scales = head._gather(ids)
            assert np.shares_memory(np.asarray(codes), head._codes_view)
            assert np.shares_memory(np.asarray(scales), head._scales_view)
            np.testing.assert_array_equal(np.asarray(codes), res["codes"][ids])
            np.testing.assert_array_equal(np.asarray(scales), res["scales"][ids])
        assert head.hot_hits + head.lru_hits + head.disk_reads == 7 * k
        assert head.bytes_read == head.disk_reads * head.row_bytes <= head.pread_bytes


@pytest.mark.parametrize("cache_records", [0, 3])
def test_prefetch_reuse_without_pollution(experts, rng, cache_records):
    """Force hits, wrong predictions and immediate overwrites across two layers."""
    from contextlib import closing

    root, cfg, _, info, _, _ = experts
    budget = cache_records * info["res_layout"]["record_bytes"]

    def make(enabled):
        return StackedConditionalStore(root, info, cfg, 0, budget, prefetch=enabled)

    with closing(make(True)) as store, closing(make(False)) as reference:
        previous, expected = None, None
        buffers = set()
        pending = {}
        for visit in range(80):
            layer = visit % 2
            ids = rng.permutation(10)[:8][None]
            mask = rng.random((1, 8)) < 0.5
            if previous is not None:
                mx.eval(previous)
            _, arena, desc = store.descriptors(layer, ids, mask)
            _, other, control = reference.descriptors(layer, ids, mask)
            buffers.add(np.asarray(desc).ctypes.data)
            if previous is not None:
                np.testing.assert_array_equal(np.asarray(previous), expected)
            pool = store.pool
            assert list(pool.lru) == list(reference.pool.lru)
            assert pool.evictions == reference.pool.evictions
            assert pool.cur_bytes == reference.pool.cur_bytes <= budget
            for key, slot in pending.items():
                if key in pool.slots:
                    assert pool.slots[key] == slot
            words, actual = [], []
            for kind in (0, 1):
                used = np.flatnonzero(mask) if kind else np.arange(8)
                if not len(used):
                    continue
                rows = mx.array(used, mx.uint32)
                col = 2 * kind + 1
                stride = mx.arange(store.sizes[kind] // 4, dtype=mx.uint32)
                actual.append(arena[desc[rows, col, None] + stride].reshape(-1))
                words.append(other[control[rows, col, None] + stride].reshape(-1))
            previous = mx.concatenate(actual)
            mx.async_eval(previous)
            live = dict(pool.slots)
            store.start_prefetch(1 - layer, rng.permutation(10)[:8].tolist(), [True] * 8)
            assert all(pool.slots[key] == pos for key, pos in live.items())
            assert list(pool.lru) == list(reference.pool.lru)
            pending = {key: slot for key, slot in pool.slots.items() if key not in live}
            expected = np.asarray(mx.concatenate(words)).copy()
        np.testing.assert_array_equal(np.asarray(previous), expected)
        store.finish_token()
        assert len(buffers) == 2 and store._pending is None
        assert store.prefetch_hits and store.prefetch_wasted
        assert store.base_disk_reads == reference.base_disk_reads + store.prefetch_base_wasted
        assert (
            store.res_disk_reads
            == reference.res_disk_reads + store.prefetch_wasted - store.prefetch_base_wasted
        )
        assert (
            store.bytes_read == store.base_disk_reads * store.sizes[0] + store.res_disk_reads * store.sizes[1]
        )
        assert 0 <= store.prefetch_wait_seconds <= store.prefetch_seconds
        assert pool.free_units + sum(4 if key[0] else 1 for key in pool.slots) == len(pool.owner)


def test_prefetch_failure_and_close(experts, monkeypatch):
    from .inkling.stacked import stacked_components as components

    root, cfg, _, info, _, _ = experts
    store = StackedConditionalStore(root, info, cfg, 0, 16_384, prefetch=True)
    initial = store.pool.free_units
    read = components._read_into

    def faulty(fd, *args):
        if fd == store.fds[1, 0]:
            raise OSError("injected read failure")
        return read(fd, *args)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(components, "_read_into", faulty)
            store.start_prefetch(0, list(range(8)), [True] * 8)
            with pytest.raises(OSError, match="injected read failure"):
                store.finish_prefetch([(1, 0, 0)])
        assert store._pending is None and not store.pool.slots
        assert store.pool.free_units == initial
        store.start_prefetch(1, list(range(8)), [True] * 8)
        assert store._pending
    finally:
        store.close()
    assert store._pending is None and not store.pool.slots
    assert store.pool.free_units == initial


def test_evolved_prefetch_logits():
    from contextlib import closing

    from .inkling.stacked.model import Inkling2StackedMLX

    if not os.getenv("LAMQ_STACKED_BUNDLE"):
        pytest.skip("set LAMQ_STACKED_BUNDLE to test real weights")
    root = Path(os.environ["LAMQ_STACKED_BUNDLE"])
    expected = {}
    for enabled in (False, True):
        with Inkling2StackedMLX(root, prefetch=enabled) as model:
            assert model.store.prefetch_enabled == enabled
            prompt = model.manifest["parity_check"]["prompt_ids"]
            for gate, value in (
                ("threshold", model.manifest["thresholds"]["4"]),
                ("energy", 0.9),
                ("base_only", 0),
            ):
                model.set_gate(gate, value)
                with closing(model.make_cache()) as cache:
                    logits = model.prefill(prompt, cache)
                    for step in range(4):
                        values = np.asarray(logits)
                        token = int(np.argmax(values))
                        if not enabled:
                            expected[gate, step] = token, values.copy()
                        else:
                            first, ref = expected[gate, step]
                            assert token == first
                            np.testing.assert_array_equal(values, ref)
                        if step < 3:
                            logits = model.decode_step(token, cache)
                assert model.store._pending is None
            assert bool(model.store.prefetch_hits) == enabled


@pytest.mark.parametrize("name,fraction,cache", [
    ("0.6gb", 0, 0), ("1.6gb", 0, 1_000_000_000), ("2.1gb", 0, 1_500_000_000),
    ("3.4gb", 0.5, 2_000_000_000), ("all", 1, 10_000_000_000), ("d24", 0.25, 1_000_000_000),
])
def test_presets(name, fraction, cache):
    from .inkling.stacked import resolve_stacked_preset

    manifest = {"experts": {"thresholds": {"4": 0.73}}, "thresholds": {"4": 0.52}}
    expected = {
        "preset": name, "gate_kind": "energy" if name == "d24" else "threshold",
        "gate_value": 0.9 if name == "d24" else 0.73, "hot_fraction": fraction, "cache_bytes": cache,
        "cpu_cache_bytes": 0 if name == "all" else 9_200_000_000,
        "cpu_cold_compute": False, "head_topk": 2048, "prefetch": True,
    }
    assert resolve_stacked_preset(manifest, memory_preset=name.upper()) == expected
    if name == "1.6gb":
        assert resolve_stacked_preset(manifest) == expected


def test_manifest_presets_and_overrides():
    from runtime_cuda.inkling.stacked.presets import (
        STACKED_PRESET_NAMES, available_stacked_presets, resolve_stacked_preset,
    )

    entry = dict(gate_kind="energy", gate_value=0.83, hot_fraction=0.42, cache_bytes=321, topk=4096)
    manifest = {"presets": {"D23": entry, "D24": entry, "1.6GB": {"head_topk": 300}}}
    assert available_stacked_presets(manifest) == [*STACKED_PRESET_NAMES, "d23"]
    assert resolve_stacked_preset({})["gate_value"] == 0.8835581541061401
    assert resolve_stacked_preset({}, memory_preset="all", hot_fraction=0.5)["cpu_cache_bytes"] == 9_200_000_000
    assert resolve_stacked_preset({"thresholds": {"4": 0.88}})["gate_value"] == 0.88
    assert resolve_stacked_preset(manifest)["head_topk"] == 300
    assert resolve_stacked_preset(manifest, memory_preset="D24")["head_topk"] == 2048
    assert resolve_stacked_preset(manifest, memory_preset="d23")["head_topk"] == 4096
    entry.update(head_topk=123, cpu_cache_bytes=789)
    assert resolve_stacked_preset(manifest, memory_preset="D24")["head_topk"] == 123
    assert resolve_stacked_preset(manifest, memory_preset="d23")["cpu_cache_bytes"] == 789
    assert resolve_stacked_preset(manifest, memory_preset="D23", hot_fraction=1)["cpu_cache_bytes"] == 789
    actual = resolve_stacked_preset(
        manifest, memory_preset="D23", cache_mb=1.1234567, hot_fraction=1, cpu_cache_mb=0.000004,
        cpu_cold_compute=True, head_topk=11, prefetch=False,
    )
    assert actual == dict(preset="d23", gate_kind="energy", gate_value=0.83, hot_fraction=1,
                          cache_bytes=1_123_457, cpu_cache_bytes=4, cpu_cold_compute=True,
                          head_topk=11, prefetch=False)
    with pytest.raises(ValueError, match="0.6gb.*d23"):
        resolve_stacked_preset(manifest, memory_preset="missing")


@pytest.mark.parametrize("kwargs", [
    {"cache_mb": -1e-9}, {"cache_mb": float("nan")}, {"hot_fraction": 1.01}, {"hot_fraction": -1},
    {"cpu_cache_mb": -1}, {"cpu_cache_mb": float("inf")}, {"head_topk": 0}, {"head_topk": 1.5},
])
def test_invalid_budget(kwargs):
    from .inkling.stacked import resolve_stacked_preset

    with pytest.raises(ValueError):
        resolve_stacked_preset({}, **kwargs)


def test_stacked_info(tmp_path, capsys):
    from runtime_mlx import detect_format, inspect_model, cli

    manifest = {
        "format": "inkling-stacked-mac-v1", "runtime_min_version": "0.8.3",
        "experts": {"base_fmt": "rtr0p5", "res_fmt": "rtr2"}, "presets": {"D44": {}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "config.json").write_text(json.dumps({
        "text_config": {"n_routed_experts": 8, "loop_config": {"num_passes": 2}},
    }))
    (tmp_path / "weights.bin").write_bytes(bytes(123))
    packed = sum(p.stat().st_size for p in tmp_path.iterdir())
    (tmp_path / "README.md").write_text("description")
    (tmp_path / "plot.png").write_bytes(bytes(31))
    info = inspect_model(tmp_path)
    assert detect_format(tmp_path) == info["format"] == info["manifest_format"] == manifest["format"]
    assert info["n_routed_experts"] == 8 and info["loop_passes"] == 2 and info["separate_lm_head"]
    assert info["packed_bytes"] == packed and info["runtime_min_version"] == "0.8.3"
    assert info["default_preset"] == "1.6gb" and info["presets"][-1] == "d44"
    assert cli.main(["info", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == info


def test_runtime_stream_and_close(tiny, monkeypatch):
    import runtime_mlx
    from .inkling.stacked import stream_stacked
    from .inkling import generate

    model, tok = runtime_mlx.load(tiny, cache_mb=0.1, memory_preset="D24", global_kv="k2v1_disk")
    with model:
        assert tok.detokenizer is not None and tok.eos_token_ids
        assert tok.chat_template == "{{ messages[-1]['content'] }}"
        assert model.active_memory_preset == "d24" and model.cfg.global_kv_mode == "k2v1_disk"
        expected = list(model.generate([1, 2], 3))
        cache = model.make_cache()
        monkeypatch.setattr(model, "make_cache", lambda: cache)
        stats = {}
        tokens = stream_stacked(model, [1, 2], max_tokens=3, stats_out=stats)
        assert next(tokens) == [expected[0]]
        tokens.close()
        assert stats["decode_tokens"] == 0 and stats["tokens"] == 1
        assert all(s is None or s._file is None for s in cache.kv_disk_lru)

    rt = runtime_mlx.Runtime.load(tiny, head_topk=12, prefetch=False, hot_fraction=0, cache_mb=0)
    with rt.model as model:
        assert rt.format == "inkling-stacked-mac-v1"
        assert model.lm_head.topk == 12
        assert rt.encode_prompt("1 2") == [1, 2]
        greedy = list(model.generate([1, 2], 3))
        for _ in range(2):
            before = model.store.bytes_read + model.lm_head.pread_bytes + model.embed.cold_bytes
            result = rt.generate("1 2", max_tokens=3)
            assert result.token_ids == greedy
            stats = result.stats
            assert stats["tokens"] == 3 and stats["decode_tokens"] == 2
            assert stats["prompt_s"] > 0 and stats["rounds_s"] > 0
            assert stats["memory_preset"] == "1.6gb" and stats["mlx_peak_gb"] > 0
            after = model.store.bytes_read + model.lm_head.pread_bytes + model.embed.cold_bytes
            assert stats["ssd_mb_per_tok"] == pytest.approx((after - before) / 3e6)
            assert 0 <= stats["l1_hit_rate"] <= 1
        kwargs = dict(max_tokens=5, temp=0.8, top_p=0.9, top_k=12, seed=-9)
        assert rt.generate("1 2", **kwargs).token_ids == rt.generate("1 2", **kwargs).token_ids
        assert list(stream_stacked(model, [1, 2], max_tokens=4, eos_ids=[greedy[0]])) == [[greedy[0]]]
        # Represent the real thinking markers in the tiny model's vocabulary.
        from runtime_mlx.server import SPECIAL

        forced = tuple(rt.tokenizer.convert_tokens_to_ids(SPECIAL[k]) for k in ("end", "model", "text"))
        monkeypatch.setattr(generate, "TOK_CONTENT_THINK", greedy[0])
        monkeypatch.setattr(generate, "FORCED_THINK_EXIT", forced)
        capped = rt.generate("1 2", max_tokens=4, max_thinking_tokens=0)
        assert capped.token_ids == [greedy[0], *forced]
        assert capped.text == rt.tokenizer.decode([greedy[0]], skip_special_tokens=True)
    assert model.embed.mapping.closed


@pytest.mark.parametrize("option,flag", [
    (dict(drafter="draft"), "--drafter"), (dict(adapter="adapter"), "--adapter"),
    (dict(codec="latin"), "--codec"), (dict(global_kv="q8"), "--global-kv"),
    (dict(cpu_cache_mb=0), "--cpu-cache-mb"), (dict(cpu_cold_compute=True), "--cpu-cold-compute"),
])
def test_mlx_load_rejections(tiny, option, flag):
    from runtime_mlx import Runtime

    with pytest.raises(ValueError, match=flag):
        Runtime.load(tiny, **option)


@pytest.mark.parametrize("command", ["generate", "chat", "serve", "benchmark"])
@pytest.mark.parametrize("device", ["mlx", "cuda:2"])
def test_cli_options(command, device):
    from runtime_mlx.cli import build_parser
    from runtime_cuda.cli import cuda_open_kwargs, stacked_load_kwargs

    parser = build_parser()
    base = [command, "model", "--device", device]
    if command == "benchmark":
        base.extend(["--tokens", "1"])
    assert stacked_load_kwargs(parser.parse_args(base)) == {}
    flags = ["--memory-preset", "2.1gb", "--cache-mb", "0", "--hot-fraction", "0",
             "--head-topk", "32", "--no-prefetch"]
    expected = dict(memory_preset="2.1gb", cache_mb=0, hot_fraction=0, head_topk=32, prefetch=False)
    if device != "mlx":
        flags += ["--cpu-cache-mb", "0", "--cpu-cold-compute"]
        expected.update(cpu_cache_mb=0, cpu_cold_compute=True)
    args = parser.parse_args(base + flags)
    assert stacked_load_kwargs(args) == expected
    if device != "mlx":
        assert expected.items() <= cuda_open_kwargs(args).items()


@pytest.mark.parametrize("command,flags", [
    ("generate", ["--hot-fraction", "1.1"]), ("generate", ["--cache-mb", "-1"]),
    ("generate", ["--cpu-cache-mb", "0"]), ("chat", ["--cpu-cold-compute"]),
    ("chat", ["--device", "cuda", "--cpu-cache-mb", "-1"]), ("generate", ["--head-topk", "0"]),
    ("serve", ["--cpu-cache-mb", "1"]), ("serve", ["--cpu-cold-compute"]),
    ("benchmark", ["--device", "mlx", "--cpu-cold-compute", "--tokens", "1"]),
])
def test_invalid_cli(command, flags, capsys):
    from runtime_mlx import cli

    with pytest.raises(SystemExit) as error:
        cli.main([command, "model", *flags])
    assert error.value.code == 2
    assert next(f for f in flags if f.startswith("--") and f != "--device") in capsys.readouterr().err


def test_mlx_commands(tiny, capsys, monkeypatch):
    from runtime_mlx import cli

    args = [str(tiny), "--memory-preset", "0.6gb", "--head-topk", "10", "--no-prefetch",
            "--top-k", "4", "--seed", "23", "--max-tokens", "3", "--device", "mlx",
            "--global-kv", "k2v1", "--prefill-chunk", "1"]
    assert cli.main(["generate", *args, "--prompt", "1 2", "--stats"]) == 0
    err = capsys.readouterr().err
    assert all(key in err for key in ("preset=0.6gb", "peak=", "ssd=", "hit=", "kv=k2v1"))
    replies = iter(["1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    assert cli.main(["chat", *args, "--stats"]) == 0
    assert "preset=0.6gb" in capsys.readouterr().err
    assert cli.main(["benchmark", *args, "--tokens", "1", "2", "--temperature", "0.8"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["memory_preset"] == "0.6gb" and receipt["decode_tokens"] == 2
    assert receipt["global_kv_mode"] == "k2v1"
    assert len(receipt["generated_tokens"]) == 3 and receipt["ssd_mb_per_tok"] > 0


def test_mlx_server(tiny):
    from contextlib import closing
    from runtime_mlx.cli import build_parser
    from runtime_mlx.server import Engine

    args = build_parser().parse_args(["serve", str(tiny), "--memory-preset", "D24", "--cache-mb", "0",
                                      "--seed", "42", "--max-tokens", "3", "--prompt-cache", "2",
                                      "--global-kv", "k2v1_disk", "--prefill-chunk", "1"])
    with closing(Engine(args)) as engine:
        assert engine.m.active_memory_preset == "d24"
        assert engine.m.cfg.global_kv_mode == "k2v1_disk"
        assert engine.prompt_cache is None and engine.scheduler is None and engine.max_concurrent == 1
        job = engine.prepare({"messages": [{"role": "user", "content": "1 2"}], "top_k": 9999,
                              "temperature": 0.8, "top_p": 0.9})
        assert job["top_k"] == 512 and job["seed"] == 42
        events = []
        usage, finish = engine.run(job, lambda *e: events.append(e), lambda: False)
        assert usage["prompt_tokens"] == 2 and usage["completion_tokens"] > 0
        assert finish in ("length", "stop")
    assert engine.rt.model.embed.mapping.closed


@pytest.mark.parametrize("hot,budget", [(0, 0), (0.25, 16_000_000), (1, 16_000_000)])
def test_grouped_prefill(tiny, hot, budget):
    from contextlib import closing
    from .inkling.stacked.model import Inkling2StackedMLX

    with Inkling2StackedMLX(tiny, hot_fraction=hot, cache_bytes=budget) as model:
        store = model.store
        assert store.resident == (hot == 1)
        prompt = list(range(128))
        expected = {}
        with closing(model.make_cache()) as cache:
            for n, token in enumerate(prompt, 1):
                logits = model.decode_step(token, cache)
                if n in (1, 7, 32, 128):
                    expected[n] = np.asarray(logits).copy()
        bound = model.cfg.total_visits * model.cfg.n_routed_experts
        for n, reference in expected.items():
            before = store.base_disk_reads, store.res_disk_reads
            with closing(model.make_cache()) as cache:
                actual = np.asarray(model.prefill(prompt[:n], cache))
            assert np.max(np.abs(actual - reference)) < 1e-3
            assert actual.argmax() == reference.argmax()
            assert store.base_disk_reads - before[0] <= bound
            assert store.res_disk_reads - before[1] <= bound
            if hot == 0:
                assert store.base_disk_reads > before[0] and store.res_disk_reads > before[1]


def test_stacked_prefill_modes(tiny):
    from contextlib import closing
    from .inkling.stacked.model import Inkling2StackedMLX

    def run(mode, chunk, *, quantize=False):
        with Inkling2StackedMLX(tiny, kv_mode=mode, cache_bytes=0, hot_fraction=0) as m, closing(m.make_cache()) as cache:
            if quantize:
                # Isolate cache/attention error from the lossy Q8 codec.
                # Reference FP16 attention reads the same rounded values.
                from .inkling.k2v1_kernels import kv_q8_dequantize, kv_q8_quantize

                append = cache._append_fp16

                def rounded(slot, kv, sliding):
                    if not sliding:
                        values = kv.reshape(-1, 128)
                        kv = kv_q8_dequantize(*kv_q8_quantize(values)).reshape(kv.shape)
                    return append(slot, kv, sliding)

                cache._append_fp16 = rounded
            output = [np.asarray(m.prefill(list(range(131)), cache, prefill_chunk=chunk))]
            for token in [3, 5, 7]:
                output.append(np.asarray(m.decode_step(token, cache)))
            assert cache.seq_len == 134
            if mode == "k2v1_disk":
                assert cache.slab_bytes_read > 0 and cache.kv_disk_bytes() == 134 * 3 * 2176
            if mode == "k2v1":
                assert cache.kv_disk_bytes() == 0 and any(k is not None for k in cache.kv_q8_i8)
            return np.stack(output)

    reference = run("fp16", 64)
    ram = run("k2v1", 64)
    disk = run("k2v1_disk", 64)
    np.testing.assert_array_equal(ram, disk)
    np.testing.assert_allclose(run("fp16", 64, quantize=True), disk, atol=1e-3, rtol=0)
    similarity = (reference * disk).sum(-1) / (np.linalg.norm(reference, axis=1) * np.linalg.norm(disk, axis=1))
    assert np.all(similarity > 0.95)
    np.testing.assert_array_equal(reference[1:].argmax(-1), disk[1:].argmax(-1))


@pytest.mark.parametrize("chunk", [None, -1, 0, 16, 64, 512])
def test_runtime_prefill_chunks(tiny, chunk, monkeypatch):
    from runtime_mlx import Runtime

    rt = Runtime.load(tiny, global_kv="auto")
    with rt.model as model:
        calls = []
        original = model._forward_core

        def trace(ids, *args, **kwargs):
            calls.append(len(ids))
            return original(ids, *args, **kwargs)

        monkeypatch.setattr(model, "_forward_core", trace)
        stats = {}
        list(rt._token_batches(list(range(67)), max_tokens=1, temp=0, top_p=1, eos_ids=set(),
                               stats_out=stats, prefill_chunk=chunk))
        width = chunk if chunk and chunk > 0 else 512
        assert calls == [min(67 - i, width) for i in range(0, 67, width)]
        assert stats["global_kv_mode"] == "fp16"


@pytest.mark.parametrize("mode", ["k2v1", "k2v1_disk"])
def test_long_global_attention(mode, tmp_path, monkeypatch):
    """At 128K, uniform attention has a closed-form reference for both cache tiers."""
    from contextlib import closing
    from .inkling.fast_kernels import kv_rht128_lm_dequantize
    from .inkling.stacked.model import StackedCache

    monkeypatch.setenv("LAMQ_KV_DISK_DIR", str(tmp_path))
    monkeypatch.setenv("LAMQ_KV_PREFILL_SLAB", "8192")
    monkeypatch.setenv("LAMQ_KV_LRU_SLOTS", "4096")
    with closing(StackedCache(Inkling2Config(global_kv_mode=mode))) as cache:
        slot = 5
        # Seed the prefix in slabs. Only the final queries need attention.
        prefix = mx.stack((mx.zeros((8, 8192, 128)), mx.full((8, 8192, 128), 0.25))).astype(mx.float16)
        for _ in range(16):
            cache.update_kv_f16(slot, prefix, False)
            cache.seq_len += 8192
            mx.eval(cache.kv_k_u8[slot], cache.kv_v_u8[slot], cache.kv_k_sc[slot], cache.kv_v_sc[slot])
            if mode == "k2v1":
                mx.eval(cache.kv_q8_i8[slot], cache.kv_q8_sc[slot])

        def attend(t):
            result = cache.attend(
                slot, False, mx.zeros((t, 24, 128)), mx.zeros((t, 8, 128)), mx.full((t, 8, 128), 0.25),
                mx.zeros((t, 24, 16)), mx.zeros((16, 1024)), mx.zeros((1, t, 2304)), mx.zeros((24, 2304)),
            )
            cache.seq_len += t
            return np.asarray(result)

        for t in (512, 1024, 2048):
            y = attend(t)
            lengths = np.arange(cache.seq_len - t + 1, cache.seq_len + 1)
            # One extra zero-valued sink participates in the denominator.
            assert np.max(np.abs(y[0] - (0.25 * lengths / (lengths + 1))[:, None])) < 1e-4
        y = attend(1)
        n = cache.seq_len
        # The in-memory kernel refines 512 peaks plus sinks and recent tokens.
        exact = cache.lru_slots if mode == "k2v1_disk" else 512 + 4 + cache.recent_exact
        compressed = kv_rht128_lm_dequantize(cache.kv_v_u8[slot][:, :1], cache.kv_v_sc[slot][:, :1], 1)
        v = np.asarray(compressed, dtype=np.float32)[:, 0].repeat(3, axis=0).reshape(-1)
        expected = (v * (n - exact) + 0.25 * exact) / (n + 1)
        np.testing.assert_allclose(y[0, 0], expected, atol=1e-3, rtol=0)


@pytest.mark.skipif(not os.getenv("LAMQ_STACKED_BUNDLE"), reason="set LAMQ_STACKED_BUNDLE for release weights")
def test_real_prefill_chunks():
    from contextlib import closing
    from .inkling.stacked.model import Inkling2StackedMLX

    root = Path(os.environ["LAMQ_STACKED_BUNDLE"])
    tokens = []
    for mode, chunk in (("fp16", 16), ("fp16", 512), ("k2v1_disk", 512)):
        with Inkling2StackedMLX(root, kv_mode=mode, hot_fraction=0, cache_bytes=0) as m, closing(m.make_cache()) as cache:
            prompt = m.manifest["parity_check"]["prompt_ids"] * 32
            logits = np.asarray(m.prefill(prompt, cache, prefill_chunk=chunk))
            first = int(logits.argmax())
            after = np.asarray(m.decode_step(first, cache))
            assert np.isfinite(logits).all() and np.isfinite(after).all()
            tokens.append((first, int(after.argmax())))
    assert tokens[0] == tokens[1] == tokens[2]


@pytest.mark.parametrize("hot,budget", [(0, 0), (0.25, 16_000_000), (1, 16_000_000)])
def test_expert_order_preserves_logits(tiny, hot, budget):
    """Hold attention and routing fixed to isolate the expert scheduling change."""
    from .inkling.stacked.model import Inkling2StackedMLX

    with Inkling2StackedMLX(tiny, hot_fraction=hot, cache_bytes=budget) as m:
        moe = m.layers[0].moe
        x = m.embed(list(range(128)))[0]
        ids, weights, mask = moe.route(x)
        xb, xr = (rht_apply_in(x, moe.signs[k, "gu"]) for k in (0, 1))
        mx.eval(ids, weights, mask, xb, xr)

        def project(sl):
            if not m.store.resident and len(ids[sl]) > 1:
                return moe._grouped(ids[sl], mask[sl], xb[sl], xr[sl], fast=False)
            packed = m.store.descriptors(0, np.asarray(ids[sl]), np.asarray(mask[sl]))
            y = moe._project(xb[sl], xr[sl], packed, False)
            mx.eval(y)
            return y

        def logits(dn, n):
            hidden = mx.sum(dn.reshape(n, moe.k, -1) * weights[:n, :, None], axis=1)
            return np.asarray(m.lm_head(hidden[None]))

        single = mx.concatenate([project(slice(t, t + 1)) for t in range(len(x))])
        for n in (1, 7, 32, 128):
            expected = logits(single[: n * moe.k], n)
            actual = logits(project(slice(n)), n)
            assert np.max(np.abs(actual - expected)) < 1e-4
            np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))


@pytest.mark.parametrize("mode,length,width", [
    ("fp16", 2049, 512), ("k2v1_disk", 32767, 1024), ("k2v1", 32768, 2048),
])
def test_automatic_stacked_chunks(tiny, mode, length, width, monkeypatch):
    from contextlib import closing
    from .inkling.stacked.model import Inkling2StackedMLX

    with Inkling2StackedMLX(tiny, kv_mode=mode) as model, closing(model.make_cache()) as cache:
        calls = []

        def trace(ids, cache, *, skip_logits, tap_visits):
            calls.append((len(ids), skip_logits))
            return mx.zeros((1, 1, 1)), cache

        monkeypatch.setattr(model, "_forward_core", trace)
        for flag in (None, -1, 0, 1536):
            calls.clear()
            model.prefill([1] * length, cache, prefill_chunk=flag)
            chunk = width if flag in (None, -1) else (flag or 2048)
            assert calls == [(min(chunk, length - s), s + chunk < length) for s in range(0, length, chunk)]
        with pytest.raises(ValueError, match="prefill-chunk"):
            model.prefill([1], cache, prefill_chunk=-2)


@pytest.mark.skipif(not os.getenv("LAMQ_STACKED_BUNDLE"), reason="set LAMQ_STACKED_BUNDLE for release weights")
def test_real_grouped_moe():
    """Exercise the release kernels with just one physical layer fully resident."""
    from contextlib import closing
    from dataclasses import replace
    from .inkling.fast_kernels import rht_in_2304_fast
    from .inkling.stacked.model import Inkling2StackedMLX

    root = Path(os.environ["LAMQ_STACKED_BUNDLE"])
    with Inkling2StackedMLX(root, hot_fraction=0, cache_bytes=0, prefetch=False) as model:
        layer = model.layers[0]
        moe = layer.moe
        n = 128
        key, residual_key = mx.random.split(mx.random.key(932))
        h = mx.random.normal((n, model.cfg.hidden_size), key=key).astype(mx.float16)
        xb = rht_in_2304_fast(h, moe.gu_signs_in, T=n)
        residual = mx.random.normal(h.shape, key=residual_key)

        def run(chunk):
            pieces = []
            with closing(model.make_cache()) as cache:
                for start in range(0, n, chunk):
                    sl = slice(start, start + chunk)
                    y = moe.forward_fast_fused_prerot(
                        h[sl], xb[sl], residual[sl], layer.post_mlp_conv_w, cache, 0, chunk,
                    )
                    mx.eval(y)
                    moe.store.finish_token()
                    pieces.append(y)
            return np.asarray(mx.concatenate(pieces))

        grouped = run(n)
        assert 0 < model.store.base_disk_reads <= model.cfg.n_routed_experts
        assert 0 < model.store.res_disk_reads <= model.cfg.n_routed_experts
        cfg = replace(model.cfg, num_hidden_layers=1)
        info = model.manifest["experts"].copy()
        info["expert_energy"] = info["expert_energy"][:1]
        info["layers"] = [row for row in info["layers"] if row["layer_idx"] == 0]
        with closing(StackedConditionalStore(root, info, cfg, 1, 1_000_000_000)) as resident:
            assert resident.resident
            moe.store = resident
            moe.set_gate(model.gate_kind, model.gate_value)
            np.testing.assert_array_equal(grouped, run(n))
            single = run(1)
            np.testing.assert_allclose(run(8), single, atol=1e-4, rtol=0)
            # Matrix products change reduction order before the intermediate
            # FP16 rotation. Bound both worst-case and relative layer error.
            assert np.max(np.abs(grouped - single)) < 1e-2
            assert np.linalg.norm(grouped - single) < 1e-4 * np.linalg.norm(single)


@pytest.mark.parametrize("override", [None, 0])
def test_all_residency(tiny, override):
    from runtime_mlx import Runtime

    rt = Runtime.load(tiny, memory_preset="all", cache_mb=override)
    with rt.model as m:
        assert m.store.resident == (override is None)
        if override is None:
            assert m.store.cache_limit == m.store.hot.size * m.store.sizes[1]
        else:
            assert m.store.cache_limit == 0
        assert np.isfinite(np.asarray(m.prefill([1, 2, 3], m.make_cache()))).all()


@pytest.mark.parametrize("n", [128, 1152, 2304])
def test_decode_expert_fp16(n, rng, luts):
    from .inkling.stacked.rtr0p5_metal import decode_rtr0p5_f16, decode_rtr2_f16

    m = 34
    for residual, decoder in enumerate((decode_rtr0p5_f16, decode_rtr2_f16)):
        codes = _codes(rng, m, n // (16 if residual else 64))
        scales = _scales(rng, m, n)
        lut = luts["rtr2" if residual else "rtr0p5"]
        data = bytes(32) + codes.tobytes() + scales.tobytes()
        buf = mx.array(np.frombuffer(data, "<u4"))
        actual = decoder(buf, 4, 16, 16 + codes.nbytes, lut, m, n)
        states = _states(codes, n, 2) if residual else unpack_rtr0p5(codes, n)
        expected = np.asarray(lut)[states].reshape(m, n).astype("f") * scales[:, None]
        assert actual.dtype == mx.float16
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-3, rtol=0)


@pytest.mark.parametrize("tile", [64, 128])
def test_stacked_moe_matmul(experts, rng, tile):
    from contextlib import closing
    from .inkling.fast_kernels import _has_mpp, build_rtr_multitable
    from .inkling.stacked.rtr0p5_metal import decode_expert_f16, stacked_moe_matmul, stacked_moe_matvec

    if not _has_mpp():
        pytest.skip("requires Metal tensor operations")
    root, cfg, _, info, luts, _ = experts
    m, n = 2 * cfg.intermediate_size, cfg.hidden_size
    tables = luts["rtr0p5"], build_rtr_multitable(luts["rtr2"], 2, 2)
    with closing(StackedConditionalStore(root, info, cfg, 0.25, 0)) as store:
        pin, arena, desc = store._stream_descriptors(0, [0, 8, 9], [True, True, False], 0)
        offsets = store.offsets["gu"]
        # Pinned, streamed, and base-only experts. Each uses a different prefix.
        sizes = [tile, tile - 3, 7]
        expansions = [3, tile - 3, 0]
        starts = np.cumsum(sizes) - sizes
        units = mx.array(np.stack((np.arange(3), starts, sizes, expansions), axis=1).astype("u4"))
        x, r = (mx.array(rng.standard_normal((sum(sizes), n)).astype("e")) for _ in range(2))
        rows = np.repeat(np.arange(3), sizes)
        per_pair = desc[mx.array(rows.astype("i"))]
        per_pair[:, 2] = mx.array(np.arange(len(rows)) - starts[rows] < np.asarray(expansions)[rows])
        ref = stacked_moe_matvec(x, r, pin, arena, per_pair, *tables, m, offsets)
        direct = stacked_moe_matmul(x, r, pin, arena, desc, *tables, units, tile, m, offsets)
        np.testing.assert_allclose(np.asarray(direct), np.asarray(ref), atol=1e-3, rtol=0)

        decoded = [decode_expert_f16(pin, arena, desc[:1], table, m, n, offsets, i, scaled=False)[0]
                   for i, table in enumerate(tables)]
        wide = stacked_moe_matmul(x[:tile], r[:tile], pin, arena, desc[:1], *decoded, units[:1], tile,
                                  m, offsets, decoded=True)
        np.testing.assert_array_equal(np.asarray(wide), np.asarray(direct[:tile]))


def test_stacked_exact_q8_tiers(tmp_path, monkeypatch, rng):
    """The backing store cannot affect attention before the first eviction."""
    from contextlib import closing
    from .inkling.stacked.model import StackedCache

    monkeypatch.setenv("LAMQ_KV_DISK_DIR", str(tmp_path))
    monkeypatch.setenv("LAMQ_KV_PREFILL_SLAB", "1024")
    monkeypatch.setenv("LAMQ_KV_LRU_SLOTS", "4096")
    prefix = mx.array(rng.standard_normal((2, 8, 1100, 128)).astype("e"))
    inputs = []
    for t in (33, 1):
        shapes = ((t, 24, 128), (t, 8, 128), (t, 8, 128), (t, 24, 16), (16, 1024), (1, t, 2304), (24, 2304))
        inputs.append([mx.array(rng.standard_normal(shape).astype("f") * 0.1) for shape in shapes])

    def run(mode):
        with closing(StackedCache(Inkling2Config(global_kv_mode=mode))) as cache:
            cache.update_kv_f16(5, prefix, False)
            cache.seq_len = prefix.shape[2]
            ys = []
            for args in inputs:
                ys.append(np.asarray(cache.attend(5, False, *args)))
                cache.seq_len += len(args[0])
            return ys

    for memory, disk in zip(run("k2v1"), run("k2v1_disk"), strict=True):
        np.testing.assert_array_equal(memory, disk)
