"""Compressed LoRA training and attachment tests. All weights are generated locally."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

from runtime_mlx import fast_q35 as fast
from runtime_mlx import lamq, lora_io, runtime
from runtime_mlx.lora import (
    LAMQLoRALinear,
    attach_adapter,
    detach_adapters,
    load_for_lora_training,
    train_lora_mlx,
)
from runtime_mlx.model import LMLinear, LMTable
from runtime_mlx.qwen4.model import PackedQwen4LinearMLX, Qwen4MLXModel
from runtime_mlx.turbo4.engine import Turbo4LinearMLX, Turbo4MLXEngine, block128_rht_mx
from runtime_mlx.turbo4.metal import has_metal4_mpp, pack_mlx_qmv
from runtime_mlx.test_fast_q35 import scalar_group, trellis_group


@pytest.fixture
def rng():
    mx.random.seed(23)
    return np.random.default_rng(23)


def _signs(rng, n):
    return mx.array(rng.choice([-1, 1], n).astype("f"))


def _coded(rng, m, n, bits):
    return mx.array(lamq.pack_codes(rng.integers(0, 1 << bits, (m, n)), bits))


def _linear(rng, bits=2, two_sided=False, trellis=False, n=512):
    return LMLinear(
        _coded(rng, n, n, bits),
        mx.array(rng.uniform(0.02, 0.04, n).astype("f")),
        _signs(rng, n),
        _signs(rng, n) if two_sided else None,
        bits,
        mx.random.normal((4096,)) if trellis else None,
    )


def _table(rng, n, name):
    # Mix rotated and unrotated rows in a nontrivial vocabulary order.
    w, meta = {}, dict(shape=[96, n], block=None, buckets=[])
    for i, rows in enumerate(np.split(rng.permutation(96), 3)):
        key = f"{name}.b{i}"
        w[key + ".rows"] = mx.array(rows, dtype=mx.int32)
        if i == 0:
            w[key + ".dense"] = (0.04 * mx.random.normal((32, n))).astype(mx.bfloat16)
            meta["buckets"].append(dict(kind="dense"))
        else:
            w[key + ".codes"] = _coded(rng, 32, n, 2)
            w[key + ".scales"] = mx.full((32, 1), 0.04)
            w[key + ".signs"] = _signs(rng, n)
            meta["buckets"].append(dict(kind="lm", bits=2, family="tr" if i == 2 else "lm"))
    w["trellis.k2"] = mx.random.normal((4096,))
    return w, meta


def _check_vjp(fn, n, dtype=mx.float32):
    """Compare independent centered directional differences to the transpose product.

    The maps are linear, so a wide step avoids amplifying half-precision rounding.
    Normalize by the largest absolute derivative over the same eight probes.
    """
    x = mx.random.normal((1, 3, n)).astype(dtype)
    weights = mx.random.normal(fn(x).shape)

    def scalar(t):
        return mx.sum(fn(t).astype(mx.float32) * weights)

    gx = mx.grad(scalar)(x)
    assert gx.shape == x.shape and gx.dtype == x.dtype
    directions = [mx.random.normal(x.shape).astype(dtype) for _ in range(8)]
    analytic = mx.stack([mx.sum(gx.astype(mx.float32) * d) for d in directions])
    numeric = mx.stack([scalar(x + 0.5 * d) - scalar(x - 0.5 * d) for d in directions])
    error = (mx.max(mx.abs(analytic - numeric)) / mx.max(mx.abs(numeric))).item()
    assert error < (0.02 if dtype == mx.float32 else 0.05), (error, analytic, numeric)


def test_wide_prompt_rotation_memory(rng):
    # At width 9216 the Paley factor is 72. A broadcast outer product
    # would require 72 copies of the prompt for a single rotation.
    rot = lamq.Rot(rng.choice([-1, 1], 9216))
    x = mx.random.normal((512, 9216))
    mx.eval(x)
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    y = rot.bwd(rot.fwd(x))
    mx.eval(y)
    assert mx.get_peak_memory() - baseline < 8 * x.nbytes
    assert mx.max(mx.abs(y - x)).item() < 5e-6


@pytest.mark.parametrize("bits,trellis", [(2, False), (4, False), (2, True)])
@pytest.mark.parametrize("two_sided", [True, False])
def test_lm_linear_vjp(rng, bits, two_sided, trellis):
    layer = _linear(rng, bits, two_sided, trellis)
    _check_vjp(layer, 512)
    _check_vjp(layer, 512, mx.float16)
    layer.eval()
    x = mx.random.normal((1, 512))
    assert mx.array_equal(layer(x), layer._forward(x)).item()


def _stage(rng, n=512):
    mats = []
    for attr, make in (("q_proj", scalar_group), ("v_proj", trellis_group)):
        group, _ = make(rng, n, n, 2, rng.permutation(n))
        mats.append((attr, n, [group]))
    st = fast.Stage(n, np.array(_signs(rng, n)), mats)
    st.names = {k: f"language_model.model.layers.0.self_attn.{k}" for k in st.slices}
    return st


def _fast_table(rng, n=512):
    arrays, meta = {}, dict(shape=[128, n], buckets=[])
    for i, (make, rows) in enumerate(zip((scalar_group, trellis_group), np.split(rng.permutation(128), 2))):
        key = f"b{i}"
        g, _ = make(rng, 64, n, 2, rng.permutation(64))
        for attr in ("rows", "codes", "scales", "table"):
            arrays[f"{key}.{attr}"] = g[attr]
        arrays[key + ".tokens"] = rows
        arrays[key + ".signs"] = np.array(_signs(rng, n))
        matrix = dict(signs=key + ".signs", groups=[dict(key=key, bits=2, kind="trellis" if i else "scalar")])
        meta["buckets"].append(dict(rows=key + ".tokens", matrix=matrix))
    return fast.FastTable(arrays, meta)


@pytest.mark.parametrize("opgraph", [False, True])
def test_mixed_table_vjp(rng, opgraph):
    if opgraph:
        table = _fast_table(rng)
    else:
        w, meta = _table(rng, 512, "emb")
        table = LMTable(w, "emb", meta, {2: w["trellis.k2"]})
    ids = mx.array([[1, 65, 7]])
    assert mx.array_equal(mx.grad(lambda i: table(i).sum())(ids), mx.zeros_like(ids)).item()
    _check_vjp(table.as_linear, 512)
    _check_vjp(table.as_linear, 512, mx.float16)
    x = mx.random.normal((3, 512))
    y = table.as_linear(x)
    table.eval()
    assert mx.array_equal(y, table.as_linear(x)).item()


def test_stage_slices_are_stateless(rng):
    st = _stage(rng)
    _check_vjp(st.forward_diff, st.n)
    layer = fast.StageLinear(st, "v_proj")
    _check_vjp(layer, st.n)
    _check_vjp(mx.checkpoint(layer), st.n, mx.float16)
    assert st._x is None and st._y is None
    x = mx.random.normal((1, 3, st.n))
    assert mx.array_equal(layer(x), st.forward_diff(x)[..., st.n :]).item()


class _Block(nn.Module):
    def __init__(self, rng):
        super().__init__()
        self.q_proj = _linear(rng)
        self.v_proj = fast.StageLinear(_stage(rng), "v_proj")

    def __call__(self, x):
        return self.v_proj(self.q_proj(x))


class _Model(nn.Module):
    def __init__(self, rng):
        super().__init__()
        self.layers = [_Block(rng)]

    def __call__(self, x):
        return self.layers[0](x)


def test_mlx_lm_native_tuner(rng):
    model = _Model(rng)
    model.freeze()
    block = model.layers[0]
    original = block.q_proj
    codes, scales = original.codes, original.scales
    linear_to_lora_layers(model, -1, dict(rank=4, scale=2.0, dropout=0.0))
    assert isinstance(block.q_proj, LAMQLoRALinear) and isinstance(block.v_proj, LAMQLoRALinear)
    x = mx.random.normal((1, 3, 512))

    def loss(params):
        model.update(params)
        return mx.mean(model(x) ** 2)

    # The first step only updates B. A must acquire gradients once B moves.
    for step in range(2):
        _, grad = mx.value_and_grad(loss)(model.trainable_parameters())
        leaves = tree_flatten(grad)
        assert len(leaves) == 4
        for name, g in leaves:
            assert name.endswith((".lora_a", ".lora_b"))
            assert mx.all(mx.isfinite(g)).item()
            assert mx.any(g != 0).item() == (step == 1 or name.endswith("lora_b"))
        if not step:
            for layer in (block.q_proj, block.v_proj):
                layer.lora_b = 0.02 * mx.random.normal(layer.lora_b.shape)
    assert original.codes is codes and original.scales is scales


def _pair(rng, m, n, rank=4):
    return rng.normal(0, 0.04, (rank, n)).astype("f"), rng.normal(0, 0.04, (m, rank)).astype("f"), 1.5


def _save(path, fmt, weights):
    save = lora_io.save_peft_adapter if fmt == "peft" else lora_io.save_mlx_adapter
    save(path, weights, dtype="float32")
    return path


@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_weighted_hot_swap_and_rejected_replacement(tmp_path, rng, fmt):
    model = _Model(rng).eval()
    key = "layers.0.q_proj"
    a, b, s = _pair(rng, 512, 512)
    path = _save(tmp_path / fmt, fmt, {key: (a, b, s)})
    other = _save(tmp_path / "other", fmt, {key: (a, b, s), "layers.99.unknown": (a, b, s)})
    zero = _save(tmp_path / "zero", fmt, {key: (a, b * 0, s)})
    x = mx.random.normal((1, 3, 512))
    block = model.layers[0]
    base = block.q_proj(x)
    attach_adapter(model, zero)
    assert mx.array_equal(block.q_proj(x), base).item()
    info = attach_adapter(model, [path, f"{other}:-0.25"])
    assert info == dict(matched_matrices=2, unmatched_matrices=1, adapters=2)
    want = base + (0.75 * s) * (x @ mx.array(a.T) @ mx.array(b.T))
    np.testing.assert_allclose(block.q_proj(x), want, atol=1e-6)
    bad = _save(tmp_path / "wrong", fmt, {"layers.1.unrelated": (a, b, s)})
    with pytest.raises(ValueError, match="matched 0"):
        attach_adapter(model, [path, bad])
    np.testing.assert_allclose(block.q_proj(x), want, atol=1e-6)
    attach_adapter(model, path)
    detach_adapters(model)
    assert mx.array_equal(block.q_proj(x), base).item()


@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_cartridge_stack(tmp_path, rng, fmt):
    stage = _stage(rng)
    model = SimpleNamespace(lamq_stages=[stage])
    key = "layers.0.self_attn.v_proj"
    a, b, s = _pair(rng, 512, 512)
    p = _save(tmp_path / fmt, fmt, {key: (a, b, s)})
    z = _save(tmp_path / "zero", fmt, {key: (a, b * 0, s)})
    x = mx.random.normal((512,))
    base = stage.single(x)
    attach_adapter(model, z)
    assert mx.array_equal(stage.single(x), base).item()
    attach_adapter(model, [p, lora_io.AdapterSpec(str(p), -0.5)])
    y = stage.single(x)
    assert mx.array_equal(y[:512], base[:512]).item()
    want = base[512:] + (0.5 * s) * (x @ mx.array(a.T) @ mx.array(b.T))
    np.testing.assert_allclose(y[512:], want, atol=6e-4)
    detach_adapters(model)
    assert mx.array_equal(stage.single(x), base).item()
    bank = fast.LoRACartridgeBank(model)
    assert bank.add_cartridge("test", lora_io.AdapterSpec(str(p)))["matched_matrices"] == 1


def _tokenizer(root):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["[UNK]", "[EOS]", "a", "b", "c", "d"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="[EOS]", unk_token="[UNK]").save_pretrained(root)


@pytest.fixture
def tiny_lamq(tmp_path, rng, request):
    """A real mlx-lm decoder, tokenizer, packed projections and tied head."""
    root = tmp_path / "tiny"
    root.mkdir()
    _tokenizer(root)
    n = 128
    config = dict(
        model_type="llama",
        hidden_size=n,
        num_hidden_layers=getattr(request, "param", 2),
        num_attention_heads=4,
        intermediate_size=n,
        vocab_size=96,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
    )
    (root / "config.json").write_text(json.dumps(config))
    embed = "model.embed_tokens.weight"
    w, table = _table(rng, n, embed)
    meta = dict(tables={embed: table}, matrices={})
    for i in range(config["num_hidden_layers"]):
        for owner, attrs in (("self_attn", "q k v o"), ("mlp", "gate up down")):
            for attr in attrs.split():
                key = f"model.layers.{i}.{owner}.{attr}_proj.weight"
                meta["matrices"][key] = dict(bits=2, shape=[n, n])
                w[key + ".codes"] = _coded(rng, n, n, 2)
                w[key + ".scales"] = mx.full((n,), 0.04)
                w[key + ".s_in"] = _signs(rng, n)
    mx.save_safetensors(str(root / "model.safetensors"), w)
    (root / "lamq.json").write_text(json.dumps(meta))
    return root


@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_training_and_exact_reload(tiny_lamq, tmp_path, monkeypatch, capsys, fmt):
    from runtime_mlx import lora

    data = tmp_path / "train.jsonl"
    data.write_text('{"prompt":"a b ","completion":"c d c d"}\n' * 3)
    out = tmp_path / "adapter"
    trained = []

    def capture(*args, **kwargs):
        result = load_for_lora_training(*args, **kwargs)
        trained.append(result[0])
        return result

    monkeypatch.setattr(lora, "load_for_lora_training", capture)
    summary = train_lora_mlx(
        tiny_lamq,
        data,
        out,
        rank=4,
        alpha=8,
        steps=10,
        lr=0.001,
        warmup_steps=2,
        grad_accum=2,
        batch_size=2,
        mask_prompt=True,
        grad_checkpoint=fmt == "peft",
        save_format=fmt,
        dtype="float32",
        log_every=1,
        eval_every=5,
    )
    assert summary["steps"] == 10 and summary["final_loss"] < summary["initial_loss"]
    # Every update sees the same three examples, including a partial microbatch.
    losses = [float(line.split()[-1]) for line in capsys.readouterr().out.splitlines() if "  loss " in line]
    assert len(losses) == 10
    assert all(a > b for a, b in zip(losses, losses[1:] + [summary["final_loss"]]))
    assert summary["total_lora_modules"] == 14
    assert summary["trainable_params"] == 14 * 2 * 128 * 4
    assert (out / "adapter_config.json").is_file()
    if fmt == "peft":
        assert all(
            name.startswith("base_model.model.model.layers.")
            for name in lora_io.load_adapter(out).raw_names.values()
        )
    assert (out / ("adapter_model.safetensors" if fmt == "peft" else "adapters.safetensors")).is_file()
    assert json.loads((out / "training_summary.json").read_text()) == summary
    ids = mx.array([[2, 3, 4, 5]])
    expected = trained[0].eval()(ids)
    model, _ = runtime.load(tiny_lamq)
    before = model(ids)
    assert attach_adapter(model, out)["matched_matrices"] == 14
    assert mx.array_equal(model(ids), expected).item()
    assert not mx.array_equal(expected, before).item()
    detach_adapters(model)
    assert mx.array_equal(model(ids), before).item()
    if fmt == "mlx":
        # Stand in for a decoder with a precomputed single-token stage.
        model.model._lamq_fast = True
        assert mx.array_equal(load_adapters(model, str(out)).eval()(ids), expected).item()
        assert model.model._lamq_on is False
    resumed, _, _ = load_for_lora_training(tiny_lamq, rank=4, alpha=4, use_rslora=True, resume=out)
    assert mx.array_equal(resumed.eval()(ids), expected).item()


def test_last_layer_and_targets(tiny_lamq):
    model, _, meta = load_for_lora_training(
        tiny_lamq,
        target_modules=["q_proj", "mlp.up_proj"],
        num_layers=1,
        rank=4,
        alpha=5.0,
        use_rslora=True,
    )
    assert meta["scale"] == 2.5 and meta["total_lora_modules"] == 2
    assert isinstance(model.layers[0].self_attn.q_proj, LMLinear)
    assert isinstance(model.layers[-1].self_attn.q_proj, LAMQLoRALinear)
    assert isinstance(model.layers[-1].mlp.up_proj, LAMQLoRALinear)


@pytest.fixture(scope="module", params=[False, True], ids=["mixed", "fused"])
def q4_paths(tmp_path_factory, request):
    pytest.importorskip("torch")
    from tests.test_qwen4_runtime import _make_mini_qwen4_fixture

    kwargs = dict(periodic=True, expert_formats=("rtr2", "rtr3", "nvfp4r", "rtr2p5")) if request.param else {}
    paths = _make_mini_qwen4_fixture(tmp_path_factory.mktemp("q4"), **kwargs)[:2]
    for path in paths:
        _tokenizer(path)
    return paths


def test_qwen4_vjps(q4_paths, rng):
    model = Qwen4MLXModel(q4_paths[0])
    try:
        model.set_training_mode(True)
        layers = {
            lin.fmt: lin for lin in model.named_lora_targets().values() if isinstance(lin, PackedQwen4LinearMLX)
        }
        dense = PackedQwen4LinearMLX(
            "fp16", (32, 64), {"dense": mx.random.normal((32, 64)).astype(mx.float16)}, {}
        )
        dense._training_mode = True
        for lin in [dense, *layers.values()]:
            _check_vjp(lin, lin.n)
            _check_vjp(lin, lin.n, mx.float16)
        _check_vjp(model.lm_head, model.lm_head.D)
        fused = model.layers[0].mlp.shared_gu_fused
        _check_vjp(lambda x: mx.concatenate(fused(x), axis=-1), fused.n)
    finally:
        model.close()


def test_qwen4_steering_and_dense_gates(q4_paths, tmp_path, rng):
    model = Qwen4MLXModel(q4_paths[0])
    try:
        targets = model.named_lora_targets()
        key, lin = next(
            (k, v) for k, v in targets.items() if isinstance(v, PackedQwen4LinearMLX) and v.lora_A is not None
        )
        x = mx.random.normal((1, 5, lin.n))
        ids = mx.array([[3, 9, 2, 5, 6]])
        before, logits = lin(x), model(ids)
        a, b, scale = _pair(rng, lin.m, lin.n)
        attach_adapter(model, _save(tmp_path / "zero", "mlx", {key: (a, b * 0, scale)}))
        assert mx.array_equal(model(ids), logits).item()
        peft = _save(tmp_path / "a", "peft", {key: (a, b, 2.0)})
        mlx = _save(tmp_path / "b", "mlx", {key: (a, b, 1.0)})
        attach_adapter(model, [peft, f"{mlx}:-0.25"])
        expected = before + 1.75 * ((x @ mx.array(a).T) @ mx.array(b).T)
        np.testing.assert_allclose(lin(x), expected, atol=1e-6)
        for name in ("in_proj_a", "in_proj_b"):
            slot = f"layers.0.linear_attn.{name}"
            w, _ = targets[slot]
            aa, bb, _ = _pair(rng, *w.shape)
            attach_adapter(model, _save(tmp_path / name, "peft", {slot: (aa, bb, 128.0)}))
            assert mx.array_equal(before, lin(x)).item()
            assert not mx.array_equal(logits, model(ids)).item()
        detach_adapters(model)
        assert mx.array_equal(logits, model(ids)).item()
    finally:
        model.close()


def test_qwen4_adapter_swap_after_decode(q4_paths, tmp_path, rng):
    model = Qwen4MLXModel(q4_paths[0])
    try:
        cache = model.make_cache()
        cache.materialize(model(mx.array([[3, 9, 2]]), cache=cache))
        prefix = cache.clone_state()

        def decode():
            # Hold the prefix fixed so only the single-token step can change.
            cache.restore_state(prefix)
            logits = model(mx.array([[5]]), cache=cache)
            cache.materialize(logits)
            return logits

        before = decode()
        name = "layers.0.linear_attn.out_proj"
        lin = model.named_lora_targets()[name]
        a, b, _ = _pair(rng, lin.m, lin.n)
        path = _save(tmp_path / "decode", "peft", {name: (a, b, 128.0)})
        attach_adapter(model, path)
        assert not mx.array_equal(decode(), before).item()
        detach_adapters(model)
        assert mx.array_equal(decode(), before).item()
    finally:
        model.close()


def test_qwen4_fused_kv_adapters(q4_paths, tmp_path, rng):
    model = Qwen4MLXModel(q4_paths[0])
    try:
        # The 14 GB pack stores the key and value matrices together in FP16.
        layer = model.layers[-1]
        m, n = layer.k_proj.m, layer.k_proj.n
        layer.kv_weight = (mx.random.normal((2 * m, n)) * 0.04).astype(mx.float16)
        layer.k_proj, layer.v_proj = [
            PackedQwen4LinearMLX("fp16", (m, n), {"dense": w}, {})
            for w in mx.split(layer.kv_weight, 2)
        ]
        ids = mx.array([[3, 9, 2, 5, 6]])
        before = model(ids)
        for proj in ("k_proj", "v_proj"):
            name = f"layers.{layer.layer_idx}.self_attn.{proj}"
            a, b, _ = _pair(rng, m, n)
            attach_adapter(model, _save(tmp_path / proj, "peft", {name: (a, b, 128.0)}))
            assert not mx.array_equal(model(ids), before).item()
        detach_adapters(model)
        assert mx.array_equal(model(ids), before).item()
    finally:
        model.close()


@pytest.mark.parametrize("split", [False, True])
def test_qwen4_train(q4_paths, split, rng):
    from runtime_mlx.lora import _checkpoint_layers

    model, _, meta = load_for_lora_training(q4_paths[split], rank=3, alpha=1.8)
    try:
        assert meta["total_lora_modules"] > 20
        if split:
            _checkpoint_layers(model)
        ids = mx.array([[11, 23, 7, 14, 4, 29, 17, 2, 3, 1]])

        def loss():
            return nn.losses.cross_entropy(model(ids[:, :-1]), ids[:, 1:], reduction="mean")

        loss0, grad = nn.value_and_grad(model, loss)()
        mx.eval(loss0, grad)
        for name, layer in model.adapters.items():
            d = grad["adapters"][name]["lora_b"]
            assert 0 < mx.linalg.norm(d).item() < float("inf"), name
            layer.lora_b = layer.lora_b - 0.5 * d
        assert loss().item() < loss0.item()
    finally:
        model.base.close()


def test_q4_q8_and_two_sided_fused():
    from runtime_mlx.qwen4.model import FusedDenseStageMLX, Qwen4Config, Qwen4GatedResidualMLX, build_fast_luts

    mx.random.seed(42)
    n = 256
    luts = {"lm8": mx.linspace(-1, 1, 256)}
    fast = build_fast_luts(luts)

    def packed():
        return {
            "codes": mx.random.randint(0, 256, (n, n)).astype(mx.uint8),
            "scales": mx.full((n,), 0.06, mx.float16),
            "s_in": mx.sign(mx.random.normal((n,))),
            "s_out": mx.sign(mx.random.normal((n,))),
        }

    linears = [
        PackedQwen4LinearMLX("lm8", (n, n), packed(), luts, fast, row_scale=mx.random.normal((n,)))
        for _ in range(2)
    ]
    for lin in linears:
        lin._training_mode = True
    fused = FusedDenseStageMLX(linears, fast)
    assert fused.all_same_m_rot
    _check_vjp(lambda x: mx.concatenate(fused(x), axis=-1), n)
    # Real-size threshold for the repacked hyper-connection path.
    prefix = "model.language_model.layers.0.attn_hyper_connection"
    cfg = Qwen4Config(hidden_size=64, hc_count=4)
    names = ["attn_hyper_connection.input_mix_weight_" + s for s in ("down", "up")]
    tensors = {f"lin.{name}.{k}": v for name in names for k, v in packed().items()}
    meta = {"linears": {name: {"fmt": "lm8", "shape": (n, n)} for name in names}}
    steering = {
        prefix + ".hc_norm.weight": mx.zeros((n,)),
        prefix + ".block_inject_weight.weight": mx.random.normal((4, n)),
    }
    hc = Qwen4GatedResidualMLX(prefix, 0, tensors, meta, steering, luts, fast, cfg)
    assert hc._fast_q8
    x = mx.random.normal((1, 2, n)).astype(mx.bfloat16)
    y, _, inj = hc(x)
    for lin in (hc.down, hc.up):
        lin._training_mode = True
        lin.train_lora = LAMQLoRALinear(lin, 2, 0.25)

    def loss(a, b):
        hc.down.train_lora.lora_b = a
        hc.up.train_lora.lora_b = b
        return hc(x)[0].sum()

    da, db = mx.grad(loss, argnums=(0, 1))(hc.down.train_lora.lora_b, hc.up.train_lora.lora_b)
    dx = mx.grad(lambda t: hc(t)[0].sum())(x)
    for g in (da, db, dx):
        assert 0 < mx.linalg.norm(g).item() < float("inf")
    hc.down.user_loras = [(mx.ones((1, n)), mx.ones((n, 1)), 1.0)]
    y2, _, inj2 = hc(x)
    assert mx.array_equal(inj, inj2).item()
    assert not mx.array_equal(y, y2).item()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_q4_active_expert_grad(monkeypatch, checkpoint):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tests"))
    from test_qwen4_mlx_moe_memory import _routed_layer

    mx.random.seed(101)
    moe, weights, signs, router = _routed_layer(256)
    moe._training_mode = True
    for lin in (moe.shared_gate, moe.shared_up, moe.shared_down):
        lin._training_mode = True
    # Alternate between the two disjoint groups of eight experts. Keep the
    # selected probabilities nonuniform and differentiable.
    x = mx.random.normal((1, 9, 256)) * 0.05
    x[:, :, 1] = mx.where(mx.arange(9) % 2 == 0, 1.0, -1.0)
    g = mx.random.normal(x.shape)
    active = []
    read = moe._expert_weights

    def fetch(e):
        active.append(e)
        return read(e)

    monkeypatch.setattr(moe, "_expert_weights", fetch)
    run = mx.checkpoint(moe) if checkpoint else moe
    actual = mx.grad(lambda z: (run(z) * g).sum())(x)
    assert sorted(active) == list(range(16))

    def dense(z):
        z = z[0]
        top = mx.softmax(z @ mx.array(router).T, axis=-1)
        xr = mx.hadamard_transform(z)
        gu = xr @ mx.array(weights["gu"]).swapaxes(1, 2)
        mid = nn.silu(gu[:, :, :256]) * gu[:, :, 256:]
        dn = mx.hadamard_transform(mid * mx.array(signs)[:, None]) @ mx.array(weights["dn"]).swapaxes(1, 2)
        sh = nn.silu(32 * z[:, 0]) * z[:, 0]
        out = (dn * top.T[..., None]).sum(0)
        out = out.at[:, 0].add(sh)
        return (out * g[0]).sum()

    expected = mx.grad(dense)(x)
    err = (mx.linalg.norm(actual - expected) / mx.linalg.norm(expected)).item()
    assert err < 0.02


def _turbo4_fixture(rng, rows=64, cols=256):
    q = rng.integers(0, 16, (rows, cols), dtype=np.uint8)
    scales = rng.uniform(0.002, 0.02, (rows, cols // 128)).astype(np.float16)
    signs = rng.choice([-1.0, 1.0], cols).astype("f")
    packed = q[:, ::2] | (q[:, 1::2] << 4)
    dense = (q.astype("f") - 8.0) * np.repeat(scales, 128, axis=1)
    return packed, scales, mx.array(signs), dense


def test_turbo4_linear_vjp(rng):
    q, s, signs, w = _turbo4_fixture(rng)
    layer = Turbo4LinearMLX(pack_mlx_qmv(q, s), signs)
    assert layer.weight.dtype == mx.uint32 and not layer.trainable_parameters()
    assert layer.to_lora().lora_a.shape == (256, 8)
    _check_vjp(layer, 256)
    _check_vjp(layer, 256, mx.float16)
    x = mx.random.normal((3, 256))
    rot = np.kron(np.eye(2), lamq._sylvester(128) / np.sqrt(128)) * np.asarray(signs)
    np.testing.assert_allclose(np.array(layer(x)), np.array(x) @ (w @ rot).T, atol=2e-3)


def _turbo4_adapter(weights):
    return lora_io.LoadedAdapter(weights, "peft", {}, "synthetic", {}, 1.0)


def test_turbo4_prerotation_and_swap():
    # Two adjacent 32-row slices in the real QKVZBA layout with a tiny input width.
    rng = np.random.default_rng(888)
    q, s, signs, _ = _turbo4_fixture(rng, 12352)
    engine = Turbo4MLXEngine.__new__(Turbo4MLXEngine)
    engine.use_hw_i4 = False
    rec = dict(
        idx=0,
        is_fa=False,
        W_qkvzba=pack_mlx_qmv(q, s),
        rht_attn_in=signs,
        rht_mlp_in=signs,
        rht_mlp_down=signs,
        rht_attn_out=signs,
    )
    engine.layers = [rec]
    engine.clear_adapters()
    x = rng.standard_normal((3, 256)).astype("f")
    h = block128_rht_mx(mx.array(x), signs)

    def project():
        return np.asarray(engine._mm_target(h, rec, "W_qkvzba", splits=1, T_tile=16))

    base = project()
    a = rng.normal(0, 0.1, (4, 256)).astype("f")
    b = rng.normal(0, 0.2, (32, 4)).astype("f")
    name = "layers.0.linear_attn.in_proj_b"
    other = "layers.0.linear_attn.in_proj_a"
    engine.attach_adapter([_turbo4_adapter({name: (a, np.zeros_like(b), 1.0)})])
    np.testing.assert_array_equal(project(), base)
    stats = engine.attach_adapter(
        [_turbo4_adapter({name: (a, b, 1.0), other: (a, b, 2.0)}), _turbo4_adapter({name: (a, b, -0.25)})]
    )
    assert stats["matched_matrices"] == 3
    expected = base.copy()
    delta = (x @ a.T) @ b.T
    expected[:, 12288:12320] += 0.75 * delta
    expected[:, 12320:] += 2 * delta
    np.testing.assert_allclose(project(), expected, atol=4e-6)
    with pytest.raises(ValueError):
        engine.attach_adapter([_turbo4_adapter({name: (a, b[:-1], 1.0)})])
    np.testing.assert_allclose(project(), expected, atol=4e-6)
    engine.attach_adapter([_turbo4_adapter({other: (a, b, 2.0)})])
    np.testing.assert_array_equal(project()[:, :12320], base[:, :12320])
    engine.clear_adapters()
    np.testing.assert_array_equal(project(), base)


@pytest.mark.skipif(not has_metal4_mpp(), reason="Metal 4 INT4 required")
def test_turbo4_metal_split_and_token_parity():
    rng = np.random.default_rng(27)
    q, s, signs, _ = _turbo4_fixture(rng, 2560, 1024)
    engine = Turbo4MLXEngine.__new__(Turbo4MLXEngine)
    engine.use_hw_i4 = True
    rec = dict(
        idx=3,
        is_fa=True,
        W_o=engine._pack_target(q, s),
        rht_attn_in=signs,
        rht_mlp_in=signs,
        rht_mlp_down=signs,
        rht_attn_out=signs,
    )
    engine.layers = [rec]
    engine.clear_adapters()
    x = mx.array(rng.standard_normal((32, 1024)).astype("f"))
    h = block128_rht_mx(x, signs).astype(mx.float16)

    def project(n):
        return engine._mm_target(h[:n], rec, "W_o", splits=8, T_tile=max(n, 16))

    base = np.asarray(project(32))
    a = rng.normal(0, 0.02, (8, 1024)).astype("f")
    b = rng.normal(0, 0.1, (2560, 8)).astype("f")
    engine.attach_adapter([_turbo4_adapter({"layers.3.self_attn.o_proj": (a, b, 0.7)})])
    y = np.asarray(project(32))
    np.testing.assert_array_equal(y[:, :16], np.asarray(project(16)))
    np.testing.assert_array_equal(y[:, :1], np.asarray(project(1)))
    # Only the first partial receives the delta. Account for half precision rounding
    # of that partial and of the already-rotated activation entering the kernel.
    np.testing.assert_array_equal(y[1:], base[1:])
    expected = base[0].astype("f") + 0.7 * (np.asarray(x) @ a.T) @ b.T
    np.testing.assert_allclose(y[0].astype("f"), expected, rtol=5e-4, atol=3e-4)


def test_turbo4_native_tuner():
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from runtime_mlx.lora import LAMQLoRALinear

    rng = np.random.default_rng(30)
    q, s, signs, _ = _turbo4_fixture(rng)
    frozen = Turbo4LinearMLX(pack_mlx_qmv(q, s), signs)
    model = nn.Module()
    model.layers = [nn.Module()]
    model.layers[0].proj = frozen
    model.freeze()
    linear_to_lora_layers(model, 1, {"rank": 4, "scale": 2.0, "dropout": 0.0})
    wrapped = model.layers[0].proj
    assert isinstance(wrapped, LAMQLoRALinear)
    x = mx.array(rng.standard_normal((3, 256)).astype("f"))
    assert mx.array_equal(wrapped(x), frozen(x)).item()
    wrapped.lora_b = mx.array(rng.standard_normal((4, 64)).astype("f"))
    loss, grad = nn.value_and_grad(model, lambda: mx.mean(wrapped(x) ** 2))()
    assert mx.isfinite(loss).item()
    flat = dict(tree_flatten(grad))
    assert set(flat) == {"layers.0.proj.lora_a", "layers.0.proj.lora_b"}
    for v in flat.values():
        assert mx.isfinite(v).all().item() and mx.linalg.norm(v).item() > 0


def test_turbo4_qmv_token_parity():
    rng = np.random.default_rng(15)
    q, s, signs, _ = _turbo4_fixture(rng, 2560, 1024)
    engine = Turbo4MLXEngine.__new__(Turbo4MLXEngine)
    engine.use_hw_i4 = False
    rec = dict(
        idx=3,
        is_fa=True,
        W_o=engine._pack_target(q, s),
        rht_attn_in=signs,
        rht_mlp_in=signs,
        rht_mlp_down=signs,
        rht_attn_out=signs,
    )
    engine.layers = [rec]
    a = rng.normal(0, 0.02, (8, 1024)).astype("f")
    b = rng.normal(0, 0.1, (2560, 8)).astype("f")
    engine.attach_adapter([_turbo4_adapter({"layers.3.self_attn.o_proj": (a, b, 0.7)})])
    h = mx.array(rng.standard_normal((32, 1024)).astype(np.float16))

    def project(n):
        return engine._mm_target(h[:n], rec, "W_o", splits=1, T_tile=max(16, n))

    y = project(32)
    assert mx.array_equal(y[:16], project(16)).item()
    assert mx.array_equal(y[:1], project(1)).item()


@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_inkling_projections_and_aliases(tmp_path, rng, fmt):
    from runtime_mlx.inkling.model import Inkling2LoopPackedMLX, Inkling2MLXModel
    from runtime_mlx.test_inkling import build_mini_packed_dir

    build_mini_packed_dir(tmp_path)
    model = Inkling2MLXModel(Inkling2LoopPackedMLX(tmp_path))
    layer = model.layers[2]  # visited three times
    names = dict(
        q_lin="q_proj",
        k_lin="k_proj.linear",
        v_lin="v_proj",
        rel_lin="relative_position_bias.linear",
        o_gate="o_proj.gate_proj",
        o_lin="o_proj",
    )
    keys = {attr: f"layers.2.self_attn.{name}" for attr, name in names.items()}
    weights = {key: _pair(rng, getattr(layer, attr).m, getattr(layer, attr).n) for attr, key in keys.items()}
    ids = mx.array([[5, 19, 42, 128, 301]])
    x = mx.random.normal((1, 3, 256))
    unadapted = {attr: getattr(layer, attr)(x) for attr in keys}
    base = model(ids)
    zeros = {key: (a, b * 0, s) for key, (a, b, s) in weights.items()}
    attach_adapter(model, _save(tmp_path / "zero", fmt, zeros))
    assert mx.array_equal(model(ids), base).item()
    stats = attach_adapter(model, _save(tmp_path / "nonzero", fmt, weights))
    assert stats["matched_matrices"] == 6
    for attr, key in keys.items():
        a, b, s = weights[key]
        expected = unadapted[attr] + s * ((x @ mx.array(a.T)) @ mx.array(b.T))
        np.testing.assert_allclose(getattr(layer, attr)(x), expected, atol=1e-6)
    assert not mx.array_equal(model(ids), base).item()
    detach_adapters(model)
    assert mx.array_equal(model(ids), base).item()


def test_native_compiled_training(tiny_lamq, tmp_path):
    import mlx.optimizers as optim
    from mlx_lm.tuner.trainer import TrainingArgs, train

    model, _ = runtime.load(tiny_lamq, fastpath=False)
    model.freeze()
    linear_to_lora_layers(
        model, 1, dict(rank=4, scale=2.0, dropout=0.0, keys=["self_attn.q_proj", "mlp.down_proj"])
    )
    path = tmp_path / "adapters.safetensors"
    args = TrainingArgs(iters=2, batch_size=1, max_seq_length=32, adapter_file=str(path))
    train(model, optim.AdamW(learning_rate=0.001), [([2, 3, 4, 5] * 5, 0)], args=args)
    weights = mx.load(str(path))
    assert len(weights) == 4
    assert all(mx.any(w != 0).item() for w in weights.values())


def test_checkpoint_replays_dropout_and_preserves_rng(tiny_lamq):
    from runtime_mlx.lora import _checkpoint_layers

    def gradients(checkpointed):
        mx.random.seed(72)
        model, _, _ = load_for_lora_training(tiny_lamq, rank=4, dropout=0.25)
        for mod in model.modules():
            if isinstance(mod, LAMQLoRALinear):
                mod.lora_b = 0.05 * mx.random.normal(mod.lora_b.shape)
        if checkpointed:
            _checkpoint_layers(model, dropout=0.25)
        ids = mx.array([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
        loss, grad = nn.value_and_grad(model, lambda: mx.mean(model(ids).astype(mx.float32) ** 2))()
        values = [loss, *[g for _, g in tree_flatten(grad)], mx.random.normal((8,))]
        mx.eval(values)
        return values

    for before, after in zip(gradients(False), gradients(True), strict=True):
        assert mx.array_equal(before, after).item()


def _adapter_gradients(model):
    ids = mx.array([[11, 23, 7, 14, 4, 29, 17, 2, 3, 1, 5, 19]])
    def loss():
        return nn.losses.cross_entropy(model(ids[:, :-1]).astype(mx.float32), ids[:, 1:], reduction="mean")
    val, grads = nn.value_and_grad(model, loss)()
    flat = {k.replace(".layer.", "."): v for k, v in tree_flatten(grads)}
    mx.eval(val, flat)
    return {"loss": val, **flat}


def _assert_gradients(before, after):
    assert before.keys() == after.keys()
    for name, expected in before.items():
        np.testing.assert_allclose(after[name], expected, rtol=0, atol=1e-5, err_msg=name)


@pytest.mark.parametrize("tiny_lamq", [4], indirect=True)
def test_frozen_prefix_gradients(tiny_lamq, monkeypatch):
    from runtime_mlx import lora

    def run():
        mx.random.seed(77)
        model, _, meta = load_for_lora_training(tiny_lamq, num_layers=2, rank=4)
        assert meta["total_lora_modules"] == 14
        for mod in model.modules():
            if isinstance(mod, LAMQLoRALinear):
                mod.lora_b = 0.01 * mx.random.normal(mod.lora_b.shape)
        lora._checkpoint_layers(model)
        return _adapter_gradients(model)

    actual = run()
    monkeypatch.setattr(lora, "_prepare_layers", lambda m, first: setattr(m, "_first_trainable", 0))
    expected = run()
    assert len(actual) == 29
    _assert_gradients(expected, actual)


@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_qwen4_checkpoint_and_prefix_gradients(q4_paths, dropout):
    from runtime_mlx.lora import _checkpoint_layers

    mx.random.seed(77)
    model, _, meta = load_for_lora_training(q4_paths[0], rank=4, num_layers=2, dropout=dropout)
    try:
        for mod in model.adapters.values():
            mod.lora_b = 0.01 * mx.random.normal(mod.lora_b.shape)
        assert model.base._first_trainable == 2
        def run():
            mx.random.seed(465)
            values = _adapter_gradients(model)
            assert len(values) == 1 + 2 * meta["total_lora_modules"]
            values["next random numbers"] = mx.random.normal((8,))
            return values
        model.base.set_training_mode(True)
        expected = run()
        model.base.set_training_mode(True, 2)
        _assert_gradients(expected, run())
        _checkpoint_layers(model, dropout)
        _assert_gradients(expected, run())
    finally:
        model.base.close()


def test_qwen4_untargeted_checkpoint_layer(q4_paths):
    from runtime_mlx.lora import _checkpoint_layers

    model, _, _ = load_for_lora_training(q4_paths[0], rank=4, target_modules=["layers.2.linear_attn.in_proj_qkv"])
    try:
        expected = _adapter_gradients(model)
        _checkpoint_layers(model)
        _assert_gradients(expected, _adapter_gradients(model))
    finally:
        model.base.close()


def test_training_memory_restored_on_error(monkeypatch):
    from runtime_mlx.lora import _training_memory

    limits = {"wired": 123, "cache": 456}

    def setter(key):
        def update(value):
            previous, limits[key] = limits[key], value
            return previous
        return update

    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 128 << 30, "max_recommended_working_set_size": 96 << 30})
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx, "set_wired_limit", setter("wired"))
    monkeypatch.setattr(mx, "set_cache_limit", setter("cache"))
    with pytest.raises(RuntimeError, match="interrupted"):
        with _training_memory():
            assert 0 < limits["cache"] < limits["wired"] < 64 << 30
            raise RuntimeError("interrupted")
    assert limits == {"wired": 123, "cache": 456}


def test_stage_decodes_only_the_requested_groups(rng, monkeypatch):
    n = 512
    first, _ = scalar_group(rng, n, n, 2, rng.permutation(n))
    groups = []
    for rows, make in zip(np.split(rng.permutation(n), 2), (trellis_group, scalar_group)):
        group, _ = make(rng, len(rows), n, 2, rows)
        groups.append(group)
    stage = fast.Stage(n, np.array(_signs(rng, n)), [("q_proj", n, [first]), ("v_proj", n, groups)])
    calls = []
    dense = stage.product.dense

    def record(*args, **kwargs):
        w = dense(*args, **kwargs)
        calls.append(w.shape)
        return w

    x = mx.random.normal((1, 7, n))
    ref = stage.forward_diff(x)[..., n:]
    monkeypatch.setattr(stage.product, "dense", record)
    y, (gx,) = mx.vjp(fast.StageLinear(stage, "v_proj"), [x], [mx.ones_like(x)])
    mx.eval(gx)
    assert calls == [(n, n), (n, n)]
    assert mx.array_equal(y[0], ref).item()
