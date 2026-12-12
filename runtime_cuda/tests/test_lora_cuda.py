"""Compressed PyTorch products, native engines, and adapter interchange."""

import json
import os
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

import compiler_artifact as artifact
from runtime_cuda.lamq_torch import _rotate


def hadamard(n: int) -> torch.Tensor:
    return _rotate(torch.eye(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64)).T
from runtime_cuda.inkling.model import (
    _effort0_router,
    _TrainL18,
    load_inkling_trainable,
)
from runtime_cuda.inkling.packed_modules import FastPackedLinear, FastPackedLMHead
from runtime_cuda.lamq_torch import (
    LAMQLinear,
    LAMQTable,
    LAMQTiedLMHead,
    OpGraphLinear,
    OpGraphTable,
    Turbo4Linear,
    _levels,
    load_lamq_torch,
    rht128_bwd,
    rht128_fwd,
)
from runtime_cuda.lora import (
    Qwen4TrainableModel,
    TorchLoRALinear,
    attach_adapter,
    attach_lora_modules,
    detach_adapters,
    train_lora_torch,
)
from runtime_cuda.qwen4.model import PackedQwen4Linear, Qwen4CUDAModel
from runtime_cuda.tests.fixture import build_mini_packed_dir
from runtime_cuda.tests.inkling_v080_fixture import (
    DENSE_FORMATS,
    linear_case,
    vocab_case,
)
from runtime_mlx import lora_io
from runtime_mlx.lora_io import LoadedAdapter


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    # Tiny matrices are dominated by thread-pool startup.
    prev = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(prev)


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


def _signs(n):
    return torch.randint(2, (n,)).float() * 2 - 1


def _codes(m, n, bits):
    return torch.from_numpy(artifact.pack_symbols(torch.randint(1 << bits, (m, n)).numpy(), bits))


def _finite_difference(op, width, device):
    x = torch.randn(1, width, device=device, dtype=torch.float64, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.shape) or t, lambda t: t):
        y = op(x)
    assert not saved, "a frozen product should save no dense activations or weights"
    v = torch.randn_like(y)
    (actual,) = torch.autograd.grad(y, x, v)
    eps = 1e-4
    with torch.no_grad():
        steps = torch.eye(width, dtype=x.dtype, device=device) * eps
        expected = (op(x + steps) - op(x - steps)) @ v.T / (2 * eps)
        max_rel_err = (actual.T - expected).abs().max() / expected.abs().max()
        assert max_rel_err.item() < 2e-2


@pytest.mark.parametrize(
    "bits,family,n,m,two_sided",
    [
        (2, "lm", 192, 48, True),
        (4, "lm", 256, 49, False),
        (2, "tr", 192, 64, True),
        (4, "lm", 192, 192, True),
        (2, "lm", 32, 13, False),
        (2, "tr", 256, 15, False),
    ],
)
def test_lamq_linear(device, bits, family, n, m, two_sided):
    codes, scales = _codes(m, n, bits), torch.rand(m).half()
    si, so = _signs(n), _signs(m) if two_sided else None
    lut = torch.randn(4096) if family == "tr" else None
    op = LAMQLinear(codes, scales, si, so, bits, lut)
    assert isinstance(op, nn.Linear) and op.weight.numel() == 0
    assert sum(p.numel() for p in op.parameters()) == 0
    levels = op.levels.clone()
    for cast in (op.half, op.bfloat16, op.float):
        cast()
        assert torch.equal(op.levels, levels) and torch.equal(op.scales, scales)
        assert op.scales.dtype == torch.float16 and op.s_in.dtype == op.levels.dtype == torch.float32
    unpack = artifact.unpack_trellis if lut is not None else artifact.unpack_symbols
    w = levels[unpack(codes.numpy(), bits, n).astype("int64")] * scales[:, None]
    ref = w @ (hadamard(n).float() * si)
    if two_sided:
        ref = (hadamard(m).float() * so).T @ ref
    op.to(device)
    x = torch.randn(2, 3, n, device=device)
    torch.testing.assert_close(op(x), F.linear(x, ref.to(device)), atol=6e-5, rtol=1e-5)
    _finite_difference(op, n, device)
    op.cpu()
    assert all(t.device.type == "cpu" for t in op.buffers())


@pytest.mark.parametrize("bits", range(1, 9))
def test_lamq_scalar_bits_and_padding(bits):
    n, m = 48, 3
    symbols = torch.randint(1 << bits, (m, n))
    codes = torch.from_numpy(artifact.pack_symbols(symbols.numpy(), bits))
    op = LAMQLinear(codes, torch.ones(m), torch.ones(n), bits=bits)
    torch.testing.assert_close(op(hadamard(n).float()).T, _levels(bits)[symbols])


def _table_data(n, block):
    slices = n // block
    data = {"trellis.k2": torch.randn(4096)}
    meta = {"shape": [12, n], "block": block, "buckets": []}
    order = torch.randperm(12)
    for i, family in enumerate(["dense", "lm", "tr"]):
        prefix = f"t.b{i}."
        data[prefix + "rows"] = order[4 * i : 4 * i + 4]
        if family == "dense":
            data[prefix + "dense"] = torch.randn(4, n).bfloat16()
            meta["buckets"].append({"kind": family, "rows": 4})
        else:
            data[prefix + "codes"] = _codes(4, n, 2)
            data[prefix + "signs"] = _signs(n).reshape(slices, block)
            data[prefix + "scales"] = torch.rand(4, slices).half()
            meta["buckets"].append({"kind": "lm", "family": family, "bits": 2, "rows": 4, "slices": slices})
    return data, meta


@pytest.mark.parametrize("block", [192, 64])
def test_tied_and_sliced_tables(block, device):
    data, meta = _table_data(192, block)
    table = LAMQTable(data, "t", meta, embed_scale=3.5).to(device)
    head = LAMQTiedLMHead(table)
    ids = torch.arange(12, device=device).reshape(2, 6)
    w = table(ids).flatten(0, 1) / 3.5
    assert table(ids).shape == (2, 6, 192)
    torch.testing.assert_close(w[data["t.b0.rows"]], data["t.b0.dense"].float().to(device))
    x = torch.randn(2, 3, 192, device=device)
    torch.testing.assert_close(head(x), F.linear(x, w), atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(head.weight[2:8], w[2:8])
    torch.testing.assert_close(x[0] @ head.weight.t(), head(x[0]))
    torch.testing.assert_close(head(x[0]) @ head.weight, head(x[0]) @ w, atol=1e-4, rtol=2e-5)
    _finite_difference(head, 192, device)


def _mixed(n=192):
    arrays = {"signs": _signs(n).numpy()}
    meta = {"shape": [12, n], "kind": "grouped", "signs": "signs", "groups": []}
    order = torch.randperm(12)
    for i, (kind, bits) in enumerate([("trellis", 2), ("trellis", 3), ("scalar", 5)]):
        k = f"g{i}"
        meta["groups"].append(dict(key=k, bits=bits, kind=kind, columns=n, padded_columns=n, state_bits=12))
        arrays[k + ".rows"] = order[i * 4 : i * 4 + 4].numpy().astype("uint32")
        arrays[k + ".codes"] = _codes(4, n, bits).numpy()
        arrays[k + ".table"] = torch.randn(4096 if kind == "trellis" else 1 << bits).numpy()
        arrays[k + ".scales"] = torch.rand(4).numpy()
    return arrays, meta


def test_opgraph_mixed(device):
    arrays, meta = _mixed()
    w = torch.from_numpy(artifact.decode_rotated(arrays, meta))
    w = w @ (hadamard(192).float() * torch.from_numpy(arrays["signs"]))
    op = OpGraphLinear(arrays, meta).to(device)
    x = torch.randn(1, 4, 192, device=device)
    torch.testing.assert_close(op(x), F.linear(x, w.to(device)), atol=3e-5, rtol=1e-5)
    _finite_difference(op, 192, device)
    arrays["tokens"] = np.arange(12)[::-1].copy()
    table = OpGraphTable(arrays, {"shape": meta["shape"], "buckets": [{"rows": "tokens", "matrix": meta}]}).to(device)
    torch.testing.assert_close(table(torch.arange(12, device=device)), w.flip(0).to(device))
    torch.testing.assert_close(table.as_linear(x), op(x).flip(-1))
    _finite_difference(table.as_linear, 192, device)


def test_turbo4_linear(device):
    m, n = 16, 256
    q = torch.randint(256, (m, n // 2), device=device, dtype=torch.uint8)
    s, signs = torch.rand(m, 2, device=device).bfloat16(), _signs(n).to(device)
    layer = Turbo4Linear(q, s, signs)
    x = torch.randn(2, 3, n, device=device)
    h = hadamard(128).float().to(device)
    xr = ((x * signs).reshape(-1, 128) @ h).reshape_as(x)
    w = torch.empty(m, n, device=device)
    w[:, 0::2], w[:, 1::2] = (q % 16).float() - 8, (q // 16).float() - 8
    w *= s.repeat_interleave(128, 1)
    torch.testing.assert_close(layer(x), F.linear(xr, w), atol=1e-4, rtol=2e-5)
    torch.testing.assert_close(rht128_bwd(rht128_fwd(x, signs), signs), x)
    _finite_difference(layer, n, device)


def _tiny_model(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    path.mkdir()
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{f"w{i}": i + 3 for i in range(29)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.save_pretrained(path)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        attention_bias=True,
        max_position_embeddings=128,
    )
    cfg.save_pretrained(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        dense = LlamaForCausalLM(cfg).state_dict()
        dense.pop("lm_head.weight")
        meta = {"format": "lamq-1", "matrices": {}, "tables": {}}
        for key in list(dense):
            if key.endswith("_proj.weight"):
                m, n = dense.pop(key).shape
                meta["matrices"][key] = {"shape": [m, n], "bits": 4, "out_rot": False}
                dense[key + ".codes"] = _codes(m, n, 4).view(torch.int32)
                dense[key + ".scales"] = torch.full((m,), 0.025, dtype=torch.float16)
                dense[key + ".s_in"] = _signs(n).to(torch.int8)
        key = "model.embed_tokens.weight"
        dense.pop(key)
        meta["tables"][key] = {"shape": [32, 32], "block": None, "buckets": [{"kind": "lm", "bits": 4, "rows": 32}]}
        dense[key + ".b0.rows"] = torch.randperm(32)
        dense[key + ".b0.codes"] = _codes(32, 32, 4).view(torch.int32)
        dense[key + ".b0.signs"] = _signs(32).to(torch.int8)
        dense[key + ".b0.scales"] = torch.full((32, 1), 0.05, dtype=torch.float16)
    save_file(dense, path / "model.safetensors")
    (path / "lamq.json").write_text(json.dumps(meta))
    return path


@pytest.fixture
def tiny(tmp_path):
    return _tiny_model(tmp_path / "base")


def _load(path, **kwargs):
    model, _ = load_lamq_torch(path, device="cpu", dtype=torch.float32, **kwargs)
    assert not any(t.is_meta for t in [*model.parameters(), *model.buffers()])
    assert all(not p.requires_grad for p in model.parameters())
    return model


def _require_peft():
    if find_spec("peft") is None:
        pytest.skip("PEFT is not installed")
    import peft

    return peft


def test_peft_round_trip(tiny, tmp_path):
    peft = _require_peft()
    base = _load(tiny)
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    expected = base(ids).logits
    cfg = peft.LoraConfig(target_modules=["q_proj", "v_proj"], r=3, lora_alpha=7, task_type="CAUSAL_LM")
    model = peft.get_peft_model(base, cfg)
    assert torch.equal(model(ids).logits, expected)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.02)
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    opt.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    trained = model.eval()(ids).logits
    assert not torch.equal(trained, expected)
    out = tmp_path / "peft"
    model.save_pretrained(out)
    adapter = lora_io.load_adapter(out)
    assert len(adapter.weights) == 4
    reloaded = peft.PeftModel.from_pretrained(_load(tiny), out)
    torch.testing.assert_close(reloaded(ids).logits, trained)
    torch.testing.assert_close(_load(tiny, adapter=out)(ids).logits, trained, atol=1e-6, rtol=1e-5)


def test_train_reload(tiny, tmp_path, monkeypatch):
    data = tmp_path / "train.jsonl"
    data.write_text('{"prompt":"w0 w1 ","completion":"w2 w3 w4 w5"}\n' * 4)
    output = tmp_path / "saved"
    # Capture the final evaluation of the actual trained instance before serialization.
    import runtime_cuda.lora as lora

    real_load = lora._load_training_model
    seen = []

    def traced(*args, **kwargs):
        model, tok = real_load(*args, **kwargs)
        seen.append(model)
        return model, tok

    monkeypatch.setattr(lora, "_load_training_model", traced)
    stats = train_lora_torch(
        tiny,
        data,
        output,
        device="cpu",
        steps=8,
        batch_size=2,
        grad_accum=2,
        grad_checkpoint=True,
        mask_prompt=True,
        target_modules=["q_proj", "v_proj"],
        rank=4,
        alpha=8,
        lr=0.01,
        warmup_steps=2,
        dtype="float32",
        num_layers=1,
    )
    assert stats["steps"] == 8 and stats["initial_loss"] > stats["final_loss"]
    assert stats["trainable_params"] == 4 * (32 + 32 + 32 + 16)
    trained = seen[0]
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 1]])
    expected = trained(ids).logits
    model = _load(tiny)
    base = model(ids).logits
    attach_adapter(model, [str(output) + ":0.3", str(output) + ":0.7"])
    torch.testing.assert_close(model(ids).logits, expected, atol=1e-6, rtol=1e-5)
    detach_adapters(model)
    assert torch.equal(model(ids).logits, base)
    attach_lora_modules(model, r=4, lora_alpha=8, resume=output)
    torch.testing.assert_close(model(ids).logits, expected)
    assert sum(isinstance(m, TorchLoRALinear) for m in model.modules()) == 2
    if find_spec("peft"):
        from peft import PeftModel

        torch.testing.assert_close(PeftModel.from_pretrained(_load(tiny), output)(ids).logits, expected)


def test_qwen_wrapper(qwen_packs):

    with closing(Qwen4CUDAModel(qwen_packs[0], device="cpu")) as engine:
        model = Qwen4TrainableModel(engine)
        ids = torch.arange(6).reshape(1, 6)
        info = attach_lora_modules(model, r=2, target_modules=["q_proj", "in_proj_qkv"])
        assert info["total_lora_modules"] == len(engine.layers)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model(ids, labels=ids).loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def _native_adapter(weights):
    return LoadedAdapter(weights, "peft", {}, "test", {k: k for k in weights}, 1.0)


def _native_pair(n, m, seed, scale=0.5):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 0.05, (3, n)).astype("f"), rng.normal(0, 0.2, (m, 3)).astype("f"), scale)


def _native_delta(x, pair):
    a, b, scale = pair
    return ((x.float() @ torch.from_numpy(a).T) @ torch.from_numpy(b).T) * scale


def _inkling_linear(fmt, seed=41, out_rot=True, n=128, m=32, device="cpu"):
    meta, arrays, luts, x, y = linear_case(fmt, n=n, m=m, seed=seed, out_rot=out_rot)
    tables = {k: torch.as_tensor(v, device=device) for k, v in luts.items()}
    return (
        FastPackedLinear(meta, arrays, tables, device),
        torch.tensor(x, device=device),
        torch.tensor(y, device=device),
    )


@pytest.mark.parametrize("fmt", DENSE_FORMATS)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_native_inkling_fast_linear(fmt, device):
    layer, x, expected = _inkling_linear(fmt, device=device)
    for tokens in (1, 8):
        actual = layer(x[:tokens])
        torch.testing.assert_close(actual, expected[:tokens], atol=1e-4, rtol=0)
    x = x[:6].reshape(2, 3, -1).bfloat16()
    base = layer(x)
    a = torch.linspace(-0.05, 0.05, 3 * 128, device=device).reshape(3, 128)
    b = torch.zeros(32, 3, device=device)
    layer.user_loras.append((a, b))
    assert torch.equal(layer(x), base)
    b.fill_(0.25)
    torch.testing.assert_close(layer(x), base + (x.float() @ a.T @ b.T).to(x.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("fmt,rot", [("lm5", True), ("rtr2p5", True), ("ht2", False)])
def test_native_inkling_adapter_gradients(fmt, rot):
    # The non-symmetric Hadamard factors make a reversed rotation visible.
    from runtime_cuda.inkling.reference import PackedLinear

    meta, arrays, luts, xs, _ = linear_case(fmt, n=192, m=48, out_rot=rot)
    layer = FastPackedLinear(meta, arrays, {k: torch.from_numpy(v) for k, v in luts.items()}, "cpu")
    ref = PackedLinear(meta, arrays, luts, "cpu")
    x = torch.from_numpy(xs[:6]).reshape(2, 3, 192).requires_grad_()
    a, b, scale = _native_pair(192, 48, 13)
    a, b = (torch.from_numpy(t).requires_grad_() for t in (a, b))
    layer.user_loras = [(a, scale * b)]
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.shape) or t, lambda t: t):
        actual = layer(x)
    assert (48, 192) not in saved and (192, 48) not in saved
    expected = ref(x) + scale * (x @ a.T @ b.T)
    torch.testing.assert_close(actual, expected)
    upstream = torch.linspace(-1, 1, actual.numel()).reshape_as(actual)
    grads = torch.autograd.grad(actual, (x, a, b), upstream)
    reference = torch.autograd.grad(expected, (x, a, b), upstream)
    for g, want in zip(grads, reference):
        torch.testing.assert_close(g, want, atol=2e-6, rtol=2e-5)
        assert g.norm() > 0


def test_native_inkling_head_backward(tmp_path):
    luts, _, w, _ = vocab_case(tmp_path, 128, formats=("lm5", "rtr2p5", "ht2"))
    head = FastPackedLMHead(tmp_path, {k: torch.from_numpy(v) for k, v in luts.items()}, "cpu", hidden=128)
    x = torch.linspace(-1, 1, 3 * 128).reshape(1, 3, 128).requires_grad_()
    logits = head(x)
    ref = x @ torch.from_numpy(w).T
    torch.testing.assert_close(logits, ref)
    torch.testing.assert_close(
        torch.autograd.grad(logits.square().sum(), x)[0], torch.autograd.grad(ref.square().sum(), x)[0]
    )


def _native_inkling():
    from runtime_cuda.inkling.model import Inkling2LoopPacked, PackedDecoderLayer

    model = object.__new__(Inkling2LoopPacked)
    layer = object.__new__(PackedDecoderLayer)
    model.device = torch.device("cpu")
    model.layers = [layer]
    for i, attr in enumerate(("q_lin", "k_lin", "v_lin", "rel_lin", "o_gate", "o_lin")):
        linear, _, _ = _inkling_linear("lm4", seed=45 + i, out_rot=i != 2, m=64 if i == 3 else 32)
        setattr(layer, attr, linear)
    layer.in_stage = [layer.q_lin, layer.k_lin, layer.v_lin, layer.rel_lin, layer.o_gate]
    layer.in_signs = torch.stack([l.signs_in for l in layer.in_stage])
    layer.out_groups = {32: [0, 1, 4], 64: [3]}
    layer.out_signs = {m: torch.stack([layer.in_stage[j].signs_out for j in js]) for m, js in layer.out_groups.items()}

    class Dense:
        def __call__(self, rows):
            return torch.cat([l.mat(x[None])[0] for l, x in zip(layer.in_stage, rows)])

        def split(self, y):
            return y.split([l.out_features for l in layer.in_stage])

    layer.in_dense = Dense()
    return model, layer


@pytest.mark.parametrize("tokens", [1, 7])
def test_native_inkling_fused_adapters(tokens):
    from runtime_cuda.inkling.model import Inkling2Cache

    model, layer = _native_inkling()
    names = [
        "layers.0.self_attn." + s
        for s in (
            "q_proj",
            "k_proj.linear",
            "v_proj",
            "relative_position_bias.linear",
            "o_proj.gate_proj",
            "o_proj.linear",
        )
    ]
    linears = [*layer.in_stage, layer.o_lin]
    pairs = {k: _native_pair(128, l.out_features, 20 + i) for i, (k, l) in enumerate(zip(names, linears))}
    extra = {names[1]: _native_pair(128, 32, 31, -1.25)}
    q, k, v = torch.linspace(-1, 1, 3 * tokens * 128).reshape(3, tokens, 128)
    xs = [q, k, v, q, q, q]
    base = [*layer._in_stage(q, k, v), layer.o_lin(q)]
    assert model.attach_adapter([_native_adapter(pairs), _native_adapter(extra)]) == 7
    expected = [y + _native_delta(x, pairs[n]) for x, y, n in zip(xs, base, names)]
    expected[1] += _native_delta(k, extra[names[1]])
    actual = [*layer._in_stage(q, k, v), layer.o_lin(q)]
    for y, want in zip(actual, expected):
        torch.testing.assert_close(y, want)
    stale = object.__new__(Inkling2Cache)
    with pytest.raises(ValueError, match="decode graph"):
        model.hidden(None, stale, None)
    with pytest.raises(ValueError, match="snapshot"):
        stale.restore_from_snapshot({"meta": {"adapter_id": model._adapter_id}})
    # A late shape error cannot wipe or partially replace live adapters.
    with pytest.raises(ValueError):
        model.attach_adapter([_native_adapter(extra), _native_adapter({names[-1]: _native_pair(127, 32, 0)})])
    for y, want in zip(layer._in_stage(q, k, v), actual):
        assert torch.equal(y, want)
    assert model.attach_adapter([_native_adapter(extra)]) == 1
    assert [len(l.user_loras) for l in linears] == [0, 1, 0, 0, 0, 0]
    q.requires_grad_()
    g = torch.autograd.grad(sum(y.sum() for y in layer._in_stage(q, q, q)), q)[0]
    torch.testing.assert_close(g, torch.autograd.grad(sum(l(q).sum() for l in layer.in_stage), q)[0])
    model.clear_adapters()
    assert all(not l.user_loras for l in linears)
    for y, want in zip([*layer._in_stage(q.detach(), k, v), layer.o_lin(q.detach())], base):
        assert torch.equal(y, want)


def _native_turbo():
    from runtime_cuda.lamq_torch import rht128_fwd
    from runtime_cuda.turbo4.engine import Turbo4CUDAEngine

    engine = object.__new__(Turbo4CUDAEngine)
    engine.device = torch.device("cpu")
    engine.context_limit = 4096
    engine.max_seq, engine.M_max, engine.vocab_size = 128, 8, 4
    engine.graph_pool = engine.dense_graph = object()
    engine.verify_graphs, engine.draft_graphs, engine.mtp_sync_graphs = ({"old": object()} for _ in range(3))
    engine.sc_qkv = engine.sc_gu = engine.sc_lm = None
    gen = torch.Generator().manual_seed(23)

    def signs(n):
        return torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1

    def packed(m):
        return ("marlin", m, 256)

    layers = [
        dict(
            idx=i,
            is_fa=i == 0,
            in_norm_w=None,
            post_norm_w=None,
            rht_attn_in=signs(256),
            rht_attn_out=signs(128),
            rht_mlp_in=signs(256),
            rht_mlp_down=signs(256),
            W_gate_up=packed(512),
            W_down=packed(256),
        )
        for i in range(2)
    ]
    layers[0].update(fa_slot=0, W_qkv=packed(384), W_o=packed(256), q_norm_w=None, k_norm_w=None)
    # 2 heads per small projection, padded to a multiple of 128 after the final row.
    layers[1].update(
        dn_slot=0,
        W_qkvzba=packed(512),
        W_out=packed(256),
        conv1d_w=None,
        A_exp_neg=None,
        dt_bias=torch.zeros(2),
        dn_norm_w=None,
        dn_norm_eps=1e-6,
    )
    engine.layers = layers
    engine.rht_lm, engine.lm_head, engine.final_norm_w = signs(256), packed(4), None
    engine.cos_tab = engine.sin_tab = engine.t1_depth = engine.t1_mask = None
    engine.t1_path = engine.t1_anc3 = None
    engine.trees = {
        "tree": dict.fromkeys(("path_nodes", "path_write_mask", "node_anc3", "node_depth", "anc_mask", "tree_children"))
    }
    for key in (
        "K_all",
        "V_all",
        "K_tmp_all",
        "V_tmp_all",
        "S_all",
        "conv_all",
        "cache_k_all",
        "cache_v_all",
        "cache_gb_all",
        "qkv_raw_all",
    ):
        setattr(engine, key, torch.zeros(1, 8))
    engine.base_pos_buf = torch.zeros(1)
    engine.mtp_pos_buf = torch.zeros(1)
    engine.draft_tok_buf = torch.zeros(8, dtype=torch.int32)
    engine.embed_w = torch.zeros(4, 256)
    engine.core_buf = torch.empty(8, 128)
    engine.act_buf, engine.x_buf, engine.h_buf, engine.delta_buf = (torch.empty(8, 256) for _ in range(4))
    raw = torch.randn(8, 256, generator=gen)
    seen = []

    def rotate_into(out, signs):
        out.copy_(rht128_fwd(raw[: len(out), : len(signs)], signs))

    def norm(x, delta, w, signs, *, out):
        if delta is not None:
            seen.append(delta.clone())
        rotate_into(out, signs)

    def dn(qkvzba, *args, core_out_fp16, **kwargs):
        seen.append(qkvzba.clone())
        rotate_into(core_out_fp16, args[6])

    def swiglu(gu, signs, out):
        seen.append(gu.clone())
        rotate_into(out, signs)

    def project(x, weight, out=None):
        # A nonzero base also catches accidental overwrites and writes to padding.
        return x.new_full((len(x), weight[-2]), 0.25) if out is None else out.fill_(0.25)

    engine._marlin_mm = project
    engine._k = dict(
        add_rmsnorm_rht128=norm,
        dn_tree=dn,
        silu_mul_rht128=swiglu,
        fa_kv_prep=lambda qkv, *a, **kw: seen.append(qkv.clone()),
        fa_tree=lambda *a, **kw: rotate_into(a[-1], a[-2]),
        fa_q_prep=lambda qkv, *a: qkv,
        fa_prefill=lambda q, *a: q,
        fa_gate=lambda attn, qkv, signs, out: rotate_into(out, signs),
    )
    return engine, raw, seen


def test_native_turbo4_fused_paths_and_graph_invalidation():
    engine, raw, seen = _native_turbo()
    weights, expected = {}, []

    def stage(prefix, n, parts, pad=0):
        pieces = []
        for suffix, rows in parts:
            name = prefix + suffix
            weights[name] = _native_pair(n, rows, len(weights))
            pieces.append(_native_delta(raw[:, :n], weights[name]))
        expected.append(0.25 + F.pad(torch.cat(pieces, dim=-1), (0, pad)))

    stage("layers.0.self_attn.", 256, [("q_proj", 256), ("k_proj", 64), ("v_proj", 64)])
    stage("layers.0.self_attn.", 128, [("o_proj", 256)])
    stage("layers.0.mlp.", 256, [("gate_proj", 256), ("up_proj", 256)])
    stage("layers.0.mlp.", 256, [("down_proj", 256)])
    stage(
        "layers.1.linear_attn.",
        256,
        [("in_proj_qkv", 256), ("in_proj_z", 128), ("in_proj_b", 2), ("in_proj_a", 2)],
        pad=124,
    )
    stage("layers.1.linear_attn.", 128, [("out_proj", 256)])
    stage("layers.1.mlp.", 256, [("gate_proj", 256), ("up_proj", 256)])
    stage("layers.1.mlp.", 256, [("down_proj", 256)])
    extra = {"layers.0.self_attn.k_proj": _native_pair(256, 64, 20, -1.25)}
    expected[0][:, 256:320] += _native_delta(raw, next(iter(extra.values())))
    assert engine.attach_adapter([_native_adapter(weights), _native_adapter(extra)]) == 16
    assert engine.dense_graph is None and not (engine.verify_graphs or engine.draft_graphs or engine.mtp_sync_graphs)
    captures = []

    def capture():
        captures.append(True)
        engine.dense_graph = object()
        for graphs in (engine.verify_graphs, engine.draft_graphs, engine.mtp_sync_graphs):
            graphs["new"] = object()

    engine._capture_default_graphs = capture
    engine._prefill_sequential = lambda *a: 0
    engine.prefill([0], sync_mtp=False)
    before = engine.dense_graph
    with pytest.raises(ValueError):
        engine.attach_adapter(
            [_native_adapter(extra), _native_adapter({"layers.0.mlp.up_proj": _native_pair(1, 1, 7)})]
        )
    assert engine.dense_graph is before
    engine.prefill([0], sync_mtp=False)
    assert len(captures) == 1
    for count, tree in [(1, None), (4, "tree"), (5, "prefill")]:
        seen.clear()
        if tree == "prefill":
            residual, *_ = engine._prefill_target_chunk(
                torch.zeros(count), 0, torch.arange(count), None, final=False, save_taps=False
            )
            seen.append(residual)  # Non-final prefill applies the final delta directly to the residual.
        else:
            engine._forward_target_body(count, tree_name=tree, return_logits=True)
        assert len(seen) == 8
        for y, want in zip(seen, expected):
            torch.testing.assert_close(y, want[:count], atol=2e-6, rtol=1e-5)
    engine.clear_adapters()
    assert engine.dense_graph is None and not (engine.verify_graphs or engine.draft_graphs or engine.mtp_sync_graphs)
    engine.prefill([0], sync_mtp=False)
    assert len(captures) == 2
    seen.clear()
    engine._forward_target_body(1, tree_name=None, return_logits=True)
    assert all(torch.equal(y, torch.full_like(y, 0.25)) for y in seen)
    assert engine.attach_adapter([_native_adapter({key: (a, b, 0.0) for key, (a, b, _) in weights.items()})]) == 15
    seen.clear()
    engine._forward_target_body(1, tree_name=None, return_logits=True)
    assert all(torch.equal(y, torch.full_like(y, 0.25)) for y in seen)


def test_native_inkling_builtin_trainer():

    first, x, _ = _inkling_linear("rtr2p5", m=128)
    second, _, _ = _inkling_linear("lm5")
    model = torch.nn.Sequential(first, second)
    base = model(x)
    assert first.weight.numel() == second.weight.numel() == 0
    frozen = [buf.clone() for buf in model.buffers()]
    model.bfloat16().float()
    assert all(torch.equal(buf, expected) for buf, expected in zip(model.buffers(), frozen))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        summary = attach_lora_modules(model, r=3, lora_alpha=6, target_modules=["0"])
    assert summary["trainable_params"] == 3 * 256
    assert torch.equal(model(x), base)
    # The upstream adapter only gets gradients through the frozen second projection.
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    target = base + 0.5
    loss = F.mse_loss(model(x), target)
    loss.backward()
    assert model[0].lora_B.weight.grad.norm() > 0
    opt.step()
    assert F.mse_loss(model(x), target) < loss.detach()


def test_native_inkling_peft_roundtrip(tmp_path):
    from runtime_cuda import LoadedModel
    from runtime_cuda.lora import attach_adapter, detach_adapters
    from runtime_mlx.lora_io import save_peft_adapter

    model, layer = _native_inkling()
    wrapped = LoadedModel(model, tmp_path, tmp_path, "triton", 0)
    pair = _native_pair(128, 32, 19, 1.5)
    save_peft_adapter(tmp_path, {"layers.0.self_attn.q_proj": pair}, dtype="float32")
    x = torch.linspace(-1.0, 1.0, 128)[None]
    base = layer.q_lin(x)
    assert attach_adapter(wrapped, tmp_path)["matched_modules"] == 1
    torch.testing.assert_close(layer.q_lin(x), base + _native_delta(x, pair))
    detach_adapters(wrapped)
    assert torch.equal(layer.q_lin(x), base)


@pytest.fixture(scope="module")
def qwen_packs(tmp_path_factory):
    from tests.test_qwen4_runtime import _make_mini_qwen4_fixture

    with torch.random.fork_rng(devices=[]):
        return _make_mini_qwen4_fixture(tmp_path_factory.mktemp("qwen4_lora"))[:2]


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def qwen_device(request):
    with torch.random.fork_rng(devices=[0] if request.param == "cuda" else []):
        torch.manual_seed(191)
        yield torch.device(request.param)


def _qwen_fd(op, x, eps=0.015625):
    """Central differences for every input coordinate, batched along the batch axis."""
    x = x.requires_grad_()
    y = op(x)
    probe = torch.randn_like(y)
    (actual,) = torch.autograd.grad(y, x, probe)
    with torch.no_grad():
        directions = torch.eye(x.numel(), device=x.device).reshape(x.numel(), *x.shape)

        def evaluate(step):
            return op((x + step * directions).flatten(0, 1)).reshape(x.numel(), -1)

        derivative = (evaluate(eps) - evaluate(-eps)) / (2 * eps)
        expected = (derivative @ probe.flatten()).reshape_as(x)
    # Relative infinity norm avoids division by near-zero individual partials.
    max_rel_err = (actual - expected).abs().max() / expected.abs().max()
    assert max_rel_err.item() < 2e-2


def test_qwen_packed_gradients(qwen_packs, qwen_device):
    from runtime_cuda.qwen4.model import _repack_packed_linear_to_int8_cuda

    with closing(Qwen4CUDAModel(qwen_packs[0], device=qwen_device)) as model:
        layer = model.layers[0]
        ops = (layer.out_proj, layer.mlp.shared_down, layer.mlp.shared_gate, layer.attn_hc.block_inject)
        assert [op.fmt for op in ops] == ["rtr2", "lm6", "nvfp4r", "fp16"]
        for op in ops:
            if op.fmt in ("rtr2", "lm6"):
                op.s_out = torch.randn(op.m, device=qwen_device).sign()
            _qwen_fd(op, torch.randn(1, 1, op.n, device=qwen_device))
        # Large CUDA packs store the hyper-connection projections as repacked int8 views.
        codes, scales = _repack_packed_linear_to_int8_cuda(layer.attn_hc.up)
        repacked = PackedQwen4Linear("int8", codes.shape, {"codes": codes, "scales": scales}, {}, qwen_device)
        _qwen_fd(repacked, torch.randn(1, 1, repacked.n, device=qwen_device))
        _qwen_fd(model.lm_head, torch.randn(1, 1, model.lm_head.D, device=qwen_device))


def test_qwen_no_saved_decode(qwen_packs, qwen_device):
    with closing(Qwen4CUDAModel(qwen_packs[0], device=qwen_device)) as model:
        saved = []

        def pack(t):
            saved.append((t.shape, t.dtype))
            return t

        layer = model.layers[0]
        x = torch.randn(1, 3, layer.out_proj.n, device=qwen_device, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            hidden = layer.out_proj(x)
            # The rank-four steering matrices are expected. A decoded base or its transpose is not.
            assert not any(shape.numel() == layer.out_proj.m * layer.out_proj.n for shape, _ in saved)
            saved.clear()
            logits = model.lm_head(hidden)
            assert not saved
        logits.sum().backward()
        assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("split", [False, True])
def test_qwen_expert_gradients(qwen_packs, qwen_device, split):
    with closing(Qwen4CUDAModel(qwen_packs[int(split)], device=qwen_device)) as model:
        moe = model.layers[0].mlp
        # Force disjoint, stable routes with nonconstant weights. Experts 4 and 7 are cold in the split.
        moe.router_w.zero_()
        moe.router_w[7, 0], moe.router_w[1, 0] = 1.25, 0.75
        moe.router_w[4, 1], moe.router_w[2, 1] = 1.4, 0.95
        x = torch.randn(1, 2, moe.H, device=qwen_device)
        x[0, :, :2] = torch.eye(2, device=qwen_device)
        with patch.object(moe, "_run_one_expert", wraps=moe._run_one_expert) as run:
            y = moe(x.requires_grad_())
            run.reset_mock()
            y.sum().backward()
            assert sorted(call.args[0] for call in run.call_args_list) == [1, 2, 4, 7]
            assert all(call.args[1].shape[0] == 1 for call in run.call_args_list)
        _qwen_fd(moe, x.detach())


def test_qwen_fused_steering_and_dispatch(qwen_packs, qwen_device):
    with closing(Qwen4CUDAModel(qwen_packs[0], device=qwen_device)) as model, torch.no_grad():
        layer = model.layers[0]
        stage, op = layer.qkvz_fused, layer.in_proj_z
        assert op.lora_A is not None and op.lora_B is not None
        op.row_scale = torch.linspace(0.5, 1.5, op.m, device=qwen_device)
        x = torch.randn(1, 3, op.n, device=qwen_device)
        a, b = torch.randn(3, op.n, device=qwen_device), torch.randn(op.m, 3, device=qwen_device)
        direct, fused = op(x), stage(x)[1]
        op.user_loras = [(a, torch.zeros_like(b))]
        assert torch.equal(op(x), direct)
        assert torch.equal(stage(x)[1], fused)
        op.user_loras.append((a, b))
        delta = F.linear(F.linear(x, a), b)
        torch.testing.assert_close(op(x), direct + delta)
        torch.testing.assert_close(stage(x)[1], fused + delta)
        op.trainable = lambda t: op.base_forward(t) + 1
        torch.testing.assert_close(stage(x)[1], direct + delta + 1)
        model.clear_adapters()
        torch.testing.assert_close(op(x), direct + 1)
        assert op.lora_A is not None and op.lora_B is not None


@pytest.mark.parametrize("split", [False, True])
def test_qwen_checkpointed_training(qwen_packs, qwen_device, split):
    with closing(Qwen4CUDAModel(qwen_packs[int(split)], device=qwen_device)) as model:
        ids = torch.arange(26, device=qwen_device).reshape(2, 13)  # Cross the sparse attention budget of 8.
        targets = dict(model.named_lora_targets())
        assert len(targets) == 57
        assert {
            "layers.0.linear_attn.in_proj_a",
            "layers.0.linear_attn.in_proj_b",
            "layers.1.ple.key_proj",
            "layers.1.ple.value_proj",
            "layers.3.self_attn.q_proj",
            "layers.2.mlp_hyper_connection.block_inject_weight",
            "layers.0.attn_hyper_connection.input_mix_weight_up",
            "layers.1.mlp.shared_expert.down_proj",
        } <= targets.keys()
        params = []
        for op in targets.values():
            assert isinstance(op, PackedQwen4Linear)
            a = (torch.randn(2, op.n, device=op.device) * 0.01).requires_grad_()
            b = (torch.randn(op.m, 2, device=op.device) * 0.01).requires_grad_()
            params.extend([a, b])
            op.trainable = lambda x, a=a, b=b, op=op: op.base_forward(x) + (x.float() @ a.T @ b.T).to(x.dtype)

        def run(checkpoint):
            model.gradient_checkpointing = checkpoint
            logits = model.forward(ids, cache=None)
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
            return logits.detach(), torch.autograd.grad(loss, params)

        baseline, grads = run(False)
        checked, checkpoint_grads = run(True)
        torch.testing.assert_close(checked, baseline)
        for grad, ref in zip(checkpoint_grads, grads):
            assert torch.isfinite(grad).all() and grad.abs().max() > 0
            torch.testing.assert_close(grad, ref)
        assert not model.forward(ids[:1, :1], cache=model.make_cache(max_seq=16)).requires_grad


def test_qwen_native_adapter_replacement(qwen_packs, qwen_device, tmp_path):
    from runtime_mlx.lora_io import load_adapter, save_peft_adapter

    with closing(Qwen4CUDAModel(qwen_packs[0], device=qwen_device)) as model, torch.no_grad():
        name = "layers.0.linear_attn.in_proj_z"
        op = dict(model.named_lora_targets())[name]
        a, b = torch.randn(2, op.n), torch.randn(op.m, 2)
        save_peft_adapter(tmp_path / "valid", {name: (a.numpy(), b.numpy(), 0.25)}, dtype="float32")
        save_peft_adapter(tmp_path / "invalid", {name: (a[:, :-1].numpy(), b.numpy())}, dtype="float32")
        valid = load_adapter(tmp_path / "valid")
        invalid = load_adapter(tmp_path / "invalid")
        cache = model.make_cache(max_seq=16)
        x = torch.randn(1, 3, op.n, device=qwen_device)
        ids = torch.arange(13, device=qwen_device).unsqueeze(0)
        base, logits = op(x), model.forward(ids)
        cache._cg_map[(1,)] = object()
        assert model.attach_adapter([valid, valid]) == 2
        assert not cache._cg_map
        delta = F.linear(F.linear(x, a.to(op.device)), b.to(op.device) * 0.25)
        torch.testing.assert_close(op(x), base + delta + delta)
        assert not torch.equal(model.forward(ids), logits)
        cache._cg_map[(1,)] = object()
        with pytest.raises(ValueError):
            model.attach_adapter([valid, invalid])
        assert cache._cg_map
        torch.testing.assert_close(op(x), base + delta + delta)
        assert model.attach_adapter([valid]) == 1
        torch.testing.assert_close(op(x), base + delta)
        cache._cg_map[(1,)] = object()
        cache.clear()
        assert not cache._cg_map
        cache._cg_map[(1,)] = object()
        model.clear_adapters()
        assert not cache._cg_map
        assert torch.equal(op(x), base)
        assert torch.equal(model.forward(ids), logits)


def test_mlx_product_parity():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx import fast_q35
    from runtime_mlx.model import LMLinear

    # Use the trellis path so this check also works in checkouts lacking generated reference files.
    n, m = 512, 48
    x = torch.randn(3, n)
    codes, scales, si, so, lut = _codes(m, n, 2), torch.rand(m).half(), _signs(n), _signs(m), torch.randn(4096)
    op = LAMQLinear(codes, scales, si, so, 2, lut)
    ref = LMLinear(*(mx.array(t.numpy()) for t in (codes, scales, si, so)), 2, mx.array(lut.numpy()))
    mlx_x = mx.array(x.numpy())
    arrays, meta = _mixed(n)
    stage = fast_q35.Stage(n, arrays["signs"], [("test", 12, fast_q35._groups(arrays, meta))])
    graph = OpGraphLinear(arrays, meta)
    for base, mlx_op in ((op, ref), (graph, stage)):
        adapted = TorchLoRALinear(base, r=4, lora_alpha=6)
        assert torch.equal(adapted(x), base(x))
        with torch.no_grad():
            adapted.lora_B.weight.normal_()
            a = mx.array(adapted.lora_A.weight.numpy())
            b = mx.array(adapted.lora_B.weight.numpy())
            expected = mlx_op(mlx_x) + ((mlx_x @ a.T) @ b.T) * 1.5
            got = adapted(x)
            assert (got - torch.from_numpy(np.array(expected))).norm() / got.norm() < 2e-3


def test_peft_qwen_wrapper(qwen_packs):
    peft = _require_peft()
    with closing(Qwen4CUDAModel(qwen_packs[0], device="cpu")) as engine:
        model = Qwen4TrainableModel(engine)
        config = peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "in_proj_qkv"], task_type="CAUSAL_LM")
        wrapped = peft.get_peft_model(model, config)
        ids = torch.arange(6)[None]
        wrapped(input_ids=ids, labels=ids).loss.backward()
        assert any(p.grad is not None and p.grad.norm() > 0 for p in wrapped.parameters())


def test_trainer_step(tiny, tmp_path):
    peft = _require_peft()
    from transformers import Trainer, TrainingArguments

    model = peft.get_peft_model(_load(tiny), peft.LoraConfig(r=2, target_modules=["v_proj"], task_type="CAUSAL_LM"))
    args = TrainingArguments(
        output_dir=str(tmp_path / "run"),
        max_steps=1,
        report_to="none",
        use_cpu=True,
        save_strategy="no",
        disable_tqdm=True,
    )
    batch = [{"input_ids": [3, 4, 5, 1], "labels": [3, 4, 5, 1]}]
    out = Trainer(model=model, args=args, train_dataset=batch).train()
    assert out.global_step == 1 and np.isfinite(out.training_loss)
    assert any(t.norm() > 0 for n, t in model.named_parameters() if "lora_B" in n)


def test_trl_step(tiny, tmp_path):
    _sft_step(_load(tiny), tiny, tmp_path, "v_proj")


def _sft_step(model, tiny, tmp_path, target):
    trl = pytest.importorskip("trl")
    peft = _require_peft()
    from datasets import Dataset
    from transformers import AutoTokenizer

    args = trl.SFTConfig(
        output_dir=str(tmp_path / "sft"),
        max_steps=1,
        report_to="none",
        use_cpu=True,
        bf16=False,
        save_strategy="no",
        disable_tqdm=True,
        max_length=32,
    )
    config = peft.LoraConfig(r=2, target_modules=[target], task_type="CAUSAL_LM")
    trainer = trl.SFTTrainer(
        model=model,
        args=args,
        peft_config=config,
        processing_class=AutoTokenizer.from_pretrained(tiny),
        train_dataset=Dataset.from_dict({"text": ["w0 w1 w2 w3"]}),
    )
    out = trainer.train()
    assert out.global_step == 1 and np.isfinite(out.training_loss)
    assert any(t.norm() > 0 for n, t in trainer.model.named_parameters() if "lora_B" in n)


@pytest.fixture
def ink_train_pack(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        build_mini_packed_dir(tmp_path)
        yield tmp_path


def test_inkling_training_loop(ink_train_pack):
    from runtime_cuda.inkling_cuda.model import Model

    model = load_inkling_trainable(ink_train_pack, "cpu", torch.float32)
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(layers) == 36 and all(m.weight.numel() == 0 for m in layers)
    assert not any(p.requires_grad for p in model.parameters())
    ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6, 5, 3]])
    # Independent token-at-a-time NumPy implementation rounds message gates to bfloat16.
    oracle = Model(ink_train_pack, None).session(ids.numel())
    expected = np.stack([oracle.step(t) for t in ids[0].tolist()])
    base = model(ids).logits
    np.testing.assert_allclose(base[0].numpy(), expected, atol=2e-3, rtol=0)

    assert attach_lora_modules(model, r=2, lora_alpha=2)["total_lora_modules"] == len(layers)
    model.train()
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, base, rtol=0, atol=0)
    ids = torch.cat((ids, ids.flip(1)))
    mask = torch.ones_like(ids)
    mask[1, :2] = mask[1, -1] = 0
    labels = ids.clone()
    labels[:, :3] = -100
    out = model(ids, labels=labels, attention_mask=mask)
    torch.testing.assert_close(base, out.logits[:1])
    torch.testing.assert_close(out.logits[1, 2:-1], model(ids[1:, 2:-1]).logits[0])
    want = nn.functional.cross_entropy(
        out.logits[:, :-1].flatten(0, 1), labels.masked_fill(~mask.bool(), -100)[:, 1:].flatten()
    )
    torch.testing.assert_close(out.loss, want)
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    assert len(grads) == 72
    assert all(g.norm() > 0 for n, g in grads.items() if "lora_B" in n)
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    assert model.get_input_embeddings()(ids).requires_grad
    check = model(ids, labels=labels, attention_mask=mask)
    check.loss.backward()
    torch.testing.assert_close(check.loss, out.loss)
    for n, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, grads[n])


def test_inkling_training_peft(ink_train_pack, tmp_path):
    peft = _require_peft()
    ids = torch.tensor([[5, 3, 1, 7]])
    model = load_inkling_trainable(ink_train_pack, "cpu", torch.float32)
    config = peft.LoraConfig(r=2, lora_alpha=2, task_type="CAUSAL_LM", target_modules=["q_proj.linear"])
    model = peft.get_peft_model(model, config)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    assert model.model.model.layers[0].self_attn.q_proj.linear.lora_B["default"].weight.grad.norm() > 0
    torch.optim.SGD(model.parameters(), lr=0.05).step()
    updated = model(input_ids=ids, labels=ids)
    assert updated.loss < loss
    model.save_pretrained(tmp_path / "peft")
    base = load_inkling_trainable(ink_train_pack, "cpu", torch.float32)
    loaded = peft.PeftModel.from_pretrained(base, tmp_path / "peft")
    torch.testing.assert_close(loaded(input_ids=ids).logits, updated.logits)


def _inkling_split_pack(path):
    from runtime_cuda.format_metadata import ID_TO_FMT

    # Move every second expert from its two-entry slab to disk, as in split-v2.
    split = {
        "format": "inkling2-split-v2",
        "layers": [],
        "embed": {"file": "embed.bin", "rows": 512, "dim": 256, "scales_offset": 512 * 256},
    }
    codes = np.random.default_rng(1).integers(-127, 127, (512, 256), dtype=np.int8)
    (path / "embed.bin").write_bytes(codes.tobytes() + np.full(512, 0.01, dtype="<f2").tobytes())
    for i in range(6):
        file = path / f"layer_{i:02d}_packed.npz"
        with np.load(file) as archive:
            arrays = dict(archive)
        layer = {"cold_file": f"cold_{i}.bin", "experts": []}
        split["layers"].append(layer)
        with (path / layer["cold_file"]).open("wb") as f:
            for e in range(8):
                row = {"kept": e % 2 == 0, "off": f.tell()}
                for side in ("gu", "dn"):
                    fid, loc = map(int, arrays[side + "_map"][e])
                    row[side] = {"fid": fid, "loc": loc}
                    if not row["kept"]:
                        row[side] = {"fid": fid}
                        for part in ("codes", "scales"):
                            name = f"{side}_{ID_TO_FMT[fid]}_{part}"
                            data = arrays[name][loc]
                            row[side][part] = data.nbytes
                            f.write(data.tobytes())
                            arrays[name] = arrays[name][:1]
                row["len"] = f.tell() - row["off"]
                layer["experts"].append(row)
        del arrays["gu_map"], arrays["dn_map"]
        np.savez(file, **arrays)
    (path / "split.json").write_text(json.dumps(split))


@pytest.mark.parametrize("device_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_inkling_training_split_expert_gradients(ink_train_pack, device_name):
    from runtime_cuda.inkling.reference import PackedExperts

    model = load_inkling_trainable(ink_train_pack, device_name, torch.float32)
    _inkling_split_pack(ink_train_pack)
    split = load_inkling_trainable(ink_train_pack, device_name, torch.float32)
    ids = torch.tensor([[5, 4, 3, 2]], device=device_name)
    inputs = split.get_input_embeddings()(ids)
    torch.testing.assert_close(model(inputs_embeds=inputs).logits, split(ids).logits)
    routes = torch.tensor([[1, 2], [2, 5], [1, 7], [5, 1]], device=device_name)
    x = inputs[0].requires_grad_()
    weights = torch.rand_like(routes, dtype=x.dtype, requires_grad=True)
    experts = split.model.layers[0].mlp.experts
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.shape) or t, lambda t: t):
        y = experts(x, routes, weights)
    assert (512, 256) not in saved and (256, 512) not in saved and (256, 256) not in saved
    grad = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, weights), grad)
    # The reference applies ordinary torch operations on CPU to the same active experts.
    base = model.model.layers[0].mlp.experts
    if device_name != "cpu":
        base = load_inkling_trainable(ink_train_pack, "cpu", torch.float32).model.layers[0].mlp.experts
    base.act_fn = lambda g, u: 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)
    x0, w0 = x.detach().cpu().requires_grad_(), weights.detach().cpu().requires_grad_()
    ref = PackedExperts.forward(base, x0, routes.cpu(), w0)
    dx0, dw0 = torch.autograd.grad(ref, (x0, w0), grad.cpu())
    for got, want in ((y, ref), (dx, dx0), (dw, dw0)):
        torch.testing.assert_close(got.cpu(), want, atol=1e-5, rtol=1e-4)


def test_inkling_training_head_tiles(ink_train_pack):
    from dataclasses import replace

    from runtime_cuda.inkling.artifacts import load_arrays
    from runtime_cuda.inkling.model import _training_head

    model = load_inkling_trainable(ink_train_pack, "cpu", torch.float32)
    tables = {k: torch.from_numpy(v) for k, v in load_arrays(ink_train_pack, "luts").items()}
    cfg = replace(model.cfg, num_attention_heads=1)  # force smaller blocks on the miniature head
    head = _training_head(ink_train_pack, tables, "cpu", cfg)
    assert max(m.m for m in head.mats) <= cfg.head_dim
    x = torch.randn(3, cfg.hidden_size, requires_grad=True)
    expected, actual = model.lm_head(x), head(x)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad), torch.autograd.grad(expected, x, grad))


def test_opgraph_loader_and_checksum(tiny, tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig.from_pretrained(tiny)
    cfg.tie_word_embeddings = False
    base = LlamaForCausalLM(cfg)
    state = base.bfloat16().state_dict()
    arrays, matrices = {}, {}

    def pack(name):
        m, n = state.pop(name).shape
        entry = {
            "codes": torch.randint(4, (m, n)).numpy(),
            "levels": _levels(2).numpy(),
            "scales": np.full(m, 0.02, np.float32),
        }
        tensors, meta = artifact.encode_entry(name, entry, signs=_signs(n).numpy())
        arrays.update(tensors)
        return meta

    for name in ["model.embed_tokens.weight", "lm_head.weight"]:
        order = name + ".tokens"
        arrays[order] = np.random.default_rng(6).permutation(32).astype("uint32")
        matrices[name] = {"kind": "table", "shape": [32, 32], "buckets": [{"rows": order, "matrix": pack(name)}]}
    key = "model.layers.0.self_attn.q_proj.weight"
    matrices[key] = pack(key)
    path = tmp_path / "graph"
    artifact.write_artifact(
        path,
        {**arrays, **state},
        {"matrices": matrices, "dense": list(state)},
        assets={"tokenizer.json": tiny / "tokenizer.json", "tokenizer_config.json": tiny / "tokenizer_config.json"},
    )
    cfg.save_pretrained(path)
    model = _load(path)
    assert isinstance(model.model.embed_tokens, OpGraphTable)
    assert model.lm_head.table is not model.model.embed_tokens
    layer = model.model.layers[0].self_attn.q_proj
    assert isinstance(layer, OpGraphLinear)
    x = torch.randn(3, 32)
    y = layer(x)
    info = attach_lora_modules(model, r=3, lora_alpha=6, target_modules=["q_proj"], use_rslora=True)
    trained = model.model.layers[0].self_attn.q_proj
    assert torch.equal(trained(x), y) and info["scale"] == pytest.approx(6 / np.sqrt(3))
    with torch.no_grad():
        trained.lora_B.weight.fill_(0.2)
    torch.testing.assert_close(trained(x), y + 6 / np.sqrt(3) * trained.lora_B(trained.lora_A(x)))
    ids = torch.arange(6)[None]
    model(ids, labels=ids).loss.backward()
    assert trained.lora_A.weight.grad.norm() > 0
    with (path / "weights.bin").open("r+b") as f:
        byte = f.read(1)
        f.seek(0)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum mismatch"):
        _load(path)


def test_turbo4_hf_loader(tiny):
    from transformers import AutoModelForCausalLM, Qwen3_5TextConfig

    (tiny / "lamq.json").unlink()
    cfg = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(tiny)
    reference = AutoModelForCausalLM.from_config(cfg)
    reference.lm_head.weight = nn.Parameter(reference.lm_head.weight.detach().clone())
    ref = reference.state_dict()
    save_file({"embed_tokens": ref["model.embed_tokens.weight"]}, tiny / "embed_tokens.safetensors")
    weights = {"final_norm_w": ref["model.norm.weight"]}
    manifest = {"format": "turbo4-packed-1", "layers": []}

    def group(key, sign_key, names):
        m = sum(ref[name].shape[0] for name in names)
        n = ref[names[0]].shape[1]
        q = weights[key + ".q"] = torch.randint(256, (m, n // 2), dtype=torch.uint8)
        s = weights[key + ".s"] = torch.full((m, n // 128), 0.003, dtype=torch.float16)
        signs = weights[sign_key] = _signs(n)
        w = torch.stack((q & 15, q >> 4), -1).float().reshape(m, -1, 128) - 8
        w = (w * s[..., None]) @ hadamard(128).float()
        rows = (w.flatten(1) * signs).split([ref[name].shape[0] for name in names])
        for name, block in zip(names, rows):
            ref[name] = block

    for i in range(2):
        p, at = f"L{i}.", f"model.layers.{i}."
        manifest["layers"].append({"is_fa": bool(i), "idx": i})
        weights[p + "in_norm_w"] = ref[at + "input_layernorm.weight"]
        weights[p + "post_norm_w"] = ref[at + "post_attention_layernorm.weight"]
        group(p + "W_gate_up", "rht." + p + "mlp_in", [at + "mlp." + k + "_proj.weight" for k in ("gate", "up")])
        group(p + "W_down", "rht." + p + "mlp_down", [at + "mlp.down_proj.weight"])
        if i == 0:
            attn = at + "linear_attn."
            group(
                p + "W_qkvzba",
                "rht." + p + "attn_in",
                [attn + "in_proj_" + k + ".weight" for k in ("qkv", "z", "b", "a")],
            )
            group(p + "W_out", "rht." + p + "attn_out", [attn + "out_proj.weight"])
            weights[p + "conv1d_w"] = ref[attn + "conv1d.weight"].squeeze(1)
            weights[p + "dn_norm_w"] = ref[attn + "norm.weight"]
            weights[p + "dt_bias"] = ref[attn + "dt_bias"]
            weights[p + "A_exp_neg"] = -ref[attn + "A_log"].exp()
        else:
            attn = at + "self_attn."
            group(p + "W_qkv", "rht." + p + "attn_in", [attn + k + "_proj.weight" for k in "qkv"])
            group(p + "W_o", "rht." + p + "attn_out", [attn + "o_proj.weight"])
            weights[p + "q_norm_w"] = ref[attn + "q_norm.weight"]
            weights[p + "k_norm_w"] = ref[attn + "k_norm.weight"]
    group("lm_head", "rht.lm_head", ["lm_head.weight"])
    save_file(weights, tiny / "weights.safetensors")
    (tiny / "manifest.json").write_text(json.dumps(manifest))
    reference.load_state_dict(ref)
    model = _load(tiny)
    ids = torch.arange(6)[None]
    torch.testing.assert_close(model(ids).logits, reference.eval()(ids).logits, atol=2e-5, rtol=1e-4)
    q, k = model.model.layers[1].self_attn.q_proj, model.model.layers[1].self_attn.k_proj
    assert q.q.untyped_storage().data_ptr() == k.q.untyped_storage().data_ptr()
    info = attach_lora_modules(model, r=2)
    assert info["total_lora_modules"] == 15 and not any("lm_head" in k for k in info["target_modules"])
    model(ids, labels=ids).loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for n, p in model.named_parameters() if ".lora_B." in n
    )


def test_strict_missing_dense_tensor(tiny):

    data = load_file(tiny / "model.safetensors")
    data.pop("model.norm.weight")
    save_file(data, tiny / "model.safetensors")
    with pytest.raises(ValueError, match="model.norm.weight"):
        _load(tiny)


def test_mlx_save_and_resume(tiny, tmp_path):
    data = tmp_path / "train.json"
    data.write_text(json.dumps([{"text": "w0 w1 w2"}, {"text": "w2 w3 w4 w5"}]))
    out = tmp_path / "mlx"
    stats = train_lora_torch(
        tiny,
        data,
        out,
        device="cpu",
        dtype="bfloat16",
        save_format="mlx",
        target_modules=["v_proj"],
        rank=3,
        alpha=6,
        batch_size=2,
        epochs=2,
        grad_accum=1,
    )
    assert stats["steps"] == 2 and stats["save_format"] == "mlx"
    saved = lora_io.load_adapter(out)
    assert saved.format == "mlx"
    ids = torch.arange(6)[None]
    model = _load(tiny)
    attach_lora_modules(model, resume=out, r=3, lora_alpha=3, use_rslora=True)
    torch.testing.assert_close(model(ids).logits, _load(tiny, adapter=out)(ids).logits, rtol=1e-5, atol=1e-6)


def test_native_qwen_trl_step(qwen_packs, tiny, tmp_path):
    pytest.importorskip("trl")
    with closing(Qwen4CUDAModel(qwen_packs[0], device="cpu")) as engine:
        model = Qwen4TrainableModel(engine)
        x = torch.randn(3, engine.config.hidden_size)
        torch.testing.assert_close(model.get_output_embeddings()(x), engine.lm_head(x), atol=1e-5, rtol=1e-5)
        _sft_step(model, tiny, tmp_path, "q_proj")


@pytest.mark.parametrize("family", ["qwen4", "inkling"])
def test_native_builtin_trainer(tiny, qwen_packs, ink_train_pack, family, tmp_path):
    import shutil

    if family == "qwen4":
        path = tmp_path / family
        shutil.copytree(qwen_packs[1], path)
        target = "in_proj_z"
    else:
        path = ink_train_pack
        target = "q_proj"
    for filename in ("tokenizer_config.json", "tokenizer.json"):
        shutil.copyfile(tiny / filename, path / filename)
    data = tmp_path / "native_train.json"
    data.write_text(json.dumps([{"text": "w0 w1 w2 w3 w4 w5"}]))
    out = tmp_path / "adapter"
    stats = train_lora_torch(
        path,
        data,
        out,
        device="cpu",
        dtype="float32",
        target_modules=[target],
        rank=3,
        alpha=6,
        steps=2,
        grad_accum=1,
        grad_checkpoint=True,
        lr=0.01,
        warmup_steps=0,
    )
    assert stats["steps"] == 2 and np.isfinite(stats["final_loss"])
    adapter = lora_io.load_adapter(out)
    assert any(np.any(b) for _, b, _ in adapter.weights.values())
    if family == "qwen4":
        with closing(Qwen4CUDAModel(path, device="cpu")) as engine:
            assert attach_adapter(engine, adapter)["matched_modules"] == len(adapter.weights)


@pytest.fixture
def split_training(tmp_path, monkeypatch):
    monkeypatch.delenv("LAMQ_SPLIT_ROUTER_MODE", raising=False)
    monkeypatch.delenv("LAMQ_SPLIT_ROUTER_BIAS", raising=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(36)
        yield tmp_path


def _write_train_memory(path, width=256):
    rng = np.random.default_rng(12)
    shapes = {"k1": (2, 8, 4), "k2": (2, 8, 4), "w_gate_tok": (8, width), "w_gate_prompt": (8, width)}
    for suffix in ("", "_prompt"):
        shapes["w_q" + suffix] = (16, width)
        shapes["w_v" + suffix] = shapes["w_gamma" + suffix] = (width, 8)
    weights = {"pkm." + k: torch.randn(*shape).half() / 10 for k, shape in shapes.items()}
    for key in (
        "out_scale",
        "think_scale",
        "prompt_out_scale",
        "film_scale",
        "prompt_film_scale",
        "tok_gate_bias",
        "prompt_gate_bias",
    ):
        weights["pkm." + key] = torch.tensor([0.75]).half()
    weights.update(
        {
            "tree.route_proj": torch.randn(width, 6).half(),
            "tree.w_gate_w": torch.randn(1, width).half() * 0.02,
            "tree.w_gate_b": torch.ones(1),
            "tree.tree_scales": torch.tensor([0.5]),
            "tree.0.eb_shrink": torch.tensor([0.6, 0.4]),
            "tree.0.node_w": torch.randn(3, 6).half(),
            "tree.0.node_b": torch.zeros(3),
            "tree.0.is_internal": torch.tensor([1, 0, 0], dtype=torch.uint8),
            "tree.0.left_child": torch.tensor([1, 1, 2]),
            "tree.0.right_child": torch.tensor([2, 1, 2]),
            "tree.0.node_to_leaf": torch.tensor([-1, 0, 1]),
        }
    )
    save_file(weights, path / "memory.safetensors")
    pkm = dict(sub_k=8, n_heads=2, top_k=3, key_dim=4, emb_dim=8, num_rows=64, silence_margin=0.15)
    tree = dict(max_depth=2, num_leaves=2)
    with (path / "memory.bin").open("wb") as f:
        for spec, rows, dim in ((pkm, 64, 8), (tree, 10, width)):
            spec.update(offset=f.tell(), packed_bytes=rows * dim // 2, scale_bytes=2 * rows)
            f.write(rng.bytes(spec["packed_bytes"]))
            f.write(np.full(rows, 0.01, dtype="<f2").tobytes())
    return dict(
        layer_idx=4,
        special_ids=list(range(200000, 200011)),
        ram_file="memory.safetensors",
        flash_file="memory.bin",
        pkm=pkm,
        tree=dict(rank=2, silence_margin=0.12, trees=[tree]),
    )


def test_split_memory_gradient(split_training):
    path = split_training
    mem = _TrainL18(path, _write_train_memory(path), "cpu")
    ids = [200000, 17, 21, 200001, 200008, 26, 200004, 42]
    h = torch.randn(len(ids), 256, requires_grad=True)
    out = mem(h, ids)
    torch.testing.assert_close(out[[0, 3, 4, 6]], h[[0, 3, 4, 6]])
    (grad,) = torch.autograd.grad(out[-1].square().sum(), h)
    assert grad[1].norm() > 0 and grad[5].norm() == 0
    direction = grad / grad.norm()

    def objective(x):
        return mem(x, ids)[-1].double().square().sum()

    fd = (objective(h.detach() + 0.001 * direction) - objective(h.detach() - 0.001 * direction)) / 0.002
    torch.testing.assert_close(fd.float(), grad.norm(), rtol=0.01, atol=1e-4)
    # A second user turn must not change the first turn's prompt anchor.
    two = mem(torch.cat([h, -h]), ids * 2)
    torch.testing.assert_close(two[: len(ids)], out)
    torch.testing.assert_close(two[len(ids) :], mem(-h, ids))


def test_split_memory_mlx(split_training):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.split import L18FlashMemory

    if os.getenv("INKLING_SPLIT_DIR"):
        path = Path(os.environ["INKLING_SPLIT_DIR"])
        cfg = json.loads((path / "split.json").read_text())["l18"]
        width = json.loads((path / "config.json").read_text())["text_config"]["hidden_size"]
    else:
        path, width = split_training, 256
        cfg = _write_train_memory(path, width)
    ids = [200000, 200004, 4, 8, 2, 200010, 200001, 200008, 41, 87, 3, 200010, 200001, 200004, 6, 9]
    x = torch.randn(len(ids), width)
    ref = L18FlashMemory(path, cfg, width)
    try:
        expected = np.asarray(ref(mx.array(x.numpy()), ids, SimpleNamespace()))
    finally:
        ref.close()
    actual = _TrainL18(path, cfg, "cpu")(x, ids)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-5, atol=2e-6)


def test_split_dual_routers(split_training, monkeypatch):
    path = split_training
    build_mini_packed_dir(path)
    dual = dict(
        he_file="high.safetensors",
        effort0_file="low.safetensors",
        effort0_marker_ids=[7, 8],
        bypass_l18_on_effort0=True,
    )
    assert _effort0_router(dual, [200002, 7, 8, 200000])
    assert not _effort0_router(dual, [200000, 7, 8])
    assert not _effort0_router(dual, [7, 200000, 8])
    split = dict(
        format="inkling2-split-v2",
        dual_routers=dual,
        layers=[],
        l18=_write_train_memory(path),
        embed=dict(file="embed.bin", rows=512, dim=256, scales_offset=512 * 256),
    )
    (path / "embed.bin").write_bytes(np.random.default_rng(2).bytes(512 * 256) + np.full(512, 0.01, "<f2").tobytes())
    st = load_file(path / "steering.safetensors")
    high = {k: v.neg() for k, v in st.items() if ".mlp.gate." in k}
    low = {k: v.flip(0) for k, v in high.items()}
    save_file(high, path / dual["he_file"])
    save_file(low, path / dual["effort0_file"])
    for i in range(6):
        with np.load(path / f"layer_{i:02d}_packed.npz") as arrays:
            experts = [
                dict(kept=True, gu=dict(fid=int(fid), loc=int(loc)), dn=dict(fid=int(fid), loc=int(loc)))
                for fid, loc in arrays["gu_map"]
            ]
        split["layers"].append(dict(experts=experts))
    (path / "split.json").write_text(json.dumps(split))
    model = load_inkling_trainable(path, "cpu", torch.float32)
    for i, layer in enumerate(model.model.layers):
        key = f"model.layers.{i}.mlp.gate.weight"
        torch.testing.assert_close(layer.w["mlp.gate.weight"], high[key])
        torch.testing.assert_close(layer.w["effort0.weight"], low[key])
    model.enable_input_require_grads()
    ids = torch.tensor([[1, 7, 8, 2], [7, 8, 5, 6]])
    mask = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]])
    calls = []
    model.l18_memory.register_forward_hook(lambda m, x, y: calls.append(x[1]))
    x = model.get_input_embeddings()(ids)
    out = model(ids, labels=ids, attention_mask=mask, inputs_embeds=x)
    assert calls == [[8, 5, 6]]
    (dx,) = torch.autograd.grad(out.loss, x)
    model.gradient_checkpointing_enable()
    check = model(ids, labels=ids, attention_mask=mask, inputs_embeds=x)
    torch.testing.assert_close(torch.autograd.grad(check.loss, x)[0], dx)
    monkeypatch.setenv("LAMQ_SPLIT_ROUTER_MODE", "he")
    assert not torch.allclose(out.logits[0], model(ids[:1]).logits[0])
    monkeypatch.setenv("LAMQ_SPLIT_ROUTER_MODE", "instant")
    calls.clear()
    torch.testing.assert_close(out.logits[0], model(ids[:1]).logits[0])
    assert not calls
    model.dual["bypass_l18_on_effort0"] = False
    model(ids[:1])
    assert calls == [[1, 7, 8, 2]]


def test_split_resident_nvfp4_words(split_training):
    from runtime_cuda.format_metadata import NVFP4_FID
    from runtime_cuda.inkling.model import Inkling2Config, _TrainExperts

    cfg = Inkling2Config(hidden_size=32, intermediate_size=16)
    arrays, kept, cold = {}, {"kept": True}, {"kept": False, "off": 0}
    with (split_training / "cold.bin").open("wb") as f:
        for side, width in (("gu", 32), ("dn", 16)):
            codes = np.arange(32 * width // 2).astype(np.uint8).reshape(1, 32, -1)
            scales = np.full((1, 32, width // 16), 56, np.uint8)
            arrays[side + "_signs_in"] = np.ones(width, np.int8)
            arrays[side + "_nvfp4_codes"] = codes.view("<u4")
            arrays[side + "_nvfp4_scales"] = scales
            arrays[side + "_nvfp4_outer"] = np.array([0.25], np.float32)
            kept[side] = dict(fid=NVFP4_FID, loc=0)
            cold[side] = dict(fid=NVFP4_FID, codes=codes.nbytes, scales=scales.nbytes, outer=0.25)
            f.write(codes.tobytes() + scales.tobytes())
    layer = dict(experts=[kept, cold], cold_file="cold.bin")
    experts = _TrainExperts(arrays, {}, cfg, "cpu", split_training, layer)
    for side in ("gu", "dn"):
        torch.testing.assert_close(experts.decode(side, 0)[0], experts.decode(side, 1)[0])


def test_native_inkling_trl_step(ink_train_pack, tiny, tmp_path):
    pytest.importorskip("trl")
    model = load_inkling_trainable(ink_train_pack, "cpu", torch.float32)
    x = torch.randn(3, model.cfg.hidden_size)
    torch.testing.assert_close(model.get_output_embeddings()(x), model.lm_head(x), atol=2e-5, rtol=1e-4)
    _sft_step(model, tiny, tmp_path, "q_proj.linear")


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_text"])
def test_optional_qwen35_chunk_rule(model_type, monkeypatch, tmp_path):
    import runtime_cuda.lora as lora

    fast = pytest.importorskip("fast_delta")
    original = fast.M.torch_chunk_gated_delta_rule
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    monkeypatch.setattr(lora, "_load_training_model", lambda *args: (model, None))

    class Finished(Exception):
        pass

    def check_install(*args, **kwargs):
        assert fast.M.torch_chunk_gated_delta_rule is fast.chunk_rule
        xs = [torch.randn(1, 17, 2, 8, requires_grad=True) for _ in range(3)]
        g = -torch.rand(1, 17, 2)
        beta = torch.rand_like(g)
        options = dict(chunk_size=16, use_qk_l2norm_in_kernel=True, output_final_state=True)
        ref = original(*xs, g, beta, **options)
        got = fast.chunk_rule(*xs, g, beta, **options)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(torch.autograd.grad(got[0].sum(), xs),
                                   torch.autograd.grad(ref[0].sum(), xs), rtol=1e-5, atol=1e-5)
        raise Finished

    monkeypatch.setattr(lora, "attach_lora_modules", check_install)
    with pytest.raises(Finished):
        train_lora_torch(tmp_path, tmp_path, tmp_path, device="cpu")
    assert fast.M.torch_chunk_gated_delta_rule is original
    monkeypatch.delattr(fast.M, "l2norm")
    assert lora._install_fast_delta(model) is None
