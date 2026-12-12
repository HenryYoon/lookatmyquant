"""Exercise the public LoRA commands using local, compressed models and adapters."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import runtime_cuda
import runtime_mlx
from runtime_mlx import cli, lora_io
from runtime_mlx.server import add_serve_args


WIDTH = 128
PROJECTION = "layers.0.self_attn.v_proj"


def _run(*args):
    assert cli.main(list(map(str, args))) == 0


def _model(root, *, opgraph=False):
    """One Llama layer with packed projections, a tied head and a real fast tokenizer."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["[UNK]", "[EOS]"] + [f"w{i}" for i in range(30)]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token=words[0]))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=words[1], unk_token=words[0])
    tokenizer.chat_template = "{% for message in messages %}{{ message.content }} {% endfor %}"
    config = dict(model_type="llama", vocab_size=len(words), hidden_size=WIDTH, intermediate_size=WIDTH,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-5,
                  max_position_embeddings=128, tie_word_embeddings=True, eos_token_id=1)
    rng = np.random.default_rng(42)
    dense = {"model.embed_tokens.weight": rng.normal(0, 0.04, (len(words), WIDTH)).astype("f")}
    for name in ("norm", "layers.0.input_layernorm", "layers.0.post_attention_layernorm"):
        dense[f"model.{name}.weight"] = np.ones(WIDTH, "f")
    arrays, matrices = {}, {}
    for owner, parts in [("self_attn", "q k v o"), ("mlp", "gate up down")]:
        for part in parts.split():
            name = f"model.layers.0.{owner}.{part}_proj.weight"
            scales = np.full(WIDTH, 0.04, "f")
            signs = rng.choice([-1, 1], WIDTH).astype("f")
            if opgraph:
                import compiler_artifact

                entry = dict(scales=scales, codes=rng.integers(4, size=(WIDTH, WIDTH)),
                             levels=np.array([-1.5, -0.5, 0.5, 1.5], "f"))
                weights, matrices[name] = compiler_artifact.encode_entry(name, entry, signs=signs)
                arrays.update(weights)
            else:
                matrices[name] = dict(shape=[WIDTH, WIDTH], bits=2)
                arrays[name + ".codes"] = rng.integers(-(2**31), 2**31, (WIDTH, WIDTH // 16), dtype=np.int32)
                arrays[name + ".scales"] = scales
                arrays[name + ".s_in"] = signs
    if opgraph:
        compiler_artifact.write_artifact(root, {**arrays, **dense}, dict(matrices=matrices, dense=list(dense)))
    else:
        root.mkdir()
        lora_io.write_safetensors_np(root / "model.safetensors", {**arrays, **dense})
        meta = dict(format="lamq-1", matrices=matrices, tables={})
        (root / "lamq.json").write_text(json.dumps(meta))
    (root / "config.json").write_text(json.dumps(config))
    tokenizer.save_pretrained(root)
    return root


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _model(tmp_path_factory.mktemp("lora") / "tiny")


@pytest.fixture
def adapter(tmp_path):
    rng = np.random.default_rng(9)
    a = rng.normal(0, 0.1, (4, WIDTH)).astype("f")
    b = rng.normal(0, 0.1, (WIDTH, 4)).astype("f")
    return runtime_mlx.save_peft_adapter(tmp_path / "a", {PROJECTION: (a, b, 2.0)}, dtype="float32")


def test_lazy_imports():
    subprocess.run([sys.executable, "-c", """
import sys
import runtime_cuda, runtime_mlx
from runtime_mlx import AdapterSpec, LoadedAdapter, inspect_adapter, convert_adapter
from runtime_mlx.cli import build_parser
build_parser()
assert not {"torch", "mlx.core", "runtime_mlx.lora", "runtime_cuda.lora", "runtime_cuda.lamq_torch"} & sys.modules.keys()
"""], check=True)


def test_info_convert_roundtrip(adapter, tmp_path, capsys):
    mlx, peft = tmp_path / "mlx", tmp_path / "peft"
    _run("lora", "convert", adapter, mlx, "--to", "mlx", "--dtype", "float32")
    _run("lora", "convert", mlx, peft, "--to", "peft", "--base-model", "test/base")
    capsys.readouterr()
    for path, fmt in [(adapter, "peft"), (mlx, "mlx"), (peft, "peft")]:
        _run("lora", "info", path, "--json")
        info = json.loads(capsys.readouterr().out)
        assert info["format"] == fmt and info["ranks"] == [4]
        assert info["num_matrices"] == 1 and info["target_suffixes"] == ["v_proj"]
        a, b, scale = runtime_mlx.load_adapter(path).weights[PROJECTION]
        if path == adapter:
            delta = scale * b @ a
        else:
            np.testing.assert_allclose(scale * b @ a, delta)
    assert info["config"]["base_model_name_or_path"] == "test/base"
    _run("lora", "info", mlx)
    assert "v_proj" in capsys.readouterr().out


@pytest.mark.parametrize(("device", "fmt"), [("mlx", "mlx"), ("cpu", "peft")])
def test_train(device, fmt, tiny, tmp_path, capsys):
    pytest.importorskip("mlx_lm" if device == "mlx" else "torch")
    data, output = tmp_path / "train.jsonl", tmp_path / "trained"
    data.write_text(json.dumps({"prompt": "w1 w2", "completion": " w3 w4 w5 w6"}) + "\n")
    _run("lora", "train", tiny, "--device", device, "--data", data, "--output", output,
         "-r", 4, "--alpha", 8, "--rslora", "--targets", "q_proj, v_proj", "--num-layers", 1,
         "--steps", 2, "--lr", "0.005", "--warmup-steps", 0, "--max-seq-len", 32,
         "--grad-accum", 1, "--grad-checkpoint", "--mask-prompt", "--dtype", "float32",
         "--format", fmt, "--log-every", 1, "--json")
    result = capsys.readouterr()
    summary = json.loads(result.out)
    assert "Step 1" in result.err
    assert summary["steps"] == 2 and summary["final_loss"] < summary["initial_loss"]
    assert summary["trainable_params"] == 2 * 2 * WIDTH * 4
    assert Path(summary["output_dir"]) == output
    saved = runtime_mlx.load_adapter(output)
    assert saved.format == fmt and set(saved.weights) == {PROJECTION, "layers.0.self_attn.q_proj"}
    assert all(np.any(b) and scale == 4 for _, b, scale in saved.weights.values())


def test_train_defaults_and_cuda_dispatch(capsys):
    pytest.importorskip("torch")
    args = ["lora", "train", "base", "--data", "train.jsonl", "--output", "result"]
    with patch("runtime_cuda.lora.train_lora_torch", return_value={"steps": 1}) as train:
        _run(*args, "--device", "cuda:2", "--json")
        assert train.call_args.args == ("base", "train.jsonl", "result")
        assert train.call_args.kwargs == dict(
            device="cuda:2", rank=16, alpha=32.0, dropout=0.0, use_rslora=False,
            target_modules=None, num_layers=-1, steps=None, epochs=1, lr=2e-4, weight_decay=0.0,
            batch_size=1, grad_accum=4, max_seq_len=1024, warmup_steps=10, grad_checkpoint=False,
            mask_prompt=False, save_format="peft", dtype="bfloat16", resume=None, seed=42,
            log_every=10, verify=True,
        )
        _run(*args, "--device", "cuda", "--resume", "init", "--no-verify", "--json")
        assert train.call_args.kwargs["resume"] == "init" and not train.call_args.kwargs["verify"]
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--device", "cuda:invalid"])
    assert exc.value.code == 2 and "--device" in capsys.readouterr().err


@pytest.mark.parametrize("opgraph", [False, True])
def test_cached_torch_generation(opgraph, tiny, tmp_path, adapter):
    torch = pytest.importorskip("torch")
    path = _model(tmp_path / "graph", opgraph=True) if opgraph else tiny
    with runtime_cuda.open_model(path, device="cpu", adapter=adapter) as (model, tok):
        assert model.engine == "lamq_torch" and runtime_cuda.eos_ids(model, tok) == {1}
        ids = [2, 3, 4]
        prompt = torch.tensor([ids])
        logits = model.target(prompt).logits[0, -1]
        stats = {}
        with patch.object(model.target, "forward", wraps=model.target.forward) as forward:
            tokens = list(runtime_cuda.stream_tokens(model, ids, max_tokens=3, stats_out=stats))
            calls = [call.kwargs for call in forward.call_args_list]
        assert [c["input_ids"].shape[1] for c in calls] == [3, 1, 1]
        cache_key = "cache" if "cache" in calls[1] else "past_key_values"
        assert calls[0].get(cache_key) is None and calls[1][cache_key] is not None
        assert tokens[0] == logits.argmax().item() and all(type(t) is int for t in tokens)
        assert stats["engine"] == "lamq_torch" and stats["generated_tokens"] == 3
        assert stats["prompt_tokens"] == 3 and stats["time_to_first_token_seconds"] > 0
        assert list(runtime_cuda.stream_tokens(model, ids, max_tokens=3, eos_ids={tokens[0]})) == tokens[:1]
        sampled = dict(max_tokens=2, temperature=0.7, seed=3, top_k=5, top_p=0.9,
                       blocked_token=tokens[0], prefill_chunk=2)
        first = list(runtime_cuda.stream_tokens(model, ids, **sampled))
        assert tokens[0] not in first and first == list(runtime_cuda.stream_tokens(model, ids, **sampled))
        runtime_cuda.detach_adapters(model)
        assert not torch.equal(logits, model.target(prompt).logits[0, -1])
    assert model.target is None


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_generate_and_chat_with_weighted_stack(device, tiny, tmp_path, adapter, monkeypatch, capsys):
    pytest.importorskip("mlx_lm" if device == "mlx" else "torch")
    other = runtime_mlx.convert_adapter(adapter, tmp_path / "b", to_format="mlx")
    stack = ["--adapter", f"{adapter}:0.5", "--adapter", f"{other}:0.5"]
    common = [tiny, "--device", device, "--max-tokens", 2]

    def generate(*args):
        _run("generate", *common, "-p", "w0 w1", "--raw", "--json", *args)
        return json.loads(capsys.readouterr().out)["text"]

    base = generate()
    single = generate("--adapter", adapter)
    assert single and single != base
    assert generate(*stack) == single
    turns = iter(["w0 w1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(turns))
    _run("chat", *common, *stack)
    assert capsys.readouterr().out.strip() == single
    _run("benchmark", *common, "--tokens", 2, 3, *stack)
    report = json.loads(capsys.readouterr().out)
    assert report["engine"] == ("mlx" if device == "mlx" else "lamq_torch")
    assert report["text"] == single


def test_mlx_load_swap_and_detach(tiny, adapter):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    model, _ = runtime_mlx.load(tiny, adapter=adapter)
    ids = mx.array([[2, 3]])
    expected = model(ids)
    rt = runtime_mlx.Runtime.load(tiny)
    before = rt.model(ids)
    assert not mx.array_equal(before, expected).item()
    stats = rt.attach_adapter([f"{adapter}:0.5", f"{adapter}:0.5"])
    assert stats["adapters"] == stats["matched_matrices"] == 2
    np.testing.assert_allclose(rt.model(ids), expected, atol=2e-6)
    rt.detach_adapters()
    assert mx.array_equal(rt.model(ids), before).item()


def test_mlx_opgraph_drafter_corrects_packed_and_gated_batches(tmp_path):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from runtime_mlx.block_q35 import BlockStage
    from runtime_mlx.test_lora_mlx import _stage

    rng = np.random.default_rng(3)
    stage = _stage(rng)
    stage.block = base = BlockStage(stage)
    block = SimpleNamespace(stages=[base], recs=[dict(linear=False, m_down=base)])
    rt = runtime_mlx.Runtime(SimpleNamespace(lamq_stages=[stage]), None, block=block)
    a = rng.normal(0, 0.1, (8, stage.n)).astype("f")
    b = rng.normal(0, 0.1, (stage.n, 8)).astype("f")
    adapter = runtime_mlx.save_peft_adapter(tmp_path / "verifier", {PROJECTION: (a, b)})
    rt.attach_adapter(adapter, quantize_q8=True)
    assert stage._lora_pair[0][0][0] == "q8_metal"
    x, up = (mx.array(rng.normal(size=(8, stage.n)).astype("f")) for _ in range(2))
    both = mx.concatenate([x, up], axis=1)
    assert block.recs[0]["m_down"] is stage.block
    for inputs, gate, kwargs in [(x, None, {}), (both, up, dict(stride=stage.n * 2, off1=stage.n))]:
        y = base(inputs, 8, **kwargs)
        corrected = stage.block(inputs, 8, **kwargs)
        assert not mx.array_equal(corrected, y).item()
        np.testing.assert_allclose(corrected, stage.correct(x, y, gate), atol=1e-5)
    rt.detach_adapters()
    assert mx.array_equal(stage.block(x, 8), base(x, 8)).item()


def test_serve_help_and_adapter_args(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--adapter PATH[:SCALE]" in help_text and "--adapter-q8" in help_text
    parser = argparse.ArgumentParser()
    add_serve_args(parser)
    default = parser.parse_args(["model"])
    assert default.adapter is None and not default.adapter_q8
    args = parser.parse_args(["model", "--adapter", "a:0.5", "--adapter", "b:0.5", "--adapter-q8"])
    assert args.adapter == ["a:0.5", "b:0.5"] and args.adapter_q8


@pytest.mark.parametrize("command", ["generate", "chat", "serve", "benchmark"])
def test_q8_rejected_before_opening_cuda_model(command, capsys):
    extra = ["--prompt", "hi"] if command in ("generate", "benchmark") else []
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "missing", "--device", "cuda:1", "--adapter", "a", "--adapter-q8", *extra])
    assert exc.value.code == 2 and "--adapter-q8" in capsys.readouterr().err


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_server_uses_adapter(tiny, adapter, device, capsys):
    if device == "mlx":
        pytest.importorskip("mlx_lm")
        from runtime_mlx.server import Engine
    else:
        pytest.importorskip("torch")
        from runtime_cuda.server import Engine

    args = cli.build_parser().parse_args(["serve", str(tiny), "--device", device, "--context", "128",
                                         "--adapter", str(adapter)])
    with closing(Engine(args)) as engine:
        job = engine.prepare({"messages": [{"role": "user", "content": "w0 w1"}], "max_tokens": 1})
        events = []
        usage, reason = engine.run(job, lambda *ev: events.append(ev), lambda: False)
        assert usage["completion_tokens"] == 1 and reason == "length"
        assert events == [("content", "w5")]
    if device == "mlx":
        assert "attached 1 LoRA adapter, matched 1 matrix" in capsys.readouterr().err


def test_inkling_cuda_requires_triton(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with pytest.raises(ValueError, match="--engine triton"):
        with runtime_cuda.open_model(tmp_path, engine="native", adapter="a"):
            pytest.fail("opened the native engine with an adapter")
    with (
        patch("runtime_cuda.inkling.schema.validate_packed_dir", return_value=[]),
        patch("transformers.AutoTokenizer.from_pretrained"),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch("runtime_cuda.inkling.model.Inkling2LoopPacked") as create,
        patch("runtime_cuda.lora.attach_adapter") as attach,
        runtime_cuda.open_model(tmp_path, engine="auto", adapter=["a", "b"]) as (model, _),
    ):
        assert model.engine == "triton"
        attach.assert_called_once_with(create.return_value, ["a", "b"])


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_qwen4_adapter_with_drafter(tiny, tmp_path, device):
    pytest.importorskip("torch")
    if device == "mlx":
        pytest.importorskip("mlx_lm")
    from transformers import AutoTokenizer
    from tests.test_qwen4_runtime import _make_mini_qwen4_fixture

    model, _, draft = _make_mini_qwen4_fixture(tmp_path)
    AutoTokenizer.from_pretrained(tiny).save_pretrained(model)
    key = "layers.3.self_attn.v_proj"
    paths = runtime_mlx.save_peft_adapter(tmp_path / "q4", {key: (np.ones((4, 64), "f"), np.ones((128, 4), "f"))})
    if device == "mlx":
        rt = runtime_mlx.Runtime.load(model, drafter=draft, adapter=paths)
        with closing(rt.model):
            assert rt.drafter is not None
            assert len(rt.model.named_lora_targets()[key].user_loras) == 1
            rt.detach_adapters()
            assert not rt.model.named_lora_targets()[key].user_loras
    else:
        with runtime_cuda.open_model(model, drafter=draft, adapter=paths) as (loaded, _):
            assert loaded.drafter is not None
            assert len(dict(loaded.target.named_lora_targets())[key].user_loras) == 1
            runtime_cuda.detach_adapters(loaded)
            assert not dict(loaded.target.named_lora_targets())[key].user_loras


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_turbo4_adapter_targets_engine(device, tiny, tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "turbo4-packed-1"}))
    if device == "mlx":
        pytest.importorskip("mlx_lm")
        engine = SimpleNamespace(mtp_variant="auto", mtp=True)
        with (
            patch("runtime_mlx.turbo4.load_turbo4", return_value=(engine, None)),
            patch("runtime_mlx.lora.attach_adapter") as attach,
        ):
            rt = runtime_mlx.Runtime.load(tmp_path, adapter=["a", "b"])
            assert rt.model is engine and rt.drafter == "auto"
            attach.assert_called_once_with(engine, ["a", "b"], quantize_q8=False)
    else:
        torch = pytest.importorskip("torch")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch("transformers.AutoTokenizer.from_pretrained"),
            patch("runtime_cuda.turbo4.Turbo4CUDAEngine") as create,
            patch("runtime_cuda.lora.attach_adapter") as attach,
            runtime_cuda.open_model(tmp_path, adapter=["a", "b"]) as (model, _),
        ):
            assert model.engine == "turbo4"
            attach.assert_called_once_with(create.return_value, ["a", "b"])
