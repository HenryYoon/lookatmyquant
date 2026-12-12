"""Interoperability tests for the NumPy LoRA format and dataset boundary."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from runtime_mlx.lora_io import (
    AdapterSpec,
    TokenizedExample,
    canonical_module_name,
    convert_adapter,
    inspect_adapter,
    load_adapter,
    load_adapters,
    load_training_dataset,
    match_module_name,
    parse_adapter_specs,
    read_safetensors_np,
    resolve_adapter_path,
    save_mlx_adapter,
    save_peft_adapter,
    write_safetensors_np,
)

Q = "layers.0.self_attn.q_proj"
V = "layers.1.self_attn.v_proj"
PREFIX = "base_model.model.model."


def factors(rank=2):
    rng = np.random.default_rng(rank)
    a = rng.normal(0, 0.2, (rank, 5)).astype(np.float32)
    b = rng.normal(0, 0.2, (7, rank)).astype(np.float32)
    return a, b


def delta(weight):
    a, b, scale = weight
    return scale * (b @ a)


def test_import_without_optional_dependencies():
    script = """
import sys
import runtime_mlx.lora_io
assert not set(sys.modules).intersection({'torch','mlx','huggingface_hub','safetensors'})
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def storage_example(path):
    x = np.array([1.0, -2.5, 0.0, 0.1, 1.00390625, 1.01171875], np.float32).reshape(
        2, 3
    )
    write_safetensors_np(
        path,
        {"bf": x, "half": x, "full": x.T},
        metadata={"format": "pt"},
        dtype_map={"bf": "BF16", "half": "float16"},
    )
    return x


def test_safetensors_numpy(tmp_path):
    path = tmp_path / "mixed.safetensors"
    x = storage_example(path)
    loaded = read_safetensors_np(path)
    assert loaded.keys() == {"bf", "half", "full"}
    assert loaded["bf"].dtype == loaded["full"].dtype == np.float32
    assert loaded["half"].dtype == np.float16
    np.testing.assert_array_equal(loaded["half"], x.astype(np.float16))
    np.testing.assert_array_equal(loaded["full"], x.T)
    # The two exact halfway cases round to the lower and upper even mantissa.
    np.testing.assert_array_equal(
        loaded["bf"], [[1.0, -2.5, 0.0], [0.10009765625, 1.0, 1.015625]]
    )


def test_all_bfloat16_bit_patterns(tmp_path):
    path = tmp_path / "bits.safetensors"
    bits = np.arange(1 << 16, dtype=np.uint32) << 16
    write_safetensors_np(
        path, {"x": bits.view(np.float32)}, dtype_map={"x": "bfloat16"}
    )
    np.testing.assert_array_equal(read_safetensors_np(path)["x"].view(np.uint32), bits)


def test_safetensors_other_dtypes_and_shapes(tmp_path):
    path = tmp_path / "other.safetensors"
    tensors = {
        "scalar": np.array(1.0 / 3, np.float64),
        "i32": np.array([-5, 0, 7], dtype=">i4"),
        "i64": np.array([2**60 + 1], np.int64),
        "bytes": np.arange(11, dtype=np.uint8),
        "empty": np.empty((3, 0), np.float32),
    }
    write_safetensors_np(path, tensors)
    loaded = read_safetensors_np(path)
    for key, x in tensors.items():
        assert loaded[key].dtype.name == x.dtype.name
        np.testing.assert_array_equal(loaded[key], x)


def test_safetensors_pytorch_interop(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    path = tmp_path / "torch.safetensors"
    x = torch.from_numpy(storage_example(path))
    tensors = st.load_file(str(path))
    assert torch.equal(tensors["bf"], x.bfloat16())
    assert tensors["bf"].dtype == torch.bfloat16
    assert torch.equal(tensors["half"], x.half())
    assert torch.equal(tensors["full"], x.T)
    with st.safe_open(str(path), framework="pt") as f:
        assert f.metadata() == {"format": "pt"}
    other = tmp_path / "from_torch.safetensors"
    st.save_file(tensors, str(other))
    loaded = read_safetensors_np(other)
    for name, tensor in tensors.items():
        np.testing.assert_array_equal(loaded[name], tensor.float().numpy())


def test_safetensors_mlx_interop(tmp_path):
    mx = pytest.importorskip("mlx.core")
    path = tmp_path / "mlx.safetensors"
    x = storage_example(path)
    tensors, metadata = mx.load(str(path), return_metadata=True)
    assert metadata == {"format": "pt"}
    assert tensors["bf"].dtype == mx.bfloat16
    assert tensors["half"].dtype == mx.float16
    assert tensors["full"].dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(tensors["full"]), x.T)
    other = tmp_path / "from_mlx.safetensors"
    mx.save_safetensors(str(other), tensors)
    loaded = read_safetensors_np(other)
    for name, tensor in tensors.items():
        np.testing.assert_array_equal(
            loaded[name], np.asarray(tensor.astype(mx.float32))
        )


@pytest.mark.parametrize("offsets", [[0, 3], [1, 5], [-1, 3], [0, 4]])
def test_safetensors_reject_bad_layout(tmp_path, offsets):
    path = tmp_path / "bad.safetensors"
    raw = json.dumps(
        {"x": {"dtype": "F32", "shape": [1], "data_offsets": offsets}}
    ).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"12345")
    with pytest.raises(ValueError, match="offsets|Unindexed"):
        read_safetensors_np(path)


@pytest.mark.parametrize(
    "key, expected",
    [
        (PREFIX + Q, Q),
        (PREFIX + Q + ".base_layer.weight", Q),
        (PREFIX + Q + ".lora_A.default.weight", Q),
        (
            "base_model.model.model.language_model.layers.3.mlp.gate_proj",
            "layers.3.mlp.gate_proj",
        ),
        ("model.layers.2.linear_attn.in_proj_qkv", "layers.2.linear_attn.in_proj_qkv"),
        (
            "layers.5.mlp.shared_expert.down_proj",
            "layers.5.mlp.shared_expert.down_proj",
        ),
        (
            "model.language_model.layers.0.per_layer_input_gate",
            "layers.0.per_layer_input_gate",
        ),
        ("language_model.model." + V + ".lora_b", V),
        ("language_model." + Q + ".linear.weight", Q + ".linear"),
        ("lm_head", "lm_head"),
    ],
)
def test_canonical_names(key, expected):
    assert canonical_module_name(key) == expected


@pytest.mark.parametrize("projection", list("qkvo"))
def test_inkling_alias_only_for_attention_projections(projection):
    name = f"layers.12.self_attn.{projection}_proj"
    alias = name + ".linear"
    assert match_module_name(name, iter([alias, name])) == name
    assert match_module_name(name, [alias]) == alias
    assert match_module_name(alias, [name]) == name
    assert match_module_name(name, [Q, V]) is None
    assert (
        match_module_name("layers.2.mlp.up_proj", ["layers.2.mlp.up_proj.linear"])
        is None
    )


def test_adapter_specs(tmp_path):
    path = tmp_path / "v:0.5"
    path.mkdir()
    given = AdapterSpec("org/repo", scale=0.125, name="custom", adapter_name="a")
    assert parse_adapter_specs(None) == []
    assert parse_adapter_specs(path) == [AdapterSpec(str(path))]
    assert parse_adapter_specs(
        [str(path), f"{path}:-2", "./dir:0.5", "org/repo:7.5e-1", given]
    ) == [
        AdapterSpec(str(path)),
        AdapterSpec(str(path), -2.0),
        AdapterSpec("./dir", 0.5),
        AdapterSpec("org/repo", 0.75),
        given,
    ]
    for source in (
        "a:NaN",
        "a:inf",
        "a:1e999",
        "a:oops",
        ":0.5",
        "a:",
        r"C:\adapters\x",
    ):
        assert parse_adapter_specs(source) == [AdapterSpec(source)]


def test_resolve_paths(monkeypatch, tmp_path):
    calls = []

    def snapshot_download(*, repo_id):
        calls.append(repo_id)
        return str(tmp_path)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.chdir(tmp_path)
    local = Path("org/local")
    local.mkdir(parents=True)
    assert resolve_adapter_path("org/local") == local
    assert resolve_adapter_path("org/remote") == tmp_path
    for missing in ("./missing", "/missing", "~/missing", "a/b/c"):
        with pytest.raises(FileNotFoundError):
            resolve_adapter_path(missing)
    assert calls == ["org/remote"]


@pytest.mark.parametrize("rslora, base_scale", [(False, 1.5), (True, 3.0)])
def test_peft_scale_and_stacking(tmp_path, rslora, base_scale):
    a, b = factors(4)
    out = save_peft_adapter(
        tmp_path / "peft",
        {Q: (a, b)},
        lora_alpha=6,
        use_rslora=rslora,
        dtype="float32",
        base_model_name_or_path="org/base",
        lora_dropout=0.25,
    )
    spec = AdapterSpec(str(out), 0.25)
    loaded = load_adapter(spec, scale=-2)
    assert loaded.format == "peft"
    assert loaded.extra_scale == -0.5
    assert loaded.raw_names == {Q: PREFIX + Q}
    assert loaded.config == {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "inference_mode": True,
        "r": 4,
        "lora_alpha": 6,
        "use_rslora": rslora,
        "target_modules": ["q_proj"],
        "base_model_name_or_path": "org/base",
        "lora_dropout": 0.25,
    }
    x, y, scale = loaded.weights[Q]
    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(y, b)
    assert scale == base_scale * -0.5
    both = load_adapters([out / "adapter_model.safetensors", f"{out}:0.25"])
    assert [m.weights[Q][2] for m in both] == [base_scale, 0.25 * base_scale]
    assert load_adapters(None) == []


def test_peft_bfloat16_and_inspection(tmp_path):
    a, b = factors()
    out = save_peft_adapter(
        tmp_path, {Q: (a, b)}, lora_alpha=4, metadata={"format": "pt"}
    )
    path = out / "adapter_model.safetensors"
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    assert header[PREFIX + Q + ".lora_A.weight"]["dtype"] == "BF16"
    assert header["__metadata__"] == {"format": "pt"}
    adapter = load_adapter(path)
    x, y, scale = adapter.weights[Q]
    assert x.dtype == y.dtype == np.float32
    np.testing.assert_allclose(x, a, rtol=0.004)
    np.testing.assert_allclose(y, b, rtol=0.004)
    assert scale == 2.0
    assert inspect_adapter(tmp_path) == {
        "source": str(tmp_path),
        "format": "peft",
        "num_matrices": 1,
        "ranks": [2],
        "total_params": a.size + b.size,
        "bytes_on_disk": path.stat().st_size,
        "target_suffixes": ["q_proj"],
        "config": adapter.config,
    }


@pytest.mark.parametrize("rslora", [False, True])
def test_peft_patterns_preserve_factors_and_deltas(tmp_path, rslora):
    weights = {Q: (*factors(2), 0.125), V: (*factors(3), 1.75)}
    save_peft_adapter(
        tmp_path, weights, r=2, lora_alpha=6, use_rslora=rslora, dtype="F32"
    )
    loaded = load_adapter(tmp_path)
    assert loaded.config["rank_pattern"] == {V: 3}
    assert set(loaded.config["alpha_pattern"]) == {Q, V}
    assert inspect_adapter(tmp_path)["ranks"] == [2, 3]
    for name, (a, b, scale) in weights.items():
        x, y, s = loaded.weights[name]
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(y, b)
        assert s == pytest.approx(scale)
        np.testing.assert_array_equal(delta(loaded.weights[name]), delta(weights[name]))


def test_named_peft_and_alpha_regex(tmp_path):
    path = tmp_path / "custom.safetensors"
    tensors = {}
    for label, rank in (("other", 5), ("default", 2)):
        for name in (Q, V):
            a, b = factors(rank)
            tensors[f"{PREFIX}{name}.lora_A.{label}.weight"] = a
            tensors[f"{PREFIX}{name}.lora_B.{label}.weight"] = b
    write_safetensors_np(path, tensors)
    config = {
        "r": 99,
        "lora_alpha": 30,
        "alpha_pattern": {
            r"^model\.layers\.\d+\.self_attn\.q_proj": 10,
            "q_proj": 50,
            "v_proj": 6,
        },
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    default = load_adapter(path)
    assert default.weights[Q][2] == 5
    assert default.weights[V][2] == 3
    other = AdapterSpec(str(path), 0.5, adapter_name="other")
    assert load_adapter(other).weights[Q][2] == 1
    assert load_adapter(other, adapter_name="default").weights[Q][2] == 2.5
    with pytest.raises(ValueError, match="missing"):
        load_adapter(path, adapter_name="missing")


def test_peft_fallbacks(tmp_path):
    a, b = factors()
    path = tmp_path / "adapter_model.safetensors"
    write_safetensors_np(
        path, {Q + ".lora_A.only.weight": a, Q + ".lora_B.only.weight": b}
    )
    assert load_adapter(tmp_path).weights[Q][2] == 2.0
    (tmp_path / "adapter_config.json").write_text("{}")
    assert load_adapter(path).weights[Q][2] == 1.0


def test_peft_unnamed_default_and_duplicate_modules(tmp_path):
    path = tmp_path / "adapter_model.safetensors"
    a, b = factors()
    tensors = {Q + ".lora_A.weight": a, Q + ".lora_B.weight": b}
    write_safetensors_np(path, tensors)
    assert load_adapter(path, adapter_name="default").weights[Q][2] == 2.0
    write_safetensors_np(
        path, {**tensors, **{PREFIX + k: v for k, v in tensors.items()}}
    )
    with pytest.raises(ValueError, match="Duplicate LoRA module"):
        load_adapter(path)


def test_mlx_transposes_and_direct_scale(tmp_path):
    a, b = factors(3)
    out = save_mlx_adapter(
        tmp_path,
        {Q: (a, b), V: (a, b, -0.75)},
        scale=3.0,
        dropout=0.1,
        num_layers=2,
        dtype="float32",
    )
    path = out / "adapters.safetensors"
    raw = read_safetensors_np(path)
    np.testing.assert_array_equal(raw[f"model.{Q}.lora_a"], a.T)
    np.testing.assert_array_equal(raw[f"model.{Q}.lora_b"], b.T)
    np.testing.assert_array_equal(raw[f"model.{V}.lora_b"], -0.25 * b.T)
    loaded = load_adapter(path)
    assert loaded.format == "mlx"
    assert loaded.config == {
        "fine_tune_type": "lora",
        "num_layers": 2,
        "lora_parameters": {
            "rank": 3,
            "scale": 3,
            "dropout": 0.1,
            "keys": ["self_attn.q_proj", "self_attn.v_proj"],
        },
    }
    x, y, s = loaded.weights[Q]
    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(y, b)
    assert s == 3.0
    np.testing.assert_array_equal(delta(load_adapter(out).weights[V]), -0.75 * (b @ a))


@pytest.mark.parametrize("dtype", ["float16", "float32", None])
def test_peft_to_mlx_to_peft(tmp_path, dtype):
    weights = {Q: (*factors(3), 1.75), V: (*factors(3), 1.75)}
    src = save_peft_adapter(tmp_path / "src", weights, dtype="float32")
    mid = convert_adapter(src, tmp_path / "mid", to_format="mlx", dtype=dtype)
    dst = convert_adapter(mid, tmp_path / "dst", dtype=dtype, base_model="org/example")
    for path in (mid, dst):
        loaded = load_adapter(path)
        for name, w in weights.items():
            error = np.max(np.abs(delta(loaded.weights[name]) - delta(w)))
            if dtype == "float16":
                assert error < 1e-3
            else:
                assert error == 0
    assert load_adapter(dst).config["base_model_name_or_path"] == "org/example"


def test_sentinel_cartridge_and_mixed_rank_conversion(tmp_path):
    src = tmp_path / "cartridge.npz"
    a, b = factors(2)
    x, y = factors(4)
    np.savez(
        src,
        **{
            f"model.{Q}.lora_A": a.astype("f2"),
            f"model.{Q}.lora_B": b,
            f"model.{Q}.scale": np.array([0.5]),
            V + ".lora_A": x,
            V + ".lora_B": y,
        },
    )
    adapter = load_adapter(src)
    assert adapter.format == "npz"
    assert adapter.raw_names == {Q: "model." + Q, V: V}
    assert adapter.weights[Q][0].dtype == np.float32
    assert adapter.weights[Q][2] == 0.5
    assert adapter.weights[V][2] == 1
    for fmt in ("peft", "mlx"):
        loaded = load_adapter(convert_adapter(src, tmp_path / fmt, to_format=fmt))
        for key in adapter.weights:
            np.testing.assert_array_equal(
                delta(loaded.weights[key]), delta(adapter.weights[key])
            )
        if fmt == "mlx":
            assert loaded.config["lora_parameters"]["rank"] == 4
            assert loaded.weights[Q][0].shape == (4, 5)


@pytest.mark.parametrize("shape", [(2,), (2, 3, 4), (0, 5), (1, 5)])
def test_invalid_shapes(tmp_path, shape):
    path = tmp_path / "bad.safetensors"
    tensors = {Q + ".lora_A": np.zeros(shape), Q + ".lora_B": np.zeros((7, 2))}
    write_safetensors_np(path, tensors)
    with pytest.raises(ValueError, match="shapes.*q_proj"):
        load_adapter(path)


def test_raw_safetensors_and_missing_pairs(tmp_path):
    path = tmp_path / "raw.safetensors"
    a, b = factors()
    write_safetensors_np(path, {V + ".lora_A": a, V + ".lora_B": b})
    raw = load_adapter(path)
    assert raw.format == "safetensors"
    assert raw.weights[V][2] == 1
    write_safetensors_np(path, {Q + ".lora_A.weight": a})
    with pytest.raises(ValueError, match="Incomplete"):
        load_adapter(path)
    write_safetensors_np(path, {"unrelated": a})
    with pytest.raises(ValueError, match="No LoRA pairs"):
        load_adapter(path)
    with pytest.raises(FileNotFoundError):
        load_adapter(tmp_path)


class Tokenizer:
    eos_token_id = ord("~")
    chat_template = "role tags"

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join(f"<{m['role']}>{m['content']}~" for m in messages)
        if add_generation_prompt:
            text += "<assistant><prefill>"
        return {"input_ids": self.encode(text)} if tokenize else text


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def example(text, target=None):
    start = 0 if target is None else text.rindex(target)
    end = len(text) if target is None else start + len(target)
    return TokenizedExample(
        list(map(ord, text)), [int(start <= i < end) for i in range(len(text))]
    )


@pytest.mark.parametrize("mask", [True, False])
def test_training_splits_and_completion_eos(tmp_path, mask):
    write_rows(
        tmp_path / "train.jsonl",
        {"prompt": "q", "completion": "answer"},
        {"prompt": "q", "completion": "answer~"},
        {"text": "abc"},
    )
    write_rows(tmp_path / "valid.jsonl", {"text": "validation"})
    answer = example("qanswer~", "answer~" if mask else None)
    assert load_training_dataset(tmp_path, Tokenizer(), mask_prompt=mask) == [
        answer,
        answer,
        example("abc"),
    ]
    assert load_training_dataset(tmp_path, Tokenizer(), split="valid") == [
        example("validation")
    ]
    with pytest.raises(FileNotFoundError, match="test.jsonl"):
        load_training_dataset(tmp_path, Tokenizer(), split="test")


@pytest.mark.parametrize("mask", [True, False])
def test_chat_only_last_response(tmp_path, mask):
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "old"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "new"},
    ]
    more = [*messages, {"role": "user", "content": "next"}]
    path = tmp_path / "data.json"
    path.write_text(json.dumps([{"messages": messages}, {"messages": more}]))
    chat = "<system>rules~<user>first~<assistant>old~<user>second~<assistant>new~"
    target = "new~" if mask else None
    assert load_training_dataset(path, Tokenizer(), mask_prompt=mask) == [
        example(chat, target),
        example(chat + "<user>next~", target),
    ]


def test_chat_without_template_and_no_eos(tmp_path):
    tokenizer = SimpleNamespace(
        chat_template=None, encode=lambda text: list(map(ord, text))
    )
    path = write_rows(
        tmp_path / "data.jsonl",
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        },
        {"prompt": "a", "completion": "b"},
    )
    assert load_training_dataset(path, tokenizer, mask_prompt=True) == [
        example("user: hi\nassistant: hello", "hello"),
        example("ab", "b"),
    ]


def test_reply_starting_with_turn_separator(tmp_path):
    path = write_rows(
        tmp_path / "train.jsonl",
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "~hi"},
            ]
        },
    )
    assert load_training_dataset(path, Tokenizer(), mask_prompt=True) == [
        example("<user>q~<assistant>~hi~", "~hi~")
    ]


def test_completion_token_crosses_boundary(tmp_path):
    class MergingTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            return super().encode(text.replace(" a", "_"), **kwargs)

    path = write_rows(
        tmp_path / "train.jsonl", {"prompt": "q ", "completion": "answer"}
    )
    assert load_training_dataset(path, MergingTokenizer(), mask_prompt=True) == [
        example("q_nswer~", "_nswer~")
    ]


def test_truncate_and_drop_without_targets(tmp_path):
    path = write_rows(
        tmp_path / "data.jsonl",
        {"text": "x"},
        {"text": ""},
        {"messages": [{"role": "user", "content": "missing answer"}]},
        {"prompt": "1234", "completion": "abc"},
        {"prompt": "123", "completion": "abc"},
        {"text": "abcdef"},
    )
    assert load_training_dataset(
        path, Tokenizer(), mask_prompt=True, max_seq_len=4
    ) == [example("123a", "a"), example("abcd")]
    with pytest.raises(ValueError, match="max_seq_len"):
        load_training_dataset(path, Tokenizer(), max_seq_len=1)


@pytest.mark.parametrize(
    "filename, data",
    [
        ("empty.jsonl", "\n"),
        ("truncated.jsonl", '{"prompt":"ab","completion":"c"}'),
        ("bad.jsonl", '{"prompt":42,"completion":"a"}'),
        ("invalid.jsonl", "not json"),
        ("invalid.json", "{}"),
        ("empty.json", "[]"),
        ("bad.json", '[{"messages":[{"role":"assistant"}]}]'),
        ("missing.json", '[{"input":"ignored"}]'),
        ("text.txt", "abc"),
    ],
)
def test_invalid_datasets(tmp_path, filename, data):
    path = tmp_path / filename
    path.write_text(data)
    with pytest.raises(ValueError, match=filename):
        load_training_dataset(path, Tokenizer(), max_seq_len=2, mask_prompt=True)
