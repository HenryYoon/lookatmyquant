"""Shared NumPy I/O for LoRA adapters and next-token training examples."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# BF16 uses unsigned storage on disk and is expanded to float32 on read.
_DTYPES = {
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "U8": np.dtype("u1"),
}
_DTYPE_NAMES = {dt.name: code for code, dt in _DTYPES.items() if code != "BF16"}
_DTYPE_NAMES["bfloat16"] = "BF16"


def _dtype_code(name: str) -> str:
    code = _DTYPE_NAMES.get(name.lower(), name.upper())
    if code not in _DTYPES:
        raise ValueError(f"Unsupported safetensors dtype {name!r}")
    return code


def _bf16_bits(array: np.ndarray) -> np.ndarray:
    x = np.asarray(array, dtype=np.float32)
    bits = x.view(np.uint32)
    high = bits >> 16
    # Exactly halfway rounds up only when the retained low bit is odd.
    rounded = (bits + (0x7FFF + (high & 1))) >> 16
    # Keep NaN payloads, including NaNs with all their payload in the low half.
    nan = high | np.where((high & 0x7F) == 0, np.uint32(0x40), np.uint32(0))
    return np.where(np.isnan(x), nan, rounded).astype("<u2")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in safetensors header")
    return result


def _check_metadata(metadata: Mapping[str, str]) -> None:
    if not isinstance(metadata, Mapping) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()
    ):
        raise ValueError("Safetensors metadata must map strings to strings")


def read_safetensors_np(path: str | Path) -> dict[str, np.ndarray]:
    """Read dense little-endian tensors, returning BF16 as exact float32 values."""
    with Path(path).open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header length in {path}")
        raw = f.read(n)
        if not raw.startswith(b"{"):
            raise ValueError(f"Invalid safetensors header in {path}")
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
        # MLX writes JSON null when the file has no metadata.
        metadata = header.pop("__metadata__", None)
        if metadata is not None:
            _check_metadata(metadata)
        entries = []
        for name, info in header.items():
            try:
                code = info["dtype"]
                dtype = _DTYPES[code]
                shape = info["shape"]
                start, end = info["data_offsets"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid safetensors entry for {name!r}: {exc}"
                ) from exc
            if (
                not isinstance(shape, list)
                or any(type(d) is not int or d < 0 for d in shape)
                or type(start) is not int
                or type(end) is not int
                or end - start != math.prod(shape) * dtype.itemsize
            ):
                raise ValueError(f"Invalid shape or byte offsets for {name!r}")
            entries.append((start, end, name, code, shape))

        # Header order is arbitrary. In storage order even empty tensors must
        # account for the data section exactly once, without gaps or overlaps.
        result = {}
        offset = 0
        for start, end, name, code, shape in sorted(entries):
            if start != offset or end > size - 8 - n:
                raise ValueError(f"Invalid safetensors byte offsets for {name!r}")
            data = np.fromfile(f, dtype=_DTYPES[code], count=math.prod(shape))
            if code == "BF16":
                data = (data.astype(np.uint32) << 16).view(np.float32)
            result[name] = data.reshape(shape)
            offset = end
        if offset != size - 8 - n:
            raise ValueError(f"Unindexed safetensors data in {path}")
        return result


def write_safetensors_np(
    path: str | Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
    dtype_map: Mapping[str, str] | None = None,
) -> None:
    """Write dense tensors, optionally overriding individual storage dtypes."""
    header: dict[str, Any] = {}
    if metadata is not None:
        _check_metadata(metadata)
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, array in tensors.items():
        if not isinstance(name, str) or name == "__metadata__":
            raise ValueError(f"Invalid tensor name {name!r}")
        code = _dtype_code((dtype_map or {}).get(name, array.dtype.name))
        end = offset + array.size * _DTYPES[code].itemsize
        header[name] = {
            "dtype": code,
            "shape": array.shape,
            "data_offsets": [offset, end],
        }
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    with Path(path).open("wb") as f:
        f.write(len(raw).to_bytes(8, "little"))
        f.write(raw)
        for name, array in tensors.items():
            code = header[name]["dtype"]
            if code == "BF16":
                array = _bf16_bits(array)
            f.write(np.ascontiguousarray(array, dtype=_DTYPES[code]))


_PREFIXES = (
    "base_model.model.",
    "language_model.model.",
    "model.language_model.",
    "language_model.",
    "model.",
)
_LORA_KEY = re.compile(r"(.+)\.lora_([ABab])((?:\.([^.]+))?\.weight)?")


def canonical_module_name(name: str) -> str:
    """Remove model wrappers and parameter suffixes without losing layer identity."""
    if match := _LORA_KEY.fullmatch(name):
        name = match[1]
    name = name.removesuffix(".weight").removesuffix(".base_layer")
    while name.startswith(_PREFIXES):
        name = next(name[len(p) :] for p in _PREFIXES if name.startswith(p))
    return name


def match_module_name(canonical: str, available: Iterable[str]) -> str | None:
    """Match a runtime module, allowing Inkling's attention projection wrapper."""
    names = available if isinstance(available, Collection) else set(available)
    if canonical in names:
        return canonical
    base = canonical.removesuffix(".linear")
    if re.fullmatch(r"layers\.\d+\.self_attn\.[qkvo]_proj", base):
        alias = base + ".linear" if base == canonical else base
        if alias in names:
            return alias
    return None


@dataclass(frozen=True)
class AdapterSpec:
    source: str
    scale: float = 1.0
    name: str | None = None
    adapter_name: str | None = None


AdapterSource = str | Path | AdapterSpec
AdapterSpecs = AdapterSource | Sequence[AdapterSource] | None
Weight = tuple[np.ndarray, np.ndarray, float]
Weights = Mapping[str, tuple[np.ndarray, np.ndarray] | Weight]


def _parse_spec(spec: AdapterSource) -> AdapterSpec:
    if isinstance(spec, AdapterSpec):
        return spec
    source = str(spec)
    prefix, _, suffix = source.rpartition(":")
    if prefix and not Path(source).expanduser().exists():
        try:
            scale = float(suffix)
        except ValueError:
            pass
        else:
            if math.isfinite(scale):
                return AdapterSpec(prefix, scale)
    return AdapterSpec(source)


def parse_adapter_specs(specs: AdapterSpecs) -> list[AdapterSpec]:
    if specs is None:
        return []
    if isinstance(specs, (str, Path, AdapterSpec)):
        specs = [specs]
    return [_parse_spec(spec) for spec in specs]


def resolve_adapter_path(source: str | Path) -> Path:
    path = Path(source).expanduser()
    if path.exists():
        return path
    repo = str(source)
    if not repo.startswith((".", "/", "~")) and re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=repo))
    raise FileNotFoundError(f"LoRA adapter not found: {source}")


@dataclass
class LoadedAdapter:
    """Each module contributes scale * ((x @ A.T) @ B.T) to its output."""

    weights: dict[str, Weight]
    format: str
    config: dict[str, Any]
    source: str
    raw_names: dict[str, str]
    extra_scale: float


def _adapter_file(source: str) -> Path:
    path = resolve_adapter_path(source)
    if path.is_dir():
        for filename in ("adapter_model.safetensors", "adapters.safetensors"):
            if (path / filename).is_file():
                return path / filename
        raise FileNotFoundError(
            f"No adapter_model.safetensors or adapters.safetensors in {path}"
        )
    if path.suffix not in (".npz", ".safetensors"):
        raise ValueError(f"Unsupported LoRA adapter file: {path}")
    return path


def _pair_keys(
    names: Iterable[str], adapter_name: str | None
) -> tuple[str, dict[str, dict[str, str]]]:
    groups: dict[str | None, dict[str, dict[str, str]]] = {}
    formats = set()
    for key in names:
        match = _LORA_KEY.fullmatch(key)
        if not match:
            continue
        base, side, suffix, label = match.groups()
        fmt = "mlx" if side.islower() else "peft" if suffix else "safetensors"
        formats.add(fmt)
        groups.setdefault(label, {}).setdefault(base, {})[side.upper()] = key
    if not groups:
        raise ValueError("No LoRA pairs found in adapter")
    if len(formats) != 1:
        raise ValueError("Mixed LoRA key conventions in one adapter")
    if adapter_name is None and len(groups) == 1:
        adapter_name = next(iter(groups))
    elif adapter_name in (None, "default"):
        # PEFT strips the adapter name on export, including "default".
        adapter_name = "default" if "default" in groups else None
    if adapter_name not in groups:
        raise ValueError(
            f"No adapter named {adapter_name!r}, available names: {list(groups)}"
        )
    return formats.pop(), groups[adapter_name]


def _matrices(name: str, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or not a.shape[0] or a.shape[0] != b.shape[1]:
        raise ValueError(
            f"Invalid LoRA shapes for {name}: A{a.shape}, B{b.shape}, "
            "expected (rank, in_features) and (out_features, rank) with matching positive rank"
        )
    return a, b


def _finite(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Expected a finite LoRA scale, got {value}")
    return value


def _divisor(rank: int, use_rslora: bool) -> float:
    return math.sqrt(rank) if use_rslora else rank


def _peft_scale(
    raw: str,
    rank: int,
    config: dict[str, Any] | None,
    patterns: list[tuple[re.Pattern[str], float]],
) -> float:
    if config is None:
        return 2.0
    alpha = config.get("lora_alpha", rank)
    # PEFT selects the first matching suffix regex on the unwrapped model.
    if patterns:
        names = (raw.removeprefix("base_model.model."), canonical_module_name(raw), raw)
        for pattern, value in patterns:
            if any(map(pattern.match, names)):
                alpha = value
                break
    return float(alpha) / _divisor(rank, config.get("use_rslora", False))


def _load(spec: AdapterSpec, path: Path) -> LoadedAdapter:
    config = None
    config_path = path.with_name("adapter_config.json")
    if path.suffix == ".npz":
        archive = np.load(path, allow_pickle=False)
    else:
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError(f"Expected a JSON object in {config_path}")
        archive = nullcontext(read_safetensors_np(path))

    weights = {}
    raw_names = {}
    with archive as tensors:
        fmt, pairs = _pair_keys(tensors, spec.adapter_name)
        if path.suffix == ".npz":
            fmt = "npz"
        patterns = [
            (re.compile(rf"(.*\.)?({key})$"), value)
            for key, value in ((config or {}).get("alpha_pattern") or {}).items()
        ]
        for raw, pair in pairs.items():
            if len(pair) != 2:
                raise ValueError(
                    f"Incomplete LoRA pair for {raw}, expected both A and B"
                )
            name = canonical_module_name(raw)
            if name in weights:
                raise ValueError(
                    f"Duplicate LoRA module {name}: {raw_names[name]} and {raw}"
                )
            a, b = tensors[pair["A"]], tensors[pair["B"]]
            if fmt == "mlx":
                a, b = a.T, b.T
            a, b = _matrices(name, a, b)
            if fmt == "peft":
                scale = _peft_scale(raw, a.shape[0], config, patterns)
            elif fmt == "mlx":
                scale = float(
                    (config or {}).get("lora_parameters", {}).get("scale", 1.0)
                )
            else:
                key = f"{raw}.scale"
                scale = float(tensors[key].item()) if key in tensors else 1.0
            weights[name] = (a, b, _finite(scale * spec.scale))
            raw_names[name] = raw
    return LoadedAdapter(weights, fmt, config or {}, spec.source, raw_names, spec.scale)


def load_adapter(
    source: AdapterSource, *, scale: float = 1.0, adapter_name: str | None = None
) -> LoadedAdapter:
    spec = _parse_spec(source)
    selected = spec.adapter_name if adapter_name is None else adapter_name
    spec = AdapterSpec(spec.source, _finite(scale * spec.scale), spec.name, selected)
    return _load(spec, _adapter_file(spec.source))


def load_adapters(specs: AdapterSpecs) -> list[LoadedAdapter]:
    return [load_adapter(spec) for spec in parse_adapter_specs(specs)]


def _suffixes(names: Iterable[str]) -> list[str]:
    return sorted({name.rsplit(".", 1)[-1] for name in names})


def inspect_adapter(source: AdapterSource) -> dict[str, Any]:
    """Summarize the selected adapter. Disk size counts the tensor file."""
    spec = _parse_spec(source)
    path = _adapter_file(spec.source)
    adapter = _load(spec, path)
    return {
        "source": adapter.source,
        "format": adapter.format,
        "num_matrices": len(adapter.weights),
        "ranks": sorted({a.shape[0] for a, _, _ in adapter.weights.values()}),
        "total_params": sum(a.size + b.size for a, b, _ in adapter.weights.values()),
        "bytes_on_disk": path.stat().st_size,
        "target_suffixes": _suffixes(adapter.weights),
        "config": adapter.config,
    }


def _prepare_weights(
    weights: Weights,
) -> dict[str, tuple[np.ndarray, np.ndarray, float | None]]:
    if not weights:
        raise ValueError("No LoRA pairs to save")
    result = {}
    for key, pair in weights.items():
        name = canonical_module_name(key)
        if not name or name in result or len(pair) not in (2, 3):
            raise ValueError(f"Invalid or duplicate LoRA entry for {key!r}")
        a, b = _matrices(name, pair[0], pair[1])
        result[name] = (a, b, _finite(pair[2]) if len(pair) == 3 else None)
    return result


def _common_scale(scales: Iterable[float | None]) -> float:
    values = set(scales)
    common = values.pop() if len(values) == 1 else None
    return common if common is not None else 1.0


def _save(
    out_dir: str | Path,
    filename: str,
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    dtype: str,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    code = _dtype_code(dtype)
    if code not in ("BF16", "F16", "F32"):
        raise ValueError(f"Unsupported LoRA dtype {dtype!r}")
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    write_safetensors_np(
        out / filename, tensors, metadata, dict.fromkeys(tensors, code)
    )
    (out / "adapter_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out


def save_peft_adapter(
    out_dir: str | Path,
    weights: Weights,
    *,
    r: int | None = None,
    lora_alpha: float | None = None,
    target_modules: Sequence[str] | str | None = None,
    base_model_name_or_path: str | None = None,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    dtype: str = "bfloat16",
    key_prefix: str = "base_model.model.model.",
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Save PEFT factors unchanged, encoding effective scales in alpha_pattern."""
    pairs = _prepare_weights(weights)
    if r is None:
        r = next(iter(pairs.values()))[0].shape[0]
    if r <= 0:
        raise ValueError("LoRA rank must be positive")
    divisor = _divisor(r, use_rslora)
    if lora_alpha is None:
        lora_alpha = divisor * _common_scale(s for _, _, s in pairs.values())
    global_scale = _finite(lora_alpha) / divisor
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "bias": "none",
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": _suffixes(pairs)
        if target_modules is None
        else target_modules,
        "use_rslora": use_rslora,
        "base_model_name_or_path": base_model_name_or_path,
    }
    tensors = {}
    ranks = {}
    alphas = {}
    for name, (a, b, effective) in pairs.items():
        rank = a.shape[0]
        scale = global_scale if effective is None else effective
        if rank != r:
            ranks[name] = rank
        if rank != r or scale != global_scale:
            alphas[name] = scale * _divisor(rank, use_rslora)
        tensors[f"{key_prefix}{name}.lora_A.weight"] = a
        tensors[f"{key_prefix}{name}.lora_B.weight"] = b
    if ranks:
        config["rank_pattern"] = ranks
    if alphas:
        config["alpha_pattern"] = alphas
    return _save(out_dir, "adapter_model.safetensors", tensors, config, dtype, metadata)


def save_mlx_adapter(
    out_dir: str | Path,
    weights: Weights,
    *,
    r: int | None = None,
    scale: float | None = None,
    num_layers: int = -1,
    keys: Sequence[str] | None = None,
    dropout: float = 0.0,
    dtype: str = "float16",
    key_prefix: str = "model.",
) -> Path:
    """Export mlx-lm's transposed factors with a single direct multiplier."""
    pairs = _prepare_weights(weights)
    max_rank = max(a.shape[0] for a, _, _ in pairs.values())
    if r is None:
        r = max_rank
    if r < max_rank:
        raise ValueError(f"MLX rank {r} cannot store a rank {max_rank} adapter")
    if scale is None:
        scale = _common_scale(s for _, _, s in pairs.values())
    scale = _finite(scale)
    if keys is None:
        keys = sorted({re.sub(r"^layers\.\d+\.", "", name) for name in pairs})
    config = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {
            "rank": r,
            "scale": scale,
            "dropout": dropout,
            "keys": keys,
        },
    }
    tensors = {}
    for name, (a, b, effective) in pairs.items():
        if effective is not None and effective != scale:
            if not scale:
                raise ValueError(
                    f"Cannot store nonzero scale for {name} with MLX scale 0"
                )
            b = b * (effective / scale)
        # mlx-lm constructs and checks every layer against the same rank.
        padding = r - a.shape[0]
        if padding:
            a = np.pad(a, ((0, padding), (0, 0)))
            b = np.pad(b, ((0, 0), (0, padding)))
        tensors[f"{key_prefix}{name}.lora_a"] = a.T
        tensors[f"{key_prefix}{name}.lora_b"] = b.T
    return _save(out_dir, "adapters.safetensors", tensors, config, dtype)


def convert_adapter(
    src: str | Path,
    dst: str | Path,
    *,
    to_format: str = "peft",
    dtype: str | None = None,
    base_model: str | None = None,
) -> Path:
    """Keep loaded float32 precision unless a lower storage precision is requested."""
    adapter = load_adapter(src)
    dtype = dtype or "float32"
    if to_format == "peft":
        return save_peft_adapter(
            dst,
            adapter.weights,
            dtype=dtype,
            base_model_name_or_path=base_model
            or adapter.config.get("base_model_name_or_path"),
        )
    if to_format == "mlx":
        return save_mlx_adapter(dst, adapter.weights, dtype=dtype)
    raise ValueError(f"Expected 'peft' or 'mlx', got {to_format!r}")


@dataclass
class TokenizedExample:
    input_ids: list[int]
    loss_mask: list[int]


def _rows(path: Path) -> Iterator[tuple[int, Any]]:
    with path.open(encoding="utf-8") as f:
        if path.suffix == ".json":
            rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError(f"Expected a JSON list in {path}")
            yield from enumerate(rows, 1)
        elif path.suffix == ".jsonl":
            for line_no, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield line_no, json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_no}: {exc.msg}") from exc
        else:
            raise ValueError(f"Expected a .json or .jsonl training file: {path}")


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return list(map(int, ids))


def _chat_ids(
    tokenizer: Any, messages: list[dict[str, Any]], *, assistant_prefix: bool = False
) -> list[int]:
    # Render a content slot in the training template. A generation prompt
    # can add different reasoning tags, and empty turns can lose their role.
    slot = "\ufffc"
    if assistant_prefix:
        messages = [*messages, {"role": "assistant", "content": slot}]
    render = getattr(tokenizer, "apply_chat_template", None)
    if callable(render) and getattr(tokenizer, "chat_template", True):
        result = render(
            messages, tokenize=not assistant_prefix, add_generation_prompt=False
        )
        if isinstance(result, Mapping):
            result = result["input_ids"]
        if not isinstance(result, str):
            return list(map(int, result))
    else:
        result = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    if assistant_prefix:
        result = result.rsplit(slot, 1)[0]
    return _encode(tokenizer, result)


def _shared_prefix(ids: list[int], prefix: list[int]) -> int:
    """A token straddling the prompt boundary belongs to the response."""
    for i, (a, b) in enumerate(zip(ids, prefix)):
        if a != b:
            return i
    return min(len(ids), len(prefix))


def _tokenize(
    row: Any, tokenizer: Any, mask_prompt: bool
) -> tuple[list[int], int, int]:
    """Return token IDs and the half-open interval of supervised tokens."""
    if not isinstance(row, dict) or not row:
        raise ValueError("Expected a training example object")
    start = 0
    if "messages" in row:
        messages = row["messages"]
        if (
            not isinstance(messages, list)
            or not messages
            or not all(
                isinstance(m, dict)
                and isinstance(m.get("role"), str)
                and isinstance(m.get("content"), str)
                for m in messages
            )
        ):
            raise ValueError("Expected nonempty messages with string role and content")
        ids = _chat_ids(tokenizer, messages)
        if mask_prompt:
            replies = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
            if not replies:
                return ids, 0, 0
            last = replies[-1]
            prefix = _chat_ids(tokenizer, messages[:last], assistant_prefix=True)
            start = _shared_prefix(ids, prefix)
            if last + 1 < len(messages):
                end = _shared_prefix(ids, _chat_ids(tokenizer, messages[: last + 1]))
                return ids, start, end
    elif isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
        ids = _encode(tokenizer, row["prompt"] + row["completion"])
        if mask_prompt:
            start = _shared_prefix(ids, _encode(tokenizer, row["prompt"]))
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None and (not ids or ids[-1] != eos):
            ids.append(int(eos))
    elif isinstance(row.get("text"), str):
        ids = _encode(tokenizer, row["text"])
    else:
        raise ValueError("Expected messages, prompt and completion, or text")
    return ids, start, len(ids)


def load_training_dataset(
    data_path: str | Path,
    tokenizer: Any,
    *,
    max_seq_len: int = 2048,
    mask_prompt: bool = False,
    split: str = "train",
) -> list[TokenizedExample]:
    """Load examples with masks aligned to token IDs, before the next-token shift."""
    path = Path(data_path).expanduser()
    if path.is_dir():
        path = path / f"{split}.jsonl"
    if max_seq_len < 2:
        raise ValueError("max_seq_len must allow at least two tokens")
    examples = []
    for number, row in _rows(path):
        try:
            ids, start, end = _tokenize(row, tokenizer, mask_prompt)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        ids = ids[:max_seq_len]
        end = min(end, len(ids))
        # Position zero has no preceding token from which to predict it.
        if end <= max(1, start):
            continue
        mask = [0] * start + [1] * (end - start) + [0] * (len(ids) - end)
        examples.append(TokenizedExample(ids, mask))
    if not examples:
        raise ValueError(f"No usable training examples with unmasked targets in {path}")
    return examples
