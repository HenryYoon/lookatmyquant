"""Low-rank adapters over frozen LookAtMyQuant MLX models."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from types import FunctionType
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.nn.utils import checkpoint
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import lora_io, runtime
from .chunk_gdn import chunk_gated_delta_mlx


def _shape(linear):
    if isinstance(linear, nn.Linear):
        return linear.weight.shape
    return linear.out_features, linear.in_features


class LAMQLoRALinear(nn.Module):
    """mlx-lm's adapter parameter layout, independent of the base weight codec."""

    def __init__(self, linear, r=8, scale=20.0, dropout=0.0):
        super().__init__()
        if r < 1:
            raise ValueError("LoRA rank must be positive")
        self.linear = linear
        if isinstance(linear, nn.Module):
            linear.freeze()
        self.out_features, self.in_features = _shape(linear)
        limit = 1 / math.sqrt(self.in_features)
        self.lora_a = mx.random.uniform(-limit, limit, (self.in_features, r))
        self.lora_b = mx.zeros((r, self.out_features))
        self.scale = float(scale)
        self.dropout = nn.Dropout(p=dropout)

    def delta(self, x):
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        return (self.scale * z).astype(x.dtype)

    def __call__(self, x):
        return self.linear(x) + self.delta(x)

    def to_peft_arrays(self) -> lora_io.Weight:
        return (
            np.asarray(self.lora_a.T.astype(mx.float32)),
            np.asarray(self.lora_b.T.astype(mx.float32)),
            self.scale,
        )


def _match_adapters(loaded_adapters, shapes):
    """Validate the entire replacement before changing any active projection."""
    grouped = {}
    matched = unmatched = 0
    for adapter in loaded_adapters:
        before = matched
        for name, (a, b, scale) in adapter.weights.items():
            key = lora_io.match_module_name(name, shapes)
            if key is None:
                unmatched += 1
                continue
            m, n = shapes[key]
            if a.shape[1] != n or b.shape != (m, a.shape[0]):
                raise ValueError(
                    f"LoRA shape mismatch for {key}: {a.shape}, {b.shape} "
                    f"on a projection with {n} inputs and {m} outputs"
                )
            grouped.setdefault(key, []).append((a, b, scale))
            matched += 1
        if matched == before:
            raise ValueError(f"LoRA adapter {adapter.source!r} matched 0 matrices on this model")
    return grouped, dict(matched_matrices=matched, unmatched_matrices=unmatched, adapters=len(loaded_adapters))


def _factors(entries):
    return [(mx.array(a.T), mx.array(b.T), scale) for a, b, scale in entries]


def _add_deltas(x, y, factors):
    for a, b, scale in factors:
        y = y + (scale * ((x @ a) @ b)).astype(y.dtype)
    return y


class _InferenceLinear(nn.Module):
    def __init__(self, linear, entries):
        super().__init__()
        self.linear = linear
        self._factors = _factors(entries)
        self.train(linear.training)

    def __call__(self, x):
        return _add_deltas(x, self.linear(x), self._factors)


def _linears(model):
    """Index the actual mlx-lm paths as well as the portable adapter names."""
    if not isinstance(model, nn.Module):
        return {}
    result = {}
    for path, layer in model.named_modules():
        if not path or "._next." in path:
            continue
        name = lora_io.canonical_module_name(path).replace(".inner.", ".")
        if isinstance(layer, _InferenceLinear):
            layer = layer.linear
        elif name.endswith(".linear") and name.removesuffix(".linear") in result:
            continue
        if isinstance(layer, nn.Linear) or (
            hasattr(layer, "in_features") and hasattr(layer, "out_features") and hasattr(layer, "to_lora")
        ):
            result[name] = (path, layer)
    return result


def detach_adapters(model) -> None:
    """Restore the exact original modules and execution paths."""
    if hasattr(model, "clear_adapters"):
        model.clear_adapters()
        return
    undo = getattr(model, "_lamq_undo_adapters", None)
    if undo is not None:
        undo(model)
        del model._lamq_undo_adapters


def attach_adapter(model, adapters, *, quantize_q8: bool = False) -> dict[str, Any]:
    """Replace the active stack. Each source may carry its own signed multiplier."""
    loaded = lora_io.load_adapters(adapters)
    if hasattr(model, "attach_adapter"):
        return model.attach_adapter(loaded)

    linears = _linears(model)
    shapes = {key: _shape(layer) for key, (_, layer) in linears.items()}
    stages = getattr(model, "lamq_stages", ())
    packed = {}
    for stage in stages:
        for attr, path in stage.names.items():
            lo, hi = stage.slices[attr]
            packed[lora_io.canonical_module_name(path)] = (hi - lo, stage.n)
    grouped, stats = _match_adapters(loaded, {**shapes, **packed})
    # Leave even the single-token fused path untouched for a freshly initialized adapter.
    replacements, originals, cartridges = [], [], {}
    for name, entries in grouped.items():
        entries = [e for e in entries if e[2] and np.any(e[1]) and np.any(e[0])]
        if name in packed:
            # Use a separate cartridge for each contribution to a given slice.
            for i, entry in enumerate(entries):
                cartridges.setdefault(str(i), {})[name] = entry
        elif entries:
            path, linear = linears[name]
            replacements.append((path, _InferenceLinear(linear, entries)))
            originals.append((path, linear))

    detach_adapters(model)
    if not (cartridges or replacements):
        return stats
    previous = []
    if cartridges:
        from .fast_q35 import LoRACartridgeBank

        previous = [(st, st.correction, st._lora_pair) for st in stages]
        bank = LoRACartridgeBank(model)
        for key, parts in cartridges.items():
            bank.add_cartridge(key, parts, quantize_q8=quantize_q8)
        bank.set_active(dict.fromkeys(cartridges, 1.0))

    overrides = []
    if replacements:
        model.update_modules(tree_unflatten(replacements))
        for path, module in model.named_modules():
            # Gemma's fast decoder bypasses the individual linears. Qwen's fused
            # delta network caches a concatenation of the two dense gate weights.
            if hasattr(module, "_lamq_fast"):
                overrides.append((module, "_lamq_on", getattr(module, "_lamq_on", True)))
                module._lamq_on = False
            if hasattr(module, "w_ab") and any(
                key.startswith(path + ".inner.in_proj_") for key, _ in replacements
            ):
                overrides.append((module, "ok", module.ok))
                module.ok = False

    def undo(model):
        for stage, correction, pair in previous:
            stage._x = stage._y = None
            stage.correction, stage._lora_pair = correction, pair
        if originals:
            model.update_modules(tree_unflatten(originals))
        for module, attr, value in overrides:
            setattr(module, attr, value)

    model._lamq_undo_adapters = undo
    return stats


def _chunk_update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, *,
                  use_kernel=False, lower_bound=None, allow_neg_eigval=False):
    # mlx-lm normalizes/scales q and k before the call. Compute log decay
    # directly: log(compute_g(...)) loses large negative values to underflow.
    rate = mx.exp(A_log.astype(mx.float32))
    if lower_bound is None:
        g = -rate * nn.softplus(a + dt_bias)
    else:
        g = lower_bound * mx.sigmoid(rate * (a.astype(mx.float32) + dt_bias))
    return chunk_gated_delta_mlx(q, k, v, g, mx.sigmoid(b), state, mask,
                                 allow_neg_eigval=allow_neg_eigval)


@lru_cache(None)
def _training_gdn_class(cls):
    # mlx-lm imports the recurrence as a module global. Give this subclass a
    # private binding, preserving each architecture's projections, convolution,
    # normalization, gate and parameter paths. Never patch mlx-lm's globals.
    call = cls.__call__

    def bind(update):
        fn = FunctionType(call.__code__, {**call.__globals__, "gated_delta_update": update},
                          call.__name__, call.__defaults__, call.__closure__)
        fn.__kwdefaults__ = call.__kwdefaults__
        return fn

    train = bind(_chunk_update)
    selective = bind(mx.checkpoint(_chunk_update))

    class TrainingGDN(cls):
        _checkpoint_core = False

        def __call__(self, *args, **kwargs):
            cache = args[2] if len(args) > 2 else kwargs.get("cache")
            if not self.training or cache is not None:
                return call(self, *args, **kwargs)
            if self._checkpoint_core and args and _checkpoint_core_only(args[0]):
                return selective(self, *args, **kwargs)
            return train(self, *args, **kwargs)

    return TrainingGDN


def _checkpoint_core_only(x):
    # Replaying a packed gate/up projection decodes a full [intermediate,
    # hidden] matrix. Save the two BF16 activations when together they are
    # smaller than that matrix. Larger batches checkpoint the entire layer.
    return 2 * (x.size // x.shape[-1]) <= x.shape[-1]


def _prepare_layers(model, first):
    model._first_trainable = first
    for module in model.modules():
        cls = type(module)
        if cls.__name__.endswith("GatedDeltaNet") and "gated_delta_update" in cls.__call__.__code__.co_names:
            module.__class__ = _training_gdn_class(cls)
    if first:
        layer = model.layers[first - 1]
        path = next(k for k, mod in model.named_modules() if mod is layer)
        model.update_modules(tree_unflatten([(path, _WrappedLayer(layer, _detach_output))]))


def _prepare_opgraph(model, directory):
    from .fast_q35 import FastTable

    cfg = json.loads((directory / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    if text.get("dtype", text.get("torch_dtype")) != "bfloat16" or not text.get("linear_num_value_heads"):
        return
    model._selective_checkpoint = True
    # The inference loader promotes the small uncoded tensors to float32.
    # Use the model's native activation dtype, keeping the decay, state,
    # LoRA parameters, loss and optimizer in float32.
    for module in model.modules():
        if isinstance(module, FastTable):
            module.training_dtype = mx.bfloat16
        elif isinstance(module, (nn.RMSNorm, nn.Linear, nn.Conv1d)):
            module.set_dtype(mx.bfloat16)
        elif type(module).__name__.endswith("GatedDeltaNet"):
            module.norm.set_dtype(mx.bfloat16)


def _detach_output(layer):
    def call(*args, **kwargs):
        result = tree_map(lambda x: mx.stop_gradient(x) if isinstance(x, mx.array) else x,
                          layer(*args, **kwargs))
        mx.eval(result)
        return result

    return call


class _TrainableQwen4(nn.Module):
    """Expose only the low-rank parameters of the standalone packed engine to MLX."""

    def __init__(self, base, adapters, first):
        super().__init__()
        self.base = base
        self.adapters = adapters
        for adapter in adapters.values():
            adapter.linear.train_lora = adapter
        base.set_training_mode(True, first)

    def __call__(self, inputs, cache=None, **kwargs):
        return self.base(inputs, cache=cache, **kwargs)


def _targeted(name, targets, first):
    parts = name.split(".")
    if len(parts) < 3 or parts[0] != "layers" or not parts[1].isdigit() or int(parts[1]) < first:
        return False
    if targets is not None:
        return any(name == key or name.endswith("." + key) for key in targets)
    return parts[2] in {"self_attn", "linear_attn", "attention", "mlp", "feed_forward"} and (
        parts[2] != "mlp" or len(parts) == 4 or parts[3] == "shared_expert"
    )


def _resume_adapters(adapters, source):
    loaded = lora_io.load_adapter(source)
    grouped, _ = _match_adapters([loaded], {name: _shape(layer) for name, layer in adapters.items()})
    for name, entries in grouped.items():
        layer = adapters[name]
        ((a, b, scale),) = entries
        if a.shape[0] != layer.lora_a.shape[1]:
            raise ValueError(
                f"LoRA rank mismatch for {name}: loaded {a.shape[0]}, expected {layer.lora_a.shape[1]}"
            )
        layer.lora_a = mx.array(a.T)
        layer.lora_b = mx.array(b.T) * (scale / layer.scale)


def load_for_lora_training(
    path_or_repo,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_modules: Sequence[str] | None = None,
    num_layers: int = -1,
    use_rslora: bool = False,
    verify: bool = True,
    resume: str | Path | None = None,
    **load_kwargs,
):
    """Load a compressed decoder and expose only the selected LoRA factors to AdamW."""
    if rank < 1 or num_layers == 0 or num_layers < -1:
        raise ValueError("rank must be positive and num_layers must be positive or -1")
    if not 0 <= dropout < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected 0 <= dropout < 1 and a finite, positive alpha")
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    if target_modules is not None:
        target_modules = [lora_io.canonical_module_name(key) for key in target_modules]
    scale = alpha / (math.sqrt(rank) if use_rslora else rank)
    directory = runtime.resolve_path(path_or_repo)
    fmt = runtime.detect_format(directory)
    load_kwargs.pop("fastpath", None)
    load_kwargs.pop("fuse", None)
    if fmt == "turbo4-packed-1":
        from .turbo4.engine import load_turbo4_trainable_mlx

        model, tokenizer = load_turbo4_trainable_mlx(directory, verify=verify, **load_kwargs)
    elif fmt in {"lamq", "opgraph-packed-1", "qwen4-packed-1"}:
        model, tokenizer = runtime.load(directory, verify=verify, fastpath=False, fuse=False, **load_kwargs)
    else:
        raise ValueError(f"MLX LoRA training is unavailable for {fmt}")

    first = 0 if num_layers == -1 else max(0, len(model.layers) - num_layers)
    if fmt == "qwen4-packed-1":
        available = {
            name: (name, linear)
            for name, linear in model.named_lora_targets().items()
            if hasattr(linear, "in_features")
        }
    else:
        model.freeze()
        if fmt == "opgraph-packed-1":
            _prepare_opgraph(model, directory)
        available = _linears(model)
    adapters = {
        name: LAMQLoRALinear(linear, rank, scale, dropout)
        for name, (_, linear) in available.items()
        if _targeted(name, target_modules, first)
    }
    if not adapters:
        raise ValueError(f"No LoRA training projections matched {target_modules!r} in {fmt}")
    if resume is not None:
        _resume_adapters(adapters, resume)
    # Explicit targets may start later than the requested layer range.
    first = min(int(k.split(".")[1]) for k in adapters)
    if fmt == "qwen4-packed-1":
        model = _TrainableQwen4(model, adapters, first)
    else:
        model.update_modules(tree_unflatten([(available[k][0], v) for k, v in adapters.items()]))
        _prepare_layers(model, first)
    model.train()
    params = tree_flatten(model.trainable_parameters())
    if len(params) != 2 * len(adapters) or any(not k.endswith((".lora_a", ".lora_b")) for k, _ in params):
        raise RuntimeError("Expected only LoRA factors to be trainable")
    mx.eval(model.parameters())
    meta = dict(
        trainable_params=sum(v.size for _, v in params),
        total_lora_modules=len(adapters),
        format=fmt,
        target_modules=target_modules
        if target_modules is not None
        else sorted({name.split(".", 2)[2] for name in adapters}),
        scale=scale,
    )
    return model, tokenizer, meta


def _checkpoint_with_dropout(module, fn=None):
    """Replay the original dropout masks without consuming the next batch's key."""
    if fn is None:
        fn = module

    @mx.checkpoint
    def forward(params, key, *args, **kwargs):
        module.update(params)
        state = mx.random.state
        saved = mx.array(state[0])
        try:
            state[0][:] = mx.stop_gradient(key)
            result = fn(*args, **kwargs)
            return result, mx.stop_gradient(mx.array(state[0]))
        finally:
            state[0][:] = saved

    def call(*args, **kwargs):
        result, key = forward(module.trainable_parameters(), mx.array(mx.random.state[0]), *args, **kwargs)
        mx.random.state[0][:] = mx.stop_gradient(key)
        return result

    return call


class _WrappedLayer(nn.Module):
    """Wrap one instance without patching every mlx-lm decoder of its class."""

    def __init__(self, layer, wrap, selective=False):
        super().__init__()
        self["layer"] = layer
        self._call = wrap(layer)
        self._selective = selective

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self["layer"], name)

    def __call__(self, *args, **kwargs):
        if self._selective and args and _checkpoint_core_only(args[0]):
            return self.layer(*args, **kwargs)
        return self._call(*args, **kwargs)


def _checkpoint_qwen4(adapters, forward, dropout):
    """Keep only a layer boundary across synchronous expert routing and replay."""
    from .qwen4.model import _materialize

    factors = [(adapter, attr) for adapter in adapters for attr in ("lora_a", "lora_b")]

    def call(h, *args, **kwargs):
        params = [getattr(layer, attr) for layer, attr in factors]
        key = mx.array(mx.random.state[0]) if dropout else None

        def run(x, *weights):
            for (layer, attr), w in zip(factors, weights):
                setattr(layer, attr, w)
            return forward(x, *args, **kwargs)

        @mx.custom_function
        def checkpointed(x, *weights):
            return _materialize(run(x, *weights))

        @checkpointed.vjp
        def backward(inputs, grad, _):
            if dropout:
                saved = mx.array(mx.random.state[0])
                mx.random.state[0][:] = key
            try:
                _, grads = mx.vjp(run, list(inputs) if factors else [inputs], [grad])
                mx.eval(grads)
                return tuple(_materialize(g) for g in grads)
            finally:
                for (layer, attr), w in zip(factors, params):
                    setattr(layer, attr, w)
                if dropout:
                    mx.random.state[0][:] = saved

        return checkpointed(h, *params)

    return call


def _checkpoint_layers(model, dropout=0.0):
    wrap = _checkpoint_with_dropout if dropout else checkpoint
    if isinstance(model, _TrainableQwen4):
        for i, layer in enumerate(model.base.layers):
            if i < model.base._first_trainable:
                continue
            group = [v for k, v in model.adapters.items() if k.startswith(f"layers.{i}.")]
            layer.forward_pass1 = _checkpoint_qwen4(group, layer.forward_pass1, dropout)
    else:
        # Some mlx-lm models return a fresh slice from their layers property.
        # Replace the registered submodules, not the temporary list.
        layers = model.layers[model._first_trainable:]
        ids = {id(layer) for layer in layers}
        selective = getattr(model, "_selective_checkpoint", False)
        if selective:
            for layer in layers:
                for module in layer.modules():
                    if hasattr(module, "_checkpoint_core"):
                        module._checkpoint_core = True
        model.update_modules(
            tree_unflatten(
                [
                    (path, _WrappedLayer(layer, wrap, selective))
                    for path, layer in model.named_modules()
                    if id(layer) in ids
                ]
            )
        )


def _batch(examples):
    length = max(len(row.input_ids) for row in examples)
    ids = np.zeros((len(examples), length), dtype=np.int32)
    mask = np.zeros((len(examples), length), dtype=np.float32)
    for i, row in enumerate(examples):
        ids[i, : len(row.input_ids)] = row.input_ids
        mask[i, : len(row.loss_mask)] = row.loss_mask
    return mx.array(ids), mx.array(mask[:, 1:]), int(mask[:, 1:].sum())


def _batches(examples, rng, batch_size, grad_accum, steps, epochs):
    """Yield optimizer steps, retaining the final partial batch of each epoch."""
    for _ in range(epochs if steps is None else steps):
        order = rng.permutation(len(examples))
        for start in range(0, len(order), batch_size * grad_accum):
            group = order[start : start + batch_size * grad_accum]
            yield [[examples[i] for i in group[j : j + batch_size]] for j in range(0, len(group), batch_size)]


def _schedule(lr, steps, warmup_steps):
    warmup = min(steps, warmup_steps)
    decay = optim.cosine_decay(lr, max(1, steps - warmup))
    if not warmup:
        return decay
    warm = optim.linear_schedule(lr / warmup, lr, max(1, warmup - 1))
    return optim.join_schedules([warm, decay], [warmup])


def _peft_prefix(directory, fmt):
    # Standard CausalLM PEFT prefix (`base_model.model.model.layers.*`),
    # matching `load_lamq_torch` / `AutoModelForCausalLM` and `train_lora_torch`.
    # LAMQ loaders normalize away `language_model.` automatically on read.
    return "base_model.model.model."


@contextmanager
def _training_memory():
    """Keep frequently reused Metal allocations resident only during training."""
    info = mx.device_info()
    recommended = info.get("max_recommended_working_set_size")
    if not recommended or mx.default_device() != mx.gpu:
        yield
        return
    # The 4B step reuses about 8.7 GB of buffers alongside the active
    # tensors. Cap both pools, and reserve less on smaller Macs.
    resident = min(18_000_000_000, recommended, info["memory_size"] // 4)
    with ExitStack() as stack:
        stack.callback(mx.set_cache_limit, mx.set_cache_limit(resident // 2))
        stack.callback(mx.set_wired_limit, mx.set_wired_limit(resident))
        stack.callback(mx.synchronize)
        yield


@_training_memory()
def train_lora_mlx(
    model_path,
    data_path,
    output_dir,
    *,
    rank=16,
    alpha=32.0,
    dropout=0.0,
    target_modules=None,
    num_layers=-1,
    use_rslora=False,
    steps=None,
    epochs=1,
    lr=2e-4,
    weight_decay=0.0,
    batch_size=1,
    grad_accum=4,
    max_seq_len=1024,
    warmup_steps=10,
    grad_checkpoint=False,
    mask_prompt=False,
    save_format="peft",
    dtype="bfloat16",
    seed=42,
    resume=None,
    log_every=10,
    eval_every=0,
    verify=True,
    **load_kwargs,
) -> dict[str, Any]:
    """Fit adapters with token-weighted next-token loss. Steps count optimizer updates."""
    if min(batch_size, grad_accum, epochs) < 1 or (steps is not None and steps < 1):
        raise ValueError("steps, epochs, batch_size and grad_accum must be positive")
    if min(warmup_steps, log_every, eval_every) < 0:
        raise ValueError("Schedule and logging intervals cannot be negative")
    if save_format not in {"peft", "mlx"}:
        raise ValueError("save_format must be 'peft' or 'mlx'")
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    mx.reset_peak_memory()
    directory = runtime.resolve_path(model_path)
    model, tokenizer, meta = load_for_lora_training(
        directory,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
        num_layers=num_layers,
        use_rslora=use_rslora,
        verify=verify,
        resume=resume,
        **load_kwargs,
    )
    if isinstance(model, _TrainableQwen4):
        adapters, prefix = model.adapters, "model."
    else:
        native = {path: mod for path, mod in model.named_modules() if isinstance(mod, LAMQLoRALinear)}
        adapters = {lora_io.canonical_module_name(path): mod for path, mod in native.items()}
        prefix = next(iter(native)).removesuffix(next(iter(adapters)))
    if grad_checkpoint:
        _checkpoint_layers(model, dropout)

    data_options = dict(max_seq_len=max_seq_len, mask_prompt=mask_prompt)
    examples = lora_io.load_training_dataset(data_path, tokenizer, **data_options)
    validation = examples[:batch_size]
    if eval_every and (Path(data_path) / "valid.jsonl").is_file():
        validation = lora_io.load_training_dataset(data_path, tokenizer, split="valid", **data_options)
    total = steps or epochs * math.ceil(len(examples) / (batch_size * grad_accum))
    optimizer = optim.AdamW(learning_rate=_schedule(lr, total, warmup_steps), weight_decay=weight_decay)

    def loss(ids, mask):
        logits = model(ids[:, :-1]).astype(mx.float32)
        return mx.sum(nn.losses.cross_entropy(logits, ids[:, 1:]) * mask)

    def evaluate():
        # Keep training projections stateless and use identical examples before
        # and after each update, with adapter dropout disabled.
        for layer in adapters.values():
            layer.dropout.eval()
        value = tokens = 0
        for i in range(0, len(validation), batch_size):
            ids, mask, count = _batch(validation[i : i + batch_size])
            value += loss(ids, mask).item()
            tokens += count
        for layer in adapters.values():
            layer.dropout.train()
        return value / tokens

    initial = evaluate()
    value_and_grad = nn.value_and_grad(model, loss)
    batches = _batches(examples, rng, batch_size, grad_accum, steps, epochs)
    for step in range(1, total + 1):
        summed, tokens, value = None, 0, 0
        for rows in next(batches):
            ids, mask, count = _batch(rows)
            micro_loss, grads = value_and_grad(ids, mask)
            summed = grads if summed is None else tree_map(mx.add, summed, grads)
            tokens += count
            value = value + micro_loss
            mx.eval(value, summed)
        if not math.isfinite(value.item()):
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        optimizer.update(model, tree_map(lambda g: g / tokens, summed))
        mx.eval(model.trainable_parameters(), optimizer.state)
        if log_every and (step % log_every == 0 or step == total):
            print(f"Step {step}/{total}  loss {value.item() / tokens:.6f}", flush=True)
        if eval_every and step % eval_every == 0 and step < total:
            print(f"Step {step}/{total}  evaluation loss {evaluate():.6f}", flush=True)

    final = evaluate()
    if not math.isfinite(final):
        raise FloatingPointError("Non-finite final loss")
    weights = {key: layer.to_peft_arrays() for key, layer in adapters.items()}
    out = Path(output_dir).expanduser()
    if save_format == "peft":
        lora_io.save_peft_adapter(
            out,
            weights,
            r=rank,
            lora_alpha=alpha,
            use_rslora=use_rslora,
            lora_dropout=dropout,
            dtype=dtype,
            key_prefix=_peft_prefix(directory, meta["format"]),
            base_model_name_or_path=None if Path(model_path).expanduser().exists() else str(model_path),
        )
    else:
        lora_io.save_mlx_adapter(
            out,
            weights,
            r=rank,
            scale=meta["scale"],
            num_layers=num_layers,
            dropout=dropout,
            dtype=dtype,
            key_prefix=prefix,
        )
    summary = dict(
        meta,
        initial_loss=initial,
        final_loss=final,
        steps=total,
        peak_memory_gb=mx.get_peak_memory() / 1e9,
        output_dir=str(out),
        save_format=save_format,
    )
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
