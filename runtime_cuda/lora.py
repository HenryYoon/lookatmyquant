"""LoRA for frozen packed PyTorch models and the native CUDA engines."""

from __future__ import annotations

import json
import math
import random
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from runtime_mlx import lora_io

from . import LoadedModel
from .downloads import resolve_path
from .lamq_torch import (
    LAMQTiedLMHead,
    _PackedLinear,
    _PackedState,
    _rotate,
    _Table,
    load_lamq_torch,
)


def _loaded(adapters):
    if isinstance(adapters, lora_io.LoadedAdapter):
        return [adapters]
    if isinstance(adapters, (tuple, list)) and all(isinstance(a, lora_io.LoadedAdapter) for a in adapters):
        return list(adapters)
    return lora_io.load_adapters(adapters)


def _adapter_pairs(loaded_adapters, targets):
    """Resolve and validate the whole set before replacing any live adapters."""
    for adapter in loaded_adapters:
        for name, (a, b, scale) in adapter.weights.items():
            key = lora_io.match_module_name(name, targets)
            if key is None:
                raise ValueError(f"Unknown LoRA target {name} in {adapter.source}")
            target = targets[key]
            if isinstance(target, tuple):
                n, m, device = target
            elif isinstance(target, nn.Linear):
                n, m, device = target.in_features, target.out_features, target.weight.device
            else:
                n, m, device = target.n, target.m, target.device
            if a.ndim != 2 or a.shape[1] != n or b.shape != (m, a.shape[0]):
                raise ValueError(
                    f"LoRA shape mismatch for {key}: expected [rank, {n}] and [{m}, rank], got {a.shape} and {b.shape}"
                )
            yield (
                key,
                target,
                torch.tensor(a, device=device, dtype=torch.float32),
                (torch.tensor(b, device=device, dtype=torch.float32) * scale),
            )


class _InferenceLinear(_PackedState):
    def __init__(self, base_layer, pairs):
        super().__init__()
        self.base_layer = base_layer
        self.in_features, self.out_features = base_layer.in_features, base_layer.out_features
        # Concatenating along rank gives exactly the sum of the individual updates.
        self.register_buffer("a", torch.cat([a for a, _ in pairs], dim=0))
        self.register_buffer("b", torch.cat([b for _, b in pairs], dim=1))

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, x):
        y = self.base_layer(x)
        return y + F.linear(F.linear(x.float(), self.a), self.b).to(y.dtype)


def _linears(model):
    for path, module in model.named_modules():
        if isinstance(module, _InferenceLinear):
            module = module.base_layer
        elif path.endswith(".base_layer"):
            continue
        if isinstance(module, nn.Linear):
            yield lora_io.canonical_module_name(path), (path, module)


def _set_module(model, path, new):
    parent, _, name = path.rpartition(".")
    setattr(model.get_submodule(parent), name, new)


def detach_adapters(model) -> None:
    """Remove inference deltas, leaving base weights and built-in steering intact."""
    if isinstance(model, LoadedModel):
        model = model.target
    if hasattr(model, "clear_adapters"):
        model.clear_adapters()
    elif isinstance(model, nn.Module):
        for path, module in list(model.named_modules()):
            if isinstance(module, _InferenceLinear):
                _set_module(model, path, module.base_layer)
    else:
        raise TypeError(f"Unsupported adapter target {type(model).__name__}")


def attach_adapter(model, adapters) -> dict[str, Any]:
    """Atomically replace the active set. Sources and multipliers follow lora_io."""
    loaded = _loaded(adapters)
    if isinstance(model, LoadedModel):
        model = model.target
    if hasattr(model, "clear_adapters") and hasattr(model, "attach_adapter"):
        count = model.attach_adapter(loaded)
    elif isinstance(model, nn.Module):
        modules = dict(_linears(model))
        targets = {key: layer for key, (_, layer) in modules.items()}
        pairs = {}
        count = 0
        for key, _, a, b in _adapter_pairs(loaded, targets):
            pairs.setdefault(key, []).append((a, b))
            count += 1
        replacements = [(modules[key][0], _InferenceLinear(targets[key], updates)) for key, updates in pairs.items()]
        detach_adapters(model)
        for path, wrapper in replacements:
            _set_module(model, path, wrapper)
    else:
        raise TypeError(f"Unsupported adapter target {type(model).__name__}")
    return {"adapters": [a.source for a in loaded], "matched_modules": count}


class TorchLoRALinear(nn.Module):
    """A frozen linear map and two trainable factors in PEFT's [r,n], [m,r] layout."""

    def __init__(self, base_layer, r=16, lora_alpha=32.0, lora_dropout=0.0, use_rslora=False):
        super().__init__()
        if r < 1:
            raise ValueError("LoRA rank must be positive")
        self.base_layer = base_layer.requires_grad_(False)
        self.in_features, self.out_features = base_layer.in_features, base_layer.out_features
        self.r, self.lora_alpha = r, lora_alpha
        self.scaling = lora_alpha / (math.sqrt(r) if use_rslora else r)
        self.lora_dropout = nn.Dropout(lora_dropout)
        opts = {"bias": False, "device": base_layer.weight.device, "dtype": torch.float32}
        self.lora_A = nn.Linear(self.in_features, r, **opts)
        self.lora_B = nn.Linear(r, self.out_features, **opts)
        nn.init.zeros_(self.lora_B.weight)

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, x):
        y = self.base_layer(x)
        a = self.lora_A(self.lora_dropout(x.to(self.lora_A.weight.dtype)))
        return y + (self.lora_B(a) * self.scaling).to(y.dtype)


def _layer_number(name):
    parts = name.split(".")
    return next((int(i) for i in parts if i.isdigit()), -1)


def attach_lora_modules(
    model, *, r=16, lora_alpha=32.0, target_modules=None, lora_dropout=0.0, use_rslora=False, num_layers=-1, resume=None
) -> dict[str, Any]:
    """Attach trainable factors to suffix-matched projections in the last num_layers."""
    if num_layers == 0 or num_layers < -1:
        raise ValueError("num_layers must be -1 or positive")
    if any(isinstance(m, (TorchLoRALinear, _InferenceLinear)) for m in model.modules()):
        raise ValueError("Attach training adapters to a clean base model")
    modules = dict(_linears(model))
    last = max(map(_layer_number, modules), default=-1)
    if isinstance(target_modules, str):
        target_modules = [part.strip() for part in target_modules.split(",")]
    if target_modules is not None:
        target_modules = [lora_io.canonical_module_name(k) for k in target_modules]
    adapter = lora_io.load_adapter(resume) if resume is not None else None
    resume_weights = {}
    if adapter is not None:
        for name, weights in adapter.weights.items():
            key = lora_io.match_module_name(name, modules)
            if key is None:
                raise ValueError(f"Unknown resume target {name}")
            resume_weights[key] = weights

    def matches(name):
        if num_layers > 0 and (_layer_number(name) < 0 or _layer_number(name) <= last - num_layers):
            return False
        if target_modules is None and adapter is not None:
            return name in resume_weights
        if target_modules is None or "all-linear" in target_modules:
            return name != "lm_head"
        base = name.removesuffix(".linear")
        return any(
            candidate == suffix or candidate.endswith("." + suffix)
            for suffix in target_modules
            for candidate in (name, base)
        )

    chosen = {name: pair for name, pair in modules.items() if matches(name)}
    if not chosen:
        raise ValueError(f"No linear modules matched {target_modules!r} in the selected layers")
    if resume_weights.keys() - chosen.keys():
        raise ValueError("Resume adapter contains modules outside the training selection")
    for name, (a, b, _) in resume_weights.items():
        base = chosen[name][1]
        if a.shape != (r, base.in_features) or b.shape != (base.out_features, r) or not lora_alpha:
            raise ValueError(f"Cannot resume {name} with rank {r} and alpha {lora_alpha}")
    model.requires_grad_(False)
    trainable = 0
    for name, (path, base) in chosen.items():
        wrapper = TorchLoRALinear(base, r, lora_alpha, lora_dropout, use_rslora)
        if name in resume_weights:
            a, b, scale = resume_weights[name]
            with torch.no_grad():
                wrapper.lora_A.weight.copy_(torch.from_numpy(a))
                wrapper.lora_B.weight.copy_(torch.from_numpy(b) * (scale / wrapper.scaling))
        _set_module(model, path, wrapper)
        trainable += r * (base.in_features + base.out_features)
    return {
        "trainable_params": trainable,
        "total_lora_modules": len(chosen),
        "target_modules": list(chosen),
        "scale": wrapper.scaling,
    }


class _Qwen4Linear(_PackedLinear):
    def __init__(self, packed):
        super().__init__(packed.m, packed.n, torch.bfloat16, device=packed.device)
        self.packed = packed

    def forward(self, x):
        return self.packed.base_forward(x)


class _NativeRows(_PackedState):
    """Expose a native vocabulary bucket to trainers that read output weight slices."""

    def __init__(self, rows, fmt, codes, scales, lut, signs):
        super().__init__()
        self.fmt = fmt
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("codes", codes.reshape(len(rows), -1), persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer("lut", lut, persistent=False)
        self.register_buffer("signs", signs, persistent=False)

    def decode(self, rows):
        from .inkling.formats import decode_lm, decode_trellis

        codes = self.codes[rows]
        if self.fmt == "fp16":
            return codes.float()
        if self.fmt.startswith("lm"):
            return decode_lm(codes, self.scales[rows], self.lut, len(codes), self.signs.numel(), int(self.fmt[2:]))
        return decode_trellis(codes, self.scales[rows], self.lut, self.signs.numel(), self.fmt)

    def rotate(self, x, transpose=False):
        return _rotate(x, self.signs, transpose)


class _NativeTrainingModel(nn.Module):
    """HF trainer entry points shared by the cache-free native decoders."""

    def _init_trainer(self):
        from transformers import GenerationConfig

        self.config._name_or_path = self.name_or_path
        self.config._attn_implementation = "eager"
        self.generation_config = GenerationConfig.from_model_config(self.config)
        self.model_tags = []
        self._loss_head = None

    def activation_checkpointing_enable(self, activation_checkpointing_kwargs=None, *, every_n_layers=1, offload=False):
        if every_n_layers != 1 or offload:
            raise ValueError("Packed decoders checkpoint each layer on its own device")
        self.gradient_checkpointing_enable(activation_checkpointing_kwargs)

    def activation_checkpointing_disable(self):
        self.gradient_checkpointing_disable()

    def add_model_tags(self, tags):
        self.model_tags.extend(tag for tag in tags if tag not in self.model_tags)

    def get_output_embeddings(self):
        # Native forward still runs its own packed kernels. The TRL view shares
        # those codes and knows how to read arbitrary unrotated vocabulary rows.
        if self._loss_head is None:
            groups = [_NativeRows(*block) for block in self._vocab_blocks()]
            shape = sum(len(g.rows) for g in groups), self.config.hidden_size
            table = _Table(shape, groups, 1.0, torch.float32).to(self.device)
            self._loss_head = LAMQTiedLMHead(table)
        return self._loss_head


class Qwen4TrainableModel(_NativeTrainingModel):
    """Expose a native Qwen4 engine's physical projections through standard HF paths."""

    def __init__(self, engine):
        from transformers import PretrainedConfig

        super().__init__()
        self.engine = engine
        # The frozen engine owns raw tensors, so PEFT cannot infer placement from parameters.
        self.hf_device_map = {"": engine.device}
        self.config = PretrainedConfig(**vars(engine.config), tie_word_embeddings=False, use_cache=False)
        self.config.model_type = "qwen4"
        self.name_or_path = str(engine.packed_dir)
        self._init_trainer()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(nn.Module() for _ in engine.layers)
        self._input_grads = False
        for name, packed in engine.named_lora_targets():
            owner, _, attr = name.rpartition(".")
            parent = self.model
            for part in owner.split("."):
                if not hasattr(parent, part):
                    parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            setattr(parent, attr, _Qwen4Linear(packed))
            # Resolve at call time so PEFT can replace this child after construction.
            packed.trainable = lambda x, parent=parent, attr=attr: getattr(parent, attr)(x)

    @property
    def device(self):
        return self.engine.device

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs):
        self.engine.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.engine.gradient_checkpointing = False

    def enable_input_require_grads(self):
        self._input_grads = True

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}

    def _vocab_blocks(self):
        return self.engine.lm_head._row_blocks()

    def base_model(self, input_ids, inputs_embeds=None, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        if self._input_grads and inputs_embeds is None and torch.is_grad_enabled():
            inputs_embeds = self.engine.embed(input_ids).requires_grad_()
        _, h = self.engine.forward(
            input_ids,
            cache=None,
            use_cuda_graph=False,
            inputs_embeds=inputs_embeds,
            return_hidden=True,
            logits_mode="none",
        )
        return BaseModelOutputWithPast(last_hidden_state=h)

    def forward(self, input_ids, labels=None, attention_mask=None, inputs_embeds=None, return_dict=True, **kwargs):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        h = self.base_model(input_ids, inputs_embeds=inputs_embeds).last_hidden_state
        logits = self.engine.lm_head(h)
        loss = None
        if labels is not None:
            targets = labels[..., 1:]
            if attention_mask is not None:
                targets = targets.masked_fill(~attention_mask[..., 1:].bool(), -100)
            loss = F.cross_entropy(logits[..., :-1, :].float().flatten(0, 1), targets.flatten())
        if return_dict is False:
            return (logits,) if loss is None else (loss, logits)
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def _load_training_model(path, device, dtype, verify):
    from transformers import AutoTokenizer

    manifest = path / "manifest.json"
    fmt = json.loads(manifest.read_text()).get("format", "") if manifest.exists() else ""
    if fmt.startswith("qwen4-packed"):
        from .qwen4.model import Qwen4CUDAModel

        model = Qwen4TrainableModel(Qwen4CUDAModel(path, device=device))
    elif fmt.startswith("inkling2-") or (path / "split.json").exists():
        from .inkling.model import load_inkling_trainable

        model = load_inkling_trainable(path, device, dtype)
    else:
        return load_lamq_torch(path, device=device, dtype=dtype, verify=verify)
    return model, AutoTokenizer.from_pretrained(path)


def _batch(examples, pad, device):
    length = max(len(ex.input_ids) for ex in examples)
    ids = torch.full((len(examples), length), pad, dtype=torch.long)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, ex in enumerate(examples):
        n = len(ex.input_ids)
        ids[i, :n] = torch.tensor(ex.input_ids)
        attention[i, :n] = 1
        labels[i, :n] = ids[i, :n].masked_fill(~torch.tensor(ex.loss_mask, dtype=torch.bool), -100)
    return {"input_ids": ids.to(device), "attention_mask": attention.to(device), "labels": labels.to(device)}


def _save_lora(model, output_dir, save_format, model_path, rank, alpha, dropout, num_layers, use_rslora):
    weights = {}
    prefixes = set()
    for name, module in model.named_modules():
        if isinstance(module, TorchLoRALinear):
            key = lora_io.canonical_module_name(name)
            prefixes.add(name.removesuffix(key))
            weights[key] = (
                module.lora_A.weight.detach().float().cpu().numpy(),
                module.lora_B.weight.detach().float().cpu().numpy(),
                module.scaling,
            )
    if save_format == "peft":
        prefix = next(iter(prefixes)) if len(prefixes) == 1 else "model."
        lora_io.save_peft_adapter(
            output_dir,
            weights,
            r=rank,
            lora_alpha=alpha,
            key_prefix="base_model.model." + prefix,
            target_modules=list(weights),
            use_rslora=use_rslora,
            lora_dropout=dropout,
            dtype="float32",
            base_model_name_or_path=str(model_path),
        )
    else:
        lora_io.save_mlx_adapter(output_dir, weights, r=rank, num_layers=num_layers, dropout=dropout, dtype="float32")


def _install_fast_delta(model):
    """Use the optional triangular solve only for the stock Qwen3.5 fallback."""
    if getattr(getattr(model, "config", None), "model_type", None) not in {"qwen3_5", "qwen3_5_text"}:
        return None
    try:
        import fast_delta

        module = fast_delta.M
        if module.torch_chunk_gated_delta_rule is not fast_delta.original or not callable(getattr(module, "l2norm", None)):
            return None
        fast_delta.install()
        return fast_delta
    except (ImportError, AttributeError, RuntimeError):
        # Older Transformers versions omit the chunk rule or its dependencies.
        return None


def train_lora_torch(
    model_path,
    data_path,
    output_dir,
    *,
    device="cuda",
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
    verify=True,
) -> dict[str, Any]:
    """Train adapter factors with token-weighted accumulation and right padding.

    The initial and final losses use the same first batch with dropout disabled.
    Explicit steps cycle through the data. Epoch training keeps the final short batch.
    """
    if save_format not in {"peft", "mlx"}:
        raise ValueError("save_format must be peft or mlx")
    if min(epochs, batch_size, grad_accum) < 1 or (steps is not None and steps < 1) or warmup_steps < 0:
        raise ValueError("Expected positive batch, accumulation and training lengths, and nonnegative warmup")
    device = torch.device(device)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model, tokenizer = _load_training_model(resolve_path(model_path), device, dtype, verify)
    delta = _install_fast_delta(model)
    try:
        info = attach_lora_modules(
            model,
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            num_layers=num_layers,
            use_rslora=use_rslora,
            resume=resume,
        )
        model.config.use_cache = False
        if grad_checkpoint:
            if hasattr(model, "activation_checkpointing_enable"):
                model.activation_checkpointing_enable()
            else:
                model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        data = lora_io.load_training_dataset(data_path, tokenizer, max_seq_len=max_seq_len, mask_prompt=mask_prompt)
        pad = tokenizer.pad_token_id or 0
        probe = _batch(data[:batch_size], pad, device)

        @torch.no_grad()
        def measure():
            model.eval()
            return model(**probe).loss.item()

        initial_loss = measure()
        model.train()
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay
        )
        batches = math.ceil(len(data) / batch_size)
        total_micro = steps * grad_accum if steps is not None else epochs * batches
        total = math.ceil(total_micro / grad_accum)
        warmup = min(warmup_steps, total)

        def next_batches():
            while True:
                rng.shuffle(data)
                for i in range(0, len(data), batch_size):
                    yield data[i : i + batch_size]

        stream = next_batches()
        for step in range(total):
            if step < warmup:
                scale = (step + 1) / warmup
            else:
                progress = (step - warmup) / (total - warmup)
                scale = 0.5 * (1.0 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = lr * scale
            optimizer.zero_grad(set_to_none=True)
            micros = [next(stream) for _ in range(min(grad_accum, total_micro - step * grad_accum))]
            counts = [sum(sum(ex.loss_mask[1:]) for ex in micro) for micro in micros]
            tokens = sum(counts)
            loss_sum = torch.zeros((), device=device)
            for micro, count in zip(micros, counts):
                loss = model(**_batch(micro, pad, device)).loss * (count / tokens)
                loss.backward()
                loss_sum += loss.detach()
            if not torch.isfinite(loss_sum):
                raise FloatingPointError(f"Non-finite loss at training step {step + 1}")
            optimizer.step()
            if log_every and (step + 1) % log_every == 0:
                print(f"Step {step + 1}/{total}, loss {loss_sum.item():.6f}")
        final_loss = measure()
        _save_lora(model, output_dir, save_format, model_path, rank, alpha, dropout, num_layers, use_rslora)
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device) / 1e9
        else:
            import resource
            import sys

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e9
        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "steps": total,
            "trainable_params": info["trainable_params"],
            "peak_memory_gb": peak,
            "output_dir": str(output_dir),
            "save_format": save_format,
        }
    finally:
        if delta is not None and delta.M.torch_chunk_gated_delta_rule is delta.chunk_rule:
            delta.M.torch_chunk_gated_delta_rule = delta.original
        if isinstance(model, Qwen4TrainableModel):
            model.engine.close()
