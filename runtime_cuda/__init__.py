"""Text inference and LoRA training for LookAtMyQuant models on NVIDIA CUDA."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import re
import sys
import time
from pathlib import Path

from .downloads import resolve_path, resolve_with_hub_cache

THINKING_TOKEN = "<|content_thinking|>"
_MODEL_DRAFTER = object()
_LORA_EXPORTS = ("attach_adapter", "detach_adapters", "attach_lora_modules", "train_lora_torch")
__all__ = [
    *_LORA_EXPORTS, "load_lamq_torch", "LoadedModel", "THINKING_TOKEN", "eos_ids", "load_drafter",
    "open_model", "prepare_multimodal_inputs", "resolve_path", "resolve_with_hub_cache", "stream_tokens",
]


def __getattr__(name: str):
    if name == "load_lamq_torch":
        from .lamq_torch import load_lamq_torch

        return load_lamq_torch
    if name in _LORA_EXPORTS:
        from . import lora

        return getattr(lora, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class LoadedModel:
    target: object
    path: Path
    source: str | Path
    engine: str
    ordinal: int
    vision: object = None
    drafter: object = None
    drafter_source: str | None = None

    @property
    def vision_stats(self):
        return self.vision.vision_stats if self.vision is not None else {}

    @property
    def device(self):
        if self.engine == "lamq_torch":
            return str(self.target.device)
        return f"cuda:{self.ordinal}"

    @property
    def context_limit(self):
        if self.engine == "turbo4" and self.target is not None:
            return int(getattr(self.target, "context_limit", self.target.max_seq))
        config = json.loads((self.path / "config.json").read_text())
        text = config.get("text_config", config)
        return int(text.get("max_position_embeddings") or text.get("model_max_length") or 32768)

    def warn_native_kv_pressure(self, context):
        """Report whether the native FP32 cache would leave less than 1 GiB for execution."""
        from .inkling.kv_policy import GIB, estimate_kv_bytes

        free, _ = self.target.dev.cuda.memory()
        needed = estimate_kv_bytes(self.target.cfg, context, element_bytes=4)
        if needed + GIB > free:
            print(f"[inkling] Warning: native DSpark uses FP32 KV (~{needed / GIB:.2f} GiB for {context} ctx) "
                  f"with {free / GIB:.2f} GiB free. Omit --drafter and use --engine triton --global-kv k2v1 "
                  "for long context.", file=sys.stderr)


def _ordinal(device):
    if device == "cuda" or device is None:
        return 0
    match = re.fullmatch(r"(?:cuda:)?([0-9]+)", str(device))
    if match is None:
        raise ValueError(f"Expected a CUDA device, got {device!r}")
    return int(match[1])


def _attach_adapter(target, adapter):
    if adapter is not None:
        from .lora import attach_adapter

        attach_adapter(target, adapter)


@contextmanager
def open_model(path_or_repo, *, device="cuda", engine="auto", revision=None, drafter=None, codec="full",
               global_kv=None, router_mode=None, ple_ram_mb=0.0, ple_table: str | Path | None = None,
               vision=None, vision_mode="auto", adapter=None, memory_preset=None, cache_mb=None,
               hot_fraction=None, cpu_cache_mb=None, cpu_cold_compute=False, head_topk=None, prefetch=True):
    """Open a packed CUDA decoder and tokenizer. Qwen4 resolves its companion on the first image by default."""
    import os

    if engine not in ("auto", "native", "triton"):
        raise ValueError(f"Unknown CUDA engine {engine!r}")
    from runtime_mlx.inkling_codec import resolve_codec

    eff_codec = resolve_codec(codec)
    selected_kv = global_kv if global_kv is not None else (os.environ.get("LAMQ_CUDA_GLOBAL_KV") or os.environ.get("LAMQ_GLOBAL_KV"))
    ordinal = 0 if device == "cpu" else _ordinal(device)
    path = resolve_with_hub_cache(path_or_repo, lambda source: resolve_path(source, revision=revision), revision=revision)
    from transformers import AutoTokenizer

    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    from .inkling.stacked.presets import resolve_stacked_preset, validate_stacked_options
    from .qwen4.codec import QWEN4_MTP_REPO

    is_stacked = str(manifest.get("format", "")).startswith("inkling-stacked")
    stacked = dict(memory_preset=memory_preset, cache_mb=cache_mb, hot_fraction=hot_fraction,
                   cpu_cache_mb=cpu_cache_mb, cpu_cold_compute=cpu_cold_compute, head_topk=head_topk,
                   prefetch=prefetch)
    validate_stacked_options(is_stacked, **stacked)
    if is_stacked and drafter not in (None, False, "none"):
        raise ValueError("--drafter is unavailable for stacked Inkling")

    if drafter in ("mtp", QWEN4_MTP_REPO) and not str(manifest.get("format", "")).startswith("qwen4-packed"):
        raise ValueError("Native Qwen4 MTP requires a packed Qwen4 text model")
    if (vision not in (None, "auto") or vision_mode != "auto") and not str(manifest.get("format", "")).startswith("qwen4-packed"):
        raise ValueError("Vision requires a Qwen4 packed text model")
    if is_stacked:
        if adapter is not None:
            raise ValueError("--adapter is unavailable for stacked Inkling")
        if engine == "native":
            raise ValueError("Stacked Inkling requires --engine auto or triton on CUDA")
        if eff_codec != "full":
            raise ValueError("--codec latin is unavailable for stacked Inkling")
        from .inkling.kv_policy import _default_global_kv_mode

        try:
            _default_global_kv_mode(selected_kv)
        except ValueError as exc:
            raise ValueError(f"--global-kv: {exc}") from exc
        if device == "cpu":
            raise ValueError("Stacked Inkling requires a CUDA device")
        if router_mode is not None or ple_ram_mb or ple_table is not None:
            raise ValueError("--router-mode, --ple-ram-mb and --ple-table require a Qwen4 model")
        preset = resolve_stacked_preset(manifest, **stacked)
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch could not find an NVIDIA CUDA device")
        from .inkling.stacked import Inkling2StackedCUDA
        from .inkling.stacked.tokenizer import ensure_chat_template

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        ensure_chat_template(tokenizer)
        eng = Inkling2StackedCUDA(
            path, device=f"cuda:{ordinal}", hot_fraction=preset["hot_fraction"], global_kv_mode=selected_kv,
            vram_cache_bytes=preset["cache_bytes"], cpu_cache_bytes=preset["cpu_cache_bytes"],
            cpu_cold_compute=preset["cpu_cold_compute"], head_topk=preset["head_topk"],
            prefetch=preset["prefetch"], gate_kind=preset["gate_kind"], gate_value=preset["gate_value"],
        )
        eng.active_memory_preset = preset["preset"]
        loaded = LoadedModel(eng, path, path_or_repo, "inkling_stacked", ordinal)
        try:
            yield loaded, tokenizer
        finally:
            loaded.target = None
            eng.close()
        return
    if (path / "lamq.json").is_file() or (path / "artifact.json").is_file():
        import torch
        from .lamq_torch import load_lamq_torch

        if drafter not in (None, False, "none"):
            raise ValueError("--drafter is unavailable for LAMQ and opgraph models on CUDA")
        dev = f"cuda:{ordinal}" if device != "cpu" and torch.cuda.is_available() else "cpu"
        target, tokenizer = load_lamq_torch(path, device=dev, adapter=adapter)
        loaded = LoadedModel(target, path, path_or_repo, "lamq_torch", ordinal)
        try:
            yield loaded, tokenizer
        finally:
            loaded.target = None
        return

    if device == "cpu":
        raise ValueError("CPU inference requires a LAMQ or opgraph model")
    if manifest:
        if manifest.get("format") in ("qwen4-mtp-1", "qwen4-drafter-nvfp4r-1"):
            raise ValueError("Pass the packed Qwen4 text model as the model and its drafter with --drafter")
        if manifest.get("format") == "qwen4-vision-1":
            raise ValueError("Pass the packed Qwen4 text model as the model and the vision bundle with --vision")
        if str(manifest.get("format", "")).startswith("turbo4-packed"):
            import torch

            from .turbo4 import Turbo4CUDAEngine

            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch could not find an NVIDIA CUDA device")
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            if drafter is False:
                drafter = "none"
            mtp_var = drafter if drafter in ("eagle3_v4", "eagle3_v5", "none") else "auto"
            eng = Turbo4CUDAEngine(path, device=f"cuda:{ordinal}", mtp_variant=mtp_var)
            loaded = LoadedModel(eng, path, path_or_repo, "turbo4", ordinal)
            try:
                _attach_adapter(eng, adapter)
                yield loaded, tokenizer
            finally:
                loaded.target = None
            return
        if str(manifest.get("format", "")).startswith("qwen4-packed"):
            import torch

            from .qwen4 import Qwen4CUDAModel
            from .qwen4.codec import normalize_qwen4_kv

            dev = f"cuda:{ordinal}" if torch.cuda.is_available() else "cpu"
            kv_mode = normalize_qwen4_kv(selected_kv, cuda=True)
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            eng = Qwen4CUDAModel(
                path,
                device=dev,
                router_mode=router_mode,
                ple_ram_mb=float(ple_ram_mb or 0.0),
                ple_table=ple_table,
                kv_mode=kv_mode,
            )
            loaded = LoadedModel(eng, path, path_or_repo, "qwen4", ordinal)
            try:
                from runtime_mlx.vision_common import VisionProjector
                _attach_adapter(eng, adapter)
                loaded.vision = VisionProjector(eng, vision, vision_mode, "cuda")
                loaded.drafter, loaded.drafter_source = _qwen4_drafter(loaded, drafter)
                yield loaded, tokenizer
            finally:
                loaded.drafter = None
                loaded.vision = None
                loaded.target = None
                eng.close()
            return

    if drafter is False or drafter == "none":
        drafter = None
    if adapter is not None:
        if engine == "native":
            raise ValueError("--adapter on Inkling CUDA requires the Triton engine (--engine triton)")
        engine = "triton"
    from .format_metadata import CUSTOM_RTR_FORMATS
    from .inkling.kv_policy import _default_global_kv_mode
    from .inkling.schema import validate_packed_dir

    eff_kv = _default_global_kv_mode(global_kv)
    formats = validate_packed_dir(path, deep=False)
    compressed_kv = eff_kv not in ("auto", "fp16")
    triton_formats = CUSTOM_RTR_FORMATS | {"lm4", "lm5", "nvfp4"}
    triton_features = sorted(
        name for name in formats if name in {"experts:out_rot", "layer_luts", "packed:safetensors"}
        or name.rsplit(":", 1)[-1] in triton_formats
    )
    needs_triton = bool(triton_features) or compressed_kv
    if engine == "auto":
        engine = "native" if drafter is not None and not needs_triton else "triton"
    if engine == "native" and "experts:nvfp4" in formats:
        raise ValueError("NVFP4 packs require the Triton CUDA engine")
    if engine == "native" and triton_features:
        raise ValueError(f"{', '.join(triton_features)} require the Triton CUDA engine")
    if engine == "native" and compressed_kv:
        raise ValueError(f"--global-kv {eff_kv} requires the Triton CUDA engine (--engine triton)")
    if engine == "triton" and drafter is not None:
        raise ValueError("DSpark currently requires the native CUDA engine and a trellis-only target")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if engine == "native":
        if eff_codec != "full":
            raise ValueError("--codec latin requires the Triton CUDA engine")
        from .inkling_cuda.device_model import DeviceModel
        from .inkling_cuda.driver import Cuda

        with Cuda(ordinal) as cuda:
            model = DeviceModel(path, cuda)
            try:
                loaded = LoadedModel(model, path, path_or_repo, engine, ordinal)
                yield loaded, tokenizer
            finally:
                loaded.target = None
                model.close()
    else:
        import torch

        from .inkling.model import Inkling2LoopPacked

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch could not find an NVIDIA CUDA device")
        loaded = LoadedModel(
            Inkling2LoopPacked(path, f"cuda:{ordinal}", codec=eff_codec, tokenizer=tokenizer, global_kv_mode=eff_kv),
            path,
            path_or_repo,
            engine,
            ordinal,
        )
        try:
            _attach_adapter(loaded.target, adapter)
            yield loaded, tokenizer
        finally:
            loaded.target = None


def eos_ids(model: LoadedModel, tokenizer) -> set[int]:
    generation = model.path / "generation_config.json"
    configured = json.loads(generation.read_text()).get("eos_token_id") if generation.exists() else None
    if configured is None:
        configured = tokenizer.eos_token_id
    out = {configured} if isinstance(configured, int) else set(configured or ())
    if model.engine in ("turbo4", "qwen4", "lamq_torch", "inkling_stacked") and (model.path / "config.json").exists():
        cfg = json.loads((model.path / "config.json").read_text())
        cfg_eos = cfg.get("text_config", cfg).get("eos_token_id", cfg.get("eos_token_id"))
        if isinstance(cfg_eos, int):
            out.add(cfg_eos)
        elif isinstance(cfg_eos, list):
            out.update(int(x) for x in cfg_eos)
    return out


def _qwen4_drafter(model, spec, revision=None):
    from .qwen4 import load_qwen4_drafter_cuda
    from .qwen4.codec import load_qwen4_companion, qwen4_drafter_source

    source = qwen4_drafter_source(spec, model.target)
    if source is None:
        return None, None
    if revision is None and getattr(model, "drafter_source", None) == str(source) and model.drafter is not None:
        return model.drafter, model.drafter_source

    def resolve(source):
        return resolve_path(source, revision=revision, drafter=True, target=model.source)

    draft, _ = load_qwen4_companion(model.target, source, resolve, load_qwen4_drafter_cuda,
                                    optional=spec is None, revision=revision)
    return draft, str(source) if draft is not None else None


def load_drafter(model, spec, *, context, revision=None):
    if model.engine == "turbo4" or spec is False or spec == "none":
        return None
    if model.engine == "qwen4":
        return _qwen4_drafter(model, spec, revision)[0]
    if model.engine != "native":
        raise ValueError("DSpark currently requires the native CUDA engine and a trellis-only target")
    from .inkling_cuda.drafter import Drafter

    if type(context) is not int or not 1 <= context <= model.context_limit:
        raise ValueError("DSpark context is outside the model context")
    path = resolve_path(spec, revision=revision, drafter=True, target=model.source)
    return Drafter(path, model.target, context, model.device)


def _native_tokens(model, ids, limit, eos, blocked, drafter, block, temperature, seed, stats):
    context = len(ids) + limit - 1
    with ExitStack() as stack:
        stack.enter_context(model.target.dev.cuda.activate())
        if temperature or drafter is not None:
            import torch

            stack.enter_context(torch.cuda.device(model.device))
            stack.enter_context(torch.cuda.stream(torch.cuda.default_stream(model.device)))
        session = stack.enter_context(model.target.session(context))
        if temperature:
            from .inkling_cuda.drafter import TemperatureSampler

            sampler = TemperatureSampler(session, model.device, temperature, seed)
        else:
            sampler = None
        if drafter is not None:
            from .inkling_cuda.drafter import stream_speculative

            yield from stream_speculative(drafter, session, ids, limit, eos, block,
                                          blocked_token=blocked, sampler=sampler, stats=stats)
            return
        session.prefill(ids[:-1])
        token = ids[-1]
        for _ in range(limit):
            token = session.predict(token, blocked_token=blocked, sampler=sampler)
            yield token
            if token in eos:
                return


def _triton_tokens(model, ids, limit, eos, blocked, temperature, seed, stats, prompt_cache=None):
    from .inkling.generate import stream_serial

    if not temperature:
        blocked_ids = () if blocked is None else (blocked,)
        triton_stats = {}
        for chunk in stream_serial(model.target, ids, max_tokens=limit, eos_ids=eos, blocked=blocked_ids,
                                   prompt_cache=prompt_cache, stats_out=triton_stats):
            yield from chunk
        if triton_stats:
            stats.update(
                prefill_seconds=triton_stats["prompt_s"],
                peak_gb=triton_stats["peak_gb"],
                prompt_cached_tokens=triton_stats.get("prompt_cached_tokens", 0),
            )
        return

    import torch

    from .inkling_cuda.drafter import sample_logits

    target = model.target
    generator = torch.Generator(device=target.device)
    generator.seed() if seed is None else generator.manual_seed(seed)
    draws = torch.rand(limit, generator=generator, device=target.device)
    cache = target.make_cache(len(ids) + limit - 1)
    pf_chunk = 2048 if cache.uses_two_tier_kv else 1024
    reused = 0
    if prompt_cache is not None and len(ids) > 1:
        mkey = f"{target.packed_dir.resolve()}|kv={cache.global_kv_mode}"
        hit = prompt_cache.match(ids, model_key=mkey)
        if hit is not None:
            saved_toks, snap = hit
            cache.restore_from_snapshot(snap)
            reused = len(saved_toks)
        if reused < len(ids) - 1:
            target.prefill(ids[reused : len(ids) - 1], cache, chunk=pf_chunk)
            prompt_cache.store(ids[: len(ids) - 1], cache.snapshot_cpu(), model_key=mkey)
            logits = target.prefill(ids[len(ids) - 1 :], cache, chunk=pf_chunk)
        else:
            logits = target.prefill(ids[reused:], cache, chunk=pf_chunk)
    else:
        logits = target.prefill(ids, cache, chunk=pf_chunk)
    stats["prompt_cached_tokens"] = reused
    for step in range(limit):
        token, = sample_logits(logits, draws[step:step + 1], temperature, blocked)
        yield token
        if token in eos or step + 1 == limit:
            break
        ids_gpu = torch.tensor([token], device=target.device)
        logits = target.logits(target.decode_step(ids_gpu, cache))


def _lamq_tokens(target, ids, limit, eos, blocked, temperature, top_p, top_k, seed, prefill_chunk):
    """Prefill once, then feed just the last sampled token to the cached causal LM."""
    import torch

    from .qwen4.model import _sample_next

    device = target.device
    generator = None
    if temperature and seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    inputs = torch.tensor([ids], dtype=torch.long, device=device)
    chunk = prefill_chunk if prefill_chunk and prefill_chunk > 0 else len(ids)
    cache_args = {}
    for step in range(limit):
        # Leave inference mode before yielding control back to the caller.
        with torch.inference_mode():
            for part in inputs.split(chunk, dim=1):
                output = target(input_ids=part, use_cache=True, logits_to_keep=1, **cache_args)
                # Transformers renamed past_key_values to cache on both input and output.
                key = "cache" if hasattr(output, "cache") else "past_key_values"
                cache_args = {key: getattr(output, key)}
            logits = output.logits[0, -1]
            if blocked is not None:
                logits[blocked] = -torch.inf
            token = _sample_next(logits, temperature, top_p, top_k, generator=generator)
        yield token
        if token in eos or step + 1 == limit:
            return
        inputs = inputs.new_full((1, 1), token)


def prepare_multimodal_inputs(model, ids, images, *, max_length=None):
    """Prepare keyword arguments for Qwen4CUDAModel.forward from a single sequence of token IDs."""
    import torch

    if model.engine != "qwen4" or model.vision is None:
        raise ValueError("Image input requires an open Qwen4 packed text model")
    prompt = model.vision.prepare(ids, images, max_length=model.context_limit if max_length is None else max_length)
    return {"input_ids": torch.tensor([prompt.ids], dtype=torch.long), **model.vision.encode(prompt)}


def stream_tokens(model, ids, *, max_tokens, eos_ids=(), blocked_token=None, drafter=_MODEL_DRAFTER, draft_block_size=None,
                  temperature=0., top_p=1., top_k=0, seed=None, stats_out=None, prompt_cache=None, prefill_chunk=None,
                  images=None, prepared_vision=None):
    """Yield generated token IDs, including EOS. For Qwen4, pass image sources in placeholder order."""
    if model.target is None:
        raise RuntimeError("The CUDA model is closed")
    if drafter is _MODEL_DRAFTER:
        drafter = getattr(model, "drafter", None)
    if draft_block_size is None:
        draft_block_size = getattr(drafter, "default_draft_steps", 2)
    vision_start = None
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if images or prepared_vision is not None:
        vision_start = time.perf_counter()
        if model.engine != "qwen4" or model.vision is None:
            raise ValueError("Image input requires a Qwen4 packed text model")
        if images and prepared_vision is not None:
            raise ValueError("Pass images or a prepared vision prompt")
        if prepared_vision is None:
            prepared_vision = model.vision.prepare(ids, images, max_length=model.context_limit - max_tokens + 1)
        ids = prepared_vision.ids
    else:
        ids = list(ids)
    if not ids or len(ids) + max_tokens - 1 > model.context_limit:
        raise ValueError("Prompt and generation exceed the context limit or are empty")
    if model.engine == "inkling_stacked":
        size = model.target.embed.rows
    elif model.engine == "turbo4":
        size = model.target.vocab_size
    elif model.engine in ("qwen4", "lamq_torch"):
        size = model.target.config.vocab_size
    elif model.engine == "native":
        size = model.target.head.size
    else:
        size = model.target.order.numel()
    if any(not 0 <= token < size for token in ids) or blocked_token is not None and not 0 <= blocked_token < size:
        raise ValueError("Token ID outside the model vocabulary")
    if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
        raise ValueError("Temperature must be in [0, 2]")
    if type(top_p) not in (float, int) or not 0 <= top_p <= 1 or type(top_k) is not int or top_k < 0:
        raise ValueError("top_p must be in [0, 1] and top_k must be a nonnegative integer")
    if model.engine not in ("qwen4", "lamq_torch", "inkling_stacked") and (top_p != 1 or top_k):
        raise ValueError("--top-p and --top-k on CUDA require a Qwen4, stacked Inkling, LAMQ or opgraph model")
    if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 64)):
        raise ValueError("Seed must be a 64-bit integer")
    if model.engine == "qwen4" and drafter is not None and (type(draft_block_size) is not int or draft_block_size < 1):
        raise ValueError("Qwen4 draft steps must be a positive integer")
    if model.engine != "qwen4" and drafter is not None and (type(draft_block_size) is not int or draft_block_size < 2):
        raise ValueError("DSpark block size must be at least two")
    if drafter is not None and model.engine not in ("native", "qwen4"):
        raise ValueError("DSpark currently requires the native CUDA engine")
    if prefill_chunk not in (None, -1) and model.engine not in ("qwen4", "turbo4", "lamq_torch", "inkling_stacked"):
        raise ValueError("--prefill-chunk on CUDA requires a Qwen4, Turbo4, stacked Inkling, LAMQ or opgraph model")
    eos = set(eos_ids)
    stats = {} if stats_out is None else stats_out
    if model.engine == "lamq_torch":
        if prefill_chunk is not None and (type(prefill_chunk) is not int or prefill_chunk < -1):
            raise ValueError("--prefill-chunk must be -1, 0, or a positive token count")
        tokens = _lamq_tokens(model.target, ids, max_tokens, eos, blocked_token, temperature, top_p, top_k,
                              seed, prefill_chunk)
    elif model.engine == "inkling_stacked":
        from .inkling.stacked import stream_stacked_cuda

        tokens = stream_stacked_cuda(
            model.target, ids, max_tokens=max_tokens, eos_ids=eos, blocked_token=blocked_token,
            temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, stats_out=stats,
            prefill_chunk=prefill_chunk,
        )
    elif model.engine == "turbo4":
        tokens = model.target.stream_tokens(
            ids, max_tokens=max_tokens, eos_ids=eos,
            temperature=temperature, seed=seed, stats_out=stats,
            prefill_chunk=None if prefill_chunk == -1 else prefill_chunk,
        )
    elif model.engine == "qwen4":
        from .qwen4 import stream_qwen4_cuda

        visual = {}
        if prepared_vision is not None:
            visual = model.vision.encode(prepared_vision)
            stats["vision_stats"] = model.vision_stats
            prompt_cache = prepared_vision = None

        chunks = stream_qwen4_cuda(
            model.target, ids, max_tokens=max_tokens, temp=temperature, eos_ids=eos,
            top_p=top_p, top_k=top_k, seed=seed,
            drafter=drafter, draft_steps=draft_block_size, stats_out=stats, prefill_chunk=prefill_chunk,
            prompt_cache=prompt_cache, **visual,
        )
        del visual

        def _qwen4_flat():
            try:
                for chunk in chunks:
                    yield from chunk
            finally:
                chunks.close()

        tokens = _qwen4_flat()
    elif model.engine == "native":
        tokens = _native_tokens(model, ids, max_tokens, eos, blocked_token, drafter, draft_block_size,
                                temperature, seed, stats)
    else:
        tokens = _triton_tokens(model, ids, max_tokens, eos, blocked_token, temperature, seed, stats,
                                prompt_cache=prompt_cache)
    start = vision_start if vision_start is not None else time.perf_counter()
    first = last = None
    count = 0
    try:
        for token in tokens:
            last = time.perf_counter()
            if first is None:
                first = last
            count += 1
            yield token
    finally:
        tokens.close()
        elapsed = last - first if first is not None else 0.
        ttft = first - start if first is not None else None
        stats.setdefault("prefill_seconds", ttft)
        stats.update(engine=model.engine, prompt_tokens=len(ids), generated_tokens=count,
                     time_to_first_token_seconds=ttft,
                     decode_tokens_per_second=(count - 1) / elapsed if count > 1 and elapsed else None)
