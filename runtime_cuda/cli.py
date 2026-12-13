"""CUDA download, inspection and benchmark commands."""
from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sys
import time

from .downloads import DRAFTER_REPO, MODEL_REVISIONS, resolve_path
from .qwen4.codec import PLETableResolutionError, QWEN4_FULL_TABLE_REPO
from .inkling.stacked.presets import resolve_stacked_preset, stacked_metadata


PREFILL_CHUNK_HELP = (
    "prompt tokens per chunk (Turbo4 CUDA defaults to 256, Qwen4 to 512). "
    "Stacked Inkling uses -1 for automatic sizing and 0 for one pass up to 2048 tokens."
)


def add_lora_args(parser):
    parser.add_argument(
        "--adapter", action="append", default=None, metavar="PATH[:SCALE]",
        help="LoRA adapter directory, safetensors/npz file, or HF repo ID "
             "(PEFT or mlx-lm format; repeat to stack, append :SCALE to weight)",
    )
    parser.add_argument(
        "--adapter-q8", action="store_true",
        help="MLX opgraph-packed-1 only: quantize attached LoRA weights to 8-bit Metal kernels",
    )


def validate_lora_args(args):
    if getattr(args, "adapter_q8", False) and args.device != "mlx":
        raise ValueError("--adapter-q8 is available only with MLX (--device mlx)")


def add_drafter_args(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--drafter", metavar="PATH_OR_REPO",
                        help="speculative drafter path or repository (auto selects the Qwen4 model's native MTP)")
    source.add_argument("--mtp", dest="drafter", action="store_const", const="mtp",
                        help="use the native MTP companion, including on Qwen4 split models")
    source.add_argument("--no-mtp", dest="drafter", action="store_const", const=False,
                        help="run the target alone, even when its manifest declares a companion")
    parser.add_argument("--draft-block-size", "--draft-steps", type=int, dest="draft_block_size", metavar="N",
                        help="draft tokens per verification (Qwen4 defaults to 3 with native MTP, 2 with Eagle-3)")


def validate_draft_args(args):
    steps = getattr(args, "draft_block_size", None)
    if steps is not None and (args.drafter in (False, "none") or steps < 1):
        raise ValueError("--draft-block-size / --draft-steps requires enabled drafting and a positive size")


def add_qwen4_args(parser):
    parser.add_argument("--router-mode", help="split Qwen4 router mode (see the available modes in lamq info)")
    parser.add_argument("--ple-ram-mb", type=float, default=0.0,
                        help="RAM budget in MB for hot compressed n-gram buckets (default 0, stream from disk)")
    table = parser.add_mutually_exclusive_group()
    table.add_argument("--ple-table", metavar="PATH_OR_HF_REPO", help="use this Qwen4 n-gram fact table")
    table.add_argument("--full-table", dest="ple_table", action="store_const", const=QWEN4_FULL_TABLE_REPO,
                       help="use the published full 16-bit Qwen4 n-gram fact table")


def add_stacked_args(parser):
    parser.add_argument("--memory-preset",
                        help="stacked Inkling memory preset: 0.6gb, 1.6gb (default), 2.1gb, 3.4gb, all, or d24")
    parser.add_argument("--cache-mb", type=float,
                        help="expert LRU cache budget in MB for stacked Inkling (overrides preset)")
    parser.add_argument("--hot-fraction", type=float,
                        help="fraction of experts pinned in GPU/unified memory in [0, 1] (overrides preset)")
    parser.add_argument("--cpu-cache-mb", type=float,
                        help="CUDA stacked Inkling host RAM expert cache in MB (overrides preset; 0 = stream from SSD)")
    parser.add_argument("--cpu-cold-compute", action="store_true",
                        help="CUDA stacked Inkling: compute cold expert misses on CPU instead of transferring over PCIe")
    parser.add_argument("--head-topk", type=int,
                        help="stacked Inkling output-head candidate shortlist size (default 2048)")
    parser.add_argument("--no-prefetch", action="store_true",
                        help="disable lookahead expert prefetching on stacked Inkling")


def stacked_load_kwargs(args):
    options = {key: getattr(args, key) for key in ("memory_preset", "cache_mb", "hot_fraction", "cpu_cache_mb", "head_topk")
               if getattr(args, key, None) is not None}
    if getattr(args, "cpu_cold_compute", False):
        options["cpu_cold_compute"] = True
    if getattr(args, "no_prefetch", False):
        options["prefetch"] = False
    return options


def validate_stacked_args(args):
    options = stacked_load_kwargs(args)
    if args.device == "mlx" and ("cpu_cache_mb" in options or "cpu_cold_compute" in options):
        raise ValueError("--cpu-cache-mb and --cpu-cold-compute require CUDA")
    # Validate numeric overrides before fetching a bundle. Names can be bundle-specific.
    options.pop("memory_preset", None)
    if options:
        resolve_stacked_preset({}, **options)


def add_vision_args(parser):
    from runtime_mlx.vision_common import VISION_MODES, VISION_VARIANTS
    parser.add_argument("--vision", metavar="VARIANT_OR_SOURCE",
                        help=f"Qwen4 vision bundle. Use auto, {', '.join(VISION_VARIANTS)}, a local path, "
                             "or a Hugging Face repo ID with an optional :variant suffix")
    parser.add_argument("--vision-mode", choices=VISION_MODES, default="auto", help="where to keep Qwen4 vision weights")


def qwen4_load_kwargs(args):
    options = {}
    if getattr(args, "router_mode", None) is not None:
        options["router_mode"] = args.router_mode
    if getattr(args, "ple_ram_mb", 0.0):
        options["ple_ram_mb"] = args.ple_ram_mb
    if getattr(args, "ple_table", None) is not None:
        options["ple_table"] = args.ple_table
    if getattr(args, "vision", None) is not None:
        options["vision"] = args.vision
    if getattr(args, "vision_mode", "auto") != "auto":
        options["vision_mode"] = args.vision_mode
    return options


def cuda_open_kwargs(args):
    """Keep generate, chat, serve and benchmark on the same CUDA loader options."""
    options = {
        "device": args.device,
        "engine": getattr(args, "engine", None) or "auto",
        "revision": getattr(args, "revision", None),
        "drafter": args.drafter,
        **qwen4_load_kwargs(args),
        **stacked_load_kwargs(args),
    }
    if getattr(args, "codec", "full") != "full":
        options["codec"] = args.codec
    if getattr(args, "global_kv", None) is not None:
        options["global_kv"] = args.global_kv
    if getattr(args, "adapter", None):
        options["adapter"] = args.adapter
    return options


def _download(args):
    path = resolve_path(args.repo, revision=args.revision, drafter=args.drafter,
                        target=args.target, local_dir=args.directory)
    print(path)
    return 0


def _info(args):
    from .qwen4.inspection import inspect_qwen4

    info = inspect_qwen4(args.model, revision=args.revision)
    if info is not None:
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0
    path = resolve_path(args.model, revision=args.revision)
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if str(manifest.get("format", "")).startswith("inkling-stacked"):
            print(json.dumps({
                "path": str(path), "format": manifest["format"], **stacked_metadata(path, manifest),
            }, indent=2, sort_keys=True))
            return 0
        if str(manifest.get("format", "")).startswith("turbo4-packed"):
            print(json.dumps({
                "path": str(path),
                "format": manifest.get("format"),
                "base_model": manifest.get("base_model"),
                "bits_per_weight": manifest.get("bits_per_weight"),
                "mtp_drafters": sorted(manifest.get("mtp_drafters", {}).keys()),
                "default_mtp_cuda": manifest.get("default_mtp_cuda"),
                "default_mode_cuda": manifest.get("default_mode_cuda"),
            }, indent=2, sort_keys=True))
            return 0

    from .inkling.schema import validate_packed_dir

    print(json.dumps({"path": str(path), "formats": validate_packed_dir(path)}, indent=2, sort_keys=True))
    if args.device:
        import torch

        from .inkling.tuning import describe

        print(describe(torch.device(args.device)))
    return 0


def _benchmark_prompt_ids(args, tokenizer):
    if args.tokens is not None:
        return args.tokens
    tpl = getattr(tokenizer, "chat_template", "") or ""
    if not tpl:
        return tokenizer.encode(args.prompt)
    messages = [{"role": "user", "content": args.prompt}]
    if "reasoning_effort" in tpl:
        effort = args.reasoning_effort
        if effort == "none" and "'off'" in tpl and "'none'" not in tpl:
            effort = "off"
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             reasoning_effort=effort)
    else:
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=(args.reasoning_effort != "none"))
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def _mlx_benchmark_result(args):
    from runtime_mlx.runtime import Runtime, _eos_ids, detect_format, resolve_path

    if args.engine != "auto" or args.revision is not None:
        raise ValueError("--engine native/triton and --revision require CUDA")
    if args.max_tokens < 1 or not 0 <= args.temperature <= 2:
        raise ValueError("--max-tokens must be positive and --temperature must be in [0, 2]")
    if args.tokens is not None and args.reasoning_effort != "none":
        raise ValueError("--reasoning-effort applies to --prompt, not pre-encoded --tokens")
    if args.prefill_chunk is not None and args.prefill_chunk < -1:
        raise ValueError("--prefill-chunk must be -1, 0, or a positive token count")

    started = time.perf_counter()
    path = resolve_path(args.model)
    fmt = detect_format(path)
    if fmt not in ("inkling2-packed", "inkling-stacked-mac-v1") and args.codec != "full":
        raise ValueError("--codec latin requires an Inkling model")
    if fmt not in ("qwen4-packed-1", "inkling-stacked-mac-v1") and (args.top_k or args.seed is not None):
        raise ValueError("--top-k and --seed on MLX require a packed Qwen4 or stacked Inkling model")
    if fmt != "qwen4-packed-1" and args.draft_block_size is not None:
        raise ValueError("--draft-steps on MLX requires a packed Qwen4 model")
    rt = Runtime.load(path, drafter=args.drafter, global_kv=args.global_kv,
                      adapter=getattr(args, "adapter", None), adapter_q8=getattr(args, "adapter_q8", False),
                      codec=args.codec,
                      **qwen4_load_kwargs(args), **stacked_load_kwargs(args))
    with closing(rt.model) if hasattr(rt.model, "close") else nullcontext(rt.model) as model:
        load_seconds = time.perf_counter() - started
        inputs = _benchmark_prompt_ids(args, rt.tokenizer)
        if fmt == "qwen4-packed-1":
            context, vocab_size = model.config.max_position_embeddings, model.config.vocab_size
        else:
            cfg = json.loads((path / "config.json").read_text())
            text = cfg.get("text_config", cfg)
            context = text.get("max_position_embeddings") or text.get("model_max_length") or 32768
            vocab_size = text["vocab_size"]
        if not inputs or len(inputs) + args.max_tokens - 1 > context:
            raise ValueError("prompt is empty or prompt and generation exceed the model context")
        if any(t < 0 or t >= vocab_size for t in inputs):
            raise ValueError("Token ID outside the model vocabulary")
        stats = {}
        output = []
        first = last = None
        eos = _eos_ids(rt.tokenizer, path)
        start = time.perf_counter()
        with closing(rt._token_batches(
            inputs, max_tokens=args.max_tokens, temp=args.temperature, eos_ids=eos,
            top_p=args.top_p, top_k=args.top_k, seed=args.seed, draft_steps=args.draft_block_size,
            prefill_chunk=args.prefill_chunk, stats_out=stats,
        )) as chunks:
            for chunk in chunks:
                last = time.perf_counter()
                if first is None:
                    first = last
                output.extend(chunk)
        ttft = first - start if first is not None else None
        return {
            **stats, "engine": "mlx", "prompt_tokens": inputs, "generated_tokens": output,
            "text": rt.tokenizer.decode(output, skip_special_tokens=True), "load_seconds": load_seconds,
            "prefill_seconds": stats.get("prompt_s", ttft), "time_to_first_token_seconds": ttft,
            "decode_tokens_per_second": (len(output) - 1) / (last - first) if len(output) > 1 and last > first else None,
        }


def benchmark_result(args):
    validate_draft_args(args)
    validate_lora_args(args)
    validate_stacked_args(args)
    if not 0 <= args.top_p <= 1 or args.top_k < 0:
        raise ValueError("--top-p must be in [0, 1] and --top-k must be nonnegative")
    if args.seed is not None and not -(1 << 63) <= args.seed < (1 << 64):
        raise ValueError("--seed must be a 64-bit integer")
    if args.device == "mlx":
        return _mlx_benchmark_result(args)
    from . import eos_ids, load_drafter, open_model, stream_tokens

    started = time.perf_counter()
    with open_model(args.model, **cuda_open_kwargs(args)) as (model, tokenizer):
        load_seconds = time.perf_counter() - started
        inputs = _benchmark_prompt_ids(args, tokenizer)
        context = len(inputs) + args.max_tokens - 1
        if model.engine == "native":
            model.warn_native_kv_pressure(context)
        drafter = getattr(model, "drafter", None)
        if model.engine != "qwen4" and args.drafter:
            drafter = load_drafter(model, args.drafter, context=context)
        stats = {}
        output = list(stream_tokens(model, inputs, max_tokens=args.max_tokens, eos_ids=eos_ids(model, tokenizer),
                                    drafter=drafter, draft_block_size=args.draft_block_size,
                                    temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                    seed=args.seed, stats_out=stats, prefill_chunk=getattr(args, "prefill_chunk", None)))
        return {**stats, "prompt_tokens": inputs, "generated_tokens": output, "load_seconds": load_seconds,
                "text": tokenizer.decode(output, skip_special_tokens=True)}


def benchmark(args):
    if args.check_telemetry:
        if args.device == "mlx":
            raise ValueError("--check-telemetry requires an NVIDIA CUDA device")
        from . import _ordinal
        from .inkling_cuda.telemetry import TelemetryWatch, report
        from .inkling_cuda.driver import gpu_pci_bus_id

        with TelemetryWatch(gpu_pci_bus_id(_ordinal(args.device))) as monitor:
            if monitor.samples[0]["issues"]:
                result = {}
            else:
                result = benchmark_result(args)
        result["telemetry"] = report(monitor.device, monitor.samples)
        if not result["telemetry"]["valid"]:
            result["decode_tokens_per_second"] = None
    else:
        result = benchmark_result(args)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)
    return 2 if result.get("telemetry", {}).get("valid") is False else 0


def telemetry(args):
    from .inkling_cuda.telemetry import read_sample, report

    samples = []
    for index in range(args.samples):
        if index:
            time.sleep(1)
        samples.append(read_sample(args.device))
    result = report(args.device, samples)
    print(json.dumps(result, indent=2))
    return 0 if result["valid"] else 2


def add_benchmark_command(sub):
    bench = sub.add_parser("benchmark", help="report token IDs and generation timing on CUDA or MLX")
    bench.add_argument("model")
    prompt = bench.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--tokens", type=int, nargs="+")
    bench.add_argument("--device", default="cuda", help="cuda (default), cuda:N, or mlx on Apple silicon")
    bench.add_argument("--engine", choices=("auto", "native", "triton"), default="auto")
    bench.add_argument("--revision")
    bench.add_argument("--max-tokens", type=int, default=32)
    bench.add_argument("--reasoning-effort", default="none")
    bench.add_argument("--temperature", type=float, default=0.)
    bench.add_argument("--top-p", type=float, default=1.0, help="nucleus sampling probability")
    bench.add_argument("--top-k", type=int, default=0, help="sampling vocabulary limit (0 uses all tokens)")
    bench.add_argument("--seed", type=int)
    add_drafter_args(bench)
    add_lora_args(bench)
    bench.add_argument("--codec", choices=("full", "latin"), default="full")
    bench.add_argument(
        "--global-kv", default=None,
        help="Qwen4 supports auto, bf16, q8_0, q4_0 and host_q8. Inkling on CUDA defaults to auto "
             "(fp16 or k2v1 by available GPU memory) and also accepts q8_0, q4_0 and lm formats. "
             "Stacked Inkling on MLX supports auto, fp16, k2v1 and k2v1_disk.",
    )
    bench.add_argument("--prefill-chunk", type=int, default=None, help=PREFILL_CHUNK_HELP)
    add_qwen4_args(bench)
    add_stacked_args(bench)
    bench.add_argument("--check-telemetry", action="store_true")
    bench.add_argument("--json", type=Path)
    bench.set_defaults(func=benchmark)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("generate", "chat", "serve"):
        from runtime_mlx.cli import main as lamq_main

        if not any(arg == "--device" or arg.startswith("--device=") for arg in argv):
            argv[1:1] = ["--device", "cuda"]
        return lamq_main(argv)
    parser = argparse.ArgumentParser(prog="python -m runtime_cuda")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, description in (("generate", "generate text"), ("chat", "interactive multi-turn chat"),
                              ("serve", "start an HTTP server")):
        sub.add_parser(name, help=description)
    download = sub.add_parser("download", help="download and verify a packed model or DSpark drafter")
    download.add_argument("repo", help=f"local release size ({', '.join(MODEL_REVISIONS)}) or Hugging Face repo ID")
    download.add_argument("--directory", type=Path)
    download.add_argument("--revision")
    download.add_argument("--drafter", action="store_true", help=f"treat the repository as a drafter, e.g. {DRAFTER_REPO}")
    download.add_argument("--target", help="target release size for choosing published DSpark weights")
    download.set_defaults(func=_download)
    info = sub.add_parser("info", help="validate and inspect a packed model")
    info.add_argument("model")
    info.add_argument("--revision")
    info.add_argument("--device", help="also show the Triton tuning for a CUDA device")
    info.set_defaults(func=_info)
    add_benchmark_command(sub)
    monitor = sub.add_parser("check-telemetry", help="check NVIDIA telemetry for independent runs")
    monitor.add_argument("--device", default="0")
    monitor.add_argument("--samples", type=int, default=3)
    monitor.set_defaults(func=telemetry)
    args = parser.parse_args(argv)
    if getattr(args, "samples", 1) < 1:
        parser.error("--samples must be positive")
    try:
        return args.func(args)
    except (ValueError, PLETableResolutionError) as exc:
        parser.error(str(exc))
