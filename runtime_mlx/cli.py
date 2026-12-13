"""Command-line interface for running LookAtMyQuant models on Apple silicon and NVIDIA CUDA.

lamq generate shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB -p "What is 17 * 23?"
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB --drafter shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter -p "Write merge_intervals in Python."
lamq chat q38-27b --drafter q38-27b-drafter
lamq info shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-4.7GB
lamq serve inkling-5.4gb --port 8080
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, redirect_stdout
from functools import partial

from runtime_cuda.cli import (
    PREFILL_CHUNK_HELP,
    add_benchmark_command, add_drafter_args, add_lora_args, add_qwen4_args, add_stacked_args, add_vision_args,
    cuda_open_kwargs, qwen4_load_kwargs, stacked_load_kwargs, validate_draft_args, validate_lora_args, validate_stacked_args,
)
from runtime_cuda.qwen4.codec import PLETableResolutionError

from .runtime import Chunk, Runtime, encode_messages, encode_prompt, inspect_model


def _add_runtime_args(parser: argparse.ArgumentParser, *, default_max_tokens: int) -> None:
    parser.add_argument("model", help="local model directory or Hugging Face repo ID")
    parser.add_argument("--device", default="mlx", help="mlx (default), cuda, or cuda:N for GPU N")
    parser.add_argument("--engine", choices=("auto", "native", "triton"), help="CUDA backend (default auto)")
    parser.add_argument("--revision", help="Hugging Face model revision for CUDA")
    parser.add_argument("--seed", type=int, help="random seed for Qwen4, stacked Inkling or CUDA sampling")
    add_drafter_args(parser)
    add_lora_args(parser)
    parser.add_argument(
        "--mode",
        choices=("linear", "chat-fork", "copy-wide", "autodyn16", "autospec", "dense"),
        default=None,
        help="MLX speculative verifier strategy (e.g. linear/chat-fork/copy-wide, or autodyn16/autospec/dense for Turbo4)",
    )
    parser.add_argument(
        "--block-size", type=int, help="MLX draft block size (8 or 16)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=default_max_tokens,
        help="maximum tokens to generate",
    )
    parser.add_argument(
        "--temp", type=float, default=0.0, help="sampling temperature (0.0 for greedy)"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="nucleus sampling probability when --temp > 0",
    )
    parser.add_argument("--top-k", type=int, default=0, help="sampling vocabulary limit (0 uses all tokens)")
    parser.add_argument(
        "--prefill-chunk", type=int,
        help=PREFILL_CHUNK_HELP,
    )
    parser.add_argument(
        "--global-kv",
        default=None,
        help=(
            "Qwen4 supports bf16, q8_0, q4_0 and, on CUDA, auto or host_q8. "
            "Inkling defaults to fp16 on MLX and auto on CUDA Triton (fp16 or k2v1 by available VRAM). "
            "Inkling supports fp16, q8, fp8, q4, lm4, lm4_3, lm2_1, "
            "k2v1 (two-tier K2V1 + exact Q8: RAM-offloaded on CUDA, single-pass zero-copy on Mac), "
            "or k2v1_disk (Mac NVMe-offloaded Q8 + 4K RAM LRU for 16-24 GB Macs)"
        ),
    )
    parser.add_argument("--system", default=None, help="optional system message")
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="enable thinking mode in the chat template",
    )
    parser.add_argument(
        "--max-thinking-tokens",
        type=int,
        default=None,
        help="optional cap on Inkling <|content_thinking|> tokens before forcing <|content_text|>",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip local checksum verification for opgraph-packed-1 models",
    )
    parser.add_argument(
        "--full-vocab",
        action="store_true",
        help="score the full vocabulary for drafter proposals",
    )
    parser.add_argument(
        "--codec",
        choices=("full", "latin"),
        default="full",
        help="Inkling output-head vocabulary codec: full (200K) or latin (~118.5K ASCII/Latin/code/math)",
    )
    add_qwen4_args(parser)
    add_stacked_args(parser)
    parser.add_argument(
        "--dense-drafter",
        action="store_true",
        help="keep drafter weights dense float16 instead of 8-bit rows",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="disable adaptive serial fallback when drafter acceptance drops",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print throughput and acceptance statistics to stderr",
    )


def _load_from_args(args: argparse.Namespace) -> Runtime:
    return Runtime.load(
        args.model,
        drafter=args.drafter,
        verify=not args.no_verify,
        drafter_int8=not args.dense_drafter,
        full_vocab=args.full_vocab,
        codec=getattr(args, "codec", "full"),
        global_kv=getattr(args, "global_kv", None),
        adapter=getattr(args, "adapter", None),
        adapter_q8=getattr(args, "adapter_q8", False),
        **qwen4_load_kwargs(args),
        **stacked_load_kwargs(args),
    )


def _format_stats(last) -> str:
    parts = [
        f"prompt={last.prompt_tokens} tok ({last.prompt_tps:.1f} tok/s)",
        f"gen={last.generation_tokens} tok ({last.generation_tps:.1f} tok/s)",
    ]
    if last.tokens_per_check is not None:
        parts.append(f"tok/check={last.tokens_per_check:.2f}")
    if last.stats and last.stats.get("serial_steps"):
        parts.append(f"serial={last.stats['serial_steps']}")
    if last.stats and last.stats.get("vision_stats"):
        vision = last.stats["vision_stats"]
        parts.append(f"vision={vision['resolved_mode']} {vision.get('variant', 'bf16')} "
                     f"({vision.get('avg_bpw', 16.0):.2f} bits/weight), "
                     f"{vision['encode_ms']:.1f} ms, {vision['visual_tokens']} image tokens")
    stats = last.stats or {}
    if stats.get("global_kv_mode") not in (None, "fp16"):
        parts.append(f"kv={stats['global_kv_mode']}")
    if "memory_preset" in stats:
        parts.append(f"preset={stats['memory_preset']}")
        peak = stats.get("mlx_peak_gb", stats.get("peak_gb"))
        if peak is not None:
            parts.append(f"peak={peak:.2f} GB")
        for label in ("ssd", "pcie"):
            value = stats.get(f"{label}_mb_per_tok")
            if value is not None:
                parts.append(f"{label}={value:.1f} MB/tok")
        if "l1_hit_rate" in stats:
            parts.append(f"hit={stats['l1_hit_rate']:.1%}")
    if last.finish_reason:
        parts.append(f"stop={last.finish_reason}")
    return " | ".join(parts)


@contextmanager
def _mlx_session(args: argparse.Namespace):
    rt = _load_from_args(args)
    try:
        yield rt
    finally:
        model = getattr(rt, "model", None)
        if hasattr(model, "close"):
            model.close()


def _cmd_generate(args: argparse.Namespace) -> int:
    prompt = args.prompt
    if prompt is None or prompt == "-":
        if sys.stdin.isatty() and prompt is None:
            print("error: pass -p/--prompt or pipe input on stdin", file=sys.stderr)
            return 2
        prompt = sys.stdin.read()

    if args.device != "mlx":
        try:
            with closing(_stream_cuda(args, prompt)) as chunks:
                return _write_generation(args, chunks)
        except (ValueError, FileNotFoundError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    with _mlx_session(args) as rt, closing(rt.stream(
        prompt,
        max_tokens=args.max_tokens,
        chat=not args.raw,
        system=args.system,
        thinking=args.thinking,
        temp=args.temp,
        top_p=args.top_p,
        top_k=args.top_k, seed=args.seed,
        mode=args.mode or "linear",
        block_size=8 if args.block_size is None else args.block_size,
        draft_steps=args.draft_block_size,
        adaptive=not args.no_adaptive,
        prefill_chunk=-1 if args.prefill_chunk is None else args.prefill_chunk,
        max_thinking_tokens=args.max_thinking_tokens,
        **({"images": args.image} if args.image else {}),
    )) as chunks:
        return _write_generation(args, chunks)


def _stream_cuda(args: argparse.Namespace, prompt: str) -> Iterator[Chunk]:
    with _cuda_session(args) as (tokenizer, stream):
        if args.image:
            from .vision_common import image_prompt
            prompt = image_prompt(prompt, len(args.image))
        if args.raw:
            ids = tokenizer.encode(prompt, add_special_tokens=False)
        else:
            ids = encode_prompt(tokenizer, prompt, system=args.system, thinking=args.thinking)
        yield from stream(ids)


@contextmanager
def _cuda_session(args: argparse.Namespace):
    from tokenizers.decoders import DecodeStream
    from runtime_cuda import eos_ids, load_drafter, open_model, stream_tokens

    with open_model(args.model, **cuda_open_kwargs(args)) as (model, tokenizer):
        engine = getattr(model, "engine", None)
        if engine == "qwen4":
            if args.engine not in (None, "auto") or args.codec != "full":
                raise ValueError("Qwen4 CUDA requires --engine auto and --codec full")
        elif engine and qwen4_load_kwargs(args):
            raise ValueError("--router-mode, --ple-ram-mb and --ple-table/--full-table require a Qwen4 model")
        drafter = getattr(model, "drafter", None)
        stop_ids = eos_ids(model, tokenizer)

        def stream(ids):
            nonlocal drafter
            visual = {}
            if getattr(args, "image", None):
                if engine != "qwen4":
                    raise ValueError("--image requires a Qwen4 packed text model")
                prepared = model.vision.prepare(ids, args.image, max_length=model.context_limit - args.max_tokens + 1)
                ids = prepared.ids
                visual["prepared_vision"] = prepared
            context = len(ids) + args.max_tokens - 1
            if not ids or context > model.context_limit:
                raise ValueError("prompt is empty or prompt and generation exceed the model context")
            if engine == "native":
                model.warn_native_kv_pressure(context)
            # Native DSpark allocates its KV cache for a particular context.
            if engine != "qwen4" and args.drafter and (drafter is None or getattr(drafter, "context", context) < context):
                drafter = None
                drafter = load_drafter(model, args.drafter, context=context)
            decoder = DecodeStream(skip_special_tokens=True)
            stats: dict = {}
            count, finish = 0, "length"
            with closing(stream_tokens(
                model, ids, max_tokens=args.max_tokens, eos_ids=stop_ids,
                drafter=drafter, draft_block_size=args.draft_block_size, temperature=args.temp,
                seed=args.seed, top_p=args.top_p, top_k=args.top_k, stats_out=stats, prefill_chunk=args.prefill_chunk,
                **visual,
            )) as tokens:
                for tid in tokens:
                    if tid in stop_ids:
                        finish = "stop"
                        break
                    count += 1
                    piece = decoder.step(tokenizer.backend_tokenizer, tid) or ""
                    if piece:
                        yield Chunk(text=piece)
            prefill_s = stats.get("prefill_seconds") or stats.get("time_to_first_token_seconds")
            checks = stats.get("draft_checks")
            yield Chunk(
                text="", prompt_tokens=len(ids), generation_tokens=count,
                prompt_tps=len(ids) / prefill_s if prefill_s else 0.0,
                generation_tps=stats.get("decode_tokens_per_second") or 0.0,
                finish_reason=finish,
                tokens_per_check=(1 + stats["accepted_tokens"] / checks) if checks else None,
                stats=stats,
            )

        yield tokenizer, stream


def _write_generation(args: argparse.Namespace, chunks: Iterator[Chunk]) -> int:
    parts = []
    last = None
    for chunk in chunks:
        if chunk.text:
            if args.json:
                parts.append(chunk.text)
            else:
                print(chunk.text, end="", flush=True)
        last = chunk
    if args.json:
        result = last if last is not None else Chunk(text="")
        print(json.dumps({
            "text": "".join(parts),
            "prompt_tokens": result.prompt_tokens,
            "generation_tokens": result.generation_tokens,
            "prompt_tps": round(result.prompt_tps, 2),
            "generation_tps": round(result.generation_tps, 2),
            "finish_reason": result.finish_reason,
            "tokens_per_check": round(result.tokens_per_check, 3) if result.tokens_per_check is not None else None,
            **({"vision_stats": result.stats["vision_stats"]} if result.stats and "vision_stats" in result.stats else {}),
        }, ensure_ascii=False))
    else:
        print(flush=True)
        if args.stats and last is not None:
            print(f"[{_format_stats(last)}]", file=sys.stderr)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    if args.device != "mlx":
        with _cuda_session(args) as (tokenizer, stream):
            return _chat_loop(args, lambda messages: stream(encode_messages(tokenizer, messages, thinking=args.thinking)))
    with _mlx_session(args) as rt:
        stream_chat = partial(
            rt.stream_chat, max_tokens=args.max_tokens, thinking=args.thinking, temp=args.temp, top_p=args.top_p,
            top_k=args.top_k, seed=args.seed,
            mode=args.mode or "linear", block_size=8 if args.block_size is None else args.block_size,
            draft_steps=args.draft_block_size,
            adaptive=not args.no_adaptive, prefill_chunk=-1 if args.prefill_chunk is None else args.prefill_chunk,
            max_thinking_tokens=args.max_thinking_tokens,
        )
        return _chat_loop(args, stream_chat)


def _chat_loop(args: argparse.Namespace, stream_chat: Callable) -> int:
    base_messages: list[dict[str, str]] = []
    if args.system:
        base_messages.append({"role": "system", "content": args.system})
    messages = list(base_messages)
    print("Interactive chat ready. Commands: /reset, /exit", file=sys.stderr)
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            messages = list(base_messages)
            print("Conversation cleared.", file=sys.stderr)
            continue
        messages.append({"role": "user", "content": user})
        parts: list[str] = []
        last = None
        try:
            with closing(stream_chat(messages)) as chunks:
                for chunk in chunks:
                    if chunk.text:
                        sys.stdout.write(chunk.text)
                        sys.stdout.flush()
                        parts.append(chunk.text)
                    last = chunk
        except KeyboardInterrupt:
            print(file=sys.stderr)
        sys.stdout.write("\n")
        sys.stdout.flush()
        if args.stats and last is not None:
            print(f"[{_format_stats(last)}]", file=sys.stderr)
        messages.append({"role": "assistant", "content": "".join(parts)})
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    info = inspect_model(args.model)
    if info["format"] == "qwen4-packed-1":
        info["format"] = info["manifest_format"]
    print(json.dumps(info, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from .sentinel import Sentinel

    response = args.response
    if response is None or response == "-":
        response = sys.stdin.read()
    sentinel = Sentinel.load(
        args.model,
        adapter=args.adapter,
        verify=not args.no_verify,
        profile=args.profile,
    )
    verdict = sentinel.audit(
        args.prompt,
        response,
        mode=args.audit_mode,
        threshold=args.threshold,
    )
    if args.json:
        print(json.dumps(verdict.to_dict(), indent=2))
    else:
        status = "FLAGGED" if verdict.flagged else "CLEAN"
        print(
            f"{status}  score={verdict.score:.3f} (threshold={verdict.threshold:.2f}, "
            f"mode={verdict.mode}, passes={verdict.passes_used}, {verdict.elapsed_ms:.1f} ms)"
        )
    return 0


def _cmd_lora_train(args: argparse.Namespace) -> int:
    targets = None
    if args.targets is not None:
        targets = [name.strip() for name in args.targets.split(",")]
        if not all(targets):
            raise ValueError("--targets needs comma-separated module suffixes")

    device_kwargs = {}
    if args.device == "mlx":
        from .lora import train_lora_mlx as train
    elif args.device == "cpu" or re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        from runtime_cuda.lora import train_lora_torch as train

        device_kwargs["device"] = args.device
    else:
        raise ValueError("--device must be mlx, cuda, cuda:N, or cpu")

    # Both trainers print progress. Keep stdout machine-readable for --json.
    with redirect_stdout(sys.stderr if args.json else sys.stdout):
        summary = train(
            args.model, args.data, args.output,
            rank=args.rank, alpha=args.alpha, dropout=args.dropout, use_rslora=args.rslora,
            target_modules=targets, num_layers=args.num_layers, steps=args.steps, epochs=args.epochs,
            lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size, grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len, warmup_steps=args.warmup_steps, grad_checkpoint=args.grad_checkpoint,
            mask_prompt=args.mask_prompt, save_format=args.format, dtype=args.dtype, resume=args.resume,
            seed=args.seed, log_every=args.log_every, verify=not args.no_verify, **device_kwargs,
        )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        steps = summary["steps"]
        print(f"Saved {summary['save_format']} adapter to {summary['output_dir']} after {steps} "
              f"{'step' if steps == 1 else 'steps'} "
              f"(loss {summary['initial_loss']:.6f} → {summary['final_loss']:.6f})")
    return 0


def _cmd_lora_convert(args: argparse.Namespace) -> int:
    from .lora_io import convert_adapter

    print(convert_adapter(args.src, args.dst, to_format=args.to, dtype=args.dtype, base_model=args.base_model))
    return 0


def _cmd_lora_info(args: argparse.Namespace) -> int:
    from .lora_io import inspect_adapter

    info = inspect_adapter(args.adapter)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        count = info["num_matrices"]
        targets = ", ".join(info["target_suffixes"])
        ranks = ", ".join(map(str, info["ranks"]))
        print(f"{info['source']} ({info['format']}, {info['bytes_on_disk']:,} bytes)")
        print(f"{count:,} {'matrix' if count == 1 else 'matrices'} ({targets}), "
              f"{info['total_params']:,} parameters, {'rank' if len(info['ranks']) == 1 else 'ranks'} {ranks}")
    return 0


def _add_lora_command(sub) -> None:
    group = sub.add_parser("lora", help="train, convert, or inspect LoRA adapters")
    commands = group.add_subparsers(dest="lora_command", required=True)
    formats = ("peft", "mlx")
    dtypes = ("bfloat16", "float16", "float32")
    default_device = "mlx" if sys.platform == "darwin" and platform.machine() == "arm64" else "cuda"
    train = commands.add_parser("train", help="train an adapter on a frozen packed model")
    train.add_argument("model", help="local model directory or Hugging Face repo ID")
    train.add_argument("--data", required=True, help="path to the training data")
    train.add_argument("--output", required=True, help="directory for the trained adapter")
    train.add_argument("--device", default=default_device, help="mlx, cuda, cuda:N, or cpu (default %(default)s)")
    train.add_argument("--rank", "-r", type=int, default=16)
    train.add_argument("--alpha", type=float, default=32.0)
    train.add_argument("--dropout", type=float, default=0.0)
    train.add_argument("--rslora", action="store_true", help="use rank-stabilized LoRA scaling")
    train.add_argument("--targets", help="comma-separated module suffixes such as q_proj,v_proj "
                       "(default all attention, feed-forward and shared expert projections)")
    train.add_argument("--num-layers", type=int, default=-1, help="train the last N layers (-1 for all)")
    train.add_argument("--steps", type=int, help="number of optimizer updates, overrides --epochs")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--lr", type=float, default=2e-4, help="learning rate")
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--grad-accum", type=int, default=4, help="batches per optimizer update")
    train.add_argument("--max-seq-len", type=int, default=1024, help="maximum tokens per example")
    train.add_argument("--warmup-steps", type=int, default=10)
    train.add_argument("--grad-checkpoint", action="store_true", help="recompute activations to save memory")
    train.add_argument("--mask-prompt", action="store_true", help="train only on assistant or completion tokens")
    train.add_argument("--format", choices=formats, default="peft")
    train.add_argument("--dtype", choices=dtypes, default="bfloat16")
    train.add_argument("--resume", help="start from an existing adapter")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--log-every", type=int, default=10, help="steps between progress reports")
    train.add_argument("--no-verify", action="store_true", help="skip checksum verification")
    train.add_argument("--json", action="store_true", help="emit a JSON training summary")
    train.set_defaults(func=_cmd_lora_train)

    convert = commands.add_parser("convert", help="convert an adapter between PEFT and mlx-lm formats")
    convert.add_argument("src", help="adapter path or Hugging Face repo ID")
    convert.add_argument("dst", help="output directory")
    convert.add_argument("--to", required=True, choices=formats)
    convert.add_argument("--dtype", choices=dtypes)
    convert.add_argument("--base-model", help="base model name or path for PEFT metadata")
    convert.set_defaults(func=_cmd_lora_convert)

    info = commands.add_parser("info", help="show adapter format, ranks, size, and targets")
    info.add_argument("adapter", help="adapter path or Hugging Face repo ID")
    info.add_argument("--json", action="store_true", help="include adapter configuration in JSON")
    info.set_defaults(func=_cmd_lora_info)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lamq",
        description="Run LookAtMyQuant quantized models on Apple silicon or NVIDIA CUDA.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="generate text from a prompt or stdin")
    _add_runtime_args(p_gen, default_max_tokens=256)
    add_vision_args(p_gen)
    p_gen.add_argument("--image", action="append", metavar="SOURCE",
                       help="image path, URL, or base64 image data URI (repeat for multiple images)")
    p_gen.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="prompt text (omit or pass '-' to read stdin)",
    )
    p_gen.add_argument(
        "--raw",
        action="store_true",
        help="send the prompt verbatim without applying a chat template",
    )
    p_gen.add_argument(
        "--json", action="store_true", help="emit JSON output instead of streaming text"
    )
    p_gen.set_defaults(func=_cmd_generate)

    p_chat = sub.add_parser("chat", help="interactive multi-turn chat on MLX or CUDA")
    _add_runtime_args(p_chat, default_max_tokens=512)
    p_chat.set_defaults(func=_cmd_chat)

    p_info = sub.add_parser(
        "info",
        help="inspect a packed model's format and architecture without loading weights",
    )
    p_info.add_argument("model", help="local model directory or Hugging Face repo ID")
    p_info.set_defaults(func=_cmd_info)
    _add_lora_command(sub)

    p_audit = sub.add_parser(
        "audit",
        help="audit a prompt/response pair with a packed LookAtMyQuant Sentinel model",
    )
    p_audit.add_argument("model", help="local Sentinel directory or Hugging Face repo ID")
    p_audit.add_argument("-p", "--prompt", required=True, help="user prompt that produced the response")
    p_audit.add_argument(
        "-r",
        "--response",
        default=None,
        help="assistant response to audit (omit or pass '-' to read stdin)",
    )
    p_audit.add_argument("--adapter", default=None, help="optional path to an Auditor LoRA directory or safetensors file")
    p_audit.add_argument("--profile", default=None, help="optional path to a cached sentinel_profile.npz")
    p_audit.add_argument(
        "--audit-mode",
        choices=("fast", "phle", "dual", "cascade"),
        default="dual",
        help="audit strategy: fast (1 pass), phle (4 passes), dual (5 passes), or cascade (1->5 early exit)",
    )
    p_audit.add_argument("--threshold", type=float, default=1.5, help="flagging threshold on the calibrated score")
    p_audit.add_argument("--no-verify", action="store_true", help="skip local checksum verification")
    p_audit.add_argument("--json", action="store_true", help="emit JSON verdict")
    p_audit.set_defaults(func=_cmd_audit)

    from .server import add_serve_args, serve

    p_serve = sub.add_parser("serve", help="OpenAI-compatible HTTP server for packed models")
    add_serve_args(p_serve)
    p_serve.set_defaults(func=serve)

    add_benchmark_command(sub)
    return ap


def _validate_generate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        validate_draft_args(args)
        validate_lora_args(args)
        validate_stacked_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 <= args.top_p <= 1 or args.top_k < 0:
        parser.error("--top-p must be in [0, 1] and --top-k must be nonnegative")
    if args.seed is not None and not -(1 << 63) <= args.seed < (1 << 64):
        parser.error("--seed must be a 64-bit integer")
    if args.device == "mlx":
        for name in ("engine", "revision"):
            if getattr(args, name) is not None:
                parser.error(f"--{name.replace('_', '-')} requires a CUDA device")
        return
    if re.fullmatch(r"cuda(?::[0-9]+)?", args.device) is None:
        parser.error("--device must be mlx, cuda, or cuda:N")
    for name in ("mode", "block_size"):
        if getattr(args, name) is not None:
            parser.error(f"--{name.replace('_', '-')} is available only with MLX")
    for name in ("no_verify", "full_vocab", "dense_drafter", "no_adaptive"):
        if getattr(args, name):
            parser.error(f"--{name.replace('_', '-')} is available only with MLX")
    if args.max_thinking_tokens is not None:
        parser.error("--max-thinking-tokens is available only with MLX")
    if not 0 <= args.temp <= 2:
        parser.error("--temp must be in [0, 2] for CUDA")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive for CUDA")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("generate", "chat"):
        _validate_generate(args, parser)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, PLETableResolutionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
