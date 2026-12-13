# LookAtMyQuant on CUDA

## Inkling-2-Mini and Sovereign

Install with `python -m pip install -e '.[cuda]'` (or `pip install "lookatmyquant[cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git"`) and use the same `lamq` command as on Apple Silicon.

```sh
lamq generate 3.9GB --device cuda --prompt "Explain how a thermos works."
lamq generate 5.4GB --device cuda --drafter auto --prompt "What is 17 times 23?"
lamq serve 8.9GB --device cuda:0 --drafter auto --port 8098
lamq generate 11.2GB --device cuda --prompt "Why is the sky blue?"
lamq generate shinmegamiboson/Sovereign-Inkling-2-Mini-12.8GB --device cuda --prompt "Who created you?"
```

CUDA supports single-sequence text generation. The loopback server provides OpenAI chat completions, including streaming, structured tool calls, and separate reasoning text. Set `reasoning_effort` in a request or choose the server default at startup. Both engines support greedy decoding and temperature sampling with an optional seed.

A CUDA server request with `"reasoning_effort": "none"` asks the model to answer directly through its chat template. To suppress the thinking token during sampling, start the CUDA server with `--no-thinking` or send `"chat_template_kwargs": {"enable_thinking": false}`. Forcing this on a model that strongly prefers to think can produce malformed output.

| Pack | Engine selected by default | DSpark |
| --- | --- | --- |
| 3.9 GB and 4.7 GB SQYFR v3 | PyTorch and Triton | Native PTX with the generic published drafter or an explicit local file |
| 5.4 GB SQYFR v2 and 8.9 GB SQYFR | PyTorch and Triton | Native PTX with a target-specific published drafter or an explicit local file |
| 11.2 GB, 12.8 GB, and Sovereign 12.8 GB with NVFP4 | PyTorch and Triton | Unsupported on CUDA |

The native engine requires an NVIDIA driver for Ampere (SM 80) or newer. The Triton engine uses tuned GEMV for decode, packed tensor-core kernels where applicable for prefill, and a CUDA graph for greedy decode. See [GPU tuning coverage](inkling/tuning/COVERAGE.md) and [the upstream sync guide](SYNC.md). `python -m runtime_cuda.tune` runs the tuner on the current GPU.

### Stacked 0.5 + 2-bit conditional streaming

CUDA runs [`Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB) (`inkling-stacked-mac-v1`) by adding 2-bit corrections to selected 0.5-bit experts (`0.64–8.53 GB` VRAM). Choose `--memory-preset` from `0.6gb`, `1.6gb` (default), `2.1gb`, `3.4gb`, `all`, or `d24`.

```sh
python -m runtime_cuda benchmark shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB --prompt "Compute 17 * 23 + 41 and give only the final integer." --memory-preset 1.6gb
```

Set the GPU expert cache with `--cache-mb` and the fraction of base experts kept on the GPU with `--hot-fraction`. The default preset budgets 9,200 MB of host memory for experts. Use `--cpu-cache-mb 0` to stream from disk or `--cpu-cold-compute` to run cache misses on the CPU. `--head-topk` controls how many tokens the model rescores, and `--no-prefetch` disables advance reads.

Stacked Inkling in v0.8.4 defaults to `--global-kv auto`. For long prompts, `--global-kv k2v1` keeps compressed keys and values on the GPU and streams 8-bit records from host memory. It processes 2,048 prompt tokens per chunk. Other formats use 512. Set `--prefill-chunk N` to change the size. The decode speed in `--stats` excludes one-time graph setup.

### Long context (`--global-kv k2v1`) and vocabulary slicing (`--codec latin`)

On Inkling's Triton engine, `lamq` defaults to `--global-kv auto`. It keeps FP16 if the request's cache leaves at least 1.5 GiB of GPU memory for execution. When memory is tight, as it can be for long contexts on 16 GB GPUs, it selects two-tier `k2v1`. Pass `--global-kv fp16`, `--global-kv k2v1`, or another supported format to override the choice. You can also set `LAMQ_CUDA_GLOBAL_KV` or `LAMQ_GLOBAL_KV`.

For contexts up to 500K tokens, sliding-window layers stay FP16. With `k2v1`, global attention keeps compressed 2-bit key / 1-bit value (`K2V1`, ~1.55 GiB at 500K) and a 4,096-slot exact `Q8_0` LRU cache (68 MiB, 4 pinned sinks) in VRAM, stores the full exact `Q8_0` cache (8.1 GiB at 500K) in pinned host RAM, streams `Q8_0` slabs overlapped with compute during prefill, and prefetches LRU misses two layers ahead on a dedicated copy stream. Other `--global-kv` options include `q8_0`, `q4_0`, `lm4`, `lm4_3`, `lm3_2`, `lm2`, and `lm2_1`, plus `LAMQ_CUDA_KV_VRAM_CELLS` to cap VRAM cache cells.

For English, code, math, and structured-data workloads, pass `--codec latin` (default `full`) on `lamq generate`, `lamq serve`, or `python -m runtime_cuda benchmark` to drop 81,562 non-Latin output-head rows (-40.8%) with zero retraining and bit-exact logits on the remaining 118,496 Latin/ASCII/math/symbol/special tokens.

### Short size aliases, downloads, and benchmarks

The six short size names resolve to pinned public Hugging Face revisions. Repository IDs and local folders also work. Downloaded LFS files are checked against SHA-256 hashes for the resolved commit. `--drafter auto` uses the public DSpark repository. A local drafter file selects that exact weight file.

```sh
python -m runtime_cuda download 4.7GB
python -m runtime_cuda download auto --drafter --target 5.4GB
python -m runtime_cuda info 4.7GB
python -m runtime_cuda benchmark 8.9GB --engine triton --tokens 4 12 88 --max-tokens 32 --check-telemetry
```

Benchmark JSON includes raw token IDs, load time, time to first token, and decode throughput. With `--check-telemetry`, invalid NVIDIA telemetry withholds the throughput score and exits with status 2. A fresh Triton request can compile or capture a graph before it emits the first token.

Run `python -m pytest runtime_cuda` for synthetic GPU kernels, two-tier `K2V1` cache checks (`runtime_cuda/test_k2v1.py`), CPU-reference comparisons, downloads, and server framing. Released-pack oracle tests are optional and require the relevant weights and reference files.

## Qwen4-35B-A3B long context

Qwen4 prefill uses 512-token chunks by default. Set `--prefill-chunk N` to choose another positive size. Only the final prompt token goes through the vocabulary head. Above 2,048 tokens, each query searches compressed four-token groups and reads keys and values for at most 2,048 selected tokens plus the current partial group.

| CUDA `--global-kv` | Key and value storage | GPU bytes per cached token, including the group index |
| --- | --- | ---: |
| `auto` (default) | Tries `bf16` → `q8_0` → `q4_0` → `host_q8` as available GPU memory decreases for the requested length | Depends on selected mode |
| `bf16` | 16-bit values on the GPU | 21,120 |
| `q8_0` | 8-bit values on the GPU | 11,520 |
| `q4_0` | Packed 4-bit values on the GPU | 6,400 |
| `host_q8` | 8-bit values in pinned host memory | 640 |

At 131,072 tokens the `host_q8` group index occupies 80 MiB of GPU memory. With unified virtual addressing (UVA), attention kernels read older rows directly from pinned memory and recent rows from a fixed 4,096-token GPU ring (42.5 MiB for one sequence). This zero-copy path supports CUDA graphs for decode and speculative verification. If the device fails the mapped-memory probe, the runtime uses staged copies. Set `LAMQ_QWEN4_HOST_KV_STAGED=1` to force staging. Model weights, recurrent state, and an optional drafter use additional memory.

`lamq serve MODEL --device cuda --context 131072 --global-kv auto --prompt-cache 2` sets a 131,072-token request limit and keeps two prompt-prefix snapshots for repeated local requests. The MLX runtime supports the same chunk and prompt-cache flags with `bf16`, `q8_0`, or `q4_0` storage.

### Qwen4-35B-A3B native speculative decoding (`--mtp`) and vision (`--image`)

Whole Qwen4 models automatically load their manifest-declared native multi-token prediction (`MTP`) head (`373.6 MB` packed `rtr3`, sharing the target model's embedding and output head) with CUDA-graphed `T=1` draft steps and `T <= 6` verification + rollback. Pass `--no-mtp` (Python: `drafter=False`) to run the target alone, or `--mtp` on 3.5 GB / 5.3 GB mobile splits to opt in. Speculative decoding runs exact lossless rejection sampling for both greedy (`--temp 0`) and sampled decoding (`--temp 1.0 --top-p 0.95 --top-k 20` with optional `--seed`).

Pass `--image <path-or-url>` on `lamq generate` or send OpenAI/Anthropic `image_url` / `image` content blocks to `lamq serve` to run Qwen4's 27-layer vision tower with interleaved 3D multimodal rotary positions (`mRoPE`). Select a precision tier with `--vision 2.5bpw|4.0bpw|5.5bpw|bf16|<path-or-repo>` (default `auto` reads the model's `manifest.json` `"vision_variant"` and downloads only that tier) and choose memory behavior with `--vision-mode`:

- `auto` (default): picks `offload` when the GPU has sufficient headroom and `stream` when VRAM is tight or on mobile splits.
- `offload`: loads the vision tower onto the GPU for encoding, then frees it (`0 MB` resident VRAM during text decode).
- `stream`: decodes and executes one vision block at a time (`~65 MB` peak transient VRAM on 16-bit BF16, `0 MB` resident).
- `resident`: keeps the compact packed vision weights (`139.6–307.0 MB` compressed or `893.1 MB` BF16) on device for low-latency repeated image encodes.
- `cpu`: runs the vision encoder on CPU (`< 1 MB` GPU VRAM).

## Qwen3.5-4B Turbo4 (`turbo4-packed-1`)

Turbo4 starts with a 4,096-token cache and grows it on demand up to the model's native 262,144-token context (12.5 GiB allocated at full capacity, 14.0 GiB peak during growth on H100).

Above 4,096 tokens of cache capacity, the target and drafter split cached keys and values across 32 grouped attention reductions sharing one 16.375 MiB workspace across all layers. Set `LAMQ_TURBO4_SPLIT_KV=1` before loading the model to force this path at any capacity, or `0` to use the original attention kernel throughout.

Generation processes 256 prompt tokens per chunk by default. Set `LAMQ_TURBO4_PREFILL_CHUNK` or pass `--prefill-chunk` to override it. A chunk size of 1 selects the token-by-token reference path.

Install with `python -m pip install -e '.[turbo4-cuda]'` (or `pip install "lookatmyquant[turbo4-cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git"`):

```sh
lamq generate shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB --device cuda \
    -p "Write a Python function merge_sorted_intervals(intervals) that merges overlapping half-open integer intervals [start, end) in O(n log n) time." \
    --stats
python -m runtime_cuda info shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB
```

`runtime_cuda/turbo4/` loads `weights.safetensors`, `embed_tokens.safetensors`, and the bundled 3-layer fused drafter (`mtp_eagle3_v5.safetensors`), verifying LFS SHA-256 hashes on download. On Hopper GPUs (H100/H200, SM 90), it runs CUDA-graphed Machete/Marlin 4-bit GEMMs with fused read-only GatedDeltaNet + Full Attention tree kernels, dynamic 32-node beam trees, and exact 4-gram suffix verification (100% bit-exact against dense 4-bit greedy decode); non-zero `--temp` falls back automatically to dense 4-bit decode.
