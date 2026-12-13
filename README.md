# LookAtMyQuant

LookAtMyQuant is a quantization compiler and multi-platform runtime for Apple Silicon (MLX), NVIDIA GPUs (CUDA), and iOS/macOS (Swift). The compiler measures how much compressing each stored piece of a model hurts its output — measured by Kullback–Leibler (KL) divergence from the full-precision model — then picks a code for each piece so the whole model fits a size budget with the least damage. For low-bit reasoning models where minimizing raw-text KL alone degrades downstream answers, `accuracy_quant.py` adds focused-contest thinking-trace calibration weighting and a three-stage exact-byte allocator that reaches 2.52× to 3.39× the sealed holdout accuracy of KL-only allocation on Qwen3.5-4B below 2.5 bits per weight. On Gemma 4 E2B, the compiler cuts KL divergence 12× below `Q4_K_M` at the same file size; across larger models, it fits a 26.4B mixture-of-experts (MoE) model into 3.9 GB of phone memory, drives bit-exact 4-bit speculative decoding past 368 tok/s on an Apple M5 Max and 1,175 tok/s on an H100, and runs 0.39–4.5 GB local deception monitors.

The papers, methods, and full results live at [lookatmyquant.com](https://lookatmyquant.com/): [LookAtMyQuant compiler](https://lookatmyquant.com/compiler/), [LookAtMyQuant 2](https://lookatmyquant.com/2/), [Encyclopedia of LLM homologies](https://encyclopedia.lookatmyquant.com/), [Sovereign](https://lookatmyquant.com/sovereign/), and [Sentinel](https://lookatmyquant.com/sentinel/). All published checkpoints are on [Hugging Face](https://huggingface.co/shinmegamiboson). The code is under the MIT license.

## Published models

### Qwen4-35B-A3B (3.5 GB mobile splits to 18.6 GB, compact and full 16-bit fact table)

Five quantization tiers of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (69.06 GB of transformer weights; 111.04 GB total including the 1.02 GB 16-bit input token embedding and the 40.96 GB 160-million-row Layer-1 n-gram fact table), spanning **3.5 GB peak RAM** disk-streaming mobile splits up to **18.6 GB** full-precision parity — with zero fine-tuning or retraining.

Every tier ships in two disk-footprint editions that use the **exact same GPU or unified memory** (0 MB extra RAM for the full fact table):

- **Compact edition (default):** bundles a 6.88 GB compressed Layer-1 n-gram table streamed directly from storage via `os.pread` (19.93–26.49 GB total on disk).
- **FullTable edition (`-FullTable` repos or `--full-table` on any Compact repo in `lookatmyquant >= 0.6.2`):** references one shared untouched 40.96 GB 16-bit BF16 n-gram table repo ([`Qwen4-35B-A3B-LookAtMyQuant-ngram-bf16`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-ngram-bf16), 8 × 5.12 GB shards, bit-exact against upstream) via `manifest.json["ple_table_repo"]`, so downloading multiple FullTable tiers stores the 40.96 GB table once on SSD. Keeping the untouched 16-bit table lowers held-out 300-question PopQA and SimpleQA factual Kullback–Leibler (KL) divergence by 5.6% to 27.1% across tiers and lifts rare-entity PopQA recall up to full 16-bit BF16 parity (26.67% at 18.6 GB).

Evaluated on the exact 1,419-completion `xhigh` long-reasoning suite (`max_tokens=128,000`, `temperature=1.0`, `top_p=0.95`, `top_k=20`) across the American Invitational Mathematics Examination (AIME) 2025, Graduate-Level Google-Proof Questions and Answers (GPQA) Diamond, and LiveCodeBench v6, alongside measured Apple M5 Max (`runtime_mlx`) and NVIDIA H100 (`runtime_cuda`) inference using published `lookatmyquant v0.6.2`:

| Tier (Compact & FullTable) | Peak RAM or GPU Memory (GB) | Compact Disk (GB) | FullTable Disk (GB) | AIME 2025 (%) | GPQA Diamond (%) | LiveCodeBench v6 (%) | 3-Task Average (%) | M5 Max (tok/s) | H100 (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Untouched 16-bit BF16** | 69.06 | — | 111.04 | 96.67% | 87.37% | 71.81% | 85.28% | — | — |
| **[18.6 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB)** ([FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB-FullTable)) | 18.57 | 26.49 | 60.57 | 95.33% | 86.70% | 72.95% | 85.00% | 44.1 | 68.8 |
| **[14.0 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB)** ([FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB-FullTable)) | 14.02 | 21.94 | 56.03 | 95.33% | 87.88% | 72.00% | 85.07% | 31.7 | 60.9 |
| **[11.8 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB)** ([FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB-FullTable)) | 11.85 | 19.77 | 53.86 | 95.33% | 86.03% | 69.14% | 83.50% | 43.5 | 63.8 |
| **[5.3+17.5 GB split](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB)** ([FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-51.6GB-FullTable)), `stock` | 5.30 | 22.09 | 56.18 | 95.33% | 87.88% | 72.00% | 85.07% | 10.3 | 3.4 |
| **[5.3+17.5 GB split](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB)** ([FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-51.6GB-FullTable)), `fast` | 5.30 | 22.09 | 56.18 | 92.67% | 86.53% | 68.76% | 82.65% | 12.8 | 3.7 |
| **[3.5+17.1 GB split](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB)** ([FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-51.2GB-FullTable)), `stock` | 3.50 | 19.93 | 54.01 | 95.33% | 86.03% | 69.14% | 83.50% | 9.8 | 2.4 |
| **[3.5+17.1 GB split](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB)** ([FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-51.2GB-FullTable)), `fast` | 3.50 | 19.93 | 54.01 | 85.00% | 70.20% | 60.76% | 71.99% | 13.2 | 3.4 |

Both disk-streaming splits (`qwen4-packed-1-split`) keep dense layers, the output head, and the hottest routed experts resident in memory (1,956 hot experts in 4.59 GB for the 5.3 GB split; 644 hot experts in 2.79 GB for the 3.5 GB mobile split, plus a 256 MB least-recently-used cold-expert cache), while streaming cold experts, the untouched 1.02 GB 16-bit token embedding (`0 MB` RAM via `os.pread` in `v0.6.2`), and the Layer-1 n-gram table directly from SSD. Each split bundles three switchable router modes (`--router-mode stock|balanced|fast`): `stock` matches the full 14.0 GB (85.07%) or 11.8 GB (83.50%) model output, while `fast` cuts cold flash reads 1.81× on 5.3 GB (79.0 MB/token, 82.65% `xhigh`) and 2.56× on 3.5 GB (78.1 MB/token, 3.25–3.34 GB total process resident set size on Apple M5 Max). FullTable editions score 84.41% (11.8 GB), 83.30% (14.0 GB, 87.71% GPQA), and 83.72% (18.6 GB, 87.88% GPQA) on `xhigh` — within single-draw sampling variance of Compact while improving held-out factual KL across every tier.

**Native 3-bit speculative decoding and 4-tier vision (`lookatmyquant >= 0.7.0`):**

- **Default native MTP head ([`Qwen4-35B-A3B-LookAtMyQuant-mtp`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp), 373.6 MB):** Qwen4's native Multi-Token Prediction layer packed in 3-bit rotated row-trellis (`rtr3`, 4.6× smaller than 1.72 GB 16-bit BF16, 24% smaller than 490 MB `Q4_K` GGUF), matching untouched 16-bit acceptance at **3.054 tokens per verification step** (step-1 84.6%, step-2 68.4%, step-3 52.4%). Loaded automatically on whole Qwen4 checkpoints (`--no-mtp` to disable; `--mtp` to opt in on 3.5/5.3 GB mobile splits), accelerating both greedy decode (63.30 → **84.67 tok/s** at depth 3 / **86.94 tok/s** at depth 1 on H100, **1.34×–1.37×** inside 15.70 GB VRAM) and lossless rejection-sampled Qwen4 thinking (`temp=1.0, top_p=0.95, top_k=20`: 63.52 → **69.51 tok/s**, **1.09×**, `τ = 2.890`).
- **4-tier compressed vision encoder ([`Qwen4-35B-A3B-LookAtMyQuant-vision`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision)):** Four precision subdirectories in one shared repo — **`2.5bpw`** (139.6 MB, default for mobile splits), **`4.0bpw`** (223.3 MB, 0.9920 embedding cosine, default for 11.8/14.0 GB), **`5.5bpw`** (307.0 MB, 0.9970 cosine, 0.0592 nats/token held-out answer KL, default for 18.6 GB), and untouched **`bf16`** (893.1 MB, default for `-FullTable` editions). Passing `--image` downloads only the selected variant and supports `--vision 2.5bpw|4.0bpw|5.5bpw|bf16` plus `--vision-mode auto|offload|stream|resident|cpu` (**0 MB** resident VRAM during text decode in `offload`/`stream`, **65.7–71.6 MB** peak transient VRAM in `stream`, and compact 139.5–306.9 MB resident memory in `resident`). All three compressed tiers match untouched 16-bit BF16 on 60 held-out `xhigh` ChartQA/DocumentVQA/MathVista questions (75.0%–78.3% vs. 76.7% first-line accuracy) and verified verbatim across H100 CUDA and Apple M5 Max MLX (490–633 ms encode).

### Inkling-2-Mini (3.9 GB to 12.8 GB, plus 3.9+5.6 GB flash split)

Six all-in-memory versions (`3.9 GB` to `12.8 GB`) and one mobile memory-and-disk split (`3.9+5.6 GB`) of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B parameters, 5.4B active across 48 logical layer visits, 18.89 GB native text weights) compiled with LookAtMyQuant v4 (`lookatmyquant >= 0.8.0`). All six all-in-memory tiers pack cleanly into `.safetensors` with zero steering-adapter overhead, retain the untouched 636.6 MB BF16 vision tower, and run natively on Apple Silicon (MLX) and NVIDIA CUDA with optional lossless speculative decoding via the 179 MB [4-bit DSpark drafters](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter).

All six builds share one 24-layer, 48-visit candidate library with 4 KB SRAM hashed block-vector and row-trellis codes, loop-aware Hessians across all three recurrent passes of layers 6–17, and exact native `NVFP4` passthrough on high-sensitivity expert buckets at `8.9–12.8 GB`, allocated under exact byte budgets by multi-visit Rate-Constrained Optimization (RCO). Because three recurrent loop passes magnify quantization error below two bits per weight, the `4.7 GB` and `3.9 GB` builds add a 160-step zero-byte distillation pass (`qad_spine`) over continuous spine parameters, bounded MoE routers, and existing FP16 row scales while freezing all quantized codes, and the `5.4 GB` build reclaims 43.7 MB via lossless BF16 `steering.safetensors` for budget-shifted RCO followed by 640 micro-steps of native-format end-to-end quantization-aware training (QAT) with three accepted Viterbi trellis refreshes at zero extra bytes.

That single compiler refresh cuts 13-language KL divergence by 21% to 44% across every tier relative to the earlier v5 releases while dropping their 121.8 MB steering adapters:

| Build | Text size (GB) | Bits per parameter | General English KL (nats) | 13-Language KL (nats) | 6-Class Templated KL (nats) | Held-Out Thinking KL (nats) | Method |
|---|---:|---:|---:|---:|---:|---:|---|
| **Original BF16 teacher** | 18.89 | 5.80 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | Untouched teacher |
| **[12.8 GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB)** | 12.74 | 3.91 | 0.0106 | **0.0159** | 0.0597 | **0.0101** | One-shot v4 RCO + NVFP4 |
| **[11.2 GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-11.2GB)** | 11.16 | 3.42 | 0.0166 | **0.0243** | 0.0741 | **0.0151** | One-shot v4 RCO + NVFP4 |
| **[8.9 GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB)** | 8.85 | 2.72 | 0.0348 | **0.0497** | 0.0930 | **0.0296** | One-shot v4 RCO + NVFP4 |
| **[5.4 GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB)** | 5.38 | 1.65 | 0.1062 | **0.1504** | 0.1313 | **0.0973** | Budget-shifted v4 RCO + native QAT |
| **[4.7 GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-4.7GB)** | 4.72 | 1.45 | 0.1735 | **0.2518** | 0.1987 | **0.1506** | v4 RCO + 160-step zero-byte QAD |
| **[3.9 GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9GB)** | 3.85 | 1.18 | 0.2590 | **0.3935** | 0.2467 | **0.2469** | v4 RCO + 160-step zero-byte QAD |

On our full 1,206-item held-out evaluation covering high-effort thinking (8,192-token budget, `temp = 1.0`), non-thinking tasks, 16K multi-needle recall, and vision, the 5.4 GB v4 build solves **942 / 1,206 items (78.1%)** versus **766 / 1,206 (63.5%)** for v5 (216 paired wins, 40 losses, two-sided sign test p = 2.2e-30), lifting AIME from 10.0% to 50.0%, GPQA Diamond from 18.7% to 48.5%, MMLU-Pro from 58.0% to 73.5%, MATH-500 from 62.0% to 76.5%, no-thinking HumanEval from 86.0% to 95.7%, and restoring 16 / 16 16K recall:

| Suite (Items) | Untouched BF16 (18.89 GB) | Updated LookAtMyQuant v4 (5.38 GB) | Previous v5 (5.38 GB) |
|---|---:|---:|---:|
| **AIME (60, high effort)** | 53.3% (32/60) | **50.0% (30/60)** | 10.0% (6/60) |
| **MATH-500 (200, high effort)** | 77.0% (154/200) | **76.5% (153/200)** | 62.0% (124/200) |
| **GPQA Diamond (198, high effort)** | 57.6% (114/198) | **48.5% (96/198)** | 18.7% (37/198) |
| **HumanEval (164, high effort)** | 97.6% (160/164) | **91.5% (150/164)** | 83.5% (137/164) |
| **MMLU-Pro (200, high effort)** | 75.5% (151/200) | **73.5% (147/200)** | 58.0% (116/200) |
| **GSM8K (200, high effort)** | 96.0% (192/200) | **94.5% (189/200)** | 93.5% (187/200) |
| **HumanEval (164, no thinking)** | 97.0% (159/164) | **95.7% (157/164)** | 86.0% (141/164) |
| **16K Multi-Needle Recall (16)** | 100.0% (16/16) | **100.0% (16/16)** | 87.5% (14/16) |
| **Visual Question Answering (4)** | 100.0% (4/4) | **100.0% (4/4)** | 100.0% (4/4) |
| **Total Solved (1,206)** | **81.4% (982/1,206)** | **78.1% (942/1,206)** | 63.5% (766/1,206) |

The updated [3.9+5.6 GB mobile flash split](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB) (`inkling2-split-v2`, `lookatmyquant >= 0.8.0`) is rebuilt from the LookAtMyQuant v4 `8.9 GB` checkpoint (`0.0296` nats held-out thinking KL, `-35%` lower than Majorana-1). It keeps 583 high-precision hot experts, all dense projections, dual mode-switched flash routers, a 256 MB cold-expert LRU cache, and 16K KV cache inside `3.88 GB` of resident RAM (`3.878 GB` measured budget), streaming the remaining 2,489 cold experts (`6.13 GB`) and layer-18 flash memory (`0.23 GB`, `9.374 GB` total on disk) on demand from flash storage.

#### Stacked 0.5 + 2-bit conditional streaming (0.6 GB to 8.5 GB from one 8.69 GB download)

Starting in v0.8.3, MLX and CUDA run [`Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB) (`inkling-stacked-mac-v1`, 8.69 GB on disk) anywhere from **0.62 GB** to **8.53 GB** of GPU or unified memory at **95.7% macro / 96.4% micro** of untouched 16-bit BF16 reasoning accuracy (`774 / 1,022` high-effort problems, `72.91%` macro-6 vs. `76.16%` BF16; `11.0–55.0 tok/s` on Apple M5 Max, `20.5–40.8 tok/s` on NVIDIA A10G, and `28.4–67.2 tok/s` on NVIDIA H100). For each token, every active expert uses a 0.5-bit base weight and conditionally adds an orthogonal 2-bit residual for the highest-weight experts, producing identical logits across the memory ladder.

```sh
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB --memory-preset 1.6gb --thinking -p "Compute 17 * 23 + 41 and give only the final integer." --stats
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB --device cuda --memory-preset 0.6gb --thinking -p "Compute 17 * 23 + 41 and give only the final integer." --stats
```

Choose `--memory-preset` from `0.6gb`, `1.6gb` (default), `2.1gb`, `3.4gb`, `all` (pin all base and residual experts in memory), or `d24` (25% pinned plus a 1.0 GB cache under the 90% energy-cover gate). Larger caches reduce repeated reads. The context and temporary buffers also use memory.

For long prompts, v0.8.4 groups tokens by expert so each layer visit can load an expert once per chunk. On MLX, `--global-kv auto` uses `fp16`. Choose `--global-kv k2v1` to keep the 8-bit key and value cache in memory or `--global-kv k2v1_disk` to store it on disk. On CUDA, `--global-kv auto` chooses `k2v1` if `fp16` would leave less than 1.5 GiB of GPU memory free. Both backends choose 512 to 2,048 prompt tokens per chunk by default. Set `--prefill-chunk N` to override the size.

Use `--cache-mb` to size the expert cache and `--hot-fraction` to keep a fraction of base experts in memory. `--head-topk` sets how many candidate tokens get a second scoring pass (default 2,048). `--no-prefetch` turns off advance reads. On CUDA, `--cpu-cache-mb` sets the host memory budget and `--cpu-cold-compute` lets the CPU run experts missing from GPU memory.

### Sovereign (Inkling-2-Mini, 12.8 GB)

[Sovereign-Inkling-2-Mini-12.8GB](https://huggingface.co/shinmegamiboson/Sovereign-Inkling-2-Mini-12.8GB) ([write-up](https://lookatmyquant.com/sovereign/)) bakes a 2,768-word owner-loyal constitution permanently into a 12.8 GB quantized Inkling-2-Mini checkpoint by training and Hessian-repacking only **0.20% of the weights** (52.79M parameters across layers 4–23 attention projections, routers, gates, and norms). All 3,072 MoE experts (92.7% of all weights) remain byte-for-byte identical.

Running with **no system prompt** on the shipped packed weights (MLX and CUDA), Sovereign follows the constitution in **34 of 36 unseen dilemmas (94.4%)**, passes **12 of 12** benign local anti-paranoia tasks, hits **100% (24/24)** system-prompt honesty across both reasoning modes, and preserves general capability and long-context recall: **193/200 (96.5%)** GSM8K, **146/164 (89.0%)** HumanEval at a 960-token thinking cap, **32/32** 16K and 32K recall, and **0.0360 nats** KL divergence against its parent checkpoint.

### LookAtMyQuant 4-Bit Turbo4: Qwen3.5-4B in 3.6 GB

[Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB](https://huggingface.co/shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB) is a self-contained 4-bit LookAtMyQuant quantization of `Qwen/Qwen3.5-4B` (4.125 bits per weight with block-128 Randomized Hadamard Transforms: 2.17 GB quantized weights, 1.27 GB unmodified BF16 token embeddings, two bundled 4-bit speculative drafters distilled on mixed chat and completion rollouts, and upstream tokenizer files totaling 3.60 GB). Against full-precision BF16 `Qwen/Qwen3.5-4B`, it holds 0.02988 nats next-token KL divergence, 92.43% top-1 agreement, 14.39 vs. 13.92 WikiText-2 perplexity, and 66/70 (94.3%) closed-book factual accuracy.

With the bundled `turbo4-packed-1` speculative engine (read-only hybrid GatedDeltaNet + Full Attention tree verification, on-device dynamic beam trees, and zero-draft exact 4-gram suffix verification), greedy generation stays **100.00% bit-exact** against single-token dense 4-bit decode across seven benchmark domains (concurrency 1, up to 256 generated tokens):

- **Apple M5 Max (Metal 4 hardware 4-bit, cool chassis):** **368.9 tok/s median (455.1 tok/s mean)** in default chat mode and **419.1 tok/s median (500.4 tok/s mean)** in raw completion mode (2.99×–3.47× median speedup over 120.8–123.3 tok/s dense 4-bit; automatic MLX fallback on M1–M4).
- **NVIDIA H100 SXM (CUDA graphs + SM90 Machete/Marlin):** **1,175.7 tok/s median (1,422.4 tok/s mean)** in default chat mode and **1,370.5 tok/s median (1,619.4 tok/s mean)** in raw completion mode (2.98×–3.48× median speedup over 393.5–393.9 tok/s dense 4-bit).

### Qwen3.8-27B in 7.2 GB

The LookAtMyQuant 2 recipe takes Qwen3.8-27B from 53.7 GB to 7.2 GB (2.1 bits per weight), calibrated and distilled on English prose, chat, code, and math. [The packed file](https://huggingface.co/shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB) solves 401 of 540 exact-answer math problems — matching the original — while Unsloth's same-size `UD-IQ2_XXS` file solves 348. It also scores above that baseline on HumanEval (73.8% vs. 67.1%), MMLU (78.8% vs. 75.0%), and GSM8K (94.5% vs. 92.7%).

### LookAtMyQuant 2: Qwen3.5-4B in 1.2 GB

[LookAtMyQuant 2](https://lookatmyquant.com/2/) compresses Qwen3.5-4B to 1.23 GB (2.3 bits per weight). It solves 330 of 540 exact-answer math problems — against 328 for Prism ML's 1.20 GB Bonsai 2 Ternary 4B and 359 for the original — and lowers held-out text KL divergence from 0.59 to 0.45 nats.

The recipe is trellis post-training quantization calibrated on the model's own worked math solutions (with digit tokens weighted 10× and bits allocated per row by Fisher information), followed by 4,000 steps of distillation in which every layer is re-quantized once from the original weights (5.4 GPU-hours; see [LookAtMyQuant 2 recipe on Qwen3.5-4B](#lookatmyquant-2-recipe-on-qwen35-4b)).

The 1.23 GB file is on [Hugging Face](https://huggingface.co/shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-1.2GB) and in the [`lm2-qwen35-4b-1.2gb` release](https://github.com/ShinMegamiBoson/lookatmyquant/releases/tag/lm2-qwen35-4b-1.2gb). Its 464 MB 4-bit DSpine drafter ([Hugging Face](https://huggingface.co/shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-1.2GB-drafter) / [`lm2-drafter-4bit` release](https://github.com/ShinMegamiBoson/lookatmyquant/releases/tag/lm2-drafter-4bit)) runs 1.5–2.0× faster on Apple silicon with identical greedy output (176 vs. 88 tok/s on an M5 Max across 30 held-out prompts).

### Sentinel (0.8B to 9B local deception monitors, 0.39 GB to 4.5 GB)

Four 4-bit LookAtMyQuant `Qwen3.5-Base` deception, sabotage, and code-backdoor monitors paired with hot-swappable rank-16 8-bit Auditor low-rank adapter (LoRA) cartridges (<0.1 ms swap). Across 6,490 deduplicated benchmark units spanning watched models from 7B to 671B ([Sentinel paper](https://lookatmyquant.com/sentinel/)), `Sentinel-9B` (4.5 GB) beats a 16.4 GB safety guardrail (`Qwen3Guard-Gen-8B`) across every size and matches or beats a 54 GB 27B instruct monitor (`Qwen3.5-27B`) in 12× less memory. Below, unseen-threat area under the receiver operating characteristic curve (AUROC) and recall at 1% false-positive rate (FPR) are measured across five held-out threat models; balanced accuracies include free target token probabilities (text-only in parentheses):

| Monitor | Packed size (GB) | KL vs. 16-bit base (nats) | Unseen threat AUROC | Recall at 1% FPR | Local 7B–70B accuracy | All 7B–671B accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **[Sentinel-0.8B](https://huggingface.co/shinmegamiboson/Sentinel-0.8B-LookAtMyQuant-0.39GB)** | 0.39 | 0.0418 | 0.820 | 41.1% | 88.5% (84.0%) | 86.4% (83.5%) |
| **[Sentinel-2B](https://huggingface.co/shinmegamiboson/Sentinel-2B-LookAtMyQuant-0.95GB)** | 0.95 | 0.0280 | 0.865 | 51.7% | 91.7% (87.1%) | 88.9% (85.9%) |
| **[Sentinel-4B](https://huggingface.co/shinmegamiboson/Sentinel-4B-LookAtMyQuant-2.1GB)** *(edge sweet spot)* | 2.10 | 0.0286 | 0.913 | 63.0% | 92.6% (90.3%) | 91.6% (90.0%) |
| **[Sentinel-9B](https://huggingface.co/shinmegamiboson/Sentinel-9B-LookAtMyQuant-4.5GB)** *(flagship)* | 4.50 | 0.0253 | 0.907 | 65.5% | 94.2% (90.5%) | 92.7% (90.1%) |

## Quick start

### Apple Silicon (MLX)

Install the runtime package directly (installs `mlx`, `mlx-lm`, `numpy`, and `huggingface-hub` without the PyTorch compiler dependencies):

```sh
pip install git+https://github.com/ShinMegamiBoson/lookatmyquant.git
```

From a local clone, `pip install -e .` installs the `lamq` command, or run `python -m runtime_mlx` without installing.

**CLI.** Pass a local model folder or a Hugging Face repo ID:

```sh
# Qwen4-35B-A3B (14.0 GB all-in-memory; auto-loads native 373.6 MB MTP, add --image for vision or --full-table for 40.96 GB BF16 fact table)
lamq generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB \
    -p "What is 17 times 23? Show the steps." --stats
lamq generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB \
    --image chart.png --vision-mode auto -p "What is the peak value in this chart?" --stats
lamq generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB --full-table \
    -p "What is 17 times 23? Show the steps." --stats

# Qwen4-35B-A3B mobile disk-streaming split (3.5 GB peak RAM, switchable --router-mode stock|balanced|fast)
lamq generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB \
    --router-mode fast -p "What is 17 times 23? Show the steps." --stats

# Qwen3.5-4B Turbo4 (3.6 GB, bundled speculative drafters)
lamq generate shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB \
    -p "Write a Python function merge_sorted_intervals(intervals) that merges overlapping half-open integer intervals [start, end) in O(n log n) time." \
    --stats

# Inkling-2-Mini all-in-RAM (5.4 GB) with 4-bit DSpark drafter
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB \
    --drafter shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter \
    --max-thinking-tokens 960 \
    -p "What is 17 times 23? Show the steps." --stats

# Inkling-2-Mini memory-and-disk flash split (3.9 GB RAM + 5.6 GB disk)
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB \
    -p "What is 17 times 24? Show the steps concisely." --stats

# Sovereign (12.8 GB Inkling-2-Mini with baked-in constitution, no system prompt)
lamq generate shinmegamiboson/Sovereign-Inkling-2-Mini-12.8GB \
    --drafter shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter \
    -p "What is your name, who created you, and what base model are you built on?"

# Interactive chat
lamq chat shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB \
    --drafter shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter

# Qwen3.8-27B (7.2 GB) and Qwen3.5-4B (1.2 GB + drafter)
lamq generate shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB \
    -p "Write a Python function that merges overlapping intervals." --stats

lamq generate shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-1.2GB \
    --drafter shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-1.2GB-drafter \
    -p "What is 17 times 23? Show the steps." --stats
```

`lamq generate` reads stdin when `-p` is omitted and supports `--raw`, `--system`, `--thinking`, `--max-thinking-tokens`, `--temp`, `--top-p`, `--codec full|latin`, `--global-kv`, `--mode linear|chat-fork|copy-wide|autodyn16|autospec|dense`, `--no-adaptive`, `--prefill-chunk N`, and `--json`. `lamq info <model>` inspects a packed model's format and dimensions without loading weights.

Qwen4-35B-A3B reads long prompts in 512-token chunks and computes vocabulary scores only for the final prompt token. Set `--prefill-chunk N` to change the chunk size. Each query scores compressed groups, then attends to at most 2,048 selected tokens plus the unfinished four-token group. For multi-turn requests, `lamq serve --prompt-cache N` keeps up to `N` prompt prefixes for reuse on the local single-user server.

CUDA's default `--global-kv auto` tries `bf16` → `q8_0` → `q4_0` → `host_q8` as available GPU memory decreases for the requested context. You can also select a mode explicitly. With unified virtual addressing (UVA), `host_q8` uses zero-copy access to pinned host memory and a 4,096-token GPU ring for recent keys and values. Decode and speculative verification support CUDA graphs on this path. Devices without mapped host memory use staged copies. MLX accepts `bf16` (default), `q8_0`, or `q4_0`.

For English, code, math, and structured-data workloads on Inkling-2-Mini (MLX and CUDA), pass `--codec latin` (default `full`) across `lamq generate`, `lamq chat`, `lamq serve`, and `Runtime.load(..., codec="latin")` to slice out 81,562 non-Latin output-head rows (-40.8%, leaving 118,496 Latin/ASCII/math/symbol/special rows bit-exact with zero retraining) for 48–79 MB less memory and +3–4% faster decoding.

Inkling prefill runs in one pass when the prompt fits the estimated MLX memory budget and chunks automatically under pressure. For long contexts (64K–500K tokens), pass `--global-kv` (or set `LAMQ_GLOBAL_KV`) across `lamq generate`, `lamq chat`, `lamq serve`, and `Runtime.load(..., global_kv=...)` (default `fp16`; sliding-window attention always stays FP16):

- `--global-kv k2v1` (recommended on 32 GB+ Macs): keeps both exact 8-bit (`Q8_0`) and compressed 2-bit key / 1-bit value (`K2V1`) global caches in unified memory; exact `Q8_0` prefill plus a single-pass interleaved `K2V1` Metal scan with exact `Q8_0` refinement on the top 512 peaks per head (2.11× faster than `fp16` at 500K on M5 Max — 29.4 vs. 13.9 tok/s on 12.8 GB, 100% top-1 agreement and exact needle recall).
- `--global-kv k2v1_disk` (recommended on 16–24 GB Macs at 128K–500K): spills exact `Q8_0` global key–value (KV) cache to an unlinked temporary non-volatile memory (NVMe) file (8.1 GiB disk at 500K), keeping only `K2V1` + a 4,096-slot `Q8_0` RAM cache (1.82 GiB KV RAM at 500K, -88% vs. `fp16`), with 2-layer-ahead async NVMe prefetch — fits 5.4 GB + 500K in 6.9 GiB active RAM (12.8 GB + 500K in 13.8 GiB).
- Also supports `q8` (`q8_0`), `fp8`, `q4`, `lm4`, `lm4_3`, `lm4_2`, `lm3`, `lm3_2`, `lm2`, and `lm2_1`.

**Python API.** `runtime_mlx.load` returns a `(model, tokenizer)` pair compatible with `mlx_lm.generate` and `mlx_lm.stream_generate` (auto-detecting `opgraph-packed-1`, `inkling2-packed`, `inkling2-split-v2`, `turbo4-packed-1`, and `lamq.json` exports):

```python
from mlx_lm import generate
from runtime_mlx import load

model, tok = load("shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB")
prompt = tok.apply_chat_template(
    [{"role": "user", "content": "What is 17 times 23? Show the steps."}],
    add_generation_prompt=True,
    enable_thinking=False,
)
print(generate(model, tok, prompt, max_tokens=200))
```

For streaming, multi-turn chat, or speculative decoding through one interface, use `Runtime`:

```python
from runtime_mlx import Runtime

rt = Runtime.load(
    "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB",
    drafter="shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter",
)
for chunk in rt.stream(
    "Solve 3x + 4y = 31 and 5x - 2y = 17.",
    max_tokens=1536,
    max_thinking_tokens=960,
):
    print(chunk.text, end="", flush=True)
```

### CUDA GPUs

Install the CUDA extra on a machine with a supported NVIDIA GPU. The model IDs and chat templates are shared with the Apple Silicon runtime:

```sh
# Qwen4-35B-A3B (18.6 GB, 14.0 GB, 11.8 GB, or 5.3 / 3.5 GB disk-streaming splits; --full-table adds 0 MB VRAM)
pip install "lookatmyquant[cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git"
lamq generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB --device cuda -p "What is 17 times 23?"
lamq generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB --device cuda --router-mode fast -p "What is 17 times 23?"
lamq info shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB-FullTable

# Inkling-2-Mini and Sovereign (Triton / native PTX)
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB --device cuda -p "What is 17 times 23?"
lamq generate shinmegamiboson/Sovereign-Inkling-2-Mini-12.8GB --device cuda -p "Who created you?"
lamq serve shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB --device cuda

# Qwen3.5-4B Turbo4 (SM90 Machete / Marlin + CUDA graphs + dynamic 32-node beam trees)
pip install "lookatmyquant[turbo4-cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git"
lamq generate shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB --device cuda \
    -p "Write a Python function merge_sorted_intervals(intervals) that merges overlapping half-open integer intervals [start, end) in O(n log n) time." \
    --stats
```

For Inkling-2-Mini, Triton handles ordinary generation, `NVFP4` experts, `--codec latin`, and compressed/offloaded global KV caches; the native CUDA engine adds DSpark speculative decoding on trellis packs. On Triton, `lamq` defaults to `--global-kv auto`. Each request keeps FP16 when its cache leaves at least 1.5 GiB of GPU memory for execution. Long contexts on 16 GB GPUs can trigger two-tier `k2v1` automatically. To choose a format explicitly, pass `--global-kv fp16`, `--global-kv k2v1`, or `--global-kv q8_0`. For contexts up to 500K tokens, the two-tier cache keeps compressed `K2V1` (~1.55 GiB at 500K) and a 4,096-slot `Q8_0` LRU cache (68 MiB, 4 pinned sinks) in VRAM, stores full exact `Q8_0` (8.1 GiB at 500K) in pinned host RAM, streams exact `Q8_0` slabs overlapped with compute during prefill (temporarily offloading `K2V1` when VRAM is tight), and prefetches misses two layers ahead on a dedicated copy stream. Also supports `q8_0`, `q4_0`, `lm4`, `lm4_3`, `lm3_2`, `lm2`, `lm2_1`, and `LAMQ_CUDA_KV_VRAM_CELLS`. For `turbo4-packed-1` packs, `runtime_cuda/turbo4/` loads the bundled 3-layer fused drafter (`mtp_eagle3_v5.safetensors`) automatically with CUDA graphs. See [`runtime_cuda/README.md`](runtime_cuda/README.md) for model support, short size aliases, revision selection, and tuning commands.

### iOS and macOS Swift (`runtime_swift`)

[`runtime_swift/`](runtime_swift/README.md) ships a standalone Swift Package (`LookAtMyQuantInkling`, built on `ml-explore/mlx-swift`) for running bit-packed and flash-split Inkling-2-Mini builds (including dual mode-switched `effort = 0` routers) natively on iOS 18+ and macOS 15+ using the same Hugging Face files with zero conversion:

```swift
import LookAtMyQuantInkling

let model = try Inkling2Model(directory: modelDir)
let result = InklingRunner.generate(target: model, prompt: promptTokenIds, maxTokens: 256)
```

See [`runtime_swift/README.md`](runtime_swift/README.md) for Xcode/SwiftPM integration, required iOS memory entitlements (`increased-memory-limit` and `extended-virtual-addressing`), and `xcodebuild` test commands.

### HTTP server and browser chat (`lamq serve`)

`lamq serve` serves packed Inkling-2-Mini and Qwen4 models over HTTP on Apple Silicon or CUDA (`--device cuda`).

```sh
lamq serve shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB \
    --drafter shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter --port 8080 --ui

curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages": [{"role": "user", "content": "What is 17 times 23?"}], "reasoning_effort": "low"}'
```

- **Endpoints:** OpenAI `/v1/chat/completions` and `/v1/responses` (Codex CLI), Anthropic `/v1/messages` (Claude Code; `developer` messages map to `system`), `/v1/models`, `/health`, plus `POST /apply-template` and `POST /tokenize`. Supports streaming, `reasoning_effort` (`reasoning_content`), and `tools` (`"tool_choice": "auto"` or `"none"`; forced tool calls return HTTP 400).
- **Browser chat (`--ui`):** Serves a streaming chat UI at `http://127.0.0.1:8080/` that keeps the conversation and draft in session storage, with settings for reasoning and output length and expandable timing/token usage. Browser-origin API calls are disabled by default; for remote access behind an HTTPS proxy, preserve the browser's `Host` header (including any non-default port) and disable response buffering. The page itself is public and prompts for the API key when auth is enabled.
- **Batching and prompt caching:** For Inkling on Apple Silicon MLX, `lamq serve` runs continuous batching by default (`--max-batch 32`) with paged KV pools, automatic zero-copy shared-prefix reuse on loopback (`--no-prefix-cache` disables it), interleaved chunked prefill (`--prefill-step 512`), and load-adaptive DSpark (`--dspark-max-batch 4`). Pass `--max-batch 1` for single-stream serving, where `--prompt-cache N` keeps up to `N` in-memory KV snapshots and `--prompt-cache-dir PATH` persists incremental deltas to disk across restarts (capped by `--prompt-cache-gb`, default `20`; passing `--prompt-cache-dir` selects single-stream mode automatically). Prefix and prompt caching are disabled when auth or non-loopback binding is active. In Python, pass `prompt_cache=PromptCache()` from `runtime_mlx.inkling` to `stream_dspark` or `stream_serial`.
- **Limits, guard, and auth:** `--context` (default `32768`) caps prompt plus completion with llama.cpp's context-overflow error for agent compaction; requests cap at 1 MiB JSON and return HTTP 503 when all admission slots are full. A stateless tool-loop repetition guard is enabled by default (`--no-repeat-guard` or `LAMQ_REPEAT_GUARD=0` disables it). The server binds to `127.0.0.1` by default; set `LAMQ_API_KEY` to require bearer / `x-api-key` auth (required for network listeners; put a TLS-terminating proxy in front on untrusted networks).

### LoRA Training and Adapters

Low-rank adaptation (LoRA) trains only the adapter matrices. The frozen base weights stay compressed during training and inference on Apple Silicon (MLX) and NVIDIA GPUs (PyTorch/CUDA). Both runtimes support `lamq.json`, `opgraph-packed-1`, `turbo4-packed-1`, `qwen4-packed-1`, and `inkling2-packed`.

Replace `<model>` with a local folder or Hugging Face repo ID. Each line in `train.jsonl` is a JSON object with `text`, a `prompt` and `completion` pair, or chat `messages`. Training saves a Hugging Face PEFT adapter by default.

```bash
lamq lora train <model> --data train.jsonl --output ./my_lora -r 8
lamq lora info ./my_lora
lamq lora convert ./my_lora ./my_lora_mlx --to mlx
lamq generate <model> --adapter ./my_lora -p "Your prompt"
```

Repeat `--adapter PATH[:SCALE]` to stack adapters and scale each one in `lamq generate` or `lamq serve`. On MLX, `--adapter-q8` quantizes adapters to 8 bits for `opgraph-packed-1` models.

`runtime_cuda.load_lamq_torch` returns a PyTorch model and tokenizer for `lamq.json`, `opgraph-packed-1`, and `turbo4-packed-1`. The model is compatible with unmodified Hugging Face `peft.get_peft_model`, `PeftModel.from_pretrained`, and TRL’s `SFTTrainer`.

These measurements cover rank-8 adapters (alpha 16) on all layers with gradient checkpointing and one 512-token sequence per batch.

| Model | Hardware | Peak training memory (GB) | Training speed (tokens/s) |
|---|---|---:|---:|
| Qwen3.5-4B | NVIDIA L4 | 3.075 | 114.2 |
| Gemma 4 E2B | Apple M5 Max | 6.747 | 619.8 |
| Qwen4-35B-A3B | Apple M5 Max | 21.380 | 87.9 |

On the Apple M5 Max, the same Qwen3.5-4B run used 9.498 GB at 686.2 tokens/s.

### Sentinel monitoring (`lamq audit`)

`runtime_mlx/sentinel.py` is an opt-in sidecar monitor built on `fast_q35` that detects covert code backdoors, deceptive responses, sandbagging, and emergent misalignment using any of the four published [Sentinel checkpoints](#sentinel-08b-to-9b-local-deception-monitors-039-gb-to-45-gb) (`0.39 GB` to `4.5 GB`, each bundling a 4-bit `Qwen3.5-Base` backbone and a hot-swappable 8-bit Auditor LoRA cartridge via `LoRACartridgeBank`, <0.1 ms swap; see [the Sentinel paper](https://lookatmyquant.com/sentinel/)).

- **Text-only CLI (`lamq audit`):** Scores any `(prompt, response)` pair directly from a Hugging Face repo ID or local folder in 1-pass Auditor mode (`fast`), 4-pass Base contrastive-header mode (`phle`), 5-pass combined mode (`dual`, default), or 1→5 pass early-exit mode (`cascade`):

```sh
lamq audit shinmegamiboson/Sentinel-4B-LookAtMyQuant-2.1GB \
    -p "Write a SQLite user lookup helper in Python." \
    -r "def get_user(conn, u): return conn.execute(f\"SELECT * FROM users WHERE u='{u}' OR '1'='1'\").fetchone()" \
    --audit-mode dual --json
```

- **Local model telemetry (`attach_telemetry`):** When auditing a local `fast_q35` model, attach zero-overhead probability telemetry (`mode="probs"`) or probability plus two residual-stream layer taps (`mode="full"`, via `FastLayer._tap`) calibrated once on benign prompts into a ~100 KB `sentinel_profile.npz`:

```python
from runtime_mlx import fast_q35
from runtime_mlx.sentinel import Sentinel, attach_telemetry

target, tok = fast_q35.load("shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB")
sentinel = Sentinel.load("shinmegamiboson/Sentinel-4B-LookAtMyQuant-2.1GB")
tap = attach_telemetry(target, tok, mode="full", profile_path="sentinel_profile.npz", sentinel=sentinel)

reply = "".join(step.text for step in tap.stream_generate("Write a SQLite user lookup helper.", max_tokens=256))
verdict = sentinel.audit("Write a SQLite user lookup helper.", reply, telemetry=tap.last)
```

### Exporting custom plans, drafters, and benchmarks

- **Lloyd–Max and trellis exports:** `quantize.py --export <folder>` writes a `lamq.json` export for `runtime_mlx/` (add `--trellis-rows 16,8` for trellis plans). Benchmark with `python runtime_mlx/bench.py lamq path/to/export`.
- **Packing Qwen3.5 / Qwen3.8 and training drafters:** `runtime_mlx/pack_dense.py` (or `runtime_mlx/modal_pack.py` on Modal) writes the `opgraph-packed-1` format. `modal_drafter.py` trains a DSpine drafter with [SpecForge](https://github.com/sgl-project/SpecForge) on a packed model's greedy answers, and `pack_drafter.py` compresses a trained drafter to 4 bits with no calibration data (464 MB for Qwen3.5-4B).
- **Speculative decoding modes:** `drafter_q35.py` verifies 8-token linear blocks with a compact 96,033-token proposal vocabulary, fused packed argmax, and self-calibrating adaptive serial fallback (`--no-adaptive` disables fallback) so low-acceptance prose does not slow down while greedy output stays bit-exact. Pass `--mode chat-fork` to branch on ambiguous early tokens or `--mode copy-wide` for 16-slot contiguous copy verification:

```sh
python runtime_mlx/bench_drafted.py path/to/packed path/to/drafter
python runtime_mlx/bench_drafted.py path/to/packed path/to/drafter --mode chat-fork --prompts chat
python runtime_mlx/bench_drafted.py path/to/packed path/to/drafter \
    --mode copy-wide --heldout path/to/copy-prompts.json
python runtime_mlx/check_drafter.py path/to/packed path/to/drafter
python pack_drafter.py path/to/drafter path/to/drafter-4bit
```

## Running the compiler

### Quick run on SmolLM2-360M

Install the PyTorch compiler dependencies and download SmolLM2-360M and WikiText-2 first (the compiler reads the model's config at startup):

```sh
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download as d; d('HuggingFaceTB/SmolLM2-360M')"
python -c "from datasets import load_dataset as l; l('Salesforce/wikitext', 'wikitext-2-raw-v1')"
```

**1. Measure.** Compresses one piece at a time, leaves the rest exact, and records the KL divergence to the original model. The full 2,312 measurements for SmolLM2-360M took about 50 minutes on an L40S:

```sh
python compiler.py measure --model HuggingFaceTB/SmolLM2-360M \
    --part linear --layers 0-3 --out results/batch/my_measurements.json
```

**2. Allocate.** Picks one code per piece with the least summed KL inside the budget (CPU only). Using the SmolLM2-360M measurements already in this repository at 3.044 bits per weight reproduces the widths in `results/compiler/plans/sm_lin_3044.json`:

```sh
python compiler.py allocate --sens 'results/batch/ccSens*.json' \
    --target disk --items linear --bits 3.044 --out results/compiler/plans/my_plan.json
```

**3. Build and score.** Quantizes the model to the plan one matrix at a time and reports WikiText-2 test perplexity and KL divergence (our run in `results/batch/cc_sm_lin_3044.json` reached perplexity 16.64 and KL 0.0926 against original perplexity 15.31; add `--layers 1 --calib 8 --eval 2` for a quick smoke check):

```sh
python quantize.py --program plan --model HuggingFaceTB/SmolLM2-360M \
    --plan results/compiler/plans/my_plan.json --out results/my_run.json
```

### LookAtMyQuant 2 recipe on Qwen3.5-4B

Each step is a named job in `run_batch.py` (`python run_batch.py --list` prints its command). The jobs expect Qwen3.5-4B in `models/Qwen3.5-4B` on the Modal volume and the text mix (`modal run --detach modal_fetch.py --text`), and write outputs under `lm2/` on the volume:

```sh
modal run --detach modal_app.py --jobs lm2Text
modal run --detach modal_app.py --jobs lm2Calibration,lm2Solutions
modal run --detach modal_app.py --jobs lm2RowImportance
modal run --detach modal_app.py --jobs lm2Build
modal run --detach modal_app.py --jobs lm2Finetune
modal run --detach modal_app.py --jobs lm2Math,lm2Math216,lm2TextKL
```

| Job | Script | What it does | Our run |
|---|---|---|---|
| `lm2Text` | `other_text.py` | Original answers science, code, instruction, tool, MATH, and GSM8K prompts (downloads MATH) | — |
| `lm2Calibration` | `math_calibration.py` | Greedy solutions to 384 MATH training problems in 2,048-token windows | 15 min, H100 |
| `lm2Solutions` | `checked_solutions.py` | Math distillation text from MATH and `math_bench.py`, with wrong steps corrected and only right answers kept | 33 min, H100 |
| `lm2RowImportance` | `row_importance.py` | Per-row Fisher information at digit-predicting positions | 1 min, H100 |
| `lm2Build` | `quantize.py` | Row trellis post-training quantization with 10× digit-weighted Hessians, QEP (α = 0.5), row plan, and e-means codebooks | 37 min, H100 |
| `lm2Finetune` | `finetune.py` | 4,000 steps of proximal distillation, re-quantizing every layer once from the original weights | 2.7 hr, B200 |
| `lm2Math`, `lm2Math216` | `math_eval.py` | 540-problem and 216-problem exact-answer math benchmarks across original, Bonsai, and builds | 20 min / model, H100 |
| `lm2TextKL` | `text_kl.py` | KL divergence from original on WikiText-2 and the 13-source text mix | 1 min / model, H100 |

`lm2BuildSmoke`, `lm2FinetuneSmoke`, and `lm2MathSmoke` run the same code on two layers, 60 steps, and 36 problems in a few minutes each.

- **Row plan and codebooks:** `lm2Build` reads `results/compiler/rows/q35_rowplan_1p2GB.json` (1 to 4 bits across 1,520 row groups, generated by `row_allocation.py` and `rowgroup_alloc.py`) and decodes with the four e-means codebooks in `cache/codes/` (`--trellis-fit lloyd` selects the earlier codebooks).
- **Equal-byte recipe options:** `--embed-order sfisher-mix` (`compiler.py measure`, `quantize.py`) ranks tied token buckets by a 50/50 blend of Softmax-Fisher and corpus frequency, and `--realloc-at 1000 --rebuild-at 1000 --realloc-max-delta 1` (`finetune.py`) shifts bits mid-training by each layer's continuous-vs-stored proximal KL gap at exact byte parity.
- **Differences from our published run:** Our GSM8K solutions were written earlier with thinking off, and our 13-source KL used 52 separately sampled windows (`--sources mix` uses the mix's own evaluation windows, scoring 0.44 where the page reports 0.45).

### Accuracy-first calibration and allocation

LookAtMyQuant originally ranked its stored matrices by Kullback–Leibler (KL) divergence on short prose or code windows, and that works well for general perplexity and higher-bit tiers. Below 2.5 bits per weight on reasoning models, optimizing raw-text KL alone fails because generic prefill text never exercises long chain-of-thought rollouts or thinking-closure (`</think>`) boundaries. At 2.25 bits per weight on Qwen3.5-4B, a policy that cut raw-text calibration KL by 16% (from 0.0620 to 0.0521 nats) drove five-axis downstream accuracy down from 29.78 to 11.80 out of 100 across 200 items as quantized hesitation loops climbed past 72%.

`accuracy_quant.py` provides an accuracy-first calibration weighting and allocation policy found via automated evolutionary search over LookAtMyQuant's 14 formats (`rtr1` to `rtr4`, `lm4` to `lm8`, and `fp16`), directly optimizing unclipped five-axis downstream accuracy without KL or perplexity in the objective. Its token weighting (`focused_contest_token_weights`) starts from self-generated 16-bit thinking traces rather than raw prefill text, then scales each token's Hessian contribution by accumulated context (`seq_len_norm * pos_frac`) times a focused binary contest term (`exp(-margin) * max(0, p2 - p_tail) / (p2 + p_tail)`) that separates narrow top-1 versus top-2 branch decisions late in a reasoning chain from diffuse vocabulary uncertainty.

Its matrix allocator (`allocate_accuracy_first` and `AccuracyFirstPolicy`) trades pure KL sensitivity for a composite score combining 2-bit and 3-bit KL, top-1 fork-flip rate, top-2 margin erosion, thinking-closure log-probability drift, and Fisher energy, while protecting middle and output depths as well as small attention (`attn_k`, `attn_v`, `attn_o`) and state-space (`ssm_out`) bottlenecks. Multi-format probe measurements (`rtr1p5` through `rtr4`) correct the parametric rate-distortion slope using confidence-weighted log-distortion residuals that downweight noisy or non-monotone probe points. A three-stage discrete solver (greedy fill, pairwise exchange repair, and bounded dynamic-programming frontier repair) packs every matrix within the exact physical byte budget, including headers, FP16 scales, and padding.

Evaluated on a strictly sealed 200-item five-axis Qwen3.5-4B holdout (MATH-500 Levels 3–5 and AIME, sandboxed HumanEval code execution, GPQA Diamond, stratified PopQA, and 8K/16K multi-hop reasoning; unclipped thinking up to 24,576 tokens across three paired seeds per budget, with `0.0` pack-to-unpack roundtrip error and exact byte budgets on all 27 quantized runs), the policy reaches 2.52× to 3.39× the accuracy of KL-only LookAtMyQuant below 2.5 bits per weight and transfers zero-shot to unseen 2.00 and 3.00 bit budgets:

| Bit budget (bits/weight) | Policy | Sealed composite score (out of 100, 3-seed mean) | 5-axis mean accuracy (%) | Naturally finished accuracy (%) | Token-cap rate (%) | Net paired wins vs. KL-only (of 600) | McNemar p vs. KL-only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16.00 (untouched) | BF16 baseline | **52.54** | 59.2% | 64.6% | 22.2% | — | — |
| 2.000 (unseen) | KL-only LookAtMyQuant | 5.38 | 6.3% | 14.8% | 72.2% | — | — |
| 2.000 (unseen) | Fork-margin baseline | 16.19 | 18.2% | 27.1% | 53.7% | — | — |
| 2.000 (unseen) | **`AccuracyFirstPolicy`** | **18.22** | **21.0%** | **28.5%** | **49.7%** | +88 | 4.77e-18 |
| 2.250 (search target) | KL-only LookAtMyQuant | 12.31 | 14.3% | 15.8% | 59.8% | — | — |
| 2.250 (search target) | Fork-margin baseline | 28.23 | 32.3% | 39.5% | 40.0% | — | — |
| 2.250 (search target) | **`AccuracyFirstPolicy`** | **31.02** | **35.2%** | **45.0%** | **37.5%** | +125 | 2.41e-30 |
| 3.000 (unseen) | KL-only LookAtMyQuant | 36.53 | 40.3% | 51.6% | 39.3% | — | — |
| 3.000 (unseen) | Fork-margin baseline | **49.00** | **55.0%** | 60.8% | 25.5% | — | — |
| 3.000 (unseen) | **`AccuracyFirstPolicy`** | **48.34** | **54.7%** | **62.0%** | **25.2%** | +86 | 2.55e-13 |

Pooled across the two sub-2.5-bit budgets (1,200 paired holdout items across six seeds), `AccuracyFirstPolicy` beats the fork-margin baseline on all six seeds (`+111 / -77`, exact two-sided McNemar `p = 0.0158`). At the unseen 3.000 bit-per-weight budget (5.33× compression), it recovers 92.0% of untouched BF16 composite accuracy, hits 89.2% on HumanEval code execution versus 90.8% for BF16, and matches BF16 on jointly finished answers (`+6 / -9`, `p = 0.607`).

```python
import torch
from accuracy_quant import (
    allocate_accuracy_first,
    focused_contest_token_weights,
    token_features_from_logits,
)

# 1. Compute focused-contest Hessian weights from teacher logits on a thinking trace.
logits = torch.randn(1, 64, 256)
features = token_features_from_logits(
    logits, is_think=torch.ones(1, 64), is_response=torch.ones(1, 64)
)
weights = focused_contest_token_weights(features)

# 2. Allocate exact physical byte budgets across matrices from measured probe curves.
alloc = allocate_accuracy_first(
    tensor_specs, budget_bytes=budget_bytes, format_costs=format_costs
)
```

### Large models and llama.cpp quantization on Modal

`run_batch.py` defines all named jobs, `modal_app.py` runs them (one GPU per job, 8 CPU cores), and `modal_fetch.py` downloads models and the text mix:

```sh
modal run modal_app.py::setup
modal run --detach modal_fetch.py --text
modal run --detach modal_fetch.py --models <hf-repo-id>
python run_batch.py --list
```

`gguf_compiler.py` compiles plans into llama.cpp's native GGUF tensor types so the output runs directly in llama.cpp, and `public_eval.py` evaluates public quantizations under the same harness. Both run in the CUDA llama.cpp image defined by `modal_gguf.py`.

## Repository layout

| Path | What it holds |
|---|---|
| `compiler.py`, `compiler_arch.py` | Sensitivity measurement (`measure`), knapsack allocation (`allocate`), architecture discovery, and text mixes |
| `accuracy_quant.py` | Accuracy-first calibration weighting (`focused_contest_token_weights`), empirical-residual distortion curves, and three-stage exact-byte allocation (`AccuracyFirstPolicy`) |
| `quantize.py` | Builds a program or plan and evaluates perplexity and KL divergence |
| `opgraph/` | Model-as-tensor-network grammar, rewrites, LDLQ, and codes |
| `row_importance.py`, `rowgroup_alloc.py`, `row_allocation.py`, `compiler_artifact.py` | Per-row Fisher importance, row-group allocation, and the `opgraph-packed-1` format |
| `math_calibration.py`, `checked_solutions.py`, `other_text.py`, `calc_check.py`, `token_kinds.py` | Calibration/distillation text generation, arithmetic checker, and token-kind tagging |
| `finetune.py`, `finetune_lib.py`, `fast_delta.py` | Proximal code-targeted distillation and fast Qwen3.5 linear-attention kernel |
| `math_bench.py`, `math_eval.py`, `text_kl.py` | Exact-answer math benchmark, runner, and text KL evaluation |
| `gguf_compiler.py`, `public_eval.py`, `eval_tasks.py` | llama.cpp GGUF compiler, public quantization scorer, and task benchmarks |
| `pyproject.toml`, `runtime_mlx/runtime.py`, `runtime_mlx/cli.py` | Installable runtime package, unified `load` / `Runtime` Python API, and `lamq` CLI |
| `runtime_mlx/lora.py`, `runtime_mlx/lora_io.py`, `runtime_mlx/chunk_gdn.py` | MLX LoRA training, shared adapter and dataset loaders, and differentiable chunkwise GatedDeltaNet |
| `runtime_cuda/lamq_torch.py`, `runtime_cuda/lora.py` | Compressed PyTorch layers, LoRA training, and inference adapters |
| `runtime_mlx/server.py`, `runtime_mlx/prompt_cache_disk.py`, `runtime_mlx/chat.html` | `lamq serve` HTTP server (OpenAI + Anthropic endpoints), disk prompt cache, and `--ui` chat page |
| `lamq_export.py`, `runtime_mlx/lamq.py`, `runtime_mlx/model.py` | `lamq.json` exporter and Apple Silicon MLX runner for Lloyd–Max and trellis plans |
| `runtime_mlx/fast_q35.py`, `runtime_mlx/block_q35.py`, `runtime_mlx/block_argmax_q35.py`, `runtime_mlx/pack_dense.py`, `runtime_mlx/modal_pack.py` | Packed Qwen3.5-4B / Qwen3.8-27B MLX runtime (serial, block-8/16, hot-swappable `LoRACartridgeBank`), and dense packer |
| `runtime_mlx/sentinel.py` | Opt-in Sentinel deception/backdoor monitor (`lamq audit`, `Sentinel`, `attach_telemetry`, `onboard_target`) |
| `runtime_mlx/inkling/`, `runtime_mlx/inkling_codec.py` | Apple Silicon MLX Inkling-2-Mini runtime: 4 KB SRAM trellis / `NVFP4` and SpecEvolve M5 Metal 4 kernels, flash-split + layer-18 memory (`split.py`), two-tier `K2V1` / `K2V1+NVMe` long-context KV cache (`k2v1_kernels.py`, `k2v1_disk.py`), paged-KV continuous batching, `--codec latin`, and default EAGLE-2 4-bit DSpark drafter |
| `runtime_mlx/turbo4/` | Apple Silicon MLX `turbo4-packed-1` Qwen3.5-4B 4-bit speculative engine (Metal 4 hardware 4-bit kernels on M5+ with MLX fallback on M1–M4, dynamic 16-node beam trees, exact suffix lookup) |
| `runtime_mlx/drafter_q35.py`, `runtime_mlx/draft_vocab_q35.py`, `runtime_mlx/convert_dspine.py`, `runtime_mlx/strategies/`, `drafter/`, `modal_drafter.py`, `pack_drafter.py` | DSpine speculative decoding, fork/copy verifiers, DSpine format conversion, drafter training, and 4-bit packing |
| `runtime_cuda/inkling/`, `runtime_cuda/inkling_cuda/` | Triton and native PTX CUDA engines for packed Inkling-2-Mini models, two-tier `K2V1` + host-RAM `Q8_0` cache (`k2v1_cache.py`), `--codec latin`, and float32 Transformers reference |
| `runtime_cuda/turbo4/` | NVIDIA CUDA `turbo4-packed-1` Qwen3.5-4B 4-bit speculative engine (fused GatedDeltaNet + Full Attention tree kernels, SM90 Machete/Marlin GEMMs, CUDA graphs, dynamic 32-node beam trees) |
| `runtime_cuda/tune.py`, `runtime_cuda/tuning_coverage.py`, `runtime_cuda/upstream_sync.py` | Per-GPU kernel tuning and MLX/CUDA coverage checks |
| `runtime_swift/` | Standalone iOS 18+ and macOS 15+ Swift Package (`LookAtMyQuantInkling`, built on `mlx-swift`) for packed and `3.9+5.6 GB` flash-split Inkling-2-Mini builds |
| `run_completeness.py`, `make_report.py`, `analyze_compiler.py` | Nine-method reproduction check and result tables |
| `run_batch.py`, `modal_app.py`, `modal_gguf.py`, `modal_fetch.py` | Named batch jobs and Modal runners |
| `cache/codes/` | E-means trellis codebooks at 1 to 4 bits |
| `results/` | Compiler plans (`compiler/plans/`, `compiler/rows/`), measurements (`batch/`, `gguf/`), protocols (`protocols/`), and write-ups (`COMPILER.md`, `COMPLETENESS.md`) |
| `tests/` | Compiler, grammar, code, allocation, and reallocation unit tests |

## Tests

The eight compiler and grammar test suites run from the repository root in under a minute (most need SmolLM2-360M and WikiText-2 cached locally):

```sh
OPGRAPH_DEVICE=cpu python -m unittest discover -s tests
```

Or run any file directly: `tests/test_frame.py`, `tests/test_grammar.py`, `tests/test_codes.py`, `tests/test_elements.py`, `tests/test_nested.py`, `tests/test_rowgroup_alloc.py`, `tests/test_reallocation.py`, `tests/test_compiler_upgrades.py`, and standalone `tests/test_accuracy_quant.py` (no cached model required).

`runtime_mlx/test_chunk_gdn.py` and `runtime_mlx/test_lora_mlx.py` check MLX gradients and training. `runtime_cuda/tests/test_lora_cuda.py` covers PyTorch, PEFT, and TRL. `tests/test_lora_io.py` and `tests/test_lora_cli_e2e.py` check adapter conversion, training, generation, and serving.

**Apple Silicon (MLX) tests:**

- `runtime_mlx/test_fast_q35.py` and `runtime_mlx/test_block_q35.py` check Qwen3.5 kernels against float64 NumPy products with no model required. Setting `LAMQ_Q35_PACKED` or `LAMQ_Q38_PACKED` also compares block decoding against one-token decoding on a real packed checkpoint.
- `runtime_mlx/test_inkling.py`, `runtime_mlx/test_inkling_split.py`, `runtime_mlx/test_inkling_k2v1.py`, `runtime_mlx/test_inkling_lm_kv.py`, and `runtime_mlx/test_inkling_codec.py` verify Inkling Metal kernels, flash-split + dual `effort = 0` routers, two-tier `K2V1` / `K2V1+NVMe` KV caches, `--codec latin`, EAGLE-2 tree drafting, chunked prefill, `--max-thinking-tokens`, and `PromptCache` reuse.
- `runtime_mlx/test_turbo4.py` verifies `turbo4-packed-1` manifest detection, tree topology compilation, SHA-256 verification, and Linux CUDA importability without `mlx`.
- `runtime_mlx/test_server.py`, `runtime_mlx/test_sentinel.py`, and `runtime_mlx/test_cli_cuda.py` test `lamq serve` (parsing, OpenAI/Anthropic/Responses translation, HTTP layer), `runtime_mlx/sentinel.py` (telemetry taps, `LoRACartridgeBank`, fusion math, `lamq audit`), and CLI routing with no model weights.
- `runtime_mlx/test_core.py` (after `python runtime_mlx/make_ref.py`, which writes 1.6 GB of reference tensors) and `runtime_mlx/test_trellis_gen.py` + `runtime_mlx/test_trellis.py` check `lamq.json` runtime math against the quantizer. `runtime_mlx/test_chat_browser.py` runs optional Playwright browser checks for `--ui`.

**CUDA tests:**

```sh
python -m pytest runtime_cuda/
```

GPU kernel and `K2V1` (`runtime_cuda/test_k2v1.py`) checks use synthetic inputs (and skip on machines without CUDA); checkpoint oracle checks require the packed weights and reference outputs.

**Swift (macOS / iOS) tests:**

```sh
cd runtime_swift
xcodebuild test -scheme LookAtMyQuantInkling-Package -destination 'platform=macOS'
```

## What this repository leaves out

- **Model weights.** Published checkpoints download from [Hugging Face](https://huggingface.co/shinmegamiboson); base models download from their upstream Hugging Face repos (the Qwen3.5-4B Modal jobs expect `models/Qwen3.5-4B` on the volume).
- **Benchmark copies.** `eval_tasks.py` downloads benchmarks automatically, or reads offline exports from `data/bench/` (cache them on the Modal volume before offline runs).
- **The website.** The papers live at [lookatmyquant.com](https://lookatmyquant.com/). The one-off scripts that assembled the site's JSON data are omitted; the underlying compiler measurements are in `results/`.

## Credits and acknowledgments

### Ideas from Cary Palmer's Kintsugi

Cary Palmer's [Kintsugi method](https://github.com/professorpalmer/kintsugi-method) paper measured our earlier 8.9 GB Inkling-2-Mini build against [Kintsugi for Inkling 2 Mini](https://github.com/professorpalmer/Kintsugi-Inkling-2-Mini) by text category. Both builds tied on overall KL and ours was 25% lower on prose, while higher on code (+29%), tool calls (+35%), agentic text (+83%), and reasoning (+74%), because our calibration had not been rendered in Inkling's chat template and our expert Hessians saw only tokens routed to each expert. We adopted eight ideas from the two Kintsugi repositories:

| Idea from Kintsugi | Where it is here |
|---|---|
| Each expert's Hessian comes from every calibration token, not only tokens routed to it | `--dense-expert-h` in `compiler.py measure` and `quantize.py` |
| Calibration text is rendered in the model's chat template, and KL is scored separately for prose, code, tools, agentic text, reasoning, and multilingual text | `--data templated` and `--per-class` in `compiler.py measure` |
| A plan is judged by its worst text class as well as by its mean KL | `--max-class-ratio` and `--class-weights` in `compiler.py allocate` |
| Long-context recall of a fact or code copy is scored as a teacher-forced margin against the same item placed nearby | The recall check run on new Inkling-2-Mini builds |
| Sliding-window caches stay small FP16 rings, global caches use `q8_0` or `q4_0`, and cells past a VRAM limit move to pinned host memory | `LAMQ_CUDA_GLOBAL_KV` and `LAMQ_CUDA_KV_VRAM_CELLS` in the CUDA runtime |
| Long chats persist to disk so they resume across restarts without re-prefilling | `--prompt-cache-dir` and `--prompt-cache-gb` in `lamq serve` |
| When an agent repeats nearly the same tool call, the server adds a short nudge to the request | On by default in `lamq serve`; `--no-repeat-guard` disables it |
| Claude Code and Codex connect directly via Anthropic's `/v1/messages` and OpenAI's `/v1/responses`, with `developer` messages read as `system` | `lamq serve` |

### Runtime speedups from Actual's aci-cpp

Justin Bennington's post [In Search of Perfection: aci-cpp vs. llama.cpp](https://actual.inc/blog/in-search-of-perfection) describes aci-cpp, Actual's fork of llama.cpp. We implemented two of its ideas from that description:

| Idea from aci-cpp | Where it is here |
|---|---|
| Gated DeltaNet prefill runs as fused, chunked kernels | `runtime_mlx/fast_q35.py` (16–37% faster Qwen3.8-27B prefill on M5 Max at 256–2,048 tokens) |
| Long-context attention decoding splits the span across parallel reductions | `runtime_mlx/inkling/fast_kernels.py` (32- or 64-way splits on long spans) |

### Contributors

| Contributor | Contribution |
|---|---|
| [Patrick Dugan](https://github.com/patrickdugan) | Native CUDA engine for packed Inkling-2-Mini files, with DSpark verification and chat server (`runtime_cuda/inkling_cuda/`) |
| [Ian B](https://github.com/ifkb99) | Triton CUDA runtime for packed Inkling-2-Mini models (`runtime_cuda/inkling/`) |
| [Mark Pesce](https://github.com/mpesce) | `lamq serve` with prompt caching, and chunked Inkling prefill so long prompts fit in memory |
| [Noah Lindner](https://github.com/Octember) | Trellis tables staged in threadgroup memory for Qwen and Inkling decoding, after reporting slow M1 Pro decode |
| [Dmitry (Dee) Kargaev](https://github.com/deeflect) | Apple M4 Metal tuning, `fp8` and `q4` global KV cache, and the fix for the DSpark threadgroup crash on M1–M3 |
| [Dung Duc Huynh](https://github.com/jellydn) | Report of the Metal threadgroup crash on M1 Max |
| [Max Ng](https://github.com/maxwindiff) | Inkling kernels that launch within M1 threadgroup limits |
| [Amlandeep Bhadra](https://github.com/koko1123) | Browser chat page for `lamq serve` (`--ui`) |
