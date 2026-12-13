"""Shared stacked Inkling metadata and memory budgets. Importable without either backend."""

from __future__ import annotations

import math

DEFAULT_STACKED_PRESET = "1.6gb"
# Pinned fraction and expert cache bytes in display order.
_BUDGETS = {
    "0.6gb": (0.0, 0),
    "1.6gb": (0.0, 1_000_000_000),
    "2.1gb": (0.0, 1_500_000_000),
    "3.4gb": (0.5, 2_000_000_000),
    "all": (1.0, None),
    "d24": (0.25, 1_000_000_000),
}
STACKED_PRESET_NAMES = tuple(_BUDGETS)
_CPU_CACHE_BYTES = 9_200_000_000


def available_stacked_presets(manifest) -> list[str]:
    """List built-ins first, followed by distinct bundle-specific names."""
    names = (name.lower() for name in manifest.get("presets", {}))
    return list(dict.fromkeys((*STACKED_PRESET_NAMES, *names)))


def _cache_bytes(mb, default, name):
    if mb is not None:
        if mb < 0 or not math.isfinite(mb * 1_000_000):
            raise ValueError(f"--{name}-mb must be non-negative and finite")
        return int(round(mb * 1_000_000))
    if type(default) is not int or default < 0:
        raise ValueError(f"{name} bytes must be a non-negative integer")
    return default


def _residual_bytes(manifest):
    experts = manifest.get("experts", {})
    size = experts.get("res_layout", {}).get("record_bytes")
    energy = experts.get("expert_energy")
    if size and energy:
        return size * len(energy) * len(energy[0])
    cfg = manifest.get("model_config", {})
    cfg = cfg.get("text_config", cfg)
    count = cfg.get("n_routed_experts") or cfg.get("num_experts")
    if size and count and cfg.get("num_hidden_layers"):
        return size * count * cfg["num_hidden_layers"]
    # Metadata-only callers can resolve a preset before opening the files.
    # Both stores allocate only the records that exist.
    return 10_000_000_000


def resolve_stacked_preset(
    manifest, *, memory_preset=None, cache_mb=None, hot_fraction=None, cpu_cache_mb=None,
    cpu_cold_compute=False, head_topk=None, prefetch=True,
) -> dict:
    """Apply explicit overrides to the bundle's entry, falling back to built-in defaults."""
    name = DEFAULT_STACKED_PRESET if memory_preset is None else str(memory_preset).lower()
    presets = manifest.get("presets", {})
    entry = presets.get(name)
    if entry is None:
        entry = next((v for k, v in presets.items() if k.lower() == name), None)
    if entry is None and name not in _BUDGETS:
        names = ", ".join(available_stacked_presets(manifest))
        raise ValueError(f"Unknown stacked Inkling memory preset {memory_preset!r}. Available presets: {names}")
    entry = entry or {}
    thresholds = manifest.get("experts", {}).get("thresholds") or manifest.get("thresholds") or {}
    t4 = float(thresholds.get("4", 0.8835581541061401))
    kind, value = ("energy", 0.9) if name == "d24" else ("threshold", t4)
    fraction, cache = _BUDGETS.get(name, (0.0, 0))
    preset_fraction = float(entry.get("hot_fraction", fraction))
    fraction = preset_fraction if hot_fraction is None else float(hot_fraction)
    if not 0 <= fraction <= 1:
        raise ValueError("--hot-fraction must be in [0, 1]")
    if head_topk is None:
        # D24's legacy topk describes the export, not the runtime shortlist.
        head_topk = entry.get("head_topk", 2048 if name == "d24" else entry.get("topk", 2048))
    if type(head_topk) is not int or head_topk < 1:
        raise ValueError("--head-topk must be a positive integer")
    needed = _residual_bytes(manifest)
    # The released all-resident preset encodes both caches as zero. Its
    # residuals still need space, and a CLI override can re-enable streaming.
    legacy_all = (name == "all" and preset_fraction == 1 and
                  entry.get("cache_bytes") == entry.get("cpu_cache_bytes") == 0)
    budgets = {} if legacy_all else entry
    cache = _cache_bytes(cache_mb, budgets.get("cache_bytes", needed if cache is None else cache), "cache")
    resident = fraction == 1 and cache >= needed
    cpu_cache = 0 if resident else budgets.get("cpu_cache_bytes", _CPU_CACHE_BYTES)
    return {
        "preset": name,
        "gate_kind": entry.get("gate_kind", kind),
        "gate_value": float(entry.get("gate_value", value)),
        "hot_fraction": fraction,
        "cache_bytes": cache,
        "cpu_cache_bytes": _cache_bytes(cpu_cache_mb, cpu_cache, "cpu-cache"),
        "cpu_cold_compute": bool(cpu_cold_compute),
        "head_topk": head_topk,
        "prefetch": bool(prefetch),
    }


def validate_stacked_options(is_stacked, *, memory_preset, cache_mb, hot_fraction, cpu_cache_mb,
                             cpu_cold_compute, head_topk, prefetch, mlx=False):
    if mlx and (cpu_cache_mb is not None or cpu_cold_compute):
        raise ValueError("--cpu-cache-mb and --cpu-cold-compute require CUDA")
    if not is_stacked and (cpu_cold_compute or not prefetch or any(
        option is not None for option in (memory_preset, cache_mb, hot_fraction, cpu_cache_mb, head_topk)
    )):
        raise ValueError("Stacked memory and prefetch options require a stacked Inkling model")


def stacked_metadata(path, manifest):
    """Metadata shared by both inspection commands, without opening the weights."""
    experts = manifest.get("experts", {})
    return {
        "runtime_min_version": manifest.get("runtime_min_version"),
        "base_fmt": experts.get("base_fmt"),
        "res_fmt": experts.get("res_fmt"),
        "presets": available_stacked_presets(manifest),
        "default_preset": DEFAULT_STACKED_PRESET,
        "packed_bytes": sum(
            f.stat().st_size for f in path.iterdir()
            if f.is_file() and f.name != "README.md" and f.suffix.lower() != ".png"
        ),
    }
