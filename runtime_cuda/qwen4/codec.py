"""Shared format codecs, zero-RAM PLE n-gram reader, and flash-split expert LRU store for `qwen4-packed-1`.

Pure Python + NumPy (no MLX or CUDA required), imported by both `runtime_cuda.qwen4` and `runtime_mlx.qwen4`.
"""
from __future__ import annotations

import json
import math
import mmap
import os
import sys
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from runtime_mlx.vision_common import MROPE_SECTION

from ..downloads import download_unavailable, resolve_with_hub_cache
from ..format_metadata import PERIODIC_RTR_KSEQ, is_rtr_fmt, normalized_hadamard, rtr_bit_offsets, rtr_wpr


QWEN4_FULL_TABLE_REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-ngram-bf16"
QWEN4_MTP_REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp"


def qwen4_drafter_source(spec, target):
    """Only whole models with a declared companion opt in implicitly."""
    if spec is False or spec == "none":
        return None
    if spec is None and (target.is_split or "mtp_repo" not in target.manifest):
        return None
    if spec is None or spec in ("auto", "mtp"):
        source = target.manifest.get("mtp_repo") or QWEN4_MTP_REPO
        local = target.packed_dir / source
        return local if local.is_dir() else source
    return spec


def qwen4_drafter_format(directory):
    directory = Path(directory)
    bundle = json.loads((directory / "manifest.json").read_text())
    fmt = bundle.get("format")
    if fmt == "qwen4-mtp-1":
        # The Hub can return a metadata-only snapshot offline. Check its
        # inventory before either backend starts allocating the layer.
        for name in bundle.get("files", ()):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
    return fmt


def load_qwen4_companion(target, source, resolve, load, *, optional=False, revision=None):
    if source is None:
        return None, None
    try:
        path = resolve_with_hub_cache(source, resolve, revision=revision)
        directory = path.parent if path.is_file() else path
        return load(directory, target), directory
    except Exception as error:
        if not optional or not download_unavailable(error):
            raise
        print(f"Native MTP companion {source} is unavailable. Continuing with the Qwen4 target alone. ({error})",
              file=sys.stderr)
        return None, None


class PLETableResolutionError(RuntimeError):
    """The selected table could not be retrieved from the Hub or its cache."""


def local_ple_table_meta(packed_dir: Path) -> dict[str, Any] | None:
    """Return local table metadata when the pack contains table data."""
    meta_path = packed_dir / "ple_ngram_meta.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    if (packed_dir / "ple_ngram.bin").is_file():
        return meta
    if meta.get("format") == "bf16_sharded" and any(
        (packed_dir / shard).is_file() for shard in meta.get("shards", [])
    ):
        return meta
    return None


def resolve_ple_table_dir(
    packed_dir: Path, manifest: dict[str, Any] | None = None, ple_table: str | Path | None = None,
) -> Path | None:
    """Select an explicit table, bundled table, or manifest-declared table, in that order."""
    packed_dir = Path(packed_dir)
    if not ple_table:
        if local_ple_table_meta(packed_dir) is not None:
            return packed_dir
        if manifest is None:
            path = packed_dir / "manifest.json"
            manifest = json.loads(path.read_text()) if path.is_file() else {}
        ple_table = manifest.get("ple_table_repo")
        if not ple_table:
            return None
        # A local manifest can also refer to a sibling table using a relative path.
        local = packed_dir / ple_table
        if local.is_dir():
            return local

    local = Path(ple_table).expanduser()
    if local.is_dir():
        return local
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(str(ple_table)))
    except Exception as exc:
        raise PLETableResolutionError(
            f"Could not resolve PLE table {str(ple_table)!r} from Hugging Face or its local cache: {exc}"
        ) from exc


def normalize_qwen4_kv(mode: str | None, *, cuda: bool) -> str:
    """Resolve user-facing cache names before allocating any model state."""
    name = ("auto" if mode is None else mode.strip().lower())
    aliases = {"fp16": "bf16", "q8": "q8_0", "q4": "q4_0", "host": "host_q8", "q8_host": "host_q8"}
    name = aliases.get(name, name)
    if not cuda and name == "auto":
        return "bf16"
    supported = ("auto", "bf16", "q8_0", "q4_0", "host_q8") if cuda else ("bf16", "q8_0", "q4_0")
    if name not in supported:
        raise ValueError(f"Unsupported Qwen4 --global-kv {mode!r}. Supported modes are {', '.join(supported)}.")
    return name


@dataclass
class Qwen4Config:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    hc_count: int = 4
    hc_lowrank: int = 256
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    output_gate_type: str = "sigmoid"
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    rms_norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_head_dim: int = 128
    indexer_kv_heads: int = 1
    indexer_n_heads: int = 4
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    eos_token_id: int = 248044
    max_position_embeddings: int = 1048576
    layer_types: tuple[str, ...] = ()
    mrope_section: tuple[int, ...] = MROPE_SECTION
    mtp_rope_theta: float | None = None

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Qwen4Config:
        tc = cfg.get("text_config", cfg)
        rp = tc.get("rope_parameters", {})
        eos = tc.get("eos_token_id", 248044)
        if isinstance(eos, list):
            eos = int(eos[0])
        lt = tuple(tc.get("layer_types") or [
            "full_attention" if (i + 1) % int(tc.get("full_attention_interval", 4)) == 0 else "linear_attention"
            for i in range(int(tc.get("num_hidden_layers", 40)))
        ])
        return cls(
            vocab_size=int(tc.get("vocab_size", 248320)),
            hidden_size=int(tc.get("hidden_size", 2048)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 40)),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
            rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            ple_layer_ids=tuple(int(x) for x in tc.get("ple_layer_ids", [2])),
            ple_embed_dim=int(tc.get("ple_embed_dim", 2048)),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ngram_size=int(tc.get("ngram_size", 3)),
            heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
            eos_token_id=int(eos),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1048576)),
            layer_types=lt,
            mrope_section=tuple(rp.get("mrope_section", MROPE_SECTION)),
            mtp_rope_theta=tc.get("mtp", {}).get("rope_theta"),
        )

def read_qwen4_mtp_meta(directory: str | Path, config: Qwen4Config) -> dict:
    """Read the packed layer geometry. The packer keeps the text config in the target."""
    meta = json.loads((Path(directory) / "layer_00_meta.json").read_text())
    experts = meta["experts"]
    actual = experts["hidden_size"], experts["intermediate_size"], experts["num_experts"]
    expected = config.hidden_size, config.moe_intermediate_size, config.num_experts
    if actual != expected:
        raise ValueError(f"Packed MTP expert geometry {actual} disagrees with the target {expected}")
    return meta


E2M1_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
FMT_TO_ID = {
    "rtr1": 0, "rtr2": 1, "rtr3": 2, "rtr4": 3,
    "lm4": 4, "lm5": 5, "lm6": 6, "lm8": 7,
    "nvfp4r": 8, "fp16": 9, "mean": 10,
    "rtr1p5": 11, "rtr2p25": 12, "rtr2p5": 13, "rtr2p75": 14, "rtr3p5": 15, "rtr5": 16,
}
ID_TO_FMT = {v: k for k, v in FMT_TO_ID.items()}
PLE_BLOCK_ROWS = 4096

def h16_matrix_np() -> np.ndarray:
    """Normalized 16x16 Sylvester Hadamard matrix (float32)."""
    return normalized_hadamard(16)


def unpack_signs_np(packed: np.ndarray, n: int | None = None) -> np.ndarray:
    """Unpack bit-packed +/-1 sign array uint8[..., n//8] -> int8[..., n]."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, bitorder="little")
    if n is not None:
        bits = bits[..., :n]
    return np.where(bits > 0, np.int8(1), np.int8(-1))


def expert_slab_formats(
    format_meta: dict[str, Any] | list[str], format_ids: np.ndarray, slots: np.ndarray, *, split: bool,
) -> tuple[tuple[str, ...], set[str]]:
    """Return resident formats and output-rotation exclusions for both resident and cold experts."""
    entries = format_meta.items() if isinstance(format_meta, dict) else ()
    unrotated = {"nvfp4r"}
    unrotated.update(fmt for fmt, info in entries if isinstance(info, dict) and not info.get("out_rot", True))
    # Split manifests may describe a format whose codes live entirely in the cold blob.
    if split:
        resident = tuple(ID_TO_FMT[int(fid)] for fid in np.unique(format_ids[slots >= 0]))
    else:
        resident = tuple(format_meta)
    return resident, unrotated


def expert_lut_overrides(
    side: str, format_meta: dict[str, Any] | list[str], format_ids: np.ndarray,
    layer_tensors: dict[str, Any], luts: dict[str, Any],
) -> dict[str, Any]:
    """Resolve tables for every routed format, including formats with no resident slots."""
    overrides = {}
    for fid in np.unique(format_ids):
        fmt = ID_TO_FMT[int(fid)]
        info = format_meta.get(fmt, {}) if isinstance(format_meta, dict) else {}
        key = info.get("lut_key") if isinstance(info, dict) else None
        local = f"exp.{side}.{fmt}.lut"
        if key in layer_tensors:
            overrides[fmt] = layer_tensors[key]
        elif key and key != fmt and key in luts:
            overrides[fmt] = luts[key]
        elif local in layer_tensors:
            overrides[fmt] = layer_tensors[local]
        elif key and key != fmt:
            raise KeyError(f"No {side} lookup table {key!r} for {fmt}")
    return overrides


class SplitRouters:
    """Named router weights from steering.safetensors, in the manifest's display order."""

    def __init__(self, steering: dict[str, Any], manifest: dict[str, Any], num_layers: int):
        prefix, suffix = "split.routers.", ".layer_00"
        self.weights = {k[len(prefix):]: v for k, v in steering.items() if k.startswith(prefix)}
        modes = {k[:-len(suffix)] for k in self.weights if k.endswith(suffix)}
        declared = [name for name in manifest.get("router_modes", []) if name in modes]
        self.modes = declared + sorted(modes.difference(declared))
        self.num_layers = num_layers

    def for_mode(self, mode: str) -> list[Any]:
        if mode not in self.modes:
            raise ValueError(f"Unknown router mode {mode!r}; available: {self.modes}")
        try:
            return [self.weights[f"{mode}.layer_{i:02d}"] for i in range(self.num_layers)]
        except KeyError as exc:
            raise ValueError(f"Incomplete router mode {mode!r}: missing {exc.args[0]}") from exc


def fwht_pow2_np(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform along last axis (power-of-2 n)."""
    y = np.asarray(x, dtype=np.float32).copy()
    n = y.shape[-1]
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], -1, 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2).reshape(*x.shape)
        h <<= 1
    return y * np.float32(1.0 / math.sqrt(n))


def unpack_lm_codes_np(packed: np.ndarray, n: int, bits: int) -> np.ndarray:
    """Unpack Lloyd-Max codes [..., *] -> [..., n] int64."""
    if bits == 8:
        return packed.astype(np.int64)
    if bits == 6:
        orig_shape = packed.shape[:-1]
        t = packed.astype(np.int64).reshape(*orig_shape, n // 4, 3)
        v = t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16)
        idx = np.stack([v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63], axis=-1)
        return idx.reshape(*orig_shape, n)
    if bits == 4:
        orig_shape = packed.shape[:-1]
        p = packed.astype(np.int64)
        idx = np.stack([p & 15, (p >> 4) & 15], axis=-1)
        return idx.reshape(*orig_shape, n)
    if bits == 5:
        u = np.ascontiguousarray(packed).view(np.uint32).astype(np.uint64)
        orig_shape = u.shape[:-1]
        u = np.concatenate([u, np.zeros((*orig_shape, 1), dtype=np.uint64)], axis=-1)
        bp = np.arange(n, dtype=np.int64) * 5
        wi, off = bp >> 5, bp & 31
        pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
        return ((pair >> off.astype(np.uint64)) & np.uint64(31)).astype(np.int64)
    raise ValueError(f"Unsupported lm bits={bits}")


def decode_trellis_np(
    packed_i32: np.ndarray, scales_f16: np.ndarray, lut_f32: np.ndarray, n: int,
    k_or_fmt: int | str | None = None, *, k: int | None = None,
) -> np.ndarray:
    """Decode packed row-wise trellis -> float32 [..., n] in rotated basis."""
    if k_or_fmt is None:
        k_or_fmt = k  # legacy keyword
    elif k is not None:
        raise TypeError("Pass a single trellis width or format")
    if isinstance(k_or_fmt, str):
        steps = PERIODIC_RTR_KSEQ[k_or_fmt]
        wpr = rtr_wpr(n, k_or_fmt)
    elif isinstance(k_or_fmt, (int, np.integer)) and k_or_fmt > 0:
        steps = (int(k_or_fmt),)
        wpr = (n * steps[0] + 31) // 32
    else:
        raise ValueError(f"Expected a trellis format name or positive integer width, got {k_or_fmt!r}")
    u = np.ascontiguousarray(packed_i32).view(np.uint32).astype(np.uint64)
    if u.shape[-1] != wpr:
        raise ValueError(f"Trellis row of {n} columns needs {wpr} words, got {u.shape[-1]}")
    u = np.concatenate([u, np.zeros((*u.shape[:-1], 1), dtype=np.uint64)], axis=-1)
    bp = rtr_bit_offsets(n, steps)
    wi, off = bp >> 5, bp & 31
    pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
    states = ((pair >> off.astype(np.uint64)) & np.uint64(4095)).astype(np.int64)
    W = np.asarray(lut_f32, dtype=np.float32).reshape(4096)[states]
    return W * np.asarray(scales_f16, dtype=np.float32)[..., None]


def decode_bf16_bytes_np(raw: bytes) -> np.ndarray:
    """Decode raw little-endian bfloat16 bytes -> float32 numpy array."""
    u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (u16 << np.uint32(16)).view(np.float32)


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly `size` bytes at `offset` via `os.pread` (handles short reads on large chunks)."""
    if size <= 0:
        return b""
    first = os.pread(fd, min(size, 1 << 28), offset)
    if len(first) == size:
        return first
    buf = bytearray(size)
    mv = memoryview(buf)
    done = len(first)
    mv[:done] = first
    del first
    while done < size:
        chunk = os.pread(fd, min(size - done, 1 << 28), offset + done)
        if not chunk:
            raise EOFError(f"short pread: got {done} of {size} bytes at offset {offset}")
        n = len(chunk)
        mv[done : done + n] = chunk
        done += n
    return bytes(buf)


class PLETableReader:
    """Read indexed compact tables or fixed-width BF16 shards with parallel pread.

    The RAM budget pins hot frequency buckets in compact tables. BF16 shards
    have no frequency index and always stream with zero pinned bytes.
    """

    def __init__(
        self,
        table_dir: Path | None = None,
        luts: dict[str, np.ndarray] | None = None,
        ram_budget_mb: float = 0.0,
        io_workers: int = 16,
        *,
        packed_dir: Path | None = None,
        luts_np: dict[str, np.ndarray] | None = None,
        ple_ram_mb: float | None = None,
    ):
        # The keyword-only aliases keep pre-0.6.2 reader callers compatible.
        if table_dir is None:
            table_dir = packed_dir
        if table_dir is None:
            raise TypeError("PLETableReader requires a table directory")
        self.dir = Path(table_dir)
        self.meta = json.loads((self.dir / "ple_ngram_meta.json").read_text())
        self.num_rows = int(self.meta["num_rows"])
        self.dim = int(self.meta["dim"])
        budget = ram_budget_mb if ple_ram_mb is None else ple_ram_mb
        self.ple_ram_budget_bytes = max(0, int(round(float(budget) * 1e6)))
        self.io_workers = max(1, int(io_workers))
        self._io_pool: ThreadPoolExecutor | None = None
        self._shard_fds: list[int] = []
        self.pinned_buckets: list[int] = []
        self.pinned_bytes = self.ram_hits = self.disk_reads = self.disk_bytes = 0
        try:
            if self.meta.get("format") == "bf16_sharded":
                self._open_shards()
                files = self.meta["shards"]
            else:
                self.luts = luts if luts is not None else (luts_np or {})
                self._open_compact()
                files = ["ple_ngram.bin", "ple_ngram_index.bin", "ple_ngram_meta.safetensors"]
            # Persistent prompt snapshots include PLE activations. Identify the opened
            # table even when a local pack is replaced in-place, without scanning its data.
            stats = [(self.dir / name).stat() for name in ["ple_ngram_meta.json", *files]]
            self.cache_identity = (str(self.dir.resolve()), [(s.st_ino, s.st_size, s.st_mtime_ns) for s in stats])
            if self.io_workers > 1:
                self._io_pool = ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="ple-pread")
        except BaseException:
            self.close()
            raise

    def _open_shards(self) -> None:
        if self.meta.get("dtype") != "bfloat16":
            raise ValueError("bf16_sharded PLE table requires dtype 'bfloat16'")
        self.rows_per_shard = int(self.meta["rows_per_shard"])
        if min(self.num_rows, self.dim, self.rows_per_shard) <= 0:
            raise ValueError("bf16_sharded num_rows, dim and rows_per_shard must be positive")
        self.row_bytes = self.dim * 2
        total_bytes = self.num_rows * self.row_bytes
        if self.meta.get("total_bytes", total_bytes) != total_bytes:
            raise ValueError(f"bf16_sharded total_bytes must be {total_bytes}")
        count = (self.num_rows + self.rows_per_shard - 1) // self.rows_per_shard
        shards = self.meta.get("shards")
        if not isinstance(shards, list) or len(shards) != count or len(set(shards)) != count:
            raise ValueError(f"bf16_sharded table requires {count} distinct shard files")
        for i, name in enumerate(shards):
            fd = os.open(self.dir / name, os.O_RDONLY)
            self._shard_fds.append(fd)
            rows = min(self.rows_per_shard, self.num_rows - i * self.rows_per_shard)
            size = os.fstat(fd).st_size
            if size != rows * self.row_bytes:
                raise ValueError(f"PLE shard {name} has {size} bytes, expected {rows * self.row_bytes}")

    def _open_compact(self) -> None:
        self.block_rows = int(self.meta["block_rows"])
        self.n_buckets = int(self.meta["n_buckets"])
        self.buckets = self.meta["buckets"]

        # Load per-bucket signs & mean vectors (~10 KB total)
        # Note: safetensors.numpy does not support bfloat16 directly -> read raw uint16 via torch or safetensors header
        meta_st_path = self.dir / "ple_ngram_meta.safetensors"
        self.bucket_s_in: dict[int, np.ndarray] = {}
        self.bucket_mean: dict[int, np.ndarray] = {}
        try:
            import torch
            from safetensors.torch import load_file as st_load_pt
            raw_m = st_load_pt(str(meta_st_path))
            for k, v in raw_m.items():
                kb = int(k.split(".")[0][1:])
                if k.endswith(".s_in"):
                    self.bucket_s_in[kb] = v.numpy().astype(np.float32)
                elif k.endswith(".mean"):
                    self.bucket_mean[kb] = v.float().numpy()
        except ImportError:
            # Pure MLX/numpy fallback when torch is not installed
            import mlx.core as mx
            raw_m = mx.load(str(meta_st_path))
            for k, v in raw_m.items():
                kb = int(k.split(".")[0][1:])
                if k.endswith(".s_in"):
                    self.bucket_s_in[kb] = np.array(v, dtype=np.float32)
                elif k.endswith(".mean"):
                    self.bucket_mean[kb] = np.array(v.astype(mx.float32), dtype=np.float32)

        # Memory-map ple_ngram_index.bin (0 resident RAM until page-faulted)
        idx_path = self.dir / "ple_ngram_index.bin"
        self._idx_fd = os.open(str(idx_path), os.O_RDONLY)
        idx_size = os.fstat(self._idx_fd).st_size
        self._idx_mm = mmap.mmap(self._idx_fd, idx_size, access=mmap.ACCESS_READ)
        self.bucket_ids = np.frombuffer(self._idx_mm, dtype=np.uint8, count=self.num_rows, offset=0)
        n_blk = (self.num_rows + self.block_rows - 1) // self.block_rows
        self.block_prefix = np.frombuffer(
            self._idx_mm, dtype=np.uint32, count=n_blk * self.n_buckets, offset=self.num_rows
        ).reshape(n_blk, self.n_buckets)

        # Open ple_ngram.bin for direct pread (thread-safe, zero extra RAM copies)
        self._bin_fd = os.open(str(self.dir / "ple_ngram.bin"), os.O_RDONLY)

        # Optional hot-bucket RAM pinning: preload hottest contiguous prefix b00..bK within ple_ram_mb
        self._pinned_raw: dict[int, bytes] = {}
        self._pinned_mv: dict[int, memoryview] = {}
        if self.ple_ram_budget_bytes > 0:
            for kb, em in enumerate(self.buckets):
                fmt = em["fmt"]
                if fmt in ("mean", "zero"):
                    self.pinned_buckets.append(kb)
                    continue
                row_bytes = int(em.get("row_bytes", 0))
                rows = int(em.get("rows", 0))
                nbytes = int(em.get("nbytes", rows * row_bytes))
                if nbytes <= 0:
                    self.pinned_buckets.append(kb)
                    continue
                if self.pinned_bytes + nbytes > self.ple_ram_budget_bytes:
                    break
                raw = _pread_exact(self._bin_fd, nbytes, int(em["byte_offset"]))
                self._pinned_raw[kb] = raw
                self._pinned_mv[kb] = memoryview(raw)
                self.pinned_buckets.append(kb)
                self.pinned_bytes += nbytes

    def close(self) -> None:
        if getattr(self, "_io_pool", None) is not None:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None
        for fd in self._shard_fds:
            os.close(fd)
        self._shard_fds.clear()
        for mv in getattr(self, "_pinned_mv", {}).values():
            mv.release()
        self._pinned_mv = {}
        self._pinned_raw = {}
        self.bucket_ids = None
        self.block_prefix = None
        if getattr(self, "_idx_mm", None) is not None:
            self._idx_mm.close()
            self._idx_mm = None
        if getattr(self, "_idx_fd", None) is not None:
            os.close(self._idx_fd)
            self._idx_fd = None
        if getattr(self, "_bin_fd", None) is not None:
            os.close(self._bin_fd)
            self._bin_fd = None

    def _pread_one(self, req: tuple[int, int]) -> bytes:
        row_bytes, off = req
        return os.pread(self._bin_fd, row_bytes, off)

    def _pread_shard_row(self, row: int) -> bytes:
        shard, local_row = divmod(row, self.rows_per_shard)
        return _pread_exact(self._shard_fds[shard], self.row_bytes, local_row * self.row_bytes)

    def lookup_rows(self, row_ids: np.ndarray) -> np.ndarray:
        """Look up arbitrary row_ids [...] -> float32 [..., dim]."""
        ids = np.asarray(row_ids)
        sharded = self.meta.get("format") == "bf16_sharded"
        if sharded and ids.size and ids.dtype.kind not in "iu":
            raise TypeError("PLE row IDs must be integers")
        ids = ids.astype(np.int64, copy=False)
        flat = ids.reshape(-1)
        if len(flat) == 0:
            return np.empty((*ids.shape, self.dim), dtype=np.float32)

        # Deduplicate row_ids within batch (common across bigrams/trigrams!)
        uniq, inv = np.unique(flat, return_inverse=True)
        if sharded:
            if uniq[0] < 0 or uniq[-1] >= self.num_rows:
                raise IndexError(f"PLE row IDs must be in [0, {self.num_rows})")
            rows = uniq.tolist()
            read = self._io_pool.map if self._io_pool is not None and len(rows) > 1 else map
            raw = b"".join(read(self._pread_shard_row, rows))
            self.disk_reads += len(rows)
            self.disk_bytes += len(raw)
            decoded = decode_bf16_bytes_np(raw).reshape(-1, self.dim)
            return decoded[inv].reshape(*ids.shape, self.dim)
        uniq_out = np.empty((len(uniq), self.dim), dtype=np.float32)

        # Group by bucket for batched RHT/dequant
        by_bucket: dict[int, list[tuple[int, int]]] = {}
        for ui, r_id in enumerate(uniq.tolist()):
            bi = r_id >> 12
            kb = int(self.bucket_ids[r_id])
            start = bi << 12
            prev = int(np.count_nonzero(self.bucket_ids[start:r_id] == kb))
            loc = int(self.block_prefix[bi, kb]) + prev
            by_bucket.setdefault(kb, []).append((ui, loc))

        # Pass 1: resolve mean/zero & RAM-pinned buckets immediately; collect ALL cold preads into one parallel wave
        bucket_raw: dict[int, list[bytes | memoryview]] = {}
        cold_reqs: list[tuple[int, int]] = []
        cold_slices: list[tuple[int, int, int]] = []  # (kb, start_idx, count)
        for kb, pairs in by_bucket.items():
            em = self.buckets[kb]
            fmt = em["fmt"]
            if fmt == "mean":
                uniq_out[[u for u, _ in pairs]] = self.bucket_mean[kb]
                continue
            if fmt == "zero":
                uniq_out[[u for u, _ in pairs]] = 0.0
                continue
            row_bytes = int(em["row_bytes"])
            mv = self._pinned_mv.get(kb)
            if mv is not None:
                bucket_raw[kb] = [mv[loc * row_bytes : (loc + 1) * row_bytes] for _, loc in pairs]
                self.ram_hits += len(pairs)
            else:
                base_off = int(em["byte_offset"])
                s0 = len(cold_reqs)
                for _, loc in pairs:
                    cold_reqs.append((row_bytes, base_off + loc * row_bytes))
                cold_slices.append((kb, s0, len(pairs)))
                self.disk_reads += len(pairs)
                self.disk_bytes += len(pairs) * row_bytes

        if cold_reqs:
            if len(cold_reqs) > 1 and self._io_pool is not None:
                fetched = list(self._io_pool.map(self._pread_one, cold_reqs))
            else:
                fetched = [os.pread(self._bin_fd, rb, off) for rb, off in cold_reqs]
            for kb, s0, cnt in cold_slices:
                bucket_raw[kb] = fetched[s0 : s0 + cnt]

        # Pass 2: batched per-bucket decode + inverse FWHT
        for kb, raw_list in bucket_raw.items():
            em = self.buckets[kb]
            fmt = em["fmt"]
            row_bytes = int(em["row_bytes"])
            uis = [u for u, _ in by_bucket[kb]]
            buf = b"".join(raw_list)
            if fmt == "fp16":
                uniq_out[uis] = decode_bf16_bytes_np(buf).reshape(len(uis), self.dim)
            else:
                mat = np.frombuffer(buf, dtype=np.uint8).reshape(len(uis), row_bytes)
                c_bytes = np.ascontiguousarray(mat[:, :-2])
                scales = np.ascontiguousarray(mat[:, -2:]).view(np.float16).reshape(len(uis))
                if is_rtr_fmt(fmt):
                    Q = decode_trellis_np(c_bytes.view(np.int32), scales, self.luts[fmt], self.dim, fmt)
                else:
                    k = int(fmt[2:])
                    idx = unpack_lm_codes_np(c_bytes, self.dim, k)
                    Q = self.luts[fmt][idx] * scales.astype(np.float32)[:, None]
                uniq_out[uis] = fwht_pow2_np(Q) * self.bucket_s_in[kb][None, :]

        return uniq_out[inv].reshape(*ids.shape, self.dim)


def compute_qwen4_ngram_ids_np(
    input_ids: np.ndarray,
    prev_ctx: np.ndarray,
    layer_multipliers: np.ndarray,
    head_vocab_sizes: np.ndarray,
    head_offsets: np.ndarray,
    eos_token_id: int,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy implementation of `Qwen4MoeTextNGramEmbedding` hashing.

    Args:
      input_ids: int64 [B, T]
      prev_ctx:  int64 [B, ngram_size - 1] (eos-filled initially)
    Returns:
      (ngram_ids: int64 [B, T, (ngram_size - 1) * heads_per_ngram], new_ctx: int64 [B, ngram_size - 1])
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    ctx_len = ngram_size - 1
    B, T = ids.shape
    hist = np.concatenate([np.asarray(prev_ctx, dtype=np.int64), ids], axis=1)  # [B, ctx_len + T]
    new_ctx = hist[:, -ctx_len:].copy()
    S = hist.shape[1]
    pos = np.arange(S, dtype=np.int64)
    eos_pos = np.where(hist == eos_token_id, pos[None, :], -1)
    prev_eos_inc = np.maximum.accumulate(eos_pos, axis=1)
    prev_eos = np.concatenate([np.full((B, 1), -1, dtype=np.int64), prev_eos_inc[:, :-1]], axis=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos[None, :] - seg_start

    shifted = [hist]
    for sh in range(1, ngram_size):
        src_pos = np.maximum(pos - sh, 0)
        gathered = hist[:, src_pos]
        valid = (pos_in_seg >= sh) & ((pos - sh)[None, :] >= 0)
        shifted.append(np.where(valid, gathered, eos_token_id))

    mult = np.asarray(layer_multipliers, dtype=np.int64)
    vsizes = np.asarray(head_vocab_sizes, dtype=np.int64)
    offsets = np.asarray(head_offsets, dtype=np.int64)

    blocks = []
    for ng in range(2, ngram_size + 1):
        s_idx = (ng - 2) * heads_per_ngram
        e_idx = s_idx + heads_per_ngram
        # Note: exact 64-bit signed arithmetic matching PyTorch int64!
        mixed = np.int64(shifted[0]) * mult[0]
        for p_i in range(1, ng):
            mixed = np.bitwise_xor(mixed, np.int64(shifted[p_i]) * mult[p_i])
        # PyTorch torch.remainder on signed int64 with positive divisor returns [0, d-1] (same as Python/NumPy %!)
        ng_ids = (mixed[:, :, None] % vsizes[None, None, s_idx:e_idx]) + offsets[None, None, s_idx:e_idx]
        blocks.append(ng_ids)

    full = np.concatenate(blocks, axis=-1)[:, -T:, :]
    return full, new_ctx


class GpuPromoteBudget:
    """Shared byte budget for keeping cold flash experts resident on the GPU after their first use."""

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self.used = 0
        self.count = 0

    def take(self, nbytes: int) -> bool:
        if self.used + nbytes > self.max_bytes:
            return False
        self.used += nbytes
        self.count += 1
        return True


_COLD_DTYPES = {"uint8": np.uint8, "int8": np.int8, "int32": np.int32, "uint32": np.uint32,
                "float16": np.float16, "float32": np.float32}


def _parse_cold_expert(entry: dict[str, Any], raw, base: int, *, copy: bool = True) -> tuple[dict[str, Any], int]:
    """Split one cold expert record into named arrays. Returns the record and its payload size."""
    parsed: dict[str, Any] = {"gu_fmt": entry["gu_fmt"], "dn_fmt": entry["dn_fmt"], "gu": {}, "dn": {}}
    pos = 0
    for part in entry["parts"]:
        nb = part["nbytes"]
        dt = _COLD_DTYPES[part["dtype"]]
        arr = np.frombuffer(raw, dtype=dt, count=nb // np.dtype(dt).itemsize, offset=base + pos).reshape(part["shape"])
        parsed[part["side"]][part["name"]] = arr.copy() if copy else arr
        pos += nb
    return parsed, pos


class ColdExpertBlobStore:
    """Thread-safe 4096B-aligned `pread` + bounded LRU cache for Stage 5 / Stage 6 cold flash experts."""

    def __init__(self, packed_dir: Path, layer_metas: list[dict[str, Any]], max_cache_bytes: int = 256 * 1024 * 1024):
        self.dir = Path(packed_dir)
        self.max_cache_bytes = int(max_cache_bytes)
        self.gpu_promote: GpuPromoteBudget | None = None
        self._lock = Lock()
        self.cur_bytes = 0
        self._cache: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        self._fds: dict[int, int] = {}
        self._index: dict[int, dict[int, dict[str, Any]]] = {}
        self.hits = 0
        self.misses = 0
        self.bytes_read = 0

        try:
            for li, m in enumerate(layer_metas):
                exp = m.get("experts", {})
                cfile = exp.get("cold_file")
                if cfile:
                    self._fds[li] = os.open(str(self.dir / cfile), os.O_RDONLY)
                    self._index[li] = {int(k): v for k, v in exp.get("cold_index", {}).items()}
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                os.close(fd)
            self._fds.clear()
            self._cache.clear()
            self.cur_bytes = 0

    def read_layer(self, layer_idx: int) -> dict[int, dict[str, Any]]:
        """Every cold expert of one layer from a single sequential read. Arrays are views into that read."""
        index = self._index.get(layer_idx, {})
        if not index:
            return {}
        end = max(v["offset"] + v["nbytes"] for v in index.values())
        with self._lock:
            raw = _pread_exact(self._fds[layer_idx], end, 0)
            self.bytes_read += len(raw)
        return {e: _parse_cold_expert(v, raw, v["offset"], copy=False)[0] for e, v in index.items()}

    def get_expert_raw(self, layer_idx: int, expert_id: int) -> dict[str, Any]:
        """Return parsed numpy dict `{gu_fmt, dn_fmt, gu: {...}, dn: {...}}` for a cold expert (LRU cached)."""
        with self._lock:
            return self._get(layer_idx, expert_id)

    def _get(self, layer_idx: int, expert_id: int) -> dict[str, Any]:
        key = (layer_idx, expert_id)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.hits += 1
            return hit

        self.misses += 1
        entry = self._index[layer_idx][expert_id]
        raw = _pread_exact(self._fds[layer_idx], entry["nbytes"], entry["offset"])
        self.bytes_read += len(raw)
        parsed, pos = _parse_cold_expert(entry, raw, 0)

        if pos > self.max_cache_bytes:
            return parsed
        self._cache[key] = parsed
        self.cur_bytes += pos
        while self.cur_bytes > self.max_cache_bytes:
            _, evicted = self._cache.popitem(last=False)
            ev_b = sum(a.nbytes for side in ("gu", "dn") for a in evicted[side].values())
            self.cur_bytes = max(0, self.cur_bytes - ev_b)
        return parsed

