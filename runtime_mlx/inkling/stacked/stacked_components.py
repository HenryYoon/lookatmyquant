"""On-demand text weights for inkling-stacked-mac-v1. All offsets are in bytes."""

import ctypes
import errno
import fcntl
import mmap
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from runtime_cuda.inkling.stacked.prefill import GEMM_MIN_PAIRS, GEMM_MIN_TOKENS, PAIR_CHUNK, expert_batches
from runtime_mlx.inkling.fast_kernels import (
    DenseStage,
    _has_mpp,
    build_rtr_multitable,
    moe_wsum_sconv4_res_fused,
    rht_in_2304_fast,
    swiglu_rht_1152_fast,
)
from runtime_mlx.inkling.kernels import rht_apply_in, trellis_matvec
from runtime_mlx.inkling.model import batched_matvec, softcap, softcapped_swiglu

from .rtr0p5_metal import decode_expert_f16, dual_swiglu_rht, route_top8, stacked_moe_matmul, stacked_moe_matvec


class _Records:
    """Own read-only files. Charge only demand reads to the streaming counters."""

    def __init__(self):
        self._files = ExitStack()
        self.nocache = os.getenv("LAMQ_STACKED_NOCACHE", "1") != "0"
        self.bytes_read = 0
        self.read_seconds = 0.0

    def _open(self, path, min_bytes):
        fd = os.open(path, os.O_RDONLY)
        self._files.callback(os.close, fd)
        if os.fstat(fd).st_size < min_bytes:
            raise ValueError(f"short file {path}, expected at least {min_bytes} bytes")
        if self.nocache:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        return fd

    def close(self):
        self._files.close()

    def __del__(self):
        if hasattr(self, "_files"):
            self.close()


class StackedInt4Embed:
    """Map the nibble table and its scale trailer. Page counts use logical 4 KiB pages."""

    PAGE = 4096

    def __init__(self, directory, embed_info, embed_norm_w, eps=1e-6):
        self.dim = int(embed_info["dim"])
        self.rows = int(embed_info["rows"])
        self.stride = self.dim // 2
        self.scales_offset = int(embed_info["scales_offset"])
        group_size = embed_info.get("group_size")
        self.group_size = self.dim if group_size is None else int(group_size)
        if self.group_size <= 0 or self.dim % self.group_size:
            raise ValueError("embedding group_size must be a positive divisor of dim")
        self.n_groups = self.dim // self.group_size
        self.scale_stride = self.n_groups * np.dtype("<f2").itemsize
        self.norm = embed_norm_w.astype(mx.float32)
        self.eps = eps
        self.lookups = self.bytes_requested = self.cold_bytes = 0
        self.pages = set()
        self._recent = set()
        self._os_pages = set()
        self._path = Path(directory) / embed_info["file"]
        if (
            self.dim % 2
            or self.scales_offset < self.stride * self.rows
            or self._path.stat().st_size < self.scales_offset + self.rows * self.scale_stride
        ):
            raise ValueError("invalid embedding layout")
        self._map()

    def _map(self):
        with self._path.open("rb") as f:
            self.mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.mapping.madvise(mmap.MADV_RANDOM)

    def close(self):
        self.mapping.close()

    @property
    def unique_pages(self):
        return len(self.pages)

    def __call__(self, input_ids):
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        if not len(ids) or ids.min() < 0 or ids.max() >= self.rows:
            raise ValueError("empty or out-of-range embedding IDs")
        # Retire old mappings periodically so a long stream of unique IDs does
        # not retain the entire table in process RSS. No borrowed views escape.
        if len(self._os_pages) * mmap.PAGESIZE >= 8_000_000:
            self.mapping.close()
            self._recent.clear()
            self._os_pages.clear()
            self._map()
        table = np.ndarray((self.rows, self.stride), np.uint8, self.mapping)
        scales = np.ndarray((self.rows, self.n_groups), "<f2", self.mapping, offset=self.scales_offset)
        b = table[ids]
        out = np.empty((len(ids), self.dim), np.float32)
        out[:, ::2] = b & 15
        out[:, 1::2] = b >> 4
        out -= 8
        grouped = out.reshape(len(ids), self.n_groups, self.group_size)
        grouped *= scales[ids, :, None]
        for token in ids.tolist():
            for off, size in (
                (token * self.stride, self.stride),
                (self.scales_offset + token * self.scale_stride, self.scale_stride),
            ):
                for page in range(off // self.PAGE, (off + size - 1) // self.PAGE + 1):
                    if page not in self._recent:
                        self.cold_bytes += self.PAGE
                        self._recent.add(page)
                        self.pages.add(page)
                        self._os_pages.add(page * self.PAGE // mmap.PAGESIZE)
        self.lookups += len(ids)
        self.bytes_requested += len(ids) * (self.stride + self.scale_stride)
        return mx.fast.rms_norm(mx.array(out), self.norm, self.eps)[None, :, :]


class StackedTwoStageLMHead(_Records):
    """Score every row at one bit and refine the candidate rows in one three-bit launch."""

    DEFAULT_CACHE_BYTES = 24_000_000
    DEFAULT_TOPK = 2048
    READERS = 16
    READ_WINDOW = 8 * 1024

    def __init__(
        self,
        directory,
        info,
        luts,
        cap=30.0,
        cache_bytes=DEFAULT_CACHE_BYTES,
        fast_luts=None,
        resident=False,
        head_topk: int | None = None,
    ):
        super().__init__()
        root = Path(directory)
        base = mx.load(str(root / info["base_file"]))
        hot = mx.load(str(root / info["hot_file"]))
        self.codes = base["codes"]
        self.scales = base["scales"]
        self.base_signs = base["signs_in"].astype(mx.float32)
        self.res_signs = hot["signs_in"].astype(mx.float32)
        self.vocab, self.dim = self.codes.shape[0], self.base_signs.size
        self.row_bytes, self.wpr = int(info["res_row_bytes"]), int(info["res_wpr"])
        limit = int(info["topk"])
        if head_topk is not None and (not isinstance(head_topk, int) or head_topk < 1):
            raise ValueError("head_topk must be a positive integer")
        self.topk = min(limit, self.DEFAULT_TOPK if head_topk is None else head_topk)
        self.lut1, self.lut3 = luts["rtr1"], luts["rtr3"]
        self.cap = cap
        self.tokens = self.hot_hits = self.lru_hits = self.disk_reads = 0
        self._lru = OrderedDict()
        self._capacity = max(0, cache_bytes // self.row_bytes)
        hot_ids = np.asarray(hot["hot_ids"], dtype=np.int32)
        self.hot_codes, self.hot_scales = hot["codes"], hot["scales"]
        if (
            not 1 <= limit <= self.vocab
            or self.dim % 128
            or self.codes.shape != (self.vocab, self.dim // 32)
            or self.scales.shape != (self.vocab,)
            or self.res_signs.size != self.dim
            or self.wpr != self.dim * 3 // 32
            or self.row_bytes < 4 * self.wpr + 2
            or self.hot_codes.shape != (hot_ids.size, self.wpr)
            or self.hot_scales.shape != (hot_ids.size,)
            or (hot_ids < 0).any()
            or (hot_ids >= self.vocab).any()
            or np.unique(hot_ids).size != hot_ids.size
        ):
            raise ValueError("invalid two-stage LM head layout")
        self.id_to_hot = np.full(self.vocab, -1, np.int32)
        self.id_to_hot[hot_ids] = np.arange(hot_ids.size, dtype=np.int32)
        self._record = np.dtype(
            {
                "names": ["codes", "scale"],
                "formats": [("<u4", self.wpr), "<f2"],
                "offsets": [0, self.wpr * 4],
                "itemsize": self.row_bytes,
            }
        )
        self.fd = self._open(root / info["res_file"], self.vocab * self.row_bytes)
        self.resident = resident or cache_bytes >= os.fstat(self.fd).st_size
        self.pread_bytes = self.pread_calls = 0
        if self.resident:
            # The disk table also contains every hot row. Keep just one copy.
            self._resident_rows = np.empty(self.vocab, dtype=self._record)
            _read_into(self.fd, self._resident_rows.ctypes.data, self._resident_rows.nbytes, 0)
            self._stage_raw = np.empty(self.topk, dtype=self._record)
        else:
            # All hot and cached rows share one index space for a single gather.
            self._hot_count = hot_ids.size
            self._capacity = min(self._capacity, self.vocab - self._hot_count)
            count = self._hot_count + self._capacity
            self._bank_codes = np.empty((count, self.wpr), dtype="<u4")
            self._bank_scales = np.empty(count, dtype="<f2")
            self._bank_codes[: self._hot_count] = np.asarray(self.hot_codes)
            self._bank_scales[: self._hot_count] = np.asarray(self.hot_scales)
            self._stripe_raw = np.empty((self.READERS, max(self.READ_WINDOW, self.row_bytes)), dtype=np.uint8)
            self._readers = self._files.enter_context(ThreadPoolExecutor(max_workers=self.READERS))
        self.coarse_stage = self.refine_stage = self._pending = None
        if fast_luts is not None and self.dim == 2304:
            base_item = {
                "fmt": "rtr1",
                "m": self.vocab,
                "codes": self.codes,
                "scales": self.scales,
                "signs_in": self.base_signs,
            }
            self.coarse_stage = DenseStage([base_item], self.dim, fast_luts)
            del self.codes, self.scales, self.base_signs
            stage = self.coarse_stage
            self.signs = mx.concatenate([stage.signs_in, self.res_signs[None]])
            stage.signs_in = self.signs[:1]
            # Keep DenseStage's end padding, and write directly into its evaluated buffers.
            item = {
                "fmt": "rtr3",
                "m": self.topk,
                "codes": np.zeros((self.topk, self.wpr), "<u4"),
                "scales": np.zeros(self.topk, "<f2"),
            }
            self.refine_stage = DenseStage([item], self.dim, fast_luts)
            self.stage_codes = self.refine_stage.codes[: self.topk * self.wpr].reshape(self.topk, self.wpr)
            self.stage_scales = self.refine_stage.scales
            pinned = (
                stage.codes,
                stage.scales,
                stage.levels,
                stage.dims,
                self.signs,
            )
            del self.res_signs
        else:
            self.stage_codes = mx.empty((self.topk, self.wpr), mx.uint32)
            self.stage_scales = mx.empty(self.topk, mx.float16)
            pinned = (
                self.codes,
                self.scales,
                self.base_signs,
                self.res_signs,
            )
        # MLX binds fewer than eight half values in Metal's constant address
        # space. Both refinement kernels require a device pointer.
        if self.topk < 8:
            self.stage_scales = mx.empty(8, mx.float16)
            if self.refine_stage is not None:
                self.refine_stage.scales = self.stage_scales
        hot_bytes = 0 if self.resident else self.hot_codes.nbytes + self.hot_scales.nbytes
        del self.hot_codes, self.hot_scales
        mx.eval(*pinned, self.stage_codes, self.stage_scales)
        self._codes_view = np.asarray(self.stage_codes)
        self._scales_view = np.asarray(self.stage_scales)
        self._codes_bytes = memoryview(self._codes_view).cast("B")
        self._scales_bytes = memoryview(self._scales_view).cast("B")
        self.pinned_bytes = sum(a.nbytes for a in pinned) + self.id_to_hot.nbytes + hot_bytes

    @property
    def rows(self):
        return self.vocab

    @property
    def cache_cur_bytes(self):
        if self.resident:
            return self._resident_rows.nbytes
        return self.row_bytes * len(self._lru)

    def _load_rows(self, stripe, groups):
        """One reusable read window per worker. Destination rows are disjoint."""
        window = self._stripe_raw[stripe]
        ptr = window.ctypes.data
        raw = memoryview(window)
        size, width = self.row_bytes, self.wpr * 4
        codes, scales = self._codes_bytes, self._scales_bytes
        total = 0
        for group in groups:
            first = group[0][0]
            length = (group[-1][0] - first + 1) * size
            _read_into(self.fd, ptr, length, first * size)
            total += length
            for token, i in group:
                off = (token - first) * size
                codes[i * width : (i + 1) * width] = raw[off : off + width]
                scales[2 * i : 2 * i + 2] = raw[off + width : off + width + 2]
        return total

    def _cold_rows(self, misses):
        # Only I/O is sorted. Gap rows never enter the LRU.
        window = max(1, self.READ_WINDOW // self.row_bytes)
        groups = []
        for entry in sorted(misses):
            if not groups or entry[0] - groups[-1][0][0] >= window:
                groups.append([])
            groups[-1].append(entry)
        n = min(self.READERS, len(groups))
        start = time.perf_counter()
        if n == 1:
            total = self._load_rows(0, groups)
        else:
            jobs = []
            try:
                for j in range(n):
                    jobs.append(self._readers.submit(self._load_rows, j, groups[j::n]))
                total = sum(job.result() for job in jobs)
            except BaseException:
                wait(jobs)
                raise
        self.read_seconds += time.perf_counter() - start
        self.pread_bytes += total
        self.pread_calls += len(groups)
        self.disk_reads += len(misses)
        self.bytes_read += self.row_bytes * len(misses)

    def _gather(self, ids):
        idx = self.id_to_hot[ids]
        cold = np.flatnonzero(idx < 0)
        self.hot_hits += len(ids) - len(cold)
        codes, scales = self._codes_view[: len(ids)], self._scales_view[: len(ids)]
        if self.resident:
            self.lru_hits += len(cold)
            records = self._stage_raw[: len(ids)]
            np.take(self._resident_rows, ids, out=records, mode="clip")
            codes[:], scales[:] = records["codes"], records["scale"]
        else:
            # Top-k IDs are distinct. Reserve in demand order, but only overwrite
            # recycled slots after gathering all earlier hits from their old contents.
            misses = []
            cache = self._lru
            for i, token in zip(cold.tolist(), ids[cold].tolist(), strict=True):
                slot = cache.get(token)
                if slot is not None:
                    idx[i] = slot
                    cache.move_to_end(token)
                    self.lru_hits += 1
                else:
                    misses.append((token, i))
                    if self._capacity:
                        if len(cache) == self._capacity:
                            _, slot = cache.popitem(last=False)
                        else:
                            slot = self._hot_count + len(cache)
                        cache[token] = slot
            if len(misses) < len(ids):
                np.take(self._bank_codes, idx, axis=0, out=codes, mode="clip")
                np.take(self._bank_scales, idx, out=scales, mode="clip")
            if misses:
                try:
                    self._cold_rows(misses)
                except BaseException:
                    cache.clear()  # never expose unfilled reservations on retry
                    raise
                if cache:
                    for token, i in misses:
                        slot = cache.get(token)
                        if slot is not None:
                            self._bank_codes[slot] = codes[i]
                            self._bank_scales[slot] = scales[i]
        return self.stage_codes[: len(ids)], self.stage_scales[: len(ids)]

    def __call__(self, h, delta_ord=None):
        x = h.reshape(-1, self.dim)
        if self.coarse_stage is not None:
            both = rht_in_2304_fast(x.astype(mx.float32), self.signs, n_signs=2, T=len(x))
            coarse = self.coarse_stage.matmul_rotated_f16(both[: len(x)], len(x))
            xr = both[len(x) :]
        else:
            coarse = trellis_matvec(
                rht_apply_in(x, self.base_signs),
                self.codes,
                self.scales,
                self.lut1,
                mx.zeros((len(x),), mx.uint32),
                self.vocab,
                self.dim,
                1,
                1,
                4096,
                0,
            )
            xr = rht_apply_in(x, self.res_signs)
        ids = mx.argpartition(-coarse, self.topk - 1, axis=-1)[:, : self.topk]
        # Force the last reader of the shared stage before overwriting it,
        # including when callers keep a lazy result from an earlier head call.
        mx.eval(ids, xr, self._pending)
        result = []
        for i, idx in enumerate(np.asarray(ids)):
            if i:
                mx.eval(self._pending)
            codes, _ = self._gather(idx)
            if self.refine_stage is not None:
                delta = self.refine_stage.matmul_rotated_f16(xr[i : i + 1], 1)
            else:
                delta = trellis_matvec(
                    xr[i],
                    codes,
                    self.stage_scales,
                    self.lut3,
                    mx.zeros(1, mx.uint32),
                    self.topk,
                    self.dim,
                    3,
                    1,
                    4096,
                    0,
                )
            self._pending = delta
            result.append(coarse[i].at[ids[i]].add(delta[0]))
        self.tokens += len(x)
        logits = mx.stack(result).reshape(*h.shape[:-1], self.vocab)
        return softcap(logits if delta_ord is None else logits + delta_ord.reshape(logits.shape), self.cap)


class _Slab(NamedTuple):
    gu_codes: mx.array
    gu_scales: mx.array
    dn_codes: mx.array
    dn_scales: mx.array


def _record_dtype(layout, hidden, inter, residual):
    # Exporters can describe the contiguous payload by field lengths, or
    # give explicit offsets (including optional alignment between fields).
    divisor = 16 if residual else 64
    fields = [
        ("<u4", (2 * inter, hidden // divisor)),
        ("<f2", 2 * inter),
        ("<u4", (hidden, inter // divisor)),
        ("<f2", hidden),
    ]
    offsets = []
    end = 0
    by_offset = layout.get("gu_codes") == 0
    for name, fmt in zip(_Slab._fields, fields):
        size = np.dtype(fmt).itemsize
        field = layout[name]
        if isinstance(field, dict):
            offset = field.get("offset", end)
            length = field.get("nbytes", field.get("bytes", size))
        elif isinstance(field, (list, tuple)):
            offset, length = field
        else:
            offset, length = (field, size) if by_offset else (end, field)
        if offset < end or size != length:
            raise ValueError(f"invalid expert {name} layout, expected {size} bytes")
        offsets.append(offset)
        end = offset + size
    return np.dtype(
        {"names": _Slab._fields, "formats": fields, "offsets": offsets, "itemsize": layout["record_bytes"]}
    )


class _ArenaPool:
    """One byte-accounted LRU. Four adjacent base slots can hold a residual.

    The last K base + K residual slots are slack for unadmitted requests and
    block rounding. They share the free lists, never the LRU byte allowance.
    """

    def __init__(self, sizes, budget, k, useful_units, resident=False, prefetch=False):
        if budget < 0:
            raise ValueError("negative expert cache size")
        self.sizes = sizes
        self.max_bytes = int(budget)
        self.cur_bytes = self.peak_bytes = self.evictions = 0
        self.unit = (max(sizes[0], (sizes[1] + 3) // 4) + 15) & ~15
        units = min(self.max_bytes // self.unit + 5 * k, useful_units)
        if resident:
            # Only residuals live in this arena. No buddy padding is needed.
            self.unit = sizes[1] // 4
            units = useful_units
        # Each cold prediction reserves up to a block, including the holes
        # beside a base that cannot move during promotion. Never lend this
        # extra space to the demand LRU.
        self.slack = 4 * (k + 2 * ((k + 3) // 4)) if prefetch and not resident else 0
        self.arena = mx.empty((units + self.slack) * (self.unit // 4), mx.uint32)
        mx.eval(self.arena)
        self.demand_units = units
        self.data = memoryview(self.arena).cast("B")
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.data))
        if resident:
            return
        units += self.slack
        self.free_units = units
        self.free_blocks = set(range(0, units - 3, 4))
        # A partial block is indexed by its free-bit mask. Fill the fullest
        # partial first, and compact the emptiest when we need a whole block.
        self.partial = {}
        self.by_free = [set() for _ in range(4)]
        self.tail = units & ~3
        if units % 4:
            self._mark(self.tail, (1 << (units % 4)) - 1)
        self.owner = [None] * units
        self.slots = {}
        self.lru = OrderedDict()
        self.transient = []

    def _mark(self, block, mask):
        old = self.partial.pop(block, 0)
        if old:
            self.by_free[old.bit_count()].remove(block)
        if mask == 15:
            self.free_blocks.add(block)
        elif mask:
            self.partial[block] = mask
            self.by_free[mask.bit_count()].add(block)

    def _base(self):
        for count in (1, 2, 3):
            if self.by_free[count]:
                block = next(iter(self.by_free[count]))
                mask = self.partial[block]
                bit = mask & -mask
                self._mark(block, mask ^ bit)
                return block + bit.bit_length() - 1
        block = self.free_blocks.pop()
        self._mark(block, 14)
        return block

    def _residual(self, ready):
        if self.free_blocks:
            return self.free_blocks.pop()
        # At least four units are free. Exclude the short tail as a donor.
        # Promoted records must keep their addresses, including during compaction.
        protected = {self.slots[key] & ~3 for key in ready if not key[0]}
        block = next(b for n in (3, 2, 1) for b in self.by_free[n] if b != self.tail and b not in protected)
        self._mark(block, 0)
        size = self.sizes[0]
        for old in range(block, block + 4):
            key = self.owner[old]
            if key is not None:
                new = self._base()
                src, dst = old * self.unit, new * self.unit
                self.data[dst : dst + size] = self.data[src : src + size]
                self.owner[old] = None
                self.owner[new] = key
                self.slots[key] = new
        return block

    def _release(self, key):
        pos = self.slots.pop(key)
        if key[0]:
            self.free_units += 4
            self.free_blocks.add(pos)
        else:
            self.free_units += 1
            self.owner[pos] = None
            block = pos & ~3
            self._mark(block, self.partial.get(block, 0) | (1 << (pos % 4)))

    def reserve_prefetch(self, keys):
        """Take only free blocks. Never relocate a slot or change LRU order."""
        reserved = []
        for key in keys:
            # Charge a whole slack block even for a base. Its other three
            # subslots may be unavailable for compaction while it is protected.
            if 4 * len(reserved) >= self.slack:
                break
            if key in self.slots:
                continue
            if key[0]:
                if not self.free_blocks:
                    continue
                pos = self.free_blocks.pop()
                self.free_units -= 4
            else:
                pos = self._base()
                self.owner[pos] = key
                self.free_units -= 1
            self.slots[key] = pos
            reserved.append(key)
        return reserved

    def reserve(self, keys, ready=()):
        """Protect all sibling hits before any eviction. Resolve offsets only after compaction."""
        for key in self.transient:
            self._release(key)
        self.transient.clear()
        free = self.free_units - self.slack
        if ready:
            free += sum(4 if key[0] else 1 for key in ready)
        hits = 0
        for key in keys:
            if key in self.lru:
                self.lru.move_to_end(key)
                hits += 1
        if hits == len(keys):
            return ()
        siblings = set(keys) if self.max_bytes else ()
        misses = []
        for key in keys:
            if key in self.lru:
                self.lru.move_to_end(key)
                continue
            if key in self.slots and key not in ready:
                continue  # repeated transient in a prefill chunk
            size = self.sizes[key[0]]
            need = 4 if key[0] else 1
            while self.lru and (
                free < need or (size <= self.max_bytes and self.cur_bytes + size > self.max_bytes)
            ):
                oldest = next(iter(self.lru))
                if oldest in siblings:
                    break
                self.lru.popitem(last=False)
                self.cur_bytes -= self.sizes[oldest[0]]
                self.evictions += 1
                self._release(oldest)
                free += 4 if oldest[0] else 1
            if free < need:
                raise ValueError("expert batch exceeds arena capacity")
            if self.cur_bytes + size <= self.max_bytes:
                self.lru[key] = None
                self.cur_bytes += size
                self.peak_bytes = max(self.cur_bytes, self.peak_bytes)
            else:
                self.transient.append(key)
            free -= need
            if key in ready:
                continue  # promote in place, in the same order as a demand read
            self.free_units -= need
            pos = self._residual(ready) if key[0] else self._base()
            self.slots[key] = pos
            if not key[0]:
                self.owner[pos] = key
            misses.append(key)
        return misses

    def discard(self, keys):
        for key in keys:
            if key in self.lru:
                del self.lru[key]
                self.cur_bytes -= self.sizes[key[0]]
            else:
                self.transient.remove(key)
            self._release(key)


try:
    _pread_into = ctypes.CDLL(None, use_errno=True).pread
    _pread_into.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64)
    _pread_into.restype = ctypes.c_ssize_t
except (OSError, AttributeError):
    _pread_into = None


def _read_into(fd, address, size, offset):
    """Read exactly one record. CDLL releases the GIL while the SSD is busy."""
    while size:
        if _pread_into is None:
            raw = os.pread(fd, size, offset)
            n = len(raw)
            memoryview((ctypes.c_ubyte * n).from_address(address)).cast("B")[:] = raw
        else:
            n = _pread_into(fd, address, size, offset)
            if n < 0:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                raise OSError(err, os.strerror(err))
        if not n:
            raise EOFError(f"short expert read at byte {offset}")
        address += n
        offset += n
        size -= n


class StackedConditionalStore(_Records):
    """One cross-layer LRU for both record types, separate resident base slabs."""

    def __init__(self, directory, info, cfg, hot_fraction=0.25, cache_bytes=1_000_000_000, prefetch=False):
        super().__init__()
        energy = np.asarray(info["expert_energy"], dtype=np.float64)
        layers, experts = cfg.num_hidden_layers, cfg.n_routed_experts
        if (
            energy.shape != (layers, experts)
            or not np.isfinite(energy).all()
            or not 0 <= hot_fraction <= 1
            or cfg.hidden_size % 128
            or cfg.intermediate_size % 128
            or info["base_fmt"] != "rtr0p5"
            or info["res_fmt"] != "rtr2"
        ):
            raise ValueError("invalid expert configuration")
        self.dtypes = [
            _record_dtype(info[f"{part}_layout"], cfg.hidden_size, cfg.intermediate_size, part == "res")
            for part in ("base", "res")
        ]
        count = round(hot_fraction * energy.size)
        self.sizes = tuple(dt.itemsize for dt in self.dtypes)
        self.resident = (
            count == energy.size
            and self.sizes[1] * energy.size <= min(cache_bytes, 2**34)
            and self.sizes[1] % 16 == 0
        )
        self._expansions = []
        self.prefetch_enabled = bool(prefetch and not self.resident)
        self._pending = None
        self.prefetch_hits = self.prefetch_wasted = self.prefetch_base_wasted = 0
        self.prefetch_bytes = 0
        self.prefetch_wait_seconds = self.prefetch_seconds = 0.0
        self.pool = _ArenaPool(
            self.sizes,
            cache_bytes,
            cfg.num_experts_per_tok,
            5 * energy.size - count,
            self.resident,
            self.prefetch_enabled,
        )
        self.cache_limit = self.pool.max_bytes
        self.offsets = {
            side: tuple(dt.fields[side + field][1] for dt in self.dtypes for field in ("_codes", "_scales"))
            for side in ("gu", "dn")
        }
        self.reader_count = max(1, int(os.getenv("LAMQ_STACKED_READERS", "4")))
        end = self.offsets["dn"][1] + self.dtypes[0].fields["dn_scales"][0].itemsize
        self.pin_stride = min(self.sizes[0], (end + 15) & ~15)
        if self.pin_stride % 4:
            raise ValueError("pinned expert records must be word aligned")
        hot = np.zeros(energy.size, dtype=bool)
        hot[np.argsort(-energy.ravel(), kind="stable")[:count]] = True
        self.hot = hot.reshape(energy.shape)
        self.id_to_hot = np.full(energy.shape, -1, dtype=np.int32)
        self.pinned = {}
        self.pinned_bytes = 0
        self.base_pinned_hits = self.base_lru_hits = self.base_disk_reads = 0
        self.res_lru_hits = self.res_disk_reads = 0
        self.expanded = self.token_visits = 0
        self.fds = {}
        if sorted(a["layer_idx"] for a in info["layers"]) != list(range(layers)):
            raise ValueError("expert layers must cover every physical layer once")
        for layer in info["layers"]:
            i = layer["layer_idx"]
            for kind, name in enumerate(("base_file", "res_file")):
                self.fds[kind, i] = self._open(
                    Path(directory) / layer[name], experts * self.dtypes[kind].itemsize
                )
            ids = np.flatnonzero(self.hot[i])
            if ids.size:
                self.id_to_hot[i, ids] = np.arange(ids.size, dtype=np.int32)
                size = self.sizes[0]
                data = mx.empty((ids.size, size), mx.uint8)
                mx.eval(data)
                ptr = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(data)))
                for j, eid in enumerate(ids.tolist()):
                    _read_into(self.fds[0, i], ptr + j * size, size, eid * size)
                # Strip only trailing disk padding, keeping all field offsets unchanged.
                compact = mx.contiguous(data[:, : self.pin_stride]).view(mx.uint32).reshape(-1)
                mx.eval(compact)
                self.pinned[i] = compact
                self.pinned_bytes += compact.nbytes
                del data
        # Decode supplies Python integer IDs. Reuse the same keys for demand,
        # prediction and lookup instead of rebuilding tuples on each visit.
        self._keys = (
            [
                [
                    (int(index), (0, layer, eid) if index < 0 else None, (1, layer, eid))
                    for eid, index in enumerate(row)
                ]
                for layer, row in enumerate(self.id_to_hot.tolist())
            ]
            if not self.resident
            else ()
        )
        self._readers = self._files.enter_context(ThreadPoolExecutor(max_workers=self.reader_count))
        if self.resident:
            self._preload_residuals(layers, experts)
        self.arena_u32 = self.pool.arena
        self._desc_type = (
            np.uint64 if max(self.arena_u32.size, experts * self.sizes[0] // 4) >= 2**32 else np.uint32
        )

        self._desc_buffers = []
        if not self.resident:
            dtype = mx.uint64 if self._desc_type == np.uint64 else mx.uint32
            for _ in range(2):
                desc = mx.empty((cfg.num_experts_per_tok, 4), dtype)
                mx.eval(desc)
                self._desc_buffers.append((desc, np.asarray(desc)))
            self._desc_index = 0

    @property
    def cache_cur_bytes(self):
        return self.pool.cur_bytes

    @property
    def cache_peak_bytes(self):
        return self.pool.peak_bytes

    @property
    def mean_expanded(self):
        return self.expanded / max(1, self.token_visits)

    def _preload_residuals(self, layers, experts):
        # Each file owns one disjoint region. Join before any Metal submission.
        stride = experts * self.sizes[1]

        def load(i):
            _read_into(self.fds[1, i], self.pool.address + i * stride, stride, 0)

        list(self._readers.map(load, range(layers)))
        self.pool.cur_bytes = self.pool.peak_bytes = layers * stride

    def close(self):
        try:
            if getattr(self, "_pending", None):
                self.finish_prefetch()
        finally:
            super().close()

    def finish_token(self):
        if self._pending:
            self.finish_prefetch()
        # All these masks were written by the router kernels in the evaluated
        # graph. Counting them here does not introduce any layer-level fences.
        if self._expansions:
            total = sum(sum(memoryview(mask).cast("B")) for mask in self._expansions)
            self.expanded += total
            self.res_lru_hits += total
            self._expansions.clear()

    @staticmethod
    def _read_stripe(tasks):
        for task in tasks:
            _read_into(*task)
        return time.perf_counter()

    def _submit(self, keys, *, background):
        # Only immutable file/offset/address tuples escape to the workers.
        tasks = []
        for key in keys:
            kind, layer, eid = key
            size = self.sizes[kind]
            ptr = self.pool.address + self.pool.slots[key] * self.pool.unit
            tasks.append((self.fds[kind, layer], ptr, size, eid * size))
        n = min(len(tasks), self.reader_count)
        if not background and n == 1:
            self._read_stripe(tasks)
            return ()
        if len(tasks) == n:
            stripes = [(task,) for task in tasks]
        else:
            stripes = [[] for _ in range(n)]
            totals = [0] * n
            for task in sorted(tasks, key=lambda t: -t[2]):
                j = totals.index(min(totals))
                stripes[j].append(task)
                totals[j] += task[2]
        jobs = []
        try:
            for stripe in stripes:
                jobs.append(self._readers.submit(self._read_stripe, stripe))
        except BaseException:
            wait(jobs)
            raise
        return jobs

    @staticmethod
    def _join(jobs):
        try:
            return max(job.result() for job in jobs)
        except BaseException:
            wait(jobs)  # don't recycle a destination while another worker still writes
            raise

    def _charge(self, keys, *, speculative=False):
        res = sum(key[0] for key in keys)
        base = len(keys) - res
        self.base_disk_reads += base
        self.res_disk_reads += res
        size = base * self.sizes[0] + res * self.sizes[1]
        self.bytes_read += size
        if speculative:
            self.prefetch_bytes += size
        return base, res

    def start_prefetch(self, layer, ids, expand):
        if not self.prefetch_enabled:
            return
        if self._pending:
            raise RuntimeError("previous prefetch has not been joined")
        lookup, slots = self._keys[layer], self.pool.slots
        keys = []
        for eid, enabled in zip(ids, expand, strict=True):
            res = lookup[eid][2]
            if enabled and res not in slots:
                keys.append(res)
        for eid in ids:
            base = lookup[eid][1]
            if base and base not in slots:
                keys.append(base)
        if not keys:
            return
        reserved = self.pool.reserve_prefetch(keys)
        if reserved:
            start = time.perf_counter()
            try:
                jobs = self._submit(reserved, background=True)
            except BaseException:
                for key in reserved:
                    self.pool._release(key)
                raise
            self._pending = (reserved, jobs, start)

    def finish_prefetch(self, requested=()):
        if not self._pending:
            return ()
        reserved, jobs, start = self._pending
        self._pending = None
        join = time.perf_counter()
        try:
            end = self._join(jobs)
        except BaseException:
            for key in reserved:
                self.pool._release(key)
            raise
        # A completed future incurs no exposed wait. Otherwise include the
        # wakeup that returns control to the requesting thread.
        if end > join:
            end = time.perf_counter()
        tail = max(0.0, end - join)
        self.prefetch_seconds += end - start
        self.prefetch_wait_seconds += tail
        self.read_seconds += tail
        self._charge(reserved, speculative=True)
        ready = set()
        for key in reserved:
            if key in requested:
                ready.add(key)
            else:
                self.pool._release(key)
                self.prefetch_base_wasted += 1 - key[0]
        self.prefetch_hits += len(ready)
        self.prefetch_wasted += len(reserved) - len(ready)
        return ready

    def _request(self, keys):
        ready = self.finish_prefetch(keys) if self._pending else ()
        misses = self.pool.reserve(keys, ready)
        nb = sum(1 for key in keys if not key[0])
        rb = rr = 0
        if misses:
            start = time.perf_counter()
            try:
                jobs = self._submit(misses, background=False)
                if jobs:
                    self._join(jobs)
            except BaseException:
                self.pool.discard(misses)
                raise
            self.read_seconds += time.perf_counter() - start
            rb, rr = self._charge(misses)
        if ready:
            pref_res = sum(key[0] for key in ready)
            rb += len(ready) - pref_res
            rr += pref_res
        self.base_lru_hits += nb - rb
        self.res_lru_hits += len(keys) - nb - rr

    def descriptors(self, layer, ids, mask):
        """Return (base in arena, base offset, expand, residual offset) per routed slot."""
        if self.resident:
            # Direct calls to the generic MoE can still use the fixed mapping.
            self.token_visits += len(ids)
            self.base_pinned_hits += ids.size
            expanded = int(mask.sum())
            self.expanded += expanded
            self.res_lru_hits += expanded
            desc = np.empty((ids.size, 4), self._desc_type)
            desc[:, 0] = 0
            desc[:, 1] = ids.ravel() * (self.pin_stride // 4)
            desc[:, 2] = mask.ravel()
            desc[:, 3] = (layer * self.hot.shape[1] + ids.ravel()) * (self.sizes[1] // 4)
            return self.pinned[layer], self.arena_u32, mx.array(desc)
        return self._stream_descriptors(layer, ids.ravel().tolist(), mask.ravel().tolist(), len(ids))

    def _stream_descriptors(self, layer, eids, enabled, visits):
        lookup = self._keys[layer]
        keys = []
        for eid, expand in zip(eids, enabled, strict=True):
            _, base, res = lookup[eid]
            if base:
                keys.append(base)
            if expand:
                keys.append(res)
        self._request(keys)
        self.token_visits += visits
        expanded = sum(enabled)
        self.expanded += expanded
        self.base_pinned_hits += len(eids) + expanded - len(keys)
        slots, stride, pin = self.pool.slots, self.pool.unit // 4, self.pin_stride // 4
        # The caller fenced the previous reader via its dependent router.
        # Prefill chunks can exceed a decode buffer and own their descriptors.
        buf, desc = self._desc_buffers[self._desc_index]
        if len(eids) == len(desc):
            self._desc_index ^= 1
        else:
            buf = None
            desc = np.empty((len(eids), 4), dtype=self._desc_type)
        for i, eid in enumerate(eids):
            index, base, res = lookup[eid]
            desc[i] = (
                index < 0,
                slots[base] * stride if base else index * pin,
                enabled[i],
                slots[res] * stride if enabled[i] else 0,
            )
        return (
            self.pinned.get(layer, self.arena_u32),
            self.arena_u32,
            buf if buf is not None else mx.array(desc),
        )

    def fetch(self, kind, layer, eid):
        """Standalone callers own a stable snapshot, independent of later arena reuse."""
        if kind not in (0, 1) or not 0 <= layer < len(self.hot) or not 0 <= eid < self.hot.shape[1]:
            raise ValueError("invalid expert key")
        key = (kind, layer, eid)
        if not kind and self.hot[layer, eid]:
            self.base_pinned_hits += 1
            data = memoryview(self.pinned[layer]).cast("B")
            offset = int(self.id_to_hot[layer, eid]) * self.pin_stride
        elif self.resident:
            self.res_lru_hits += 1
            data = self.pool.data
            offset = (layer * self.hot.shape[1] + eid) * self.sizes[1]
        else:
            self._request([key])
            offset = self.pool.slots[key] * self.pool.unit
            data = self.pool.data
        return _Slab(
            *(
                mx.array(
                    np.frombuffer(
                        data, dt.base, count=dt.itemsize // dt.base.itemsize, offset=offset + start
                    ).reshape(dt.shape)
                )
                for dt, start in (self.dtypes[kind].fields[f] for f in _Slab._fields)
            )
        )


def expand_mask(weights, kind, value):
    """Input weights are sorted, unbiased and already scaled by route_scale."""
    rank = mx.arange(weights.shape[-1])
    if kind == "threshold":
        return weights > value
    if kind == "energy":
        e2 = weights * weights
        target = value * mx.sum(e2, axis=-1, keepdims=True)
        count = 1 + mx.sum(mx.cumsum(e2, axis=-1) < target, axis=-1, keepdims=True)
        return rank < mx.minimum(6, count)
    if kind in ("fixed", "base_only"):
        return mx.broadcast_to(rank < (int(value) if kind == "fixed" else 0), weights.shape)
    raise ValueError(f"unknown gate {kind}")


# Two experts fit the four FP16 projections in 64 MB, even if both expand.
_MATRIX_BATCH = 2


class StackedConditionalMoE:
    """Route once. Both sides of the activation use the same expanded slots."""

    def __init__(self, layer_idx, cfg, store, steering, luts, gate_kind="energy", gate_value=0.90):
        self.layer, self.cfg, self.store = layer_idx, cfg, store
        self.k = cfg.num_experts_per_tok
        self.lookahead = {}
        self.luts = (
            luts["rtr0p5"],
            luts["rtr2_g2"] if "rtr2_g2" in luts else build_rtr_multitable(luts["rtr2"], 2, 2),
        )
        prefix = f"model.layers.{layer_idx}.mlp.gate."
        self.router = steering[prefix + "weight"].astype(mx.float32)
        self.bias = steering[prefix + "e_score_correction_bias"].astype(mx.float32)
        self.signs = {}
        for kind, part in enumerate(("base", "res")):
            for side in ("gu", "dn"):
                signs = steering[f"experts_{part}_{side}_signs_in"]
                if signs.ndim == 2:
                    signs = signs[layer_idx]
                self.signs[kind, side] = signs.astype(mx.float32)
        self.gu_signs_in = self.signs[0, "gu"]
        g, u = cfg.mlp_gate_softcap, cfg.mlp_up_softcap
        self.caps = mx.array([g, 1 / g, u, 1 / u], mx.float32)
        self.set_gate(gate_kind, gate_value)

    def set_gate(self, kind, value):
        self.gate_kind, self.gate_value = kind, value
        self.base_only = kind == "base_only" or (kind == "fixed" and value == 0)
        mode = {"threshold": 0, "energy": 1, "fixed": 2, "base_only": 2}[kind]
        values = [self.cfg.route_scale, mode, 0 if kind == "base_only" else value]
        if self.store.resident:
            values.extend(
                [self.store.pin_stride // 4, self.store.sizes[1] // 4, self.layer * self.cfg.n_routed_experts]
            )
        self.params = mx.array(values, mx.float32)

    def _scores(self, flat):
        if len(flat) == 1:
            return flat @ self.router.T
        # Use batched matrix-vector products. On M5 the equivalent matrix
        # product rounds FP32 inputs to TF32 and can change the chosen experts.
        return batched_matvec(flat, self.router)

    def route(self, flat):
        scores = mx.sigmoid(self._scores(flat.astype(mx.float32)))
        ids = mx.argsort(-(scores + self.bias), axis=-1)[:, : self.k]
        raw = mx.take_along_axis(scores, ids, axis=-1)
        weights = raw / (mx.sum(raw, axis=-1, keepdims=True) + 1e-20) * self.cfg.route_scale
        order = mx.argsort(-weights, axis=-1)
        weights = mx.take_along_axis(weights, order, axis=-1)
        ids = mx.take_along_axis(ids, order, axis=-1)
        return ids, weights, expand_mask(weights, self.gate_kind, self.gate_value)

    def _grouped(self, ids, expand, xb, xr, *, fast, tree=False):
        store = self.store
        routes, masks = np.asarray(ids), np.asarray(expand)
        hot = store.hot[self.layer]
        units = store.pool.demand_units
        if store.resident:
            pin, arena, full = store.descriptors(self.layer, routes, masks)
            units = 5 * len(hot)
        else:
            store.token_visits += len(ids)
        pieces, indices = [], []
        pipeline = store.prefetch_enabled and fast and not tree and len(ids) >= 64
        if pipeline:
            units = min(units, store.pool.slack)
        batches = list(expert_batches(routes, masks, hot, units))
        for group, (eids, needs, pairs, rows) in enumerate(batches):
            counts = np.bincount(rows)
            starts = np.cumsum(counts) - counts
            expanded = masks.ravel()[pairs]
            if store.resident:
                desc = full[mx.array(pairs[starts])]
            else:
                pin, arena, desc = store._stream_descriptors(self.layer, eids, needs, 0)
                if pipeline and group + 1 < len(batches):
                    store.start_prefetch(self.layer, *batches[group + 1][:2])
                # Reuse within a reservation counts as a hit.
                pinned = int(hot[eids][rows].sum() - hot[eids].sum())
                extra = int(expanded.sum()) - sum(needs)
                store.base_pinned_hits += pinned
                store.base_lru_hits += len(pairs) - len(eids) - pinned
                store.expanded += extra
                store.res_lru_hits += extra

            large = (counts >= GEMM_MIN_PAIRS) & (len(ids) >= GEMM_MIN_TOKENS and not tree)
            tail = np.flatnonzero(~large[rows])
            first = len(pieces)
            for start in range(0, len(tail), PAIR_CHUNK):
                sl = tail[start : start + PAIR_CHUNK]
                ix = pairs[sl]
                tok = mx.array(ix // self.k)
                sub = desc[mx.array(rows[sl])]
                sub[:, 2] = mx.array(expanded[sl])
                pieces.append(self._project(xb[tok], xr[tok], (pin, arena, sub), fast, x_div=1))
                indices.append(ix)
            if not large.any():
                mx.eval(*pieces[first:])
                continue

            n_exp = np.bincount(rows[expanded], minlength=len(eids))
            if fast and _has_mpp():
                # Most experts fit one matrix tile. Limit a launch to 1,024
                # pairs and keep the decoded weights in threadgroup memory.
                for tile in (64, 128):
                    batch = np.flatnonzero(large & (counts <= tile))
                    large[batch] = False
                    for start in range(0, len(batch), 1024 // tile):
                        selected = batch[start:start + 1024 // tile]
                        sizes = counts[selected]
                        units = np.stack((selected, sizes.cumsum() - sizes, sizes, n_exp[selected]), axis=1)
                        ix = np.concatenate([pairs[starts[e]:starts[e] + counts[e]] for e in selected])
                        tok = mx.array(ix // self.k)
                        args = pin, arena, desc, *self.luts, mx.array(units.astype(np.uint32)), tile
                        gu = stacked_moe_matmul(xb[tok], xr[tok], *args, 2 * self.cfg.intermediate_size,
                                                store.offsets["gu"])
                        dn = stacked_moe_matmul(*self._activate(gu, True), *args, self.cfg.hidden_size,
                                                store.offsets["dn"])
                        mx.async_eval(dn)
                        pieces.append(dn)
                        indices.append(ix)

            # Decode wider matrices once across all token tiles. Independent
            # shapes keep the arithmetic stable across arena sizes.
            flush = _MATRIX_BATCH if fast and _has_mpp() else 1
            for j, e in enumerate(np.flatnonzero(large)):
                ix = pairs[starts[e]:starts[e] + counts[e]]
                tok = mx.array(ix // self.k)
                dn = self._matmul(xb[tok], xr[tok], (pin, arena, desc[e:e + 1]), int(n_exp[e]), fast)
                indices.append(ix)
                pieces.append(dn)
                if (j + 1) % flush == 0:
                    mx.eval(*pieces[-flush:])
            mx.eval(*pieces[first:])
        # One gather restores router order without repeatedly copying a full [T*k, H] array.
        inverse = np.empty(routes.size, dtype=np.int32)
        inverse[np.concatenate(indices)] = np.arange(routes.size, dtype=np.int32)
        return mx.concatenate(pieces)[mx.array(inverse)]

    def _matmul(self, xb, xr, packed, expanded, fast):
        pin, arena, desc = packed
        mpp = fast and _has_mpp()
        if mpp:
            tile = 64
            starts = np.arange(0, len(xb), tile)
            units = mx.array(np.stack((np.zeros_like(starts), starts, np.minimum(tile, len(xb) - starts),
                                       np.clip(expanded - starts, 0, tile)), axis=1).astype(np.uint32))

        def project(side, x, r, m):
            offsets = self.store.offsets[side]
            n = x.shape[-1]

            def decode(index):
                return decode_expert_f16(pin, arena, desc, self.luts[index], m, n, offsets, index == 1, scaled=False)

            def multiply(inputs, weight, scales):
                # Preserve the FP32 accumulator through the row scale, as
                # in the Metal tensor kernel. Half values fit exactly in TF32.
                w = weight.astype(mx.float32).T
                if inputs.dtype == mx.float16:
                    return (inputs.astype(mx.float32) @ w) * scales
                # FP32 rotations can lose enough precision in TF32 to flip
                # routing decisions. Two half-precision parts retain the low bits.
                hi = inputs.astype(mx.float16).astype(mx.float32)
                lo = (inputs - hi).astype(mx.float16).astype(mx.float32)
                return (hi @ w + lo @ w) * scales

            base = decode(0)
            res = decode(1) if expanded else base
            if mpp:
                return stacked_moe_matmul(x, r, *packed, base[0], res[0], units, tile, m, offsets, decoded=True)
            y = multiply(x, *base)
            if expanded:
                z = multiply(r[:expanded], *res)
                if expanded == len(x):
                    return y + z
                y = mx.concatenate((y[:expanded] + z, y[expanded:]))
            return y

        gu = project("gu", xb, xr, 2 * self.cfg.intermediate_size)
        return project("dn", *self._activate(gu, fast), self.cfg.hidden_size)

    def _project(self, xb, xr, packed, fast, x_div=None):
        store, cfg = self.store, self.cfg
        gu = stacked_moe_matvec(
            xb, xr, *packed, *self.luts, 2 * cfg.intermediate_size, store.offsets["gu"], x_div or self.k
        )
        mid = self._activate(gu, fast)
        return stacked_moe_matvec(*mid, *packed, *self.luts, cfg.hidden_size, store.offsets["dn"])

    def _activate(self, gu, fast):
        cfg = self.cfg
        if fast and self.base_only:
            # No slot can read the residual input. Use the release single-sign
            # activation and pass its result in both argument positions.
            act = swiglu_rht_1152_fast(gu, self.signs[0, "dn"], cfg.mlp_gate_softcap, cfg.mlp_up_softcap)
            mid = (act, act)
        elif fast:
            mid = dual_swiglu_rht(gu, self.signs[0, "dn"], self.signs[1, "dn"], self.caps)
        else:
            act = softcapped_swiglu(gu, cfg.mlp_gate_softcap, cfg.mlp_up_softcap)
            mid = [rht_apply_in(act, self.signs[k, "dn"]) for k in (0, 1)]
        return mid

    def forward_fast_fused_prerot(self, h, xb, residual, conv, cache, cache_slot, T, tree_lag=None):
        flat = h.astype(mx.float32)
        store = self.store
        target = self.lookahead.get(cache_slot) if T == 1 else None
        ahead = (flat @ target[1].T, target[2]) if target is not None else None
        grouped = T >= GEMM_MIN_TOKENS and tree_lag is None
        ids, weights, expand = route_top8(
            self._scores(flat), self.bias, self.params, store.resident and not grouped, lookahead=ahead
        )
        if grouped or not store.resident:
            # This single fence also retires all readers of the previous
            # visit's slots. The residual rotation can stay lazy until MoE.
            mx.eval(ids, expand)
        # Match the single-token reduction order before rounding to FP16.
        xr = xb if self.base_only else rht_in_2304_fast(flat, self.signs[1, "gu"], T=T, match_decode=True)
        prev = cache.get_conv_prev(cache_slot, 3, 2304)
        if grouped or (T > 1 and not store.resident):
            dn = self._grouped(ids, expand, xb, xr, fast=True, tree=tree_lag is not None)
        elif store.resident:
            store.token_visits += T
            store.base_pinned_hits += self.k * T
            store._expansions.append(expand)
            dn = self._project(xb, xr, (store.pinned[self.layer], store.arena_u32, ids), True)
        else:
            routes = memoryview(ids).tolist()
            masks = memoryview(expand).tolist()
            packed = store._stream_descriptors(self.layer, routes[0], masks[0], 1)
            if target is not None:
                store.start_prefetch(target[0], routes[1], masks[1])
                weights = weights[:1]
            dn = self._project(xb, xr, packed, True)
        out, new_prev, raw = moe_wsum_sconv4_res_fused(
            dn, weights, prev, conv, residual, T, tree_lag=tree_lag
        )
        cache.set_conv_after(cache_slot, 3, prev, raw, new_prev)
        if T == 1 and not store.resident:
            # Run this visit's experts while Python builds the next attention
            # graph. Only the next router waits for completion.
            mx.async_eval(out)
        return out

    def __call__(self, hidden_states):
        x = hidden_states.reshape(-1, self.cfg.hidden_size)
        ids, weights, expand = self.route(x)
        mx.eval(ids, weights, expand)
        xb, xr = (rht_apply_in(x, self.signs[k, "gu"]) for k in (0, 1))
        if len(x) >= GEMM_MIN_TOKENS or (len(x) > 1 and not self.store.resident):
            dn = self._grouped(ids, expand, xb, xr, fast=False)
        else:
            packed = self.store.descriptors(self.layer, np.asarray(ids), np.asarray(expand))
            dn = self._project(xb, xr, packed, False)
        result = mx.sum(dn.reshape(len(x), self.k, -1) * weights[..., None], axis=1)
        mx.eval(result)
        return result.reshape(hidden_states.shape)
