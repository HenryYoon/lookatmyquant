"""Cross-layer expert storage. Keys are (0=base or 1=residual, layer, expert)."""

from __future__ import annotations

import ctypes
import errno
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_pread = ctypes.CDLL(None, use_errno=True).pread
_pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_pread.restype = ctypes.c_ssize_t


def _read_into(fd, address, size, offset):
    calls = 0
    while size:
        n = _pread(fd, address, size, offset)
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if not n:
            raise EOFError(f"short record at byte {offset}")
        calls += 1
        address += n
        size -= n
        offset += n
    return calls


def _read_stripe(tasks):
    return sum(_read_into(*task) for task in tasks)


def _layout(layout, h, d, kind):
    end, offsets = 0, []
    for side, rows, cols in (("gu", 2 * d, h), ("dn", h, d)):
        for field, size, align in (
            ("codes", rows * cols // (4 if kind else 16), 4),
            ("scales", rows * 2, 2),
        ):
            f = layout[f"{side}_{field}"]
            if isinstance(f, dict):
                off, length = (
                    f.get("offset", end),
                    f.get("nbytes", f.get("bytes", size)),
                )
            elif isinstance(f, (list, tuple)):
                off, length = f
            else:
                off, length = (f, size) if layout["gu_codes"] == 0 else (end, f)
            if length != size or off < end or off % align:
                raise ValueError(f"invalid {side}_{field} layout")
            offsets.append(off)
            end = off + size
    size = layout["record_bytes"]
    if size < end or size % 4:
        raise ValueError("invalid record size")
    return size, offsets


def _empty(words, device, pinned=False, alignment=0):
    """Use an aligned view for Linux O_DIRECT, including small host allocations."""
    a = torch.empty(
        words + alignment // 4, dtype=torch.int32, device=device, pin_memory=pinned
    )
    start = (-a.data_ptr() % alignment) // 4 if alignment else 0
    return a[start : start + words]


class _Buddy:
    """Four base subslots per block. Only demanded keys count against the LRU."""

    def __init__(
        self, sizes, budget, k, useful, device, prefetch, pinned=False, alignment=0
    ):
        self.sizes = sizes
        self.unit = (max(sizes[0], (sizes[1] + 3) // 4) + 15) & ~15
        self.limit = budget
        self.units = min(budget // self.unit, useful)
        # One live visit plus an independent prediction. A predicted residual
        # needs a whole block, even if all partial blocks are protected.
        self.slack = 4 * (k + (k + 3) // 4) if prefetch else 0
        blocks = (self.units + 5 * k + self.slack + 3) // 4
        # Each block holds four unit-sized byte ranges, or unit int32 words.
        self.data = _empty(blocks * self.unit, device, pinned, alignment)
        self.free = [set() for _ in range(5)]
        self.free[4].update(range(0, 4 * blocks, 4))
        self.masks = [15] * blocks
        self.owners = [None] * (4 * blocks)
        self.slots = {}
        self.lru = OrderedDict()
        self.transient = set()
        self.used = self.used_units = self.evictions = self.moves = 0

    def _mark(self, block, mask):
        i = block // 4
        self.free[self.masks[i].bit_count()].discard(block)
        if mask:
            self.free[mask.bit_count()].add(block)
        self.masks[i] = mask

    def _base(self, key):
        block = next(next(iter(s)) for s in self.free[1:] if s)
        mask = self.masks[block // 4]
        bit = mask & -mask
        self._mark(block, mask ^ bit)
        pos = block + bit.bit_length() - 1
        self.owners[pos] = key
        self.slots[key] = pos

    def _allocate(self, key, fixed=()):
        if not key[0]:
            self._base(key)
            return
        if self.free[4]:
            block = next(iter(self.free[4]))
            self._mark(block, 0)
        else:
            # Relocate only base records. All offsets are resolved *after*
            # reservation. Never move a just-promoted prefetch hit.
            protected = {self.slots[k] & ~3 for k in fixed if not k[0]}
            block = next(
                b for n in (3, 2, 1) for b in self.free[n] if b not in protected
            )
            self._mark(block, 0)
            for pos in range(block, block + 4):
                old = self.owners[pos]
                if old is not None:
                    src = self[old]
                    self._base(old)
                    self[old].copy_(src)
                    self.owners[pos] = None
                    self.moves += 1
        self.slots[key] = block

    def __getitem__(self, key):
        off = self.word(key)
        return self.data[off : off + self.sizes[key[0]] // 4]

    def word(self, key):
        return self.slots[key] * (self.unit // 4)

    def discard(self, keys):
        for key in tuple(keys):
            if key not in self.slots:
                continue
            pos = self.slots.pop(key)
            if key in self.lru:
                del self.lru[key]
                self.used -= self.sizes[key[0]]
                self.used_units -= 4 if key[0] else 1
            self.transient.discard(key)
            if key[0]:
                self._mark(pos, 15)
            else:
                self.owners[pos] = None
                self._mark(pos & ~3, self.masks[pos // 4] | (1 << (pos % 4)))

    def speculate(self, keys):
        """No victim selection, compaction, or recency updates during speculation."""
        reserved = []
        for key in keys:
            if key in self.slots or (key[0] and not self.free[4]):
                continue
            self._allocate(key)
            reserved.append(key)
        return reserved

    def reserve(self, keys, ready=(), on_evict=None, *, protect=(), victim=False):
        if not victim:
            self.discard(self.transient)
        siblings = set(keys).union(protect)
        misses = []
        for key in keys:
            if key in self.lru:
                self.lru.move_to_end(key)
                continue
            size = self.sizes[key[0]]
            units = 4 if key[0] else 1
            if units <= self.units and size <= self.limit:
                while (
                    self.used_units + units > self.units
                    or self.used + size > self.limit
                ):
                    old = next((k for k in self.lru if k not in siblings), None)
                    if old is None:
                        break
                    if on_evict is not None:
                        on_evict(old)
                    self.discard([old])
                    self.evictions += 1
            if self.used_units + units <= self.units and self.used + size <= self.limit:
                self.lru[key] = None
                self.used += size
                self.used_units += units
            elif victim:
                continue
            else:
                self.transient.add(key)
            if key not in ready:
                self._allocate(key, ready)
                misses.append(key)
        return misses


@dataclass
class Visit:
    pinned: torch.Tensor
    arena: torch.Tensor
    desc: torch.Tensor
    # slot, base, optional residual. Views remain valid through this visit.
    cold: list
    records: np.ndarray | None = None  # Prefill launch offsets without another device fence.


class TieredExpertStore:
    def __init__(
        self,
        directory,
        info,
        cfg,
        hot_fraction=0.25,
        vram_cache_bytes=1_000_000_000,
        cpu_cache_bytes=9_200_000_000,
        *,
        device="cuda",
        prefetch=True,
        cpu_cold_compute=False,
    ):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.cuda else None
        self.cpu_cold_compute = cpu_cold_compute
        self._pending = None
        self.graph_expanded = None
        self._stack = ExitStack()
        self._closed = False
        self.reset_stats()
        try:
            self._init(
                Path(directory),
                info,
                cfg,
                hot_fraction,
                int(vram_cache_bytes),
                int(cpu_cache_bytes),
                prefetch,
            )
        except BaseException:
            self.close()
            raise

    def _init(self, root, info, cfg, fraction, vram, cpu, prefetch):
        layers, experts = cfg.num_hidden_layers, cfg.n_routed_experts
        self.k = cfg.num_experts_per_tok
        h, d = cfg.hidden_size, cfg.intermediate_size
        energy = np.asarray(info["expert_energy"], np.float64)
        if (
            energy.shape != (layers, experts)
            or not np.isfinite(energy).all()
            or not 0 <= fraction <= 1
            or min(vram, cpu) < 0
            or h % 64
            or d % 64
            or not 0 < self.k <= experts
            or info["base_fmt"] != "rtr0p5"
            or info["res_fmt"] != "rtr2"
            or sorted(x["layer_idx"] for x in info["layers"]) != list(range(layers))
        ):
            raise ValueError("invalid expert configuration")
        self.sizes, fields = zip(
            *(
                _layout(info[name + "_layout"], h, d, kind)
                for kind, name in enumerate(("base", "res"))
            )
        )
        self.offsets = {
            s: tuple(v for f in fields for v in f[i : i + 2])
            for i, s in ((0, "gu"), (2, "dn"))
        }
        count = round(fraction * energy.size)
        self.hot = np.zeros(energy.size, dtype=bool)
        self.hot[np.argsort(-energy.ravel(), kind="stable")[:count]] = True
        self.hot = self.hot.reshape(energy.shape)
        self.id_to_hot = np.full(energy.shape, -1, dtype=np.int32)
        self.pinned = {}
        self.fds = {}
        self.pin_stride = self.sizes[0]
        self.resident = count == energy.size and vram >= self.sizes[1] * energy.size
        if self.resident and self.cuda:
            # Graph captures the counter's address. reset_stats zeros it in place.
            self.graph_expanded = torch.zeros((), device=self.device, dtype=torch.int64)
        self._desc_host = torch.empty(
            (self.k, 4), dtype=torch.int32, pin_memory=self.cuda
        )
        self._desc_array = self._desc_host.numpy()
        self.desc_dev = torch.zeros((self.k, 4), dtype=torch.int32, device=self.device)
        # Warmup may execute before any expert record has been fetched.
        self.desc_dev[:, 0].fill_(2)
        self.total_expert_bytes = sum(self.sizes) * energy.size - count * self.sizes[0]
        self.full_ram = not self.resident and cpu >= self.total_expert_bytes
        self.prefetch_enabled = bool(
            prefetch
            and not self.resident
            and not (self.cpu_cold_compute and vram == 0 and not count)
        )
        self._readers = self._stack.enter_context(
            ThreadPoolExecutor(4, thread_name_prefix="expert-read")
        )
        self._sender = self._stack.enter_context(
            ThreadPoolExecutor(1, thread_name_prefix="expert-copy")
        )
        nocache = os.getenv("LAMQ_STACKED_NOCACHE", "0") not in ("", "0")
        direct = nocache and sys.platform == "linux"
        if direct and any(s % 4096 for s in self.sizes):
            raise ValueError("O_DIRECT requires page-aligned records")
        align = 4096 if direct else 0
        self._host = {}
        self._hot_host = {}
        self.l1 = self.l2 = None
        useful = 5 * energy.size - count
        if self.resident:
            self.arena = _empty(energy.size * self.sizes[1] // 4, self.device)
        else:
            self.l1 = _Buddy(
                self.sizes, vram, self.k, useful, self.device, self.prefetch_enabled
            )
            self.arena = self.l1.data
            if not self.full_ram:
                self.l2 = _Buddy(
                    self.sizes,
                    cpu,
                    self.k,
                    useful,
                    "cpu",
                    self.prefetch_enabled,
                    self.cuda,
                    align,
                )
        # The largest scratch allocation is one physical layer. Each full-RAM
        # tensor is the final destination of pread, with no bytes-object copy.
        for layer in info["layers"]:
            i = layer["layer_idx"]
            hot = np.flatnonzero(self.hot[i]).tolist()
            self.id_to_hot[i, hot] = np.arange(len(hot))
            for kind, name in enumerate(("base_file", "res_file")):
                path = root / layer[name]
                size = self.sizes[kind]
                fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
                self._stack.callback(os.close, fd)
                if os.fstat(fd).st_size < experts * size:
                    raise ValueError(f"truncated {path.name}")
                if nocache and sys.platform == "darwin":
                    import fcntl

                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                self.fds[kind, i] = fd
                ids = hot if not kind else (range(experts) if self.resident else ())
                if ids:
                    buf = _empty(len(ids) * size // 4, "cpu", self.cuda, align)
                    self.read_many(
                        [
                            (fd, buf.data_ptr() + j * size, size, eid * size)
                            for j, eid in enumerate(ids)
                        ]
                    )
                    if not kind:
                        self.pinned[i] = buf.to(self.device)
                        if self.cpu_cold_compute and not self.resident:
                            self._hot_host[i] = buf
                    else:
                        self.arena.narrow(0, i * buf.numel(), buf.numel()).copy_(buf)
                    del buf
                elif not kind:
                    # Triton expects a valid pointer even if no slot selects it.
                    self.pinned[i] = self.arena[:1]
                if self.full_ram:
                    ids = (
                        range(experts)
                        if kind
                        else np.flatnonzero(~self.hot[i]).tolist()
                    )
                    buf = _empty(len(ids) * size // 4, "cpu", self.cuda, align)
                    self.read_many(
                        [
                            (fd, buf.data_ptr() + j * size, size, eid * size)
                            for j, eid in enumerate(ids)
                        ]
                    )
                    for j, eid in enumerate(ids):
                        self._host[kind, i, eid] = buf.narrow(
                            0, j * size // 4, size // 4
                        )
        self.pinned_bytes = count * self.pin_stride
        self.host_bytes = self._desc_host.nbytes + (
            (self.total_expert_bytes if self.full_ram else 0)
            + (self.l2.data.nbytes if self.l2 else 0)
            + sum(t.nbytes for t in self._hot_host.values())
        )

    def read_many(self, tasks):
        jobs = [
            self._readers.submit(_read_stripe, tasks[j::4])
            for j in range(min(4, len(tasks)))
        ]
        if jobs:
            wait(
                jobs
            )  # never recycle a destination while another stripe is still writing
        return sum(job.result() for job in jobs)

    def read_demand(self, tasks):
        if tasks:
            start = time.perf_counter()
            calls = self.read_many(tasks)
            self.io_seconds += time.perf_counter() - start
            self.l3_ssd_reads += calls
            self.ssd_bytes_read += sum(t[2] for t in tasks)

    def _host_get(self, key):
        if not key[0] and self.hot[key[1:]]:
            start = int(self.id_to_hot[key[1:]]) * self.pin_stride // 4
            return self._hot_host[key[1]].narrow(0, start, self.pin_stride // 4)
        return self._host[key] if self.full_ram else self.l2[key]

    def _read(self, keys):
        if not keys:
            return
        tasks = [
            (
                self.fds[k[:2]],
                self.l2[k].data_ptr(),
                self.sizes[k[0]],
                k[2] * self.sizes[k[0]],
            )
            for k in keys
        ]
        self.read_demand(tasks)

    def _copies(self, keys):
        if not keys:
            return None
        if not self.cuda:
            for k in keys:
                self.l1[k].copy_(self._host_get(k))
            return None
        transfers = [(self.l1[k], self._host_get(k)) for k in keys]
        with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record(self.copy_stream)
            for dst, src in transfers:
                dst.copy_(src, non_blocking=True)
            end.record(self.copy_stream)
            self._events.append((start, end))
            size = sum(self.sizes[k[0]] for k in keys)
            self.expert_bytes_h2d += size
            self.pcie_bytes_h2d += size
        return end

    def _keys(self, layer, ids, expand, *, batch=False):
        if (
            len(ids) != len(expand)
            or len(ids) > (self.hot.shape[1] if batch else self.k)
            or not 0 <= layer < len(self.hot)
        ):
            raise ValueError("invalid expert batch")
        slots = []
        for e, ex in zip(ids, expand):
            e = int(e)
            if not 0 <= e < self.hot.shape[1]:
                raise ValueError("out-of-range expert")
            slots.append(((0, layer, e), (1, layer, e) if ex else None))
        return slots

    def _dynamic(self, slots):
        return list(
            dict.fromkeys(
                k
                for pair in slots
                for k in pair
                if k is not None and (k[0] or not self.hot[k[1:]])
            )
        )

    def _background(self, keys, reads):
        with torch.inference_mode():
            self._read(reads)
            event = self._copies(keys)
            if event is not None:
                # Wait on the sender thread, so both arenas remain protected
                # while the main thread queues expert and attention kernels.
                event.synchronize()
            return time.perf_counter()

    def start_prefetch(self, layer, ids, expand):
        if not self.prefetch_enabled:
            return
        if self._pending is not None:
            raise RuntimeError("unreconciled prediction")
        keys = self.l1.speculate(self._dynamic(self._keys(layer, ids, expand)))
        if not keys:
            return
        reads = self.l2.speculate(keys) if self.l2 else []
        # A fragmented L2 may not have free *whole* blocks. Do not touch
        # demand slots to make a prediction fit.
        if self.l2:
            unavailable = [k for k in keys if k not in self.l2.slots]
            self.l1.discard(unavailable)
            keys = [k for k in keys if k in self.l2.slots]
        self.prefetch_bytes += sum(self.sizes[k[0]] for k in keys)
        self.l2_hits += len(keys) - len(reads)
        start = time.perf_counter()
        try:
            future = self._sender.submit(self._background, keys, reads)
        except BaseException:
            self.l1.discard(keys)
            if self.l2:
                self.l2.discard(reads)
            raise
        self._pending = keys, reads, start, future

    def finish_prefetch(self, requested=()):
        if self._pending is None:
            return set(), set()
        keys, reads, start, future = self._pending
        self._pending = None
        before = time.perf_counter()
        try:
            end = future.result()
        except BaseException:
            if self.cuda:
                self.copy_stream.synchronize()
            self.l1.discard(keys)
            if self.l2:
                self.l2.discard(reads)
            raise
        # Exclude idle time between transfer completion and the next router.
        self.prefetch_wait += max(0.0, end - before)
        self.prefetch_seconds += end - start
        ready = set(keys).intersection(requested)
        self.prefetch_hits += len(ready)
        self.prefetch_wasted += len(keys) - len(ready)
        self.l1.discard(set(keys) - ready)
        if self.l2:
            self.l2.discard(set(reads) - ready)
        return ready, ready.intersection(reads)

    @property
    def batch_units(self):
        # Both demand arenas must fit the same misses. Predictions own their
        # own slack. Full-RAM records don't need a host staging reservation.
        units = min(self.l1.units, self.l2.units) if self.l2 else self.l1.units
        return units + 5 * self.k

    def _batch_visit(self, layer, desc):
        target = torch.from_numpy(desc).to(self.device, non_blocking=True)
        if self.cuda:
            self.pcie_bytes_h2d += target.nbytes
        return Visit(self.pinned[layer], self.arena, target, [], desc)

    def prepare(self, layer, ids, expand, *, batch=False):
        """Reserve either one decode row or a batch of unique prefill experts."""
        if self._closed or (self.resident and not batch):
            raise RuntimeError("streaming store unavailable")
        if self.resident:
            desc = np.zeros((len(ids), 4), dtype=np.int32)
            eids = np.asarray(ids)
            desc[:, 1] = eids * (self.pin_stride // 4)
            desc[:, 2] = expand
            desc[:, 3] = (layer * self.hot.shape[1] + eids) * (self.sizes[1] // 4)
            self.expanded += sum(expand)
            self.l1_hits += len(ids)  # telemetry adds the resident residual hits
            return self._batch_visit(layer, desc)
        slots = self._keys(layer, ids, expand, batch=batch)
        keys = self._dynamic(slots)
        ready, host_ready = self.finish_prefetch(keys)
        hot_hits = sum(self.hot[b[1:]] for b, _ in slots)
        self.l1_hits += int(hot_hits) + sum(k in self.l1.lru for k in keys)
        self.expanded += sum(map(bool, expand))
        if not batch:
            self.token_visits += 1
        cold_ids = set()
        if self.cpu_cold_compute:
            for i, (b, r) in enumerate(slots):
                parts = self._dynamic([(b, r)])
                missing = [k for k in parts if k not in ready and k not in self.l1.lru]
                if missing and (
                    self.full_ram
                    or all(
                        k in self.l2.lru or k in missing or k in host_ready
                        for k in parts
                    )
                ):
                    cold_ids.add(i)
        gpu = self._dynamic([s for i, s in enumerate(slots) if i not in cold_ids])
        cold = self._dynamic([s for i, s in enumerate(slots) if i in cold_ids])
        # A base-only prediction may have hit while the residual missed.
        # Keep the hit in L1 even if the CPU computes the entire expert.
        gpu += [k for k in keys if k in ready and k not in gpu]
        needed = list(
            dict.fromkeys(
                cold + [k for k in gpu if k not in self.l1.lru and k not in ready]
            )
        )
        self.l2_hits += sum(
            k not in ready and (self.full_ram or k in self.l2.lru) for k in needed
        )
        if self.l2:
            self.l2.discard(self.l2.transient)
            for k in keys:
                if k in self.l2.lru:
                    self.l2.lru.move_to_end(k)

        victims = set()

        def spill(key):
            if not self.l2:
                return
            if key in self.l2.lru:
                self.l2.lru.move_to_end(key)
                victims.add(key)
                return
            if key in self.l2.slots:
                return
            # Usually the inclusive copy still exists. If L2 is smaller than
            # L1, restore an evicted copy directly, never by rereading disk.
            admitted = self.l2.reserve([key], host_ready, protect=keys, victim=True)
            if admitted:
                self.l2[key].copy_(self.l1[key])
                victims.add(key)

        # The blocking route read already retired the previous post graph
        # and all its demand copies. Speculative copies use disjoint slots.
        misses = reads = ()
        try:
            with torch.cuda.stream(self.copy_stream) if self.cuda else nullcontext():
                misses = self.l1.reserve(gpu, ready, spill)
            if self.l2:
                host = list(dict.fromkeys(needed + list(host_ready)))
                # A grouped reservation may use the entire host arena.
                # Its demand records take priority over recently spilled victims.
                reads = self.l2.reserve(host, host_ready, protect=() if batch else victims)
                self._read(reads)
            demand = self._copies(misses)
            if demand is not None:
                torch.cuda.current_stream(self.device).wait_event(demand)
        except BaseException:
            if self.cuda:
                self.copy_stream.synchronize()
            self.l1.discard(set(misses).union(ready))
            if self.l2:
                self.l2.discard(set(reads).union(host_ready))
            raise

        jobs = []
        desc = np.empty((len(slots), 4), np.int32) if batch else self._desc_array
        for i, (b, r) in enumerate(slots):
            if i in cold_ids:
                jobs.append((i, self._host_get(b), self._host_get(r) if r else None))
                desc[i] = (2, 0, 0, 0)
            else:
                hot = int(self.id_to_hot[b[1:]])
                off = hot * self.pin_stride // 4 if hot >= 0 else self.l1.word(b)
                desc[i] = (int(hot < 0), off, int(bool(r)), self.l1.word(r) if r else 0)
        if batch:
            # The graph's fixed descriptor has only one token's worth of rows.
            return self._batch_visit(layer, desc)
        count = len(slots)
        target = self._desc_host if count == self.k else self._desc_host[:count]
        if self.cuda and len(jobs) < count:
            # The same device address is read by every captured projection.
            dev = self.desc_dev if count == self.k else self.desc_dev[:count]
            target = dev.copy_(target, non_blocking=True)
            self.pcie_bytes_h2d += target.nbytes
        return Visit(self.pinned[layer], self.arena, target, jobs)

    def finish_token(self):
        self.finish_prefetch()
        if len(self._events) > 4096 or len(self._resident_masks) > 4096:
            self._drain_events()

    def _drain_events(self):
        # Count resident masks once per token, without a router fence per layer.
        if self._resident_masks:
            self.expanded = self.expanded + torch.cat(self._resident_masks).sum()
            self._resident_masks.clear()
        if self._events:
            events, self._events = self._events, []
            # Only expert transfers on copy_stream are timed. The last event
            # covers all earlier events on that stream, including lookahead.
            events[-1][1].synchronize()
            self.pcie_ms += sum(start.elapsed_time(end) for start, end in events)

    def reset_stats(self):
        if self.graph_expanded is not None:
            self.graph_expanded.zero_()
        self.l1_hits = self.l2_hits = self.l3_ssd_reads = self.ssd_bytes_read = 0
        self.pcie_bytes_h2d = self.expert_bytes_h2d = self.cpu_computed_experts = 0
        self.prefetch_hits = self.prefetch_wasted = self.prefetch_bytes = 0
        self.prefetch_seconds = self.prefetch_wait = 0.0
        self.io_seconds = self.cpu_seconds = self.pcie_ms = 0.0
        self.token_visits = self.expanded = self.tokens = 0
        self._events = []
        self._resident_masks = []

    def telemetry(self):
        self._drain_events()
        n = max(1, self.tokens)
        expanded = int(self.expanded)
        if self.graph_expanded is not None:
            expanded += int(self.graph_expanded)
        return {
            "l1_hits": self.l1_hits + (expanded if self.resident else 0),
            "l1_requests": self.token_visits * self.k + expanded,
            "l2_hits": self.l2_hits,
            "l3_ssd_reads": self.l3_ssd_reads,
            "pcie_bytes_h2d": self.pcie_bytes_h2d,
            "expert_bytes_h2d": self.expert_bytes_h2d,
            "expert_h2d_gb_per_second": self.expert_bytes_h2d / (1e6 * self.pcie_ms)
            if self.pcie_ms
            else 0.0,
            "ssd_bytes_read": self.ssd_bytes_read,
            "cpu_computed_experts": self.cpu_computed_experts,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_wasted": self.prefetch_wasted,
            "prefetch_bytes": self.prefetch_bytes,
            "prefetch_hidden_fraction": 1 - self.prefetch_wait / self.prefetch_seconds
            if self.prefetch_seconds
            else 0.0,
            "io_ms_per_tok": 1000 * self.io_seconds / n,
            "pcie_ms_per_tok": self.pcie_ms / n,
            "cpu_compute_ms_per_tok": 1000 * self.cpu_seconds / n,
            "tokens": self.tokens,
            "mean_expanded": expanded / max(1, self.token_visits),
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.finish_token()
            self._drain_events()
        finally:
            if self.cuda:
                self.copy_stream.synchronize()
                torch.cuda.current_stream(self.device).synchronize()
            self._stack.close()
            self._host = self._hot_host = self.pinned = {}
            self.l1 = self.l2 = self.arena = None
            self._desc_host = self._desc_array = self.desc_dev = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
