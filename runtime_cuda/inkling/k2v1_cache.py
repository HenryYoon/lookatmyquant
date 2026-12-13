"""Two-Tier K2V1 (VRAM) + Q8_0 (Pinned Host RAM) + 4,096-slot VRAM LRU cache for NVIDIA CUDA.

Implements all four JetBrains Junie Local optimizations for 500K-context Inkling-2-Mini on 16 GB GPUs:
  1. Streaming exact `q8_0` prefill with double-buffered `copy_stream` slabs (`~136 MiB` shared VRAM)
     and automatic temporary `K2V1` VRAM offload during prefill when VRAM headroom is tight.
  2. Sparse exact `q8_0` decode attention over hot tokens stored in a `4,096`-slot resident VRAM LRU
     cache (first `4` attention sinks permanently pinned; `~68 MiB` total VRAM across all 8 visits).
  3. Compressed `K2V1` (`RHT-128` 2-bit Lloyd-Max K + 1-bit L1-optimal V = `3.25 KiB/tok` across 8 visits,
     `~1.55 GiB` at 500K tokens) for full-context tail attention and coarse scoring.
  4. 2-layer-ahead speculative lookahead prefetch on a dedicated CUDA `copy_stream` overlapped with
     layers `L_{target-2}` and `L_{target-1}`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def _grow_cap(cur_cap: int, need: int, max_cap: int) -> int:
    aligned = ((need + 255) // 256) * 256
    if cur_cap <= 0:
        cap = aligned
    elif cur_cap < 16384:
        cap = max(aligned, cur_cap * 2)
    else:
        cap = max(aligned, ((cur_cap + max(16384, cur_cap // 2) + 255) // 256) * 256)
    return min(max(max_cap, aligned), cap)


class SharedPrefillSlabs:
    """Reusable single-layer ping-pong VRAM `q8_0` staging buffers (~136 MiB total at slab=32768)."""

    def __init__(self, n_kv: int, head_dim: int, slab_size: int, device: torch.device):
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.slab_size = int(slab_size)
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device)
        self._kv: list[torch.Tensor] | None = None
        self._sc: list[torch.Tensor] | None = None

    def ensure(self, need_len: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        cap = min(self.slab_size, max(256, ((need_len + 255) // 256) * 256))
        if self._kv is None or self._kv[0].shape[0] < cap:
            self._kv = [
                torch.empty((cap, 2, self.n_kv, self.head_dim), dtype=torch.int8, device=self.device)
                for _ in range(2)
            ]
            self._sc = [
                torch.empty((cap, 2, self.n_kv, self.head_dim // 32), dtype=torch.float16, device=self.device)
                for _ in range(2)
            ]
        assert self._kv is not None and self._sc is not None
        return self._kv, self._sc

    def release(self) -> None:
        self._kv = None
        self._sc = None


class CudaK2V1Slot:
    """One global visit's pinned-host `Q8_0` store + VRAM `K2V1` compressed store + `4,096`-slot VRAM LRU."""

    def __init__(
        self,
        *,
        n_kv: int,
        head_dim: int,
        capacity: int,
        device: torch.device,
        lru_slots: int = 4096,
        n_sinks: int = 4,
        recent_protect: int = 64,
        prefetch_topk: int = 1024,
    ):
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.n_groups = self.head_dim // 32
        self.capacity = int(capacity)
        self.device = device
        self.n_sinks = int(n_sinks)
        self.recent_protect = int(recent_protect)
        self.lru_slots = max(int(lru_slots), self.n_sinks + self.recent_protect + 16)
        self.prefetch_topk = max(64, int(prefetch_topk))

        self.cap_alloc: int = 0
        self.kv_len: int = 0
        self.offloaded_prefill: bool = False

        # Full exact Q8_0 store in pinned host RAM (token-major, 0 bytes VRAM!)
        self.host_q8_kv: torch.Tensor | None = None   # [cap_alloc, 2, n_kv, D] int8 pinned
        self.host_q8_sc: torch.Tensor | None = None   # [cap_alloc, 2, n_kv, D//32] fp16 pinned

        # Compressed K2V1 store (VRAM normally; temporarily moved to pinned host RAM during tight prefill)
        self.k2_buf: torch.Tensor | None = None       # [n_kv, cap_alloc, D//4] uint8
        self.k2_sc: torch.Tensor | None = None        # [n_kv, cap_alloc] fp16
        self.v1_buf: torch.Tensor | None = None       # [n_kv, cap_alloc, D//8] uint8
        self.v1_sc: torch.Tensor | None = None        # [n_kv, cap_alloc] fp16

        # Resident VRAM Q8_0 LRU cache (~8.5 MiB per global visit for 4,096 slots)
        self.lru_kv: torch.Tensor | None = None       # [lru_slots, 2, n_kv, D] int8 VRAM
        self.lru_sc: torch.Tensor | None = None       # [lru_slots, 2, n_kv, D//32] fp16 VRAM
        self.lru_pos_gpu: torch.Tensor | None = None  # [lru_slots] int32 VRAM
        self.pos_to_lru_gpu: torch.Tensor | None = None  # [cap_alloc] int16 VRAM

        # Host mirrors for O(1) LRU tracking without GPU syncs
        self.lru_pos_np = np.full((self.lru_slots,), -1, dtype=np.int32)
        self.lru_tick_np = np.zeros((self.lru_slots,), dtype=np.int64)
        self.pos_to_lru_np = np.full((256,), -1, dtype=np.int16)
        self.n_lru_used: int = 0
        self._tick: int = 1

        # Reusable pinned staging buffers for async H2D miss transfers
        self._stg_kv_pin: torch.Tensor | None = None
        self._stg_sc_pin: torch.Tensor | None = None
        self._prefetch_event: torch.cuda.Event | None = None
        self.prefetch_hits: int = 0
        self.prefetch_misses: int = 0

    def _ensure_lru_vram(self) -> None:
        if self.lru_kv is None:
            self.lru_kv = torch.zeros(
                (self.lru_slots, 2, self.n_kv, self.head_dim), dtype=torch.int8, device=self.device,
            )
            self.lru_sc = torch.zeros(
                (self.lru_slots, 2, self.n_kv, self.n_groups), dtype=torch.float16, device=self.device,
            )
            self.lru_pos_gpu = torch.full((self.lru_slots,), -1, dtype=torch.int32, device=self.device)

    def _ensure_capacity(self, need: int) -> None:
        if need <= self.cap_alloc and self.host_q8_kv is not None:
            return
        new_cap = _grow_cap(self.cap_alloc, need, self.capacity)
        if self.host_q8_kv is not None and self.kv_len > 0:
            torch.cuda.current_stream(self.device).synchronize()
        # 1. Grow pinned host Q8_0
        new_hqv = torch.empty((new_cap, 2, self.n_kv, self.head_dim), dtype=torch.int8, pin_memory=True)
        new_hsc = torch.empty((new_cap, 2, self.n_kv, self.n_groups), dtype=torch.float16, pin_memory=True)
        if self.host_q8_kv is not None and self.kv_len > 0:
            new_hqv[: self.kv_len].copy_(self.host_q8_kv[: self.kv_len])
            new_hsc[: self.kv_len].copy_(self.host_q8_sc[: self.kv_len])
        self.host_q8_kv = new_hqv
        self.host_q8_sc = new_hsc

        # 2. Grow K2V1 (on host if offloaded_prefill else VRAM)
        k2_dev = torch.device("cpu") if self.offloaded_prefill else self.device
        pin = self.offloaded_prefill
        kw = {"pin_memory": True} if pin else {"device": k2_dev}
        new_k2 = torch.zeros((self.n_kv, new_cap, self.head_dim // 4), dtype=torch.uint8, **kw)
        new_k2s = torch.zeros((self.n_kv, new_cap), dtype=torch.float16, **kw)
        new_v1 = torch.zeros((self.n_kv, new_cap, self.head_dim // 8), dtype=torch.uint8, **kw)
        new_v1s = torch.zeros((self.n_kv, new_cap), dtype=torch.float16, **kw)
        if self.k2_buf is not None and self.kv_len > 0:
            new_k2[:, : self.kv_len].copy_(self.k2_buf[:, : self.kv_len])
            new_k2s[:, : self.kv_len].copy_(self.k2_sc[:, : self.kv_len])
            new_v1[:, : self.kv_len].copy_(self.v1_buf[:, : self.kv_len])
            new_v1s[:, : self.kv_len].copy_(self.v1_sc[:, : self.kv_len])
        self.k2_buf, self.k2_sc, self.v1_buf, self.v1_sc = new_k2, new_k2s, new_v1, new_v1s

        # 3. Grow pos_to_lru host & GPU maps
        new_p2l_np = np.full((new_cap,), -1, dtype=np.int16)
        copy_n = min(self.pos_to_lru_np.shape[0], new_cap)
        new_p2l_np[:copy_n] = self.pos_to_lru_np[:copy_n]
        self.pos_to_lru_np = new_p2l_np
        if not self.offloaded_prefill:
            self._ensure_lru_vram()
            self.pos_to_lru_gpu = torch.from_numpy(self.pos_to_lru_np).to(self.device)
        self.cap_alloc = new_cap

    def vram_bytes(self) -> int:
        total = 0
        for t in (self.k2_buf, self.k2_sc, self.v1_buf, self.v1_sc, self.lru_kv, self.lru_sc, self.lru_pos_gpu, self.pos_to_lru_gpu):
            if t is not None and t.is_cuda:
                total += t.numel() * t.element_size()
        return total

    def host_bytes(self) -> int:
        total = 0
        for t in (self.host_q8_kv, self.host_q8_sc, self.k2_buf, self.k2_sc, self.v1_buf, self.v1_sc):
            if t is not None and not t.is_cuda:
                total += t.numel() * t.element_size()
        return total

    def offload_k2v1_for_prefill(self) -> None:
        """Temporarily remove K2V1 + LRU buffers from VRAM during prefill to maximize compute headroom."""
        if self.offloaded_prefill:
            return
        self.finish_prefetch()
        if self.k2_buf is not None and self.k2_buf.is_cuda:
            L = self.kv_len
            cap = self.cap_alloc
            k2_h = torch.empty((self.n_kv, cap, self.head_dim // 4), dtype=torch.uint8, pin_memory=True)
            k2s_h = torch.empty((self.n_kv, cap), dtype=torch.float16, pin_memory=True)
            v1_h = torch.empty((self.n_kv, cap, self.head_dim // 8), dtype=torch.uint8, pin_memory=True)
            v1s_h = torch.empty((self.n_kv, cap), dtype=torch.float16, pin_memory=True)
            if L > 0:
                k2_h[:, :L].copy_(self.k2_buf[:, :L])
                k2s_h[:, :L].copy_(self.k2_sc[:, :L])
                v1_h[:, :L].copy_(self.v1_buf[:, :L])
                v1s_h[:, :L].copy_(self.v1_sc[:, :L])
            self.k2_buf, self.k2_sc, self.v1_buf, self.v1_sc = k2_h, k2s_h, v1_h, v1s_h
        # Free VRAM LRU buffers (rebuilt cleanly from host Q8_0 on restore)
        self.lru_kv = None
        self.lru_sc = None
        self.lru_pos_gpu = None
        self.pos_to_lru_gpu = None
        self.offloaded_prefill = True

    def restore_k2v1_after_prefill(self) -> None:
        """Upload K2V1 back to VRAM (~10 ms) and rebuild resident 4,096-slot Q8 LRU (4 sinks + newest tail)."""
        if not self.offloaded_prefill:
            return
        self.offloaded_prefill = False
        if self.k2_buf is not None and not self.k2_buf.is_cuda:
            self.k2_buf = self.k2_buf.to(self.device, non_blocking=True)
            self.k2_sc = self.k2_sc.to(self.device, non_blocking=True)
            self.v1_buf = self.v1_buf.to(self.device, non_blocking=True)
            self.v1_sc = self.v1_sc.to(self.device, non_blocking=True)
        self._rebuild_lru_from_host()

    def _rebuild_lru_from_host(self) -> None:
        self._ensure_lru_vram()
        assert self.lru_kv is not None and self.lru_sc is not None and self.lru_pos_gpu is not None
        L = self.kv_len
        self.lru_pos_np.fill(-1)
        self.lru_tick_np.fill(0)
        self.pos_to_lru_np.fill(-1)
        self.n_lru_used = 0
        if L > 0 and self.host_q8_kv is not None and self.host_q8_sc is not None:
            torch.cuda.current_stream(self.device).synchronize()
            self._tick += 1
            n_sink = min(self.n_sinks, L)
            rem_start = max(n_sink, L - (self.lru_slots - n_sink))
            n_tail = L - rem_start
            n_keep = n_sink + n_tail
            self.lru_kv[:n_sink].copy_(self.host_q8_kv[:n_sink], non_blocking=True)
            self.lru_sc[:n_sink].copy_(self.host_q8_sc[:n_sink], non_blocking=True)
            if n_tail > 0:
                self.lru_kv[n_sink:n_keep].copy_(self.host_q8_kv[rem_start:L], non_blocking=True)
                self.lru_sc[n_sink:n_keep].copy_(self.host_q8_sc[rem_start:L], non_blocking=True)
            keep_pos = np.concatenate([
                np.arange(0, n_sink, dtype=np.int32),
                np.arange(rem_start, L, dtype=np.int32),
            ])
            self.lru_pos_np[:n_keep] = keep_pos
            self.lru_tick_np[:n_keep] = self._tick
            self.pos_to_lru_np[keep_pos] = np.arange(n_keep, dtype=np.int16)
            self.n_lru_used = n_keep
        self.lru_pos_gpu.copy_(torch.from_numpy(self.lru_pos_np))
        self.pos_to_lru_gpu = torch.from_numpy(self.pos_to_lru_np).to(self.device)

    def _alloc_lru_slots(self, count: int, *, cur_len: int) -> np.ndarray:
        if count <= 0:
            return np.empty((0,), dtype=np.int32)
        free = np.nonzero(self.lru_pos_np < 0)[0]
        free = free[free >= self.n_sinks]
        chosen: list[np.ndarray] = []
        if free.size > 0:
            take = min(count, free.size)
            chosen.append(free[:take].astype(np.int32))
            count -= take
        if count > 0:
            recent_lo = max(self.n_sinks, cur_len - self.recent_protect)
            cand_mask = np.ones((self.lru_slots,), dtype=bool)
            cand_mask[: self.n_sinks] = False
            if chosen:
                cand_mask[chosen[0]] = False
            pref_mask = cand_mask & ((self.lru_pos_np < recent_lo) | (self.lru_pos_np < 0))
            cands = np.nonzero(pref_mask)[0]
            if cands.size < count:
                cands = np.nonzero(cand_mask)[0]
            ticks = self.lru_tick_np[cands]
            if cands.size > count:
                part = np.argpartition(ticks, count - 1)[:count]
                ev = cands[part].astype(np.int32)
            else:
                ev = cands[:count].astype(np.int32)
            old_pos = self.lru_pos_np[ev]
            valid_old = old_pos >= 0
            if np.any(valid_old):
                self.pos_to_lru_np[old_pos[valid_old]] = -1
            chosen.append(ev)
        return np.concatenate(chosen) if len(chosen) > 1 else chosen[0]

    def append_chunk(
        self,
        start: int,
        q8_kv: torch.Tensor,
        q8_sc: torch.Tensor,
        k2_buf: torch.Tensor,
        k2_sc: torch.Tensor,
        v1_buf: torch.Tensor,
        v1_sc: torch.Tensor,
        *,
        update_lru: bool = True,
        commit: bool = True,
    ) -> None:
        """Append `[T]` newly quantized tokens to pinned host `Q8_0`, `K2V1`, and (when resident) VRAM LRU."""
        self.finish_prefetch()
        T = int(q8_kv.shape[0])
        need = start + T
        self._ensure_capacity(need)
        assert self.host_q8_kv is not None and self.host_q8_sc is not None
        assert self.k2_buf is not None and self.k2_sc is not None and self.v1_buf is not None and self.v1_sc is not None

        # 1. Persist exact Q8_0 to pinned host RAM
        self.host_q8_kv[start:need].copy_(q8_kv, non_blocking=True)
        self.host_q8_sc[start:need].copy_(q8_sc, non_blocking=True)

        # 2. Persist compressed K2V1 (to VRAM normally, or pinned host RAM during offloaded prefill)
        self.k2_buf[:, start:need].copy_(k2_buf, non_blocking=True)
        self.k2_sc[:, start:need].copy_(k2_sc, non_blocking=True)
        self.v1_buf[:, start:need].copy_(v1_buf, non_blocking=True)
        self.v1_sc[:, start:need].copy_(v1_sc, non_blocking=True)

        if commit:
            self.kv_len = max(self.kv_len, need)

        if not update_lru or self.offloaded_prefill:
            return

        # 3. Insert into VRAM LRU directly from GPU q8_kv/q8_sc (zero host round-trip!)
        self._ensure_lru_vram()
        assert self.lru_kv is not None and self.lru_sc is not None
        assert self.lru_pos_gpu is not None and self.pos_to_lru_gpu is not None
        self._tick += 1

        # Until the first eviction, append-only decode has an identity map.
        # Do not build and transfer three CPU index arrays for a single row.
        if T == 1 and start == self.n_lru_used and start < self.lru_slots and self.pos_to_lru_np[start] < 0:
            self.lru_kv[start].copy_(q8_kv[0])
            self.lru_sc[start].copy_(q8_sc[0])
            self.lru_pos_np[start] = self.pos_to_lru_np[start] = start
            self.lru_tick_np[start] = self._tick
            self.lru_pos_gpu[start].fill_(start)
            self.pos_to_lru_gpu[start].fill_(start)
            self.n_lru_used = need
            return

        sink_end = min(self.n_sinks, need)
        if start < sink_end:
            n_s = sink_end - start
            self.lru_kv[start:sink_end].copy_(q8_kv[:n_s])
            self.lru_sc[start:sink_end].copy_(q8_sc[:n_s])
            s_pos = np.arange(start, sink_end, dtype=np.int32)
            self.lru_pos_np[start:sink_end] = s_pos
            self.lru_tick_np[start:sink_end] = self._tick
            self.pos_to_lru_np[start:sink_end] = s_pos.astype(np.int16)
            self.n_lru_used = max(self.n_lru_used, sink_end)
            s_t = torch.arange(start, sink_end, dtype=torch.int32, device=self.device)
            self.lru_pos_gpu[start:sink_end] = s_t
            self.pos_to_lru_gpu[start:sink_end] = s_t.to(torch.int16)

        rem_start = max(start, self.n_sinks)
        rem_n = need - rem_start
        if rem_n > 0:
            max_keep = self.lru_slots - self.n_sinks
            if rem_n > max_keep:
                rem_start = need - max_keep
                rem_n = max_keep
            positions = np.arange(rem_start, need, dtype=np.int32)
            existing = self.pos_to_lru_np[positions]
            hit_m = existing >= 0
            evicted_old_pos: list[np.ndarray] = []
            dst_slots_all = np.empty((rem_n,), dtype=np.int32)
            if np.any(hit_m):
                hit_slots = existing[hit_m].astype(np.int32)
                dst_slots_all[hit_m] = hit_slots
                self.lru_tick_np[hit_slots] = self._tick
            miss_m = ~hit_m
            if np.any(miss_m):
                miss_pos = positions[miss_m]
                # Track evicted positions before _alloc_lru_slots clears host map
                n_miss = int(miss_pos.size)
                # Peek & alloc
                old_map_snapshot = self.lru_pos_np.copy()
                new_slots = self._alloc_lru_slots(n_miss, cur_len=need)
                old_p = old_map_snapshot[new_slots]
                ev_p = old_p[old_p >= 0]
                if ev_p.size > 0:
                    evicted_old_pos.append(ev_p)
                dst_slots_all[miss_m] = new_slots
                self.lru_pos_np[new_slots] = miss_pos
                self.lru_tick_np[new_slots] = self._tick
                self.pos_to_lru_np[miss_pos] = new_slots.astype(np.int16)
                self.n_lru_used = max(self.n_lru_used, int(np.max(new_slots)) + 1)

            offs_gpu = torch.arange(rem_start - start, need - start, dtype=torch.long, device=self.device)
            slots_gpu = torch.from_numpy(dst_slots_all.astype(np.int64)).to(self.device, non_blocking=True)
            pos_gpu = torch.from_numpy(positions).to(self.device, non_blocking=True)
            if evicted_old_pos:
                ev_gpu = torch.from_numpy(np.concatenate(evicted_old_pos).astype(np.int64)).to(self.device, non_blocking=True)
                self.pos_to_lru_gpu.index_fill_(0, ev_gpu, -1)
            self.lru_kv.index_copy_(0, slots_gpu, q8_kv.index_select(0, offs_gpu))
            self.lru_sc.index_copy_(0, slots_gpu, q8_sc.index_select(0, offs_gpu))
            self.lru_pos_gpu.index_copy_(0, slots_gpu, pos_gpu)
            self.pos_to_lru_gpu.index_copy_(0, pos_gpu.long(), slots_gpu.to(torch.int16))

    def start_prefetch(self, cand_pos_np: np.ndarray, *, cur_len: int, copy_stream: torch.cuda.Stream) -> None:
        """2-layer-ahead async H2D prefetch of ONLY LRU misses from pinned host `Q8_0` onto `copy_stream`."""
        if self.offloaded_prefill or cur_len <= self.lru_slots or cand_pos_np.size == 0:
            return
        self.finish_prefetch()
        assert self.host_q8_kv is not None and self.host_q8_sc is not None
        assert self.lru_kv is not None and self.lru_sc is not None
        assert self.lru_pos_gpu is not None and self.pos_to_lru_gpu is not None

        pos = np.asarray(cand_pos_np, dtype=np.int32).reshape(-1)
        pos = pos[(pos >= 0) & (pos < cur_len)]
        if pos.size == 0:
            return
        self._tick += 1
        existing = self.pos_to_lru_np[pos]
        hits = existing >= 0
        if np.any(hits):
            self.lru_tick_np[existing[hits]] = self._tick
            self.prefetch_hits += int(np.sum(hits))
        misses = np.unique(pos[~hits])
        if misses.size == 0:
            return
        max_fetch = max(1, self.lru_slots - self.n_sinks - self.recent_protect)
        if misses.size > max_fetch:
            misses = misses[:max_fetch]
        n_miss = int(misses.size)
        self.prefetch_misses += n_miss

        old_pos_snap = self.lru_pos_np.copy()
        dst_slots = self._alloc_lru_slots(n_miss, cur_len=cur_len)
        ev_p = old_pos_snap[dst_slots]
        ev_p = ev_p[ev_p >= 0]

        self.lru_pos_np[dst_slots] = misses
        self.lru_tick_np[dst_slots] = self._tick
        self.pos_to_lru_np[misses] = dst_slots.astype(np.int16)
        self.n_lru_used = max(self.n_lru_used, int(np.max(dst_slots)) + 1)

        # Gather missing rows from pinned host RAM into contiguous pinned staging
        if self._stg_kv_pin is None or self._stg_kv_pin.shape[0] < n_miss:
            stg_cap = max(n_miss, self.prefetch_topk)
            self._stg_kv_pin = torch.empty((stg_cap, 2, self.n_kv, self.head_dim), dtype=torch.int8, pin_memory=True)
            self._stg_sc_pin = torch.empty((stg_cap, 2, self.n_kv, self.n_groups), dtype=torch.float16, pin_memory=True)
        idx_cpu = torch.from_numpy(misses.astype(np.int64))
        torch.index_select(self.host_q8_kv, 0, idx_cpu, out=self._stg_kv_pin[:n_miss])
        torch.index_select(self.host_q8_sc, 0, idx_cpu, out=self._stg_sc_pin[:n_miss])

        # Async H2D copy + scatter on dedicated copy_stream (overlapped behind L_{target-2} and L_{target-1}!)
        comp_s = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
            copy_stream.wait_stream(comp_s)
            kv_gpu = self._stg_kv_pin[:n_miss].to(self.device, non_blocking=True)
            sc_gpu = self._stg_sc_pin[:n_miss].to(self.device, non_blocking=True)
            slots_gpu = torch.from_numpy(dst_slots.astype(np.int64)).to(self.device, non_blocking=True)
            pos_gpu = torch.from_numpy(misses).to(self.device, non_blocking=True)
            if ev_p.size > 0:
                ev_gpu = torch.from_numpy(ev_p.astype(np.int64)).to(self.device, non_blocking=True)
                self.pos_to_lru_gpu.index_fill_(0, ev_gpu, -1)
            self.lru_kv.index_copy_(0, slots_gpu, kv_gpu)
            self.lru_sc.index_copy_(0, slots_gpu, sc_gpu)
            self.lru_pos_gpu.index_copy_(0, slots_gpu, pos_gpu)
            self.pos_to_lru_gpu.index_copy_(0, pos_gpu.long(), slots_gpu.to(torch.int16))
            ev = torch.cuda.Event()
            ev.record(copy_stream)
            self._prefetch_event = ev

    def finish_prefetch(self) -> None:
        ev = self._prefetch_event
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)
            self._prefetch_event = None

    def rollback(self, new_len: int) -> None:
        """Invalidate any positions `>= new_len` after linear speculative rollback."""
        self.finish_prefetch()
        self.kv_len = min(self.kv_len, new_len)
        stale = self.lru_pos_np >= new_len
        if np.any(stale):
            stale_slots = np.nonzero(stale)[0]
            old_pos = self.lru_pos_np[stale_slots]
            self.pos_to_lru_np[old_pos] = -1
            self.lru_pos_np[stale_slots] = -1
            self.lru_tick_np[stale_slots] = 0
            if self.lru_pos_gpu is not None and self.pos_to_lru_gpu is not None:
                ss_g = torch.from_numpy(stale_slots.astype(np.int64)).to(self.device, non_blocking=True)
                op_g = torch.from_numpy(old_pos.astype(np.int64)).to(self.device, non_blocking=True)
                self.lru_pos_gpu.index_fill_(0, ss_g, -1)
                self.pos_to_lru_gpu.index_fill_(0, op_g, -1)

    def commit_tree(self, base: int, accepted_path: Sequence[int]) -> None:
        """Compact accepted speculative tree nodes `[base + accepted_path]` into `[base : base + k]`."""
        self.finish_prefetch()
        k_accept = len(accepted_path)
        if list(accepted_path) == list(range(k_accept)):
            self.rollback(base + k_accept)
            return
        assert self.host_q8_kv is not None and self.host_q8_sc is not None
        assert self.k2_buf is not None and self.k2_sc is not None and self.v1_buf is not None and self.v1_sc is not None
        # Ensure prior D2H writes landed on host before compacting
        torch.cuda.current_stream(self.device).synchronize()
        src_cpu = torch.tensor([base + int(p) for p in accepted_path], dtype=torch.long)
        q8_sel = self.host_q8_kv.index_select(0, src_cpu).to(self.device)
        sc_sel = self.host_q8_sc.index_select(0, src_cpu).to(self.device)
        src_k2 = src_cpu.to(self.k2_buf.device)
        k2_sel = self.k2_buf.index_select(1, src_k2).clone()
        k2s_sel = self.k2_sc.index_select(1, src_k2).clone()
        v1_sel = self.v1_buf.index_select(1, src_k2).clone()
        v1s_sel = self.v1_sc.index_select(1, src_k2).clone()
        self.rollback(base)
        self.append_chunk(base, q8_sel, sc_sel, k2_sel, k2s_sel, v1_sel, v1s_sel, update_lru=True, commit=True)

    def reset(self) -> None:
        self.finish_prefetch()
        self.kv_len = 0
        self.lru_pos_np.fill(-1)
        self.lru_tick_np.fill(0)
        self.pos_to_lru_np.fill(-1)
        self.n_lru_used = 0
        self._tick = 1
        if self.lru_pos_gpu is not None:
            self.lru_pos_gpu.fill_(-1)
        if self.pos_to_lru_gpu is not None:
            self.pos_to_lru_gpu.fill_(-1)

    def snapshot_cpu(self, n_save: int) -> dict[str, torch.Tensor]:
        self.finish_prefetch()
        torch.cuda.current_stream(self.device).synchronize()
        assert self.host_q8_kv is not None and self.host_q8_sc is not None
        assert self.k2_buf is not None and self.k2_sc is not None and self.v1_buf is not None and self.v1_sc is not None
        return {
            "q8_kv": self.host_q8_kv[:n_save].clone().contiguous(),
            "q8_sc": self.host_q8_sc[:n_save].clone().contiguous(),
            "k2_buf": self.k2_buf[:, :n_save].detach().cpu().contiguous(),
            "k2_sc": self.k2_sc[:, :n_save].detach().cpu().contiguous(),
            "v1_buf": self.v1_buf[:, :n_save].detach().cpu().contiguous(),
            "v1_sc": self.v1_sc[:, :n_save].detach().cpu().contiguous(),
        }

    def restore_from_snapshot(self, tensors: dict[str, torch.Tensor]) -> None:
        self.reset()
        n = int(tensors["q8_kv"].shape[0])
        if n == 0:
            return
        self._ensure_capacity(n)
        assert self.host_q8_kv is not None and self.host_q8_sc is not None
        assert self.k2_buf is not None and self.k2_sc is not None and self.v1_buf is not None and self.v1_sc is not None
        self.host_q8_kv[:n].copy_(tensors["q8_kv"])
        self.host_q8_sc[:n].copy_(tensors["q8_sc"])
        self.k2_buf[:, :n].copy_(tensors["k2_buf"], non_blocking=True)
        self.k2_sc[:, :n].copy_(tensors["k2_sc"], non_blocking=True)
        self.v1_buf[:, :n].copy_(tensors["v1_buf"], non_blocking=True)
        self.v1_sc[:, :n].copy_(tensors["v1_sc"], non_blocking=True)
        self.kv_len = n
        self._rebuild_lru_from_host()
