"""Text-only Inkling-2-Mini on MLX, with separate cache slots for each loop visit."""

from __future__ import annotations

import ctypes
import gc
import json
import os
import resource
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path

import mlx.core as mx
import numpy as np
from runtime_cuda.inkling.stacked.prefill import GEMM_MIN_TOKENS, prefill_size
from runtime_cuda.inkling.stacked.presets import resolve_stacked_preset
from runtime_mlx.inkling import model as ink
from runtime_mlx.inkling.fast_kernels import (
    DenseStage,
    build_fast_luts,
    gqa_relpos_sinks_sdpa_fast,
)
from runtime_mlx.inkling.k2v1_disk import TOKEN_RECORD_BYTES
from runtime_mlx.inkling.k2v1_kernels import (
    gqa_k2v1_lru_sdpa_fast,
    k2_lookahead_prob_score_fast,
    kv_q8_dequantize,
)
from runtime_mlx.inkling.kernels import (
    lm_dense_matmul,
    rht_apply_in,
    rht_apply_out,
    trellis_dense_matmul,
)

from .stacked_components import (
    StackedConditionalMoE,
    StackedConditionalStore,
    StackedInt4Embed,
    StackedTwoStageLMHead,
)


def _kv_mode(mode):
    if mode in (None, "auto"):
        return "fp16"
    if mode not in ("fp16", "k2v1", "k2v1_disk"):
        raise ValueError("Stacked Inkling on MLX supports --global-kv auto, fp16, k2v1 or k2v1_disk")
    return mode


def _config(raw, kv_mode):
    kv_mode = _kv_mode(kv_mode)
    text = raw.get("text_config", raw)
    kw = {f.name: text[f.name] for f in fields(ink.Inkling2Config) if f.name in text}
    for key, name in (
        ("core_start", "loop_start"),
        ("core_end", "loop_end"),
        ("num_passes", "loop_passes"),
        ("gate_rank", "loop_gate_rank"),
    ):
        if key in text.get("loop_config", {}):
            kw[name] = text["loop_config"][key]
    if "num_experts" in text:
        kw["n_routed_experts"] = text["num_experts"]
    if "padded_vocab_size" in text:
        kw["unpadded_vocab_size"] = text.get("unpadded_vocab_size", text["vocab_size"])
        kw["vocab_size"] = text["padded_vocab_size"]
    kw.update(global_kv_mode=kv_mode, shared_loop_kv=False, global_kv_plan=None)
    cfg = ink.Inkling2Config(**kw)
    if (
        not 0 <= cfg.loop_start <= cfg.loop_end <= cfg.num_hidden_layers
        or cfg.loop_passes < 1
        or not 0 < cfg.num_experts_per_tok <= cfg.n_routed_experts
        or cfg.num_attention_heads % cfg.num_key_value_heads
    ):
        raise ValueError("invalid Inkling text configuration")
    return cfg


class StackedLinear:
    """Resident packed matrix, including the independent output rotation."""

    def __init__(self, key, meta, arrays, luts):
        self.fmt = meta["fmt"]
        self.m, self.n = meta["shape"]
        if self.fmt == "fp16":
            self.weight = arrays[key + ".weight"]
            if self.weight.shape != (self.m, self.n):
                raise ValueError(f"invalid FP16 shape for {key}")
            return
        if self.fmt not in ("rtr1", "rtr2", "rtr3", "rtr4", "lm6", "lm8"):
            raise ValueError(f"unsupported {key} format {self.fmt}")
        self.k = int(self.fmt[-1])
        self.trellis = self.fmt.startswith("rtr")
        self.codes = arrays[key + ".codes"]
        self.scales = arrays[key + ".scales"].astype(mx.float16)
        self.signs = arrays[key + ".signs_in"].astype(mx.float32)
        self.out = arrays[key + ".signs_out"].astype(mx.float32) if meta.get("out_rot") else None
        self.lut = luts[self.fmt]
        unit = 32 if self.trellis else 8
        if (
            self.n * self.k % unit
            or self.codes.shape != (self.m, self.n * self.k // unit)
            or self.codes.dtype != (mx.uint32 if self.trellis else mx.uint8)
            or self.scales.size != self.m
            or self.signs.size != self.n
            or (self.out is not None and self.out.size != self.m)
        ):
            raise ValueError(f"invalid packed shape or dtype for {key}")
        # A 64-wide message gate is narrower than the release half-warp
        # primitive. Zero extension goes before reversed trellises, after LM.
        self.pad = -self.n % 128
        if self.pad:
            self.codes = mx.pad(self.codes, [(0, 0), (0, self.pad * self.k // unit)])

    def __call__(self, x):
        if self.fmt == "fp16":
            return ink.batched_matvec(x, self.weight)
        xr = rht_apply_in(x.reshape(-1, self.n), self.signs)
        if self.pad:
            xr = mx.pad(xr, [(0, 0), (self.pad, 0) if self.trellis else (0, self.pad)])
        args = (xr, self.codes, self.scales, self.lut, self.m, self.n + self.pad, self.k)
        if self.trellis:
            y = trellis_dense_matmul(*args, 1, 4096, 0)
        else:
            y = lm_dense_matmul(*args)
        if self.out is not None:
            y = rht_apply_out(y, self.out)
        return y.reshape(*x.shape[:-1], self.m)


class StackedCache(ink.Inkling2Cache):
    """Preallocated FP16 windows and the release compressed global cache."""

    def __init__(self, cfg):
        super().__init__(cfg)
        # The release Q8 codec uses fixed 8x128 records, even in small tests.
        if cfg.global_kv_mode in ("k2v1", "k2v1_disk"):
            if cfg.num_key_value_heads > 8 or cfg.head_dim > 128:
                raise ValueError("K2V1 requires at most eight 128-wide KV heads")
            if not self._fast:
                self.lru_slots = min(128, self.lru_slots)
            self._fast = True
        self.slab_bytes_read = 0

    def update_kv_f16(self, slot, kv_f16, is_sliding, **kwargs):
        result = super().update_kv_f16(slot, kv_f16, is_sliding, **kwargs)
        length = result[1]
        if (
            kwargs.get("layer_idx") is not None
            and not is_sliding
            and self.cfg.global_kv_mode in ("k2v1", "k2v1_disk")
            and length == kv_f16.shape[2] > 8
        ):
            # Attend to the first chunk before quantization. The append
            # above persists it without an immediate read back from disk.
            return kv_f16, length, 0, length, False, None
        return result

    def k2v1_attention(self, slot, q, rel, proj_t, q_in, sink_w, length, q_pos0, tree_depth=None, tree_mask=None):
        # Use identical Q8 chunks and reduction order across both backing stores.
        data, scales, cap = self.kv_q8_i8[slot], self.kv_q8_sc[slot], self.kv_cap[slot]
        if len(q) > 8 and tree_depth is None:
            def read(start, n):
                return data, scales, cap, start

            return self._q8_prefill(read, q, rel, proj_t, q_in, sink_w, length, q_pos0)
        if length <= self.lru_slots:
            # Before eviction all Q8 positions are exact, with an identity map.
            positions = mx.arange(length, dtype=mx.int32)
            return gqa_k2v1_lru_sdpa_fast(
                q, self.kv_k_u8[slot], self.kv_k_sc[slot], self.kv_v_u8[slot], self.kv_v_sc[slot],
                data, scales, positions, length, positions, rel, proj_t, q_in, sink_w,
                len(q), length, self.kv_start[slot], q_pos0, cap, cap,
                tree_depth=tree_depth, tree_mask=tree_mask,
            )
        return super().k2v1_attention(slot, q, rel, proj_t, q_in, sink_w, length, q_pos0, tree_depth, tree_mask)

    def disk_prefill(self, dslot, q, rel, proj_t, q_in, sink_w, length, q_pos0):
        result = super().disk_prefill(dslot, q, rel, proj_t, q_in, sink_w, length, q_pos0)
        self.slab_bytes_read += length * TOKEN_RECORD_BYTES
        return result

    def _append_fp16(self, slot, kv, sliding):
        if kv.shape[1] == 8 and kv.shape[3] == 128:
            buf, length, *_ = self.update_kv_f16(slot, kv, sliding)
            return buf, length
        # Smaller synthetic models retain only their own head dimensions.
        cur = self.kv_len[slot]
        n = kv.shape[2]
        buf = self.kv_f16[slot]
        if cur + n > self.kv_cap[slot]:
            keep = min(cur, self.cfg.sliding_window_size) if sliding else cur
            self.kv_start[slot] += cur - keep
            cap = self._grow_cap(0 if sliding else self.kv_cap[slot], keep + n)
            new = mx.zeros((2, kv.shape[1], cap, kv.shape[3]), mx.float16)
            if keep:
                new[:, :, :keep, :] = buf[:, :, cur - keep : cur, :]
            buf = self.kv_f16[slot] = new
            self.kv_cap[slot] = cap
            cur = keep
        buf[:, :, cur : cur + n, :] = kv
        self.kv_len[slot] = cur + n
        self.kv_is_sliding[slot] = sliding
        return buf, cur + n

    def _read_slab(self, dslot, start, n):
        i8, sc = dslot.read_slab_mx(start, n)
        self.slab_bytes_read += i8.nbytes + sc.nbytes
        return i8, sc

    def attend(self, slot, sliding, q, k, v, rel, proj, q_in, sink_w):
        cfg = self.cfg
        t = q.shape[0]
        kv = mx.stack([k, v]).transpose(0, 2, 1, 3).astype(mx.float16)
        disk = not sliding and cfg.global_kv_mode == "k2v1_disk"
        if not sliding and cfg.global_kv_mode in ("k2v1", "k2v1_disk"):
            pad_h, pad_d = 8 - kv.shape[1], 128 - kv.shape[3]
            if pad_h or pad_d:
                kv = mx.pad(kv, [(0, 0), (0, pad_h), (0, 0), (0, pad_d)])
            _, length, *_ = self.update_kv_f16(slot, kv, False)
            if disk:
                dslot = self.kv_disk_lru[slot]
                if cfg.use_fast_metal:
                    return self._disk_attention(slot, dslot, q, rel, proj, q_in, sink_w, length)
                exact = self._read_slab(dslot, 0, length)
            else:
                exact = self.kv_q8_i8[slot], self.kv_q8_sc[slot]
                if cfg.use_fast_metal:
                    return self.k2v1_attention(
                        slot, q, rel, proj.T.astype(mx.float16), q_in, sink_w.astype(mx.float16), length, self.seq_len,
                    )[None]
            # Small geometries use the same codec with generic grouped attention.
            buf = kv_q8_dequantize(*exact)
            buf = buf[:, : cfg.num_key_value_heads, :, : cfg.head_dim]
        else:
            buf, length = self._append_fp16(slot, kv, sliding)
            if cfg.use_fast_metal:
                return gqa_relpos_sinks_sdpa_fast(
                    q,
                    buf,
                    rel,
                    proj.T.astype(mx.float16),
                    q_in,
                    sink_w.astype(mx.float16),
                    t,
                    length,
                    self.kv_start[slot],
                    self.seq_len,
                    self.kv_cap[slot],
                    sliding,
                )[None, :, :]
        keys, values = buf[:, :, :length, :].astype(mx.float32)
        d = mx.arange(t)[:, None] + length - t - mx.arange(length)[None, :]
        logits = ink.batched_matvec(rel, proj.T).transpose(1, 0, 2)
        bias = logits[:, mx.arange(t)[:, None], mx.clip(d, 0, cfg.rel_extent - 1)]
        bias = mx.where((d >= 0) & (d < cfg.rel_extent), bias, 0.0)
        allowed = (d >= 0) & (d < cfg.sliding_window_size) if sliding else d >= 0
        sinks = ink.batched_matvec(q_in, sink_w).transpose(0, 2, 1)[..., None]
        return ink._gqa_sdpa_sinks(
            q.transpose(1, 0, 2)[None],
            keys[None],
            values[None],
            bias[None],
            allowed,
            sinks,
            cfg.num_key_value_heads,
            cfg.num_attention_heads // cfg.num_key_value_heads,
            cfg.head_dim,
        )

    def _disk_attention(self, slot, dslot, q, rel, proj, q_in, sink_w, length):
        t = q.shape[0]
        pt, sw = proj.T.astype(mx.float16), sink_w.astype(mx.float16)
        if t > 8:
            return self.disk_prefill(dslot, q, rel, pt, q_in, sw, length, self.seq_len)[None]
        k, ks = self.kv_k_u8[slot], self.kv_k_sc[slot]
        v, vs = self.kv_v_u8[slot], self.kv_v_sc[slot]
        cap = self.kv_cap[slot]
        if length > dslot.lru_slots:
            scores = k2_lookahead_prob_score_fast(q[-1], k, ks, length, cap)
            top = min(self.prefetch_topk, dslot.lru_slots - dslot.recent_protect - dslot.n_sinks)
            ids = mx.argpartition(-scores, top - 1)[:top]
            dslot.start_prefetch(np.asarray(ids, dtype=np.int32), cur_len=length)
            dslot.finish_prefetch()
        buf, sc, pos, lookup, count = dslot.get_mlx_lru()
        return gqa_k2v1_lru_sdpa_fast(
            q,
            k,
            ks,
            v,
            vs,
            buf,
            sc,
            pos,
            count,
            lookup,
            rel,
            pt,
            q_in,
            sw,
            t,
            length,
            self.kv_start[slot],
            self.seq_len,
            cap,
            dslot.lru_slots,
        )[None, :, :]

    def kv_bytes(self):
        total = super().kv_bytes()
        for slot in self.kv_disk_lru:
            if slot is not None:
                total += slot.lru_tick_np.nbytes
                # The shared slot reports the host arrays only. The MLX
                # mirrors are allocated lazily by the first decode.
                total += sum(a.nbytes for a in vars(slot).values() if isinstance(a, mx.array))
        return total


def _dense_weight(w):
    if isinstance(w, mx.array):
        return w
    if w.fmt == "fp16":
        return w.weight
    if w.fmt == "lm8" and w.out is None:
        # Each row is Q @ R_in. Undo the rotation on the dequantized row.
        q = w.lut[w.codes[:, : w.n]] * w.scales.reshape(-1, 1)
        return rht_apply_out(q, w.signs)
    # Other packed steering matrices can have an independent output rotation.
    # Bound temporary storage by projecting a strip of basis vectors at a time.
    parts = []
    for i in range(0, w.n, 64):
        basis = mx.arange(i, min(w.n, i + 64))[:, None] == mx.arange(w.n)[None]
        parts.append(w(basis.astype(mx.float32)).T)
        mx.eval(parts[-1])
    return mx.concatenate(parts, axis=1)


class _Layer(ink.PackedDecoderLayer):
    """One physical decoder. The release loop supplies its visit and cross-pass messages."""

    def __init__(self, i, cfg, st, linears, moe, fast_luts=None):
        self.cfg = cfg
        self.moe = moe
        self.is_sliding = i in cfg.local_layer_ids
        self.is_block_boundary = i % cfg.n_layers_per_attn_res_block == 0
        p = f"model.layers.{i}."
        self.attn_q = st.get(p + "attention_input.query")
        self.mlp_q = st[p + "mlp_input.query"]
        self.norms = (
            [st[p + "input_layernorm.weight"]] * 3
            if self.is_sliding
            else [st[p + f"{a}_input_layernorm.weight"] for a in "qkv"]
        )
        self.post = st[p + "post_attention_layernorm.weight"]
        self.conv = [
            st[p + f"post_{part}_convolution.conv1d.weight"][:, 0, :].T for part in ("attention", "mlp")
        ]
        self.msg = {}
        if cfg.loop_start <= i < cfg.loop_end and cfg.loop_passes > 1:
            for name in ("q", "k", "v", "mlp"):
                prefix = p + name + "_message_gate."
                self.msg[name] = tuple(
                    linears[prefix + s] if prefix + s in linears else st[prefix + s + ".weight"]
                    for s in ("down_proj", "forget_gate_proj", "message_gate_proj")
                )
        p += "self_attn."
        self.q, self.k, self.v = [linears[p + a + "_proj.linear"] for a in "qkv"]
        self.o = linears[p + "o_proj.linear"]
        self.gate = linears[p + "o_proj.gate_proj"]
        self.rel = linears[p + "relative_position_bias.linear"]
        self.q_scale = st[p + "q_proj.norm.scale"]
        self.rel_scale = st[p + "relative_position_bias.norm.scale"]
        self.proj = st[p + "relative_position_bias.proj"]
        self.sink = st[p + "sink_proj.weight"]
        self.kv_conv = []
        for a in "kv":
            key = p + a + "_proj.sconv."
            if self.is_sliding:
                self.kv_conv.append(st[key + "conv1d.weight"][:, 0, :].T)
            else:
                proj = key + "weight_proj"
                self.kv_conv.append(
                    (st[key + "static_weight"], linears[proj] if proj in linears else st[proj + ".weight"])
                )

        self._fast = fast_luts is not None
        if self._fast:
            self._init_fast(i, fast_luts)

    def _init_fast(self, i, fast_luts):
        """Adapt stacked weights to the release decoder's forward_fast and approx_q_fast."""
        self.layer_idx = i
        self.is_loop = bool(self.msg)
        self.attn_in_q, self.mlp_in_q = self.attn_q, self.mlp_q
        self.post_attn_ln = self.post
        self.post_attn_conv_w, self.post_mlp_conv_w = self.conv
        self.rel_proj_t_f16 = self.proj.T.astype(mx.float16)
        self.sink_w_f16 = self.sink.astype(mx.float16)
        if self.is_sliding:
            self.in_ln = self.norms[0]
            self.k_conv_w, self.v_conv_w = self.kv_conv
        else:
            self.q_in_ln, self.k_in_ln, self.v_in_ln = self.norms
            self.qkv_in_ln = mx.stack(self.norms)
            (self.k_dyn_st, kp), (self.v_dyn_st, vp) = self.kv_conv
            self.k_dyn_pr_f16 = _dense_weight(kp).astype(mx.float16)
            self.v_dyn_pr_f16 = _dense_weight(vp).astype(mx.float16)

        def item(linear):
            return {
                "fmt": linear.fmt,
                "m": linear.m,
                "codes": linear.codes,
                "scales": linear.scales,
                "signs_in": linear.signs,
                "levels": linear.lut,
            }

        qkv = [self.q, self.k, self.v, self.rel, self.gate]
        self.qkv_stage = DenseStage([item(w) for w in qkv], 2304, fast_luts)
        self.q_only_stage = None  # lookahead reuses the Q slice
        self.qkv_out_rots = [w.out for w in qkv]
        self.has_qkv_out_rot = any(w is not None for w in self.qkv_out_rots[:4])
        self.o_stage = DenseStage([item(self.o)], 3072, fast_luts)
        self.o_out_rot = self.o.out
        # DenseStage packs through NumPy. Co-locate the two immutable code
        # streams in a single device allocation and release the host buffers.
        split = self.qkv_stage.codes.size
        codes = mx.concatenate([self.qkv_stage.codes, self.o_stage.codes])
        self.qkv_stage.codes, self.o_stage.codes = codes[:split], codes[split:]
        mx.eval(self.qkv_stage.codes, self.o_stage.codes)
        del self.q, self.k, self.v, self.rel, self.gate, self.o, self.kv_conv, self.proj, self.sink

        if self.msg:

            def pack(name):
                down, forget, message = (_dense_weight(w).astype(mx.bfloat16) for w in self.msg[name])
                h = self.cfg.hidden_size
                return down[:, :h], down[:, h:], mx.concatenate([forget, message])

            self.qkv_dh3, self.qkv_dm3, self.qkv_fm3 = (
                mx.stack(list(parts)) for parts in zip(*(pack(name) for name in "qkv"))
            )
            self.mlp_dh, self.mlp_dm, self.mlp_fm = pack("mlp")
            self.msg.clear()
        # Detach the packing graph now, while at most one layer's raw tensors are live.
        mx.eval([v for v in vars(self).values() if isinstance(v, mx.array)])

    def _dynamic(self, x, inputs, cache, slot, j):
        static, project = self.kv_conv[j]
        nh = self.cfg.num_key_value_heads
        if not isinstance(project, StackedLinear):
            return ink.dynamic_short_conv(x, inputs, static, project, nh, cache, slot, j)
        b, t, c = x.shape
        width = static.shape[0]
        ctx = cache.update_conv(slot, j, x, width).reshape(b, t + width - 1, nh, c // nh)
        weights = static.T.reshape(nh, c // nh, width) + project(inputs).reshape(b, t, nh, 1, width)
        # Dynamic lag zero is the current token, unlike the static Conv1d ordering.
        value = sum(ctx[:, width - lag - 1 : width - lag - 1 + t] * weights[..., lag] for lag in range(width))
        return (value.reshape(x.shape) + x) * (2 * width + 1) ** -0.5

    def _message(self, x, msg, name):
        weights = self.msg[name]
        if all(isinstance(w, mx.array) for w in weights):
            return ink.message_gate(x, msg, *weights, self.cfg.rms_norm_eps)

        def project(w, v):
            return w(v) if isinstance(w, StackedLinear) else v @ w.T

        cat = mx.concatenate([ink.unweighted_rms_norm(z) for z in (x, msg)], axis=-1)
        z = project(weights[0], cat)
        return (1 - mx.tanh(project(weights[1], z))) * x + mx.tanh(project(weights[2], z)) * msg

    def __call__(self, h, blocks, positions, cache, cache_slot, messages=None, kv_slot=None, kv_commit=True):
        cfg = self.cfg
        t = h.shape[1]
        if kv_slot is not None or not kv_commit:
            raise ValueError("stacked inference requires independent committed visits")
        inputs = ink.block_attn_res(self.attn_q, blocks, h) if self.attn_q is not None else (h,)
        if len(inputs) == 1:
            inputs = inputs * 3
        if messages is not None:
            inputs = [self._message(inputs[i], messages[i], a) for i, a in enumerate("qkv")]
        qi, ki, vi = [ink.rms_norm(x, w, cfg.rms_norm_eps) for x, w in zip(inputs, self.norms, strict=True)]
        q = self.q(qi).reshape(1, t, cfg.num_attention_heads, cfg.head_dim)
        q = ink.l2_clip(q * self.q_scale, cfg.qk_l2_clip_threshold)
        rel = self.rel(qi).reshape(1, t, cfg.num_attention_heads, cfg.d_rel)
        rel = ink.l2_clip(rel * self.rel_scale, cfg.rel_l2_clip_threshold)
        if not self.is_sliding:
            q, rel = [
                ink.log_scale(x, positions, cfg.log_scaling_alpha, cfg.log_scaling_n_floor) for x in (q, rel)
            ]
        kv = []
        for j, (linear, x) in enumerate(((self.k, ki), (self.v, vi))):
            if self.is_sliding:
                val = ink.short_conv(linear(x), self.kv_conv[j], cache, cache_slot, j)
            else:
                val = self._dynamic(linear(x), x, cache, cache_slot, j)
            kv.append(val.reshape(t, cfg.num_key_value_heads, cfg.head_dim))
        k = ink.l2_clip(kv[0], cfg.qk_l2_clip_threshold)
        v = ink.unweighted_rms_norm(kv[1], cfg.rms_norm_eps)
        att = cache.attend(cache_slot, self.is_sliding, q[0], k, v, rel[0], self.proj, qi, self.sink)
        o = self.o(att * mx.sigmoid(self.gate(qi)))
        residual = ink.short_conv(o, self.conv[0], cache, cache_slot, 2)
        if self.is_block_boundary:
            blocks = blocks + [h]
        else:
            residual = h + residual
        x = ink.block_attn_res(self.mlp_q, blocks, residual)[0]
        if messages is not None:
            x = self._message(x, messages[3], "mlp")
        y = self.moe(ink.rms_norm(x, self.post, cfg.rms_norm_eps))
        return residual + ink.short_conv(y, self.conv[1], cache, cache_slot, 3)


def _load_steering(path):
    # mx.load is lazy. Select text tensors before evaluation to avoid paging
    # any vision weights (including in a bundle with extra vision keys).
    st = {}
    for key, value in mx.load(str(path)).items():
        if not key.startswith(
            (
                "model.layers.",
                "model.embed_tokens.embed_norm.",
                "model.final_input",
                "model.message_input",
                "model.norm.",
                "model.final_norm.",
                "experts_",
            )
        ):
            continue
        if key.endswith("_input_q"):
            key = key.removesuffix("_q") + ".query"
        if key == "model.final_norm.weight":
            key = "model.norm.weight"
        dtype = mx.bfloat16 if "_message_gate." in key else mx.float32
        st[key] = value.astype(dtype)
    mx.eval(*st.values())
    return st


def process_footprint():
    """Darwin charges unified GPU allocations to footprint even when RSS omits them."""
    if sys.platform != "darwin":
        return {}
    # sys/resource.h, rusage_info_v4. The 16-byte UUID occupies words 0-1.
    info = (ctypes.c_uint64 * 37)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)):
        return {}
    return {
        "physical_footprint_mb": info[9] / 1e6,
        "peak_physical_footprint_mb": info[30] / 1e6,
        "os_bytes_read": info[18],
    }


def _process_memory():
    rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        **process_footprint(),
        "rss_mb": rss * 1024 / 1e6,
        "ru_maxrss_mb": peak * (1 if sys.platform == "darwin" else 1024) / 1e6,
        "mlx_active_mb": mx.get_active_memory() / 1e6,
        "mlx_peak_mb": mx.get_peak_memory() / 1e6,
        "mlx_cache_mb": mx.get_cache_memory() / 1e6,
    }


class Inkling2StackedMLX(ink.Inkling2LoopPackedMLX):
    """Single-stream text generation. prefill/decode_step return last-token [V] logits."""

    # Retaining the twelve loop layers in FP16 costs ~644 MB across passes.
    _cache_loop_weights = False

    def __init__(
        self,
        bundle,
        *,
        hot_fraction=0.25,
        cache_bytes=1_000_000_000,
        gate_kind="energy",
        gate_value=0.9,
        kv_mode="fp16",
        head_cache_bytes=StackedTwoStageLMHead.DEFAULT_CACHE_BYTES,
        head_topk: int | None = None,
        prefetch=True,
    ):
        root = self.packed_dir = Path(bundle)
        manifest = self.manifest = json.loads((root / "manifest.json").read_text())
        if manifest["format"] != "inkling-stacked-mac-v1" or manifest.get("partial"):
            raise ValueError("expected a complete inkling-stacked-mac-v1 bundle")
        cfg = self.cfg = _config(manifest["model_config"], kv_mode)
        self._fast = bool(cfg.use_fast_metal)
        self.split = None
        self.l18_memory = None
        self._old_cache_limit = mx.set_cache_limit(24_000_000)
        try:
            self._load(root, manifest, cfg, hot_fraction, cache_bytes, head_cache_bytes, head_topk, prefetch)
            self.set_gate(gate_kind, gate_value)
            gc.collect()
            mx.clear_cache()
        except BaseException:
            self.close()
            raise

    def _load(self, root, manifest, cfg, hot_fraction, cache_bytes, head_cache_bytes, head_topk, prefetch):
        luts = mx.load(str(root / manifest["luts_file"]))
        self.fast_luts = build_fast_luts(luts) if self._fast else None
        if self.fast_luts:
            luts["rtr2_g2"] = self.fast_luts["rtr2_g2"]
        st = _load_steering(root / manifest["steering_file"])
        self.final_in_q = st["model.final_input.query"]
        self.final_norm_w = st["model.norm.weight"]
        self.message_in_q = st.get("model.message_input.query")
        self.embed = StackedInt4Embed(
            root, manifest["embed"], st["model.embed_tokens.embed_norm.weight"], cfg.rms_norm_eps
        )
        self.store = StackedConditionalStore(
            root, manifest["experts"], cfg, hot_fraction, cache_bytes, prefetch=prefetch and self._fast
        )
        self.lm_head = StackedTwoStageLMHead(
            root,
            manifest["lm_head"],
            luts,
            cfg.final_logit_softcapping,
            head_cache_bytes,
            fast_luts=self.fast_luts,
            resident=self.store.resident,
            head_topk=head_topk,
        )
        if self.lm_head.dim != cfg.hidden_size or self.embed.dim != cfg.hidden_size:
            raise ValueError("text dimensions disagree")
        arrays = mx.load(str(root / manifest["attn_file"]))
        self.layers = []
        for i in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{i}."
            linears = {
                k: StackedLinear(k, meta, arrays, luts)
                for k, meta in manifest["non_expert"]["linears"].items()
                if k.startswith(prefix)
            }
            moe = StackedConditionalMoE(i, cfg, self.store, st, luts)
            layer = _Layer(i, cfg, st, linears, moe, self.fast_luts)
            self.layers.append(layer)
            if self._fast:
                for key in [k for k in arrays if k.startswith(prefix)]:
                    del arrays[key]
            del linears

        if self.store.prefetch_enabled:
            # The first pass and coda use physical slot IDs. Additional loop
            # passes occupy the appended cache slots in execution order.
            loop = list(range(cfg.loop_start, cfg.loop_end))
            schedule = (
                list(range(cfg.loop_end))
                + loop * (cfg.loop_passes - 1)
                + list(range(cfg.loop_end, cfg.num_hidden_layers))
            )
            slots = (
                list(range(cfg.loop_end))
                + list(range(cfg.num_hidden_layers, cfg.total_visits))
                + list(range(cfg.loop_end, cfg.num_hidden_layers))
            )
            for slot, current, nxt in zip(slots, schedule, schedule[1:]):
                target = self.layers[nxt].moe
                self.layers[current].moe.lookahead[slot] = (nxt, target.router, target.bias)

        # Count only retained weights. The packed stages replace their input matrices.
        tensors = {}

        def count(obj):
            if isinstance(obj, mx.array):
                tensors[id(obj)] = obj
            elif isinstance(obj, (StackedLinear, DenseStage, _Layer, StackedConditionalMoE)):
                count(vars(obj))
            elif isinstance(obj, dict):
                for v in obj.values():
                    count(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    count(v)

        count([self.final_in_q, self.final_norm_w, self.message_in_q, self.embed.norm, self.layers])
        mx.eval(list(tensors.values()))
        self.spine_bytes = sum(a.nbytes for a in tensors.values())

    def set_gate(self, kind, value=0):
        if kind not in ("threshold", "energy", "fixed", "base_only") or not np.isfinite(value):
            raise ValueError("invalid gate")
        if kind == "energy" and not 0 <= value <= 1:
            raise ValueError("energy fraction must be between zero and one")
        if kind == "fixed" and (value != int(value) or not 0 <= value <= self.cfg.num_experts_per_tok):
            raise ValueError("fixed gate requires an integer number of active experts")
        self.gate_kind, self.gate_value = kind, float(value)
        for layer in self.layers:
            layer.moe.set_gate(kind, value)

    def make_cache(self):
        return StackedCache(self.cfg)

    def close(self):
        if self._old_cache_limit is None:
            return
        # A context manager's target can stay in scope after exiting. Drop the
        # large weight owners now instead of waiting for that name to disappear.
        if hasattr(self, "embed"):
            self.embed.close()
        if hasattr(self, "layers"):
            self.layers.clear()
        for attr in ("lm_head", "store"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.close()
                delattr(self, attr)
        mx.set_cache_limit(self._old_cache_limit)
        self._old_cache_limit = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _last(self, ids, cache, *, with_hidden=False, prefill_chunk: int | None = None):
        if not len(ids):
            raise ValueError("prompt cannot be empty")
        default = 512 if self.cfg.global_kv_mode == "fp16" else (1024 if len(ids) < 32768 else 2048)
        chunk = prefill_size(prefill_chunk, len(ids), default)
        # Retain freed matrix and activation buffers for the next expert.
        # The small decode allocator cache would repeatedly discard them.
        old = mx.set_cache_limit(160_000_000) if self._fast and chunk >= GEMM_MIN_TOKENS else None
        try:
            for start in range(0, len(ids), chunk):
                last = start + chunk >= len(ids)
                taps = (self.cfg.total_visits,) if last and with_hidden else ()
                try:
                    result = self._forward_core(
                        ids[start : start + chunk], cache, skip_logits=not last, tap_visits=taps
                    )
                    if chunk > 1:
                        # Prefill attention reads Q8. Materialize the otherwise
                        # lazy K2V1 writes now so they cannot retain FP16 history.
                        if last and self._fast:
                            cache.trim_sliding()
                        mx.eval(result[0], *cache.state)
                    else:
                        mx.eval(result[0])
                except BaseException:
                    mx.synchronize()  # no outstanding GPU reader on a retry with a fresh cache
                    raise
                finally:
                    self.store.finish_token()
        finally:
            if old is not None:
                mx.set_cache_limit(old)
        logits = result[0][0, -1]
        return (logits, result[2][-1, 0]) if with_hidden else logits

    def prefill(self, ids, cache, prefill_chunk: int | None = None):
        return self._last(ids, cache, prefill_chunk=prefill_chunk)

    def decode_step(self, token_id, cache):
        return self._last([int(token_id)], cache)

    def generate(self, prompt_ids, max_new_tokens, *, eos_token_id=None):
        """Yield greedy token IDs. The first token comes from prefill."""
        if max_new_tokens <= 0:
            return
        cache = self.make_cache()
        try:
            logits = self.prefill(prompt_ids, cache)
            for i in range(max_new_tokens):
                token = int(mx.argmax(logits).item())
                yield token
                if token == eos_token_id or i + 1 == max_new_tokens:
                    break
                logits = self.decode_step(token, cache)
        finally:
            cache.close()

    def memory_report(self, cache=None):
        s = self.store
        return dict(
            pinned_attn_spine_mb=self.spine_bytes / 1e6,
            lm_head_pinned_mb=self.lm_head.pinned_bytes / 1e6,
            lm_head_lru_mb=self.lm_head.cache_cur_bytes / 1e6,
            experts_pinned_mb=s.pinned_bytes / 1e6,
            lru_cache_limit_mb=s.cache_limit / 1e6,
            lru_cache_cur_mb=s.cache_cur_bytes / 1e6,
            lru_cache_peak_mb=s.cache_peak_bytes / 1e6,
            embed_pages_mb=self.embed.unique_pages * self.embed.PAGE / 1e6,
            vision_mb=0,
            kv_ram_mb=cache.kv_bytes() / 1e6 if cache else 0,
            kv_disk_mb=cache.kv_disk_bytes() / 1e6 if cache else 0,
            **_process_memory(),
        )

    def verify_parity(self):
        """Compare scores at the checkpoint IDs, even if their ordering changes."""
        check = self.manifest.get("parity_check")
        if not check:
            return {"available": False}
        thresholds = self.manifest["experts"].get("thresholds") or self.manifest.get("thresholds", {})
        original = self.gate_kind, self.gate_value
        cases = {}
        for name, item in check.items():
            if not isinstance(item, dict) or "pytorch_top10_ids" not in item:
                continue
            if name.startswith("threshold_m"):
                gate = ("threshold", thresholds[name.removeprefix("threshold_m")])
            elif name.startswith("cover_"):
                gate = ("energy", float(name.removeprefix("cover_")) / 100)
            elif name == "base_only":
                gate = ("base_only", 0)
            else:
                gate = (item.get("gate_kind", name), item.get("gate_value", original[1]))
            cases[name] = (item, gate)
        if not cases and "pytorch_top10_ids" in check:
            # checkpoint_logits copies threshold_m4 into the flat fields.
            gate = (check.get("gate_kind", original[0]), check.get("gate_value", original[1]))
            if "gate_kind" not in check and "gate_value" not in check and "4" in thresholds:
                gate = ("threshold", thresholds["4"])
            cases["default"] = (check, gate)
        if not cases:
            raise ValueError("unrecognized parity_check layout")
        results = {}
        try:
            for name, (item, gate) in cases.items():
                self.set_gate(*gate)
                cache = self.make_cache()
                try:
                    prompt = item.get("prompt_ids", check.get("prompt_ids"))
                    logits, h = self._last(prompt, cache, with_hidden=True)
                    scores = np.asarray(logits)
                    reference = np.asarray(item["pytorch_top10_logits"], dtype=np.float32).ravel()
                    ids = np.asarray(item["pytorch_top10_ids"], dtype=np.int32).ravel()
                    if (
                        not ids.size
                        or len(ids) != len(reference)
                        or ids.min() < 0
                        or ids.max() >= len(scores)
                        or not np.isfinite(scores).all()
                    ):
                        raise ValueError("invalid parity checkpoint or non-finite logits")
                    top = np.argsort(-scores)[: len(ids)]
                    diff = np.abs(scores[ids] - reference)
                    norm = float(mx.linalg.norm(h).item())
                    results[name] = {
                        "gate": gate[0],
                        "gate_value": gate[1],
                        "max_logit_diff": float(diff.max()),
                        "top1_match": bool(top[0] == ids[0]),
                        "top5_overlap": len(set(top[:5]) & set(ids[:5])),
                        "exact_top10": bool(np.array_equal(top, ids) and not diff.any()),
                        "mlx_top10_ids": top.tolist(),
                        "mlx_top10_logits": scores[top].tolist(),
                        "mlx_last_hidden_norm": norm,
                        "last_hidden_norm_diff": abs(norm - float(item["pytorch_last_hidden_norm"])),
                    }
                finally:
                    cache.close()
        finally:
            self.set_gate(*original)
        return {
            "available": True,
            "by_mode": results,
            "max_logit_diff": max(r["max_logit_diff"] for r in results.values()),
            "top1_match": all(r["top1_match"] for r in results.values()),
            "top5_overlap": min(r["top5_overlap"] for r in results.values()),
        }


def load_inkling_stacked(path, *, memory_preset=None, cache_mb=None, hot_fraction=None,
                         head_topk=None, prefetch=True, global_kv_mode=None):
    """Load the packed model and the same streaming tokenizer as standard Inkling."""
    from mlx_lm.utils import load_tokenizer
    from runtime_cuda.inkling.stacked.tokenizer import ensure_chat_template

    path = Path(path)
    global_kv_mode = _kv_mode(global_kv_mode)
    preset = resolve_stacked_preset(
        json.loads((path / "manifest.json").read_text()), memory_preset=memory_preset,
        cache_mb=cache_mb, hot_fraction=hot_fraction, head_topk=head_topk, prefetch=prefetch,
    )
    tokenizer = load_tokenizer(path)
    ensure_chat_template(getattr(tokenizer, "_tokenizer", tokenizer))
    model = Inkling2StackedMLX(
        path, hot_fraction=preset["hot_fraction"], cache_bytes=preset["cache_bytes"],
        gate_kind=preset["gate_kind"], gate_value=preset["gate_value"], kv_mode=global_kv_mode,
        head_topk=preset["head_topk"], prefetch=preset["prefetch"],
    )
    model.active_memory_preset = preset["preset"]
    return model, tokenizer


def _stream_counts(model):
    store = model.store
    # Embeddings are memory mapped. Count newly touched pages and coalesced head reads.
    disk = store.bytes_read + model.lm_head.pread_bytes + model.embed.cold_bytes
    hits = store.base_pinned_hits + store.base_lru_hits + store.res_lru_hits
    requests = store.token_visits * model.cfg.num_experts_per_tok + store.expanded
    return disk, hits, requests


def stream_stacked(
    model, prompt_ids, *, max_tokens, eos_ids=(), temp=0.0, top_p=1.0, top_k=0, seed=None,
    max_thinking_tokens=None, stats_out=None, prefill_chunk: int | None = None,
) -> Iterator[list[int]]:
    """Yield raw tokens, including EOS, while retaining the model's warm expert cache."""
    from runtime_mlx.inkling.generate import FORCED_THINK_EXIT, _ThinkCapState
    from runtime_mlx.qwen4.model import _sample_next_mx

    if not len(prompt_ids):
        raise ValueError("prompt must contain at least one token")
    if temp < 0 or not 0 <= top_p <= 1 or type(top_k) is not int or top_k < 0:
        raise ValueError("temp and top_k must be nonnegative and top_p must be in [0, 1]")
    if type(max_tokens) is not int:
        raise ValueError("max_tokens must be an integer")
    if max_tokens <= 0:
        return
    eos = set(eos_ids)
    cap = _ThinkCapState(max_thinking_tokens) if max_thinking_tokens is not None else None
    forced = iter(())
    key = mx.random.key(seed & ((1 << 64) - 1)) if temp and seed is not None else None
    if stats_out is not None:
        disk, hits, requests = _stream_counts(model)
    emitted = 0
    prompt_s = rounds_s = 0.0
    cache = model.make_cache()
    try:
        start = time.perf_counter()
        logits = model.prefill(prompt_ids, cache, prefill_chunk=prefill_chunk)
        while True:
            token = next(forced, None)
            if token is None:
                draw = None
                if key is not None:
                    key, draw = mx.random.split(key)
                token = _sample_next_mx(logits, temp, top_p, top_k, key=draw)
            if cap is not None and cap.step(token, eos):
                forced = iter(FORCED_THINK_EXIT)
            if emitted == 0:
                prompt_s = time.perf_counter() - start
            else:
                rounds_s += time.perf_counter() - start
            emitted += 1
            yield [token]
            if emitted == max_tokens or token in eos:
                break
            start = time.perf_counter()
            logits = model.decode_step(token, cache)
    finally:
        cache.close()
        if stats_out is not None:
            end_disk, end_hits, end_requests = _stream_counts(model)
            stats_out.update(
                global_kv_mode=model.cfg.global_kv_mode,
                prompt_s=prompt_s, rounds_s=rounds_s, tokens=emitted, decode_tokens=max(0, emitted - 1),
                memory_preset=getattr(model, "active_memory_preset", None),
                mlx_peak_gb=mx.get_peak_memory() / 1e9,
                ssd_mb_per_tok=(end_disk - disk) / max(1, emitted) / 1e6,
                l1_hit_rate=(end_hits - hits) / max(1, end_requests - requests),
            )
