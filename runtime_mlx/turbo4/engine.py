"""Apple Silicon MLX Turbo4 (`turbo4-packed-1`) 4-Bit LookAtMyQuant Speculative Engine.

Runs 100% locally on Apple Silicon with:
  - Metal 4 `mpp::tensor_ops::matmul2d` (`HW-INT4`) on Apple M5+ GPUs (automatic fallback to
    MLX native 4-bit `quantized_matmul` on M1–M4 Macs)
  - Fused custom Metal kernels for GatedDeltaNet (24 layers), FullAttn (8 layers), Block-128 RHT,
    and 128-thread on-GPU dynamic beam tree construction
  - Bundled 4-bit EAGLE-3 v4 / v5 1-layer MTP drafters + frequency-ranked 32K shortlist
  - `AutoDyn16` (`DynBeam16_D6_B5` + zero-draft `chain_L31` 4-gram suffix lookup) with 100%
    bit-exact greedy parity against single-token dense 4-bit decode
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .metal import (
    has_metal4_mpp,
    m5_add_rmsnorm_rht128_split,
    m5_argmax_shortlist_f16,
    m5_beam_expand_step,
    m5_build_dynamic_tree,
    m5_deltanet_commit_one,
    m5_deltanet_t1_rht128,
    m5_deltanet_tree_rht128,
    m5_fullattn_kv_prep,
    m5_fullattn_tree_attn_rht128,
    m5_fuse_h10_h20_rht128,
    m5_hw_i4_lm_argmax,
    m5_hw_i4_mm,
    m5_mtp_embed_norm_cat_rht128,
    m5_reduce_rmsnorm_rht128,
    m5_rmsnorm_rht128,
    m5_silu_mul_rht128_split,
    m5_topk3_shortlist_f16,
    m5_topk3_shortlist_f16_prob,
    m5_topk4_logp_shortlist_f16,
    m5_tree_verify_accept,
    pack_mlx_qmv,
    tile_pack_hw_i4,
)
from .tree import StaticTreeTopology, preset_trees


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(path: Path, verify: bool) -> dict[str, Any]:
    file = path / "manifest.json"
    if not file.exists():
        file = path / "meta.json"
        if not file.exists():
            raise FileNotFoundError(f"no manifest.json found in {path}")
    manifest = json.loads(file.read_text())
    if verify and isinstance(manifest.get("sha256"), dict):
        for name, expected in manifest["sha256"].items():
            if (path / name).exists():
                got = _sha256_file(path / name)
                if got != expected:
                    raise ValueError(f"SHA-256 mismatch for {name}: expected {expected}, got {got}")
    return manifest


def _load_embedding(path: Path) -> mx.array:
    if not path.exists():
        raise FileNotFoundError(f"missing {path.name} in {path.parent}")
    arrays = mx.load(str(path))
    key = "embed_tokens" if "embed_tokens" in arrays else next(iter(arrays))
    return arrays[key].astype(mx.bfloat16)


def _projection_groups(is_fa: bool):
    """Packed key, input rotation, and projections in packed row order."""
    if is_fa:
        yield "W_qkv", "attn_in", (
            ("self_attn.q_proj", 8192), ("self_attn.k_proj", 1024), ("self_attn.v_proj", 1024),
        )
        yield "W_o", "attn_out", (("self_attn.o_proj", 2560),)
    else:
        yield "W_qkvzba", "attn_in", (
            ("linear_attn.in_proj_qkv", 8192), ("linear_attn.in_proj_z", 4096),
            ("linear_attn.in_proj_b", 32), ("linear_attn.in_proj_a", 32),
        )
        yield "W_out", "attn_out", (("linear_attn.out_proj", 2560),)
    yield "W_gate_up", "mlp_in", (("mlp.gate_proj", 9216), ("mlp.up_proj", 9216))
    yield "W_down", "mlp_down", (("mlp.down_proj", 2560),)


def block128_rht_mx(x: mx.array, signs: mx.array) -> mx.array:
    """Apply the same signed, orthonormal 128-wide transform as the Metal kernels."""
    return mx.hadamard_transform((x * signs).reshape(-1, 128)).reshape(x.shape)


class Turbo4LinearMLX(nn.Module):
    """Frozen 4-bit projection with native MLX gradients through its input."""

    def __init__(self, packed, rht_signs: mx.array):
        super().__init__()
        self.weight, self.scales, self.biases = packed
        self.rht_signs = rht_signs
        self.out_features, self.in_features = self.weight.shape[0], self.weight.shape[1] * 8
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        h = block128_rht_mx(x, self.rht_signs)
        if x.dtype != mx.float32:
            h = h.astype(mx.float16)
        return mx.quantized_matmul(
            h, self.weight, self.scales, self.biases, transpose=True, group_size=128, bits=4,
        ).astype(x.dtype)

    def to_lora(self, r: int = 8, scale: float = 20.0, dropout: float = 0.0):
        from ..lora import LAMQLoRALinear

        return LAMQLoRALinear(self, r=r, scale=scale, dropout=dropout)


class _SafetensorsReader:
    """Zero-PyTorch safetensors tensor reader preferring `safetensors.numpy` with `mx.load` fallback."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._sf = None
        self._mx_dict: dict[str, mx.array] | None = None

    def __enter__(self) -> _SafetensorsReader:
        try:
            from safetensors.numpy import safe_open

            self._sf = safe_open(str(self._path), framework="numpy")
        except ImportError:
            self._mx_dict = dict(mx.load(str(self._path)))
        return self

    def __exit__(self, *_exc) -> None:
        if self._sf is not None:
            self._sf.__exit__(None, None, None)
            self._sf = None
        self._mx_dict = None

    def keys(self) -> set[str]:
        if self._sf is not None:
            return set(self._sf.keys())
        assert self._mx_dict is not None
        return set(self._mx_dict.keys())

    def get_numpy(self, key: str) -> np.ndarray:
        if self._sf is not None:
            return self._sf.get_tensor(key)
        assert self._mx_dict is not None
        return np.array(self._mx_dict.pop(key), copy=False)


class _SuffixLookup:
    """O(1) risk-free prompt + generated suffix lookup (2/3/4-gram, up to 31-token bursts)."""

    def __init__(self) -> None:
        self.hist: list[int] = []
        self.idx4: dict[tuple[int, int, int, int], int] = {}
        self.idx3: dict[tuple[int, int, int], int] = {}
        self.idx2: dict[tuple[int, int], int] = {}

    def reset(self, prompt_ids: Sequence[int]) -> None:
        self.hist = []
        self.idx4.clear()
        self.idx3.clear()
        self.idx2.clear()
        self.extend(prompt_ids)

    def extend(self, toks: Sequence[int]) -> None:
        h = self.hist
        i2, i3, i4 = self.idx2, self.idx3, self.idx4
        for t in toks:
            pos = len(h)
            h.append(int(t))
            if pos >= 2:
                i2[(h[pos - 2], h[pos - 1])] = pos
            if pos >= 3:
                i3[(h[pos - 3], h[pos - 2], h[pos - 1])] = pos
            if pos >= 4:
                i4[(h[pos - 4], h[pos - 3], h[pos - 2], h[pos - 1])] = pos

    def query(self, n_out: int = 3) -> list[int] | None:
        h = self.hist
        L = len(h)
        pos = None
        if L >= 4:
            p = self.idx4.get((h[-4], h[-3], h[-2], h[-1]))
            if p is not None and p + n_out <= L - 1:
                pos = p
        if pos is None and L >= 3:
            p = self.idx3.get((h[-3], h[-2], h[-1]))
            if p is not None and p + n_out <= L - 1:
                pos = p
        if pos is None and L >= 2:
            p = self.idx2.get((h[-2], h[-1]))
            if p is not None and p + n_out <= L - 1:
                pos = p
        return h[pos : pos + n_out] if pos is not None else None

    def query_long(self, min_len: int = 6, max_len: int = 31) -> list[int] | None:
        h = self.hist
        L = len(h)
        if L < 4:
            return None
        p = self.idx4.get((h[-4], h[-3], h[-2], h[-1]))
        if p is None:
            return None
        avail = L - p
        if avail < min_len:
            return None
        return h[p : p + min(avail, max_len)]


def _tree_to_mx(tr: StaticTreeTopology) -> dict[str, Any]:
    target_m = 32 if tr.M > 16 else 16
    pad = max(0, target_m - tr.M)
    node_anc3 = (
        tr.node_anc3
        if pad == 0
        else np.concatenate([tr.node_anc3, np.full((pad, 3), -1, dtype=np.int32)], axis=0)
    )
    node_depth = (
        tr.node_depth
        if pad == 0
        else np.concatenate([tr.node_depth, np.zeros((pad,), dtype=np.int32)], axis=0)
    )
    anc_mask = (
        tr.anc_mask
        if pad == 0
        else np.concatenate([tr.anc_mask, np.ones((pad,), dtype=np.uint32)], axis=0)
    )
    d = {
        "M": tr.M,
        "pad": pad,
        "path_nodes": mx.array(tr.path_nodes, dtype=mx.int32),
        "path_wr": mx.array(tr.path_write_mask, dtype=mx.int32),
        "node_anc3": mx.array(node_anc3, dtype=mx.int32),
        "node_depth": mx.array(node_depth, dtype=mx.int32),
        "anc_mask": mx.array(anc_mask, dtype=mx.uint32),
        "tree_children": mx.array(tr.tree_children, dtype=mx.int32),
    }
    mx.eval(
        d["path_nodes"],
        d["path_wr"],
        d["node_anc3"],
        d["node_depth"],
        d["anc_mask"],
        d["tree_children"],
    )
    return d


def _sample_from_logits(logits_1d: mx.array, temp: float, top_p: float) -> int:
    if temp <= 0.0:
        tok = mx.argmax(logits_1d).astype(mx.int32)
        mx.eval(tok)
        return int(tok.item())
    scaled = logits_1d.astype(mx.float32) / float(temp)
    if 0.0 < top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        idx = mx.argsort(-probs)
        sorted_probs = probs[idx]
        cum = mx.cumsum(sorted_probs)
        keep = cum - sorted_probs < float(top_p)
        filtered = mx.where(keep, sorted_probs, mx.zeros_like(sorted_probs))
        filtered = filtered / mx.maximum(mx.sum(filtered), 1e-12)
        pick = mx.random.categorical(mx.log(mx.maximum(filtered, 1e-30)))
        tok = idx[pick].astype(mx.int32)
    else:
        tok = mx.random.categorical(scaled).astype(mx.int32)
    mx.eval(tok)
    return int(tok.item())


class Turbo4MLXEngine:
    """Native Apple Silicon MLX 4-Bit LookAtMyQuant Turbo4 (`turbo4-packed-1`) Speculative Engine."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        verify: bool = True,
        mtp_variant: str = "auto",
        shortlist_kind: str = "auto",
        shortlist_size: int = 32768,
        max_seq: int = 4096,
        use_hw_i4: bool | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.manifest = _load_manifest(self.model_dir, verify)
        self._adapters = {}

        self.weights_file = str(self.manifest.get("weights_file", "weights.safetensors"))
        self.embed_file = str(self.manifest.get("embed_file", "embed_tokens.safetensors"))
        self.vocab_size = int(self.manifest["vocab_size"])
        self.rope_scale = float(self.manifest.get("rope_scale", 1.0))
        self.max_position_embeddings = int(self.manifest.get("max_position_embeddings", 262144))
        self.use_hw_i4 = has_metal4_mpp() if use_hw_i4 is None else bool(use_hw_i4)
        self.backend_name = "metal4-hw-int4" if self.use_hw_i4 else "mlx-qmv"

        self.embed_w = _load_embedding(self.model_dir / self.embed_file)
        mx.eval(self.embed_w)

        self._lm_head_qmv: Any = None
        self.shortlist_ids_bank: dict[str, np.ndarray] = {}
        self._shortlist_cache: dict[tuple[str, int], tuple[mx.array, Any, Any]] = {}
        self.mtp_banks: dict[str, dict[str, Any]] = {}
        self._mtp_specs: dict[str, dict[str, Any]] = {}

        if isinstance(self.manifest.get("mtp_drafters"), dict):
            for name, spec in self.manifest["mtp_drafters"].items():
                self._mtp_specs[name] = dict(spec)
        else:
            for name, fname, has_3l in (
                ("eagle3_v4", "mtp_eagle3_v4.safetensors", False),
                ("eagle3_v4", "m5_mtp_eagle3_v4.safetensors", False),
                ("eagle3_v5", "mtp_eagle3_v5.safetensors", True),
                ("eagle3_v5", "m5_mtp_eagle3_v5.safetensors", True),
            ):
                if name not in self._mtp_specs and (self.model_dir / fname).exists():
                    self._mtp_specs[name] = {
                        "file": fname,
                        "prefix": f"mtp_{name}",
                        "shortlist_key": "shortlist_freq_32k",
                        "has_3layer_fuse": has_3l,
                    }

        weights_path = self.model_dir / self.weights_file
        with _SafetensorsReader(weights_path) as f:
            keys = f.keys()
            self.final_norm_w = mx.array(f.get_numpy("final_norm_w")).astype(mx.bfloat16)
            self._inv_freq_np = f.get_numpy("inv_freq").astype(np.float32)
            self.max_seq = 0
            self.cos_tab = mx.zeros((0, 64), dtype=mx.float32)
            self.sin_tab = mx.zeros((0, 64), dtype=mx.float32)
            self._ensure_seq(max_seq)

            if "shortlist_32k" in keys:
                self.shortlist_ids_bank["raw"] = f.get_numpy("shortlist_32k").astype(np.int32)
            q_lm_np = f.get_numpy("lm_head.q")
            s_lm_np = f.get_numpy("lm_head.s")
            self.rht_lm = mx.array(f.get_numpy("rht.lm_head"), dtype=mx.float32)
            if self.use_hw_i4:
                self.lm_head_pack = tile_pack_hw_i4(q_lm_np, s_lm_np, N_tile=128)
            else:
                self.lm_head_pack = None
                self._lm_head_qmv = pack_mlx_qmv(q_lm_np, s_lm_np)

            self.layers: list[dict[str, Any]] = []
            dn_slot, fa_slot = 0, 0
            for lmeta in self.manifest["layers"]:
                li = int(lmeta["idx"])
                is_fa = bool(lmeta["is_fa"])
                p = f"L{li}"
                rec: dict[str, Any] = {
                    "idx": li,
                    "is_fa": is_fa,
                    "in_norm_w": mx.array(f.get_numpy(f"{p}.in_norm_w")).astype(mx.bfloat16),
                    "post_norm_w": mx.array(f.get_numpy(f"{p}.post_norm_w")).astype(mx.bfloat16),
                    "rht_attn_in": mx.array(f.get_numpy(f"rht.{p}.attn_in"), dtype=mx.float32),
                    "rht_attn_out": mx.array(f.get_numpy(f"rht.{p}.attn_out"), dtype=mx.float32),
                    "rht_mlp_in": mx.array(f.get_numpy(f"rht.{p}.mlp_in"), dtype=mx.float32),
                    "rht_mlp_down": mx.array(f.get_numpy(f"rht.{p}.mlp_down"), dtype=mx.float32),
                    "W_gate_up": self._pack_target(f.get_numpy(f"{p}.W_gate_up.q"), f.get_numpy(f"{p}.W_gate_up.s")),
                    "W_down": self._pack_target(f.get_numpy(f"{p}.W_down.q"), f.get_numpy(f"{p}.W_down.s")),
                }
                if is_fa:
                    rec["fa_slot"] = fa_slot
                    fa_slot += 1
                    rec["W_qkv"] = self._pack_target(f.get_numpy(f"{p}.W_qkv.q"), f.get_numpy(f"{p}.W_qkv.s"))
                    rec["W_o"] = self._pack_target(f.get_numpy(f"{p}.W_o.q"), f.get_numpy(f"{p}.W_o.s"))
                    rec["q_norm_w"] = mx.array(f.get_numpy(f"{p}.q_norm_w")).astype(mx.bfloat16)
                    rec["k_norm_w"] = mx.array(f.get_numpy(f"{p}.k_norm_w")).astype(mx.bfloat16)
                else:
                    rec["dn_slot"] = dn_slot
                    dn_slot += 1
                    rec["W_qkvzba"] = self._pack_target(f.get_numpy(f"{p}.W_qkvzba.q"), f.get_numpy(f"{p}.W_qkvzba.s"))
                    rec["W_out"] = self._pack_target(f.get_numpy(f"{p}.W_out.q"), f.get_numpy(f"{p}.W_out.s"))
                    rec["conv1d_w"] = mx.array(f.get_numpy(f"{p}.conv1d_w")).astype(mx.bfloat16)
                    rec["A_exp_neg"] = mx.array(f.get_numpy(f"{p}.A_exp_neg"), dtype=mx.float32)
                    rec["dt_bias"] = mx.array(f.get_numpy(f"{p}.dt_bias"), dtype=mx.float32)
                    rec["dn_norm_w"] = mx.array(f.get_numpy(f"{p}.dn_norm_w"), dtype=mx.float32)
                    rec["dn_norm_eps"] = float(lmeta["dn_norm_eps"])
                self.layers.append(rec)

            for legacy_v, pref in (("eagle3_v2", "mtp_eagle3_v2"), ("stock", "mtp_stock")):
                if f"{pref}.fc.q" in keys and legacy_v not in self._mtp_specs:
                    self._mtp_specs[legacy_v] = {
                        "file": self.weights_file,
                        "prefix": pref,
                        "has_3layer_fuse": False,
                    }

            if mtp_variant == "auto":
                pref_default = str(self.manifest.get("default_mtp_mlx", "eagle3_v4"))
                if pref_default in self._mtp_specs:
                    mtp_variant = pref_default
                elif self._mtp_specs:
                    mtp_variant = next(iter(self._mtp_specs))
                else:
                    mtp_variant = "none"

            self.mtp: dict[str, Any] | None = None
            self.mtp_variant = mtp_variant
            if mtp_variant != "none":
                self._load_mtp_variant(mtp_variant)
                self.mtp = self.mtp_banks[mtp_variant]

            if shortlist_kind == "auto":
                shortlist_kind = (
                    "freq"
                    if ("freq" in self.shortlist_ids_bank and mtp_variant in ("eagle3_v4", "eagle3_v5"))
                    else ("freq" if "freq" in self.shortlist_ids_bank else "raw")
                )
            if self.shortlist_ids_bank:
                self._pack_shortlist_from_lm(q_lm_np, s_lm_np, shortlist_kind, shortlist_size)
            else:
                self.sl32_ids = mx.zeros((0,), dtype=mx.int32)
                self.short32k_pack = None
                self.short32k_qmv = None
                self.shortlist_kind = "none"
                self.shortlist_size = 0

        self._last_step1_prob: mx.array | None = None
        self._last_logp4: mx.array | None = None
        self._last_h10: mx.array | None = None
        self._last_h20: mx.array | None = None

        self.tree_objs = preset_trees()
        self.trees = {k: _tree_to_mx(v) for k, v in self.tree_objs.items()}
        self.t1_depth = mx.array([0], dtype=mx.int32)
        self.causal_depths = [mx.array(list(range(k)), dtype=mx.int32) for k in range(1, 33)]
        self.d_lvl = [mx.array([d] * 4, dtype=mx.int32) for d in range(14)]
        self.chain_masks = [mx.array([(1 << (s + 1)) - 1], dtype=mx.uint32) for s in range(14)]
        self.zeros_4 = mx.zeros((4,), dtype=mx.int32)
        self.pid_1234 = mx.array([1, 2, 3, 4], dtype=mx.int32)
        self.mask_init4 = mx.array([1, 2, 4, 8], dtype=mx.uint32)
        self.dm = {
            "d3_l1": mx.array([1 << 0, 1 << 1, 1 << 2], dtype=mx.uint32),
            "d3_l2": mx.array([(1 << 0) | (1 << 3), (1 << 0) | (1 << 4), (1 << 1) | (1 << 5), (1 << 2) | (1 << 6)], dtype=mx.uint32),
            "t12_l1": mx.array([1 << 0, 1 << 1, 1 << 2], dtype=mx.uint32),
            "t12_l2": mx.array([(1 << 0) | (1 << 3), (1 << 1) | (1 << 4), (1 << 2) | (1 << 5)], dtype=mx.uint32),
            "t12_l3": mx.array([(1 << 0) | (1 << 3) | (1 << 6), (1 << 2) | (1 << 5) | (1 << 7)], dtype=mx.uint32),
            "t16_l1": mx.array([1 << 0, 1 << 1, 1 << 2], dtype=mx.uint32),
            "t16_l2": mx.array([(1 << 0) | (1 << 3), (1 << 0) | (1 << 4), (1 << 1) | (1 << 5), (1 << 2) | (1 << 6)], dtype=mx.uint32),
            "t16_l3": mx.array([(1 << 0) | (1 << 3) | (1 << 7), (1 << 0) | (1 << 4) | (1 << 8), (1 << 1) | (1 << 5) | (1 << 9)], dtype=mx.uint32),
            "t16_l4": mx.array([(1 << 0) | (1 << 3) | (1 << 7) | (1 << 10)], dtype=mx.uint32),
            "d6_l1": mx.array([1 << 0, 1 << 1, 1 << 2], dtype=mx.uint32),
            "d6_l2": mx.array([(1 << 0) | (1 << 3), (1 << 0) | (1 << 4), (1 << 1) | (1 << 5), (1 << 2) | (1 << 6)], dtype=mx.uint32),
            "d6_l3": mx.array([(1 << 0) | (1 << 3) | (1 << 7), (1 << 0) | (1 << 4) | (1 << 8)], dtype=mx.uint32),
            "d6_l4": mx.array([(1 << 0) | (1 << 3) | (1 << 7) | (1 << 9)], dtype=mx.uint32),
            "d6_l5": mx.array([(1 << 0) | (1 << 3) | (1 << 7) | (1 << 9) | (1 << 10)], dtype=mx.uint32),
            "d7_l1": mx.array([1 << 0, 1 << 1, 1 << 2], dtype=mx.uint32),
            "d7_l2": mx.array([(1 << 0) | (1 << 3), (1 << 0) | (1 << 4), (1 << 1) | (1 << 5)], dtype=mx.uint32),
            "d7_l3": mx.array([(1 << 0) | (1 << 3) | (1 << 6), (1 << 0) | (1 << 4) | (1 << 7)], dtype=mx.uint32),
            "d7_l4": mx.array([(1 << 0) | (1 << 3) | (1 << 6) | (1 << 8)], dtype=mx.uint32),
            "d7_l5": mx.array([(1 << 0) | (1 << 3) | (1 << 6) | (1 << 8) | (1 << 9)], dtype=mx.uint32),
            "d7_l6": mx.array([(1 << 0) | (1 << 3) | (1 << 6) | (1 << 8) | (1 << 9) | (1 << 10)], dtype=mx.uint32),
            "d9_l1": mx.array([1 << 0, 1 << 1, 1 << 2], dtype=mx.uint32),
            "d9_l2": mx.array([(1 << 0) | (1 << 3), (1 << 0) | (1 << 4)], dtype=mx.uint32),
            "d9_l3": mx.array([(1 << 0) | (1 << 3) | (1 << 5)], dtype=mx.uint32),
            "d9_l4": mx.array([(1 << 0) | (1 << 3) | (1 << 5) | (1 << 6)], dtype=mx.uint32),
            "d9_l5": mx.array([(1 << 0) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7)], dtype=mx.uint32),
            "d9_l6": mx.array([(1 << 0) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8)], dtype=mx.uint32),
            "d9_l7": mx.array([(1 << 0) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9)], dtype=mx.uint32),
            "d9_l8": mx.array([(1 << 0) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10)], dtype=mx.uint32),
        }
        self.idx_0012 = mx.array([0, 0, 1, 2], dtype=mx.int32)
        self.idx_001 = mx.array([0, 0, 1], dtype=mx.int32)
        self.idx_00 = mx.array([0, 0], dtype=mx.int32)
        self.idx_02 = mx.array([0, 2], dtype=mx.int32)
        self.prefill_win = mx.array(list(range(16)), dtype=mx.int32)
        self.prefill_ks = [mx.array([k], dtype=mx.int32) for k in range(1, 17)]
        self.dummy_kv = mx.zeros((4, 1, 256), dtype=mx.bfloat16)
        self.pad_zeros = {k: mx.zeros((k,), dtype=mx.int32) for k in range(1, 32)}
        mx.eval(
            self.final_norm_w,
            self.cos_tab,
            self.sin_tab,
            self.sl32_ids,
            self.rht_lm,
            self.t1_depth,
            self.idx_0012,
            self.idx_001,
            self.idx_00,
            self.idx_02,
            self.prefill_win,
            self.dummy_kv,
            self.zeros_4,
            self.pid_1234,
            self.mask_init4,
            *self.pad_zeros.values(),
            *self.prefill_ks,
            *self.causal_depths,
            *self.d_lvl,
            *self.chain_masks,
            *self.dm.values(),
        )
        self.reset_state()

    def _pack_target(self, q_np: np.ndarray, s_np: np.ndarray) -> Any:
        if self.use_hw_i4:
            return tile_pack_hw_i4(q_np, s_np, N_tile=32)
        return pack_mlx_qmv(q_np, s_np)

    def attach_adapter(self, loaded_adapters) -> dict[str, Any]:
        """Replace all adapters after matching and rotating their inputs once."""
        from ..lora import _match_adapters

        targets, shapes = {}, {}
        for rec in self.layers:
            for key, rotation, projections in _projection_groups(rec["is_fa"]):
                signs = rec[f"rht_{rotation}"]
                lo = 0
                for proj, rows in projections:
                    name = f"layers.{rec['idx']}.{proj}"
                    shapes[name] = (rows, signs.size)
                    targets[name] = (rec["idx"], key, lo, lo + rows, signs)
                    lo += rows

        grouped, stats = _match_adapters(loaded_adapters, shapes)
        adapters = {}
        for name, weights in grouped.items():
            idx, key, lo, hi, signs = targets[name]
            for a, b, scale in weights:
                if not scale or not np.any(b) or not np.any(a):
                    continue
                a_rot = block128_rht_mx(mx.array(a, dtype=mx.float32), signs)
                b_scaled = mx.array(b, dtype=mx.float32) * scale
                adapters.setdefault((idx, key), []).append((lo, hi, a_rot, b_scaled))
        mx.eval(adapters)
        self._adapters = adapters
        return stats

    def clear_adapters(self) -> None:
        self._adapters = {}

    def _target_qmv(self, h: mx.array, w) -> mx.array:
        def project(x):
            return mx.quantized_matmul(x, *w, transpose=True, group_size=128, bits=4)

        # MLX chooses different reductions for decode, prefill and larger trees.
        # With adapters, use the prefill tile for all three, including the head.
        if self._adapters:
            if h.shape[0] == 1:
                return project(mx.broadcast_to(h, (16, h.shape[1])))[:1]
            if h.shape[0] > 16:
                return mx.concatenate([project(h[:16]), project(h[16:])])
        return project(h)

    def _mm_target(self, h: mx.array, rec: dict, key: str, *, splits: int, T_tile: int) -> mx.array:
        w = rec[key]
        if self.use_hw_i4:
            y = m5_hw_i4_mm(h, w, N_tile=32, sg=1, splits=splits, T_tile=T_tile)
        else:
            y = self._target_qmv(h, w)
        if self._adapters:
            for lo, hi, a, b in self._adapters.get((rec["idx"], key), ()):
                # Batched column vectors keep MLX's reduction identical for 1, 16 and 32 tokens.
                delta = (b @ (a @ h[..., None]))[..., 0]
                # Metal reduces split outputs downstream. Add to just one partial sum.
                if y.ndim == 3:
                    y[0, :, lo:hi] += delta
                else:
                    y[:, lo:hi] += delta
        return y

    def _lm_argmax(self, h: mx.array, *, T_tile: int = 16) -> mx.array:
        if self.use_hw_i4:
            return m5_hw_i4_lm_argmax(h, self.lm_head_pack, N_tile=128, sg=2, T_tile=T_tile)
        lg = self._target_qmv(h, self._lm_head_qmv)
        return mx.argmax(lg, axis=-1).astype(mx.int32)

    def _lm_logits_1d(self, h_1: mx.array) -> mx.array:
        if self._lm_head_qmv is None:
            with _SafetensorsReader(self.model_dir / self.weights_file) as f:
                self._lm_head_qmv = pack_mlx_qmv(f.get_numpy("lm_head.q"), f.get_numpy("lm_head.s"))
        return self._target_qmv(h_1, self._lm_head_qmv)[0]

    def _ensure_seq(self, needed: int) -> None:
        if needed <= self.max_seq:
            return
        new_max = max(4096, self.max_seq * 2)
        while new_max < needed:
            new_max *= 2
        new_max = min(new_max, self.max_position_embeddings)
        if needed > new_max:
            raise ValueError(f"sequence length {needed} exceeds max_position_embeddings {self.max_position_embeddings}")
        pos_all = np.arange(new_max, dtype=np.float32)
        freqs = np.outer(pos_all, self._inv_freq_np)
        emb = np.concatenate([freqs, freqs], axis=-1)
        self.cos_tab = mx.array(np.cos(emb) * self.rope_scale, dtype=mx.float32)
        self.sin_tab = mx.array(np.sin(emb) * self.rope_scale, dtype=mx.float32)
        self.max_seq = new_max
        mx.eval(self.cos_tab, self.sin_tab)

    def _load_mtp_variant(self, variant: str) -> None:
        if variant in self.mtp_banks:
            return
        if variant not in self._mtp_specs:
            raise ValueError(f"unknown MTP drafter variant {variant!r}; available: {sorted(self._mtp_specs)}")
        spec = self._mtp_specs[variant]
        fpath = self.model_dir / spec["file"]
        pref = str(spec["prefix"])
        has_3l = bool(spec.get("has_3layer_fuse", False))
        sl_key = spec.get("shortlist_key")
        with _SafetensorsReader(fpath) as fm:
            keys = fm.keys()
            if sl_key and sl_key in keys and "freq" not in self.shortlist_ids_bank:
                self.shortlist_ids_bank["freq"] = fm.get_numpy(sl_key).astype(np.int32)
            mb: dict[str, Any] = {"has_3layer_fuse": has_3l}
            for k in (
                "pre_fc_norm_embedding",
                "pre_fc_norm_hidden",
                "norm",
                "in_norm_w",
                "post_norm_w",
                "q_norm_w",
                "k_norm_w",
            ):
                mb[k] = mx.array(fm.get_numpy(f"{pref}.{k}")).astype(mx.bfloat16)
            w_names = ("fc", "W_qkv", "W_o", "W_gate_up", "W_down", "W_fuse") if has_3l else ("fc", "W_qkv", "W_o", "W_gate_up", "W_down")
            for wn in w_names:
                q_w = fm.get_numpy(f"{pref}.{wn}.q")
                s_w = fm.get_numpy(f"{pref}.{wn}.s")
                mb[wn] = tile_pack_hw_i4(q_w, s_w, N_tile=32) if self.use_hw_i4 else None
                mb[f"{wn}_qmv"] = pack_mlx_qmv(q_w, s_w)
                mb[f"{wn}_rht"] = mx.array(fm.get_numpy(f"{pref}.{wn}.rht"), dtype=mx.float32)
            self.mtp_banks[variant] = mb

    def _pack_shortlist_from_lm(self, q_lm_np: np.ndarray, s_lm_np: np.ndarray, kind: str, size: int) -> None:
        if kind not in self.shortlist_ids_bank:
            kind = next(iter(self.shortlist_ids_bank))
        size = min(size, len(self.shortlist_ids_bank[kind]))
        sl_np = self.shortlist_ids_bank[kind][:size]
        sl_mx = mx.array(sl_np, dtype=mx.int32)
        pack_hw = tile_pack_hw_i4(q_lm_np[sl_np], s_lm_np[sl_np], N_tile=64) if self.use_hw_i4 else None
        pack_qmv = pack_mlx_qmv(q_lm_np[sl_np], s_lm_np[sl_np])
        mx.eval(sl_mx)
        self._shortlist_cache[(kind, size)] = (sl_mx, pack_hw, pack_qmv)
        self.sl32_ids, self.short32k_pack, self.short32k_qmv = sl_mx, pack_hw, pack_qmv
        self.shortlist_kind = kind
        self.shortlist_size = size

    def set_mtp(self, variant: str) -> None:
        self._load_mtp_variant(variant)
        self.mtp = self.mtp_banks[variant]
        self.mtp_variant = variant

    def reset_state(self) -> None:
        self.S_list = [mx.zeros((32, 128, 128), dtype=mx.float32) for _ in range(24)]
        self.conv_list = [mx.zeros((12288, 3), dtype=mx.bfloat16) for _ in range(24)]
        self.K_list = [mx.zeros((4, 0, 256), dtype=mx.bfloat16) for _ in range(8)]
        self.V_list = [mx.zeros((4, 0, 256), dtype=mx.bfloat16) for _ in range(8)]
        self.mtp_K = mx.zeros((4, 0, 256), dtype=mx.bfloat16)
        self.mtp_V = mx.zeros((4, 0, 256), dtype=mx.bfloat16)
        self.base_pos = 0
        self.mtp_pos = 0
        mx.eval(*self.S_list, *self.conv_list, *self.K_list, *self.V_list, self.mtp_K, self.mtp_V)

    def _target_t1_step(self, tok_mx: mx.array, *, return_h_lm: bool = False) -> tuple[mx.array, mx.array]:
        x = self.embed_w[tok_mx]
        h = m5_rmsnorm_rht128(x, self.layers[0]["in_norm_w"], self.layers[0]["rht_attn_in"])
        bp = self.base_pos
        sp8 = 8 if self.use_hw_i4 else 1
        sp6 = 6 if self.use_hw_i4 else 1

        for li, rec in enumerate(self.layers):
            if rec["is_fa"]:
                slot = rec["fa_slot"]
                qkv = self._mm_target(h, rec, "W_qkv", splits=1, T_tile=16)
                kn, vn = m5_fullattn_kv_prep(qkv, rec["k_norm_w"], self.cos_tab, self.sin_tab, bp, self.t1_depth)
                Kc = mx.concatenate([self.K_list[slot], kn], axis=1)
                Vc = mx.concatenate([self.V_list[slot], vn], axis=1)
                self.K_list[slot], self.V_list[slot] = Kc, Vc
                core = m5_fullattn_tree_attn_rht128(
                    qkv, rec["q_norm_w"], self.cos_tab, self.sin_tab, Kc, Vc,
                    self.t1_depth, rec["rht_attn_out"], base_pos=bp, tree_mode=0,
                )
                delta = self._mm_target(core, rec, "W_o", splits=sp8, T_tile=16)
            else:
                slot = rec["dn_slot"]
                qkvzba = self._mm_target(h, rec, "W_qkvzba", splits=1, T_tile=16)
                core, S_new, conv_new = m5_deltanet_t1_rht128(
                    qkvzba, rec["conv1d_w"], self.conv_list[slot], self.S_list[slot],
                    rec["A_exp_neg"], rec["dt_bias"], rec["dn_norm_w"], rec["rht_attn_out"], rec["dn_norm_eps"],
                )
                self.S_list[slot], self.conv_list[slot] = S_new, conv_new
                delta = self._mm_target(core, rec, "W_out", splits=sp8, T_tile=16)

            x, h = m5_add_rmsnorm_rht128_split(x, delta, rec["post_norm_w"], rec["rht_mlp_in"], splits=sp8)
            gu = self._mm_target(h, rec, "W_gate_up", splits=1, T_tile=16)
            act = m5_silu_mul_rht128_split(gu, rec["rht_mlp_down"], splits=1)
            delta = self._mm_target(act, rec, "W_down", splits=sp6, T_tile=16)
            if li + 1 < 32:
                x, h = m5_add_rmsnorm_rht128_split(x, delta, self.layers[li + 1]["in_norm_w"], self.layers[li + 1]["rht_attn_in"], splits=sp6)
            else:
                x, h = m5_add_rmsnorm_rht128_split(x, delta, self.final_norm_w, self.rht_lm, splits=sp6)

        self.base_pos = bp + 1
        if return_h_lm:
            return h, x
        arg = self._lm_argmax(h, T_tile=16)
        return arg, x

    def _target_tree_verify(
        self,
        draft_toks: mx.array,
        tree_name: str | None = None,
        *,
        dyn_topo: dict[str, Any] | None = None,
    ):
        tr = dyn_topo if dyn_topo is not None else self.trees[tree_name]
        pad = int(tr.get("pad", 0))
        toks_in = mx.concatenate([draft_toks, self.pad_zeros[pad]], axis=0) if pad > 0 else draft_toks
        T_tile = 32 if int(toks_in.shape[0]) > 16 else 16
        x = self.embed_w[toks_in]
        h = m5_rmsnorm_rht128(x, self.layers[0]["in_norm_w"], self.layers[0]["rht_attn_in"])
        bp = self.base_pos
        sp8 = 8 if self.use_hw_i4 else 1
        sp6 = 6 if self.use_hw_i4 else 1

        dn_caches: list[tuple[mx.array, mx.array, mx.array, mx.array]] = [None] * 24  # type: ignore
        fa_tmps: list[tuple[mx.array, mx.array]] = [None] * 8  # type: ignore

        for li, rec in enumerate(self.layers):
            if rec["is_fa"]:
                slot = rec["fa_slot"]
                qkv = self._mm_target(h, rec, "W_qkv", splits=1, T_tile=T_tile)
                kt, vt = m5_fullattn_kv_prep(qkv, rec["k_norm_w"], self.cos_tab, self.sin_tab, bp, tr["node_depth"])
                fa_tmps[slot] = (kt, vt)
                kc = self.K_list[slot] if bp > 0 else self.dummy_kv
                vc = self.V_list[slot] if bp > 0 else self.dummy_kv
                core = m5_fullattn_tree_attn_rht128(
                    qkv, rec["q_norm_w"], self.cos_tab, self.sin_tab,
                    kc, vc, tr["node_depth"], rec["rht_attn_out"],
                    base_pos=bp, tree_mode=1, k_tmp=kt, v_tmp=vt, anc_mask=tr["anc_mask"],
                )
                delta = self._mm_target(core, rec, "W_o", splits=sp8, T_tile=T_tile)
            else:
                slot = rec["dn_slot"]
                qkvzba = self._mm_target(h, rec, "W_qkvzba", splits=1, T_tile=T_tile)
                core, ck, cv, cgb, qraw = m5_deltanet_tree_rht128(
                    qkvzba, rec["conv1d_w"], self.conv_list[slot], self.S_list[slot],
                    rec["A_exp_neg"], rec["dt_bias"], rec["dn_norm_w"], rec["rht_attn_out"],
                    tr["path_nodes"], tr["path_wr"], tr["node_anc3"], rec["dn_norm_eps"],
                )
                dn_caches[slot] = (qraw, ck, cv, cgb)
                delta = self._mm_target(core, rec, "W_out", splits=sp8, T_tile=T_tile)

            x, h = m5_add_rmsnorm_rht128_split(x, delta, rec["post_norm_w"], rec["rht_mlp_in"], splits=sp8)
            gu = self._mm_target(h, rec, "W_gate_up", splits=1, T_tile=T_tile)
            act = m5_silu_mul_rht128_split(gu, rec["rht_mlp_down"], splits=1)
            delta = self._mm_target(act, rec, "W_down", splits=sp6, T_tile=T_tile)
            if li + 1 < 32:
                x, h = m5_add_rmsnorm_rht128_split(x, delta, self.layers[li + 1]["in_norm_w"], self.layers[li + 1]["rht_attn_in"], splits=sp6)
                if li == 10:
                    self._last_h10 = x
                elif li == 20:
                    self._last_h20 = x
            else:
                x, h = m5_add_rmsnorm_rht128_split(x, delta, self.final_norm_w, self.rht_lm, splits=sp6)

        arg = self._lm_argmax(h, T_tile=T_tile)
        win_nodes, acc_toks, k_acc = m5_tree_verify_accept(arg, draft_toks, tr["tree_children"])
        return x, dn_caches, fa_tmps, win_nodes, acc_toks, k_acc

    def _commit_target_states(
        self,
        dn_caches: list[tuple[mx.array, mx.array, mx.array, mx.array]],
        fa_tmps: list[tuple[mx.array, mx.array]],
        win_nodes: mx.array,
        k_acc_mx: mx.array,
        k_acc: int,
    ) -> None:
        win_sl = win_nodes[:k_acc]
        for slot in range(24):
            qraw, ck, cv, cgb = dn_caches[slot]
            self.S_list[slot], self.conv_list[slot] = m5_deltanet_commit_one(
                self.S_list[slot], self.conv_list[slot], qraw, ck, cv, cgb, win_nodes, k_acc_mx,
            )
        for slot in range(8):
            kt, vt = fa_tmps[slot]
            self.K_list[slot] = mx.concatenate([self.K_list[slot], kt[:, win_sl, :]], axis=1)
            self.V_list[slot] = mx.concatenate([self.V_list[slot], vt[:, win_sl, :]], axis=1)
        self.base_pos += k_acc

    def _mtp_step(
        self,
        h_in: mx.array,
        tok_in: mx.array,
        base_pos: int,
        depths: mx.array,
        *,
        write_to_cache: bool,
        k_tmp_prev: mx.array | None,
        v_tmp_prev: mx.array | None,
        anc_mask: mx.array | None,
        top3: bool,
        only_last: bool,
        return_prob: bool = False,
        top4_logp: bool = False,
        h10_in: mx.array | None = None,
        h20_in: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None, mx.array | None]:
        mb = self.mtp
        assert mb is not None
        B = int(tok_in.shape[0])
        use_qmv = (B <= 4) or (not self.use_hw_i4)
        mt_t = 32 if B > 16 else 16
        h_delta = None
        if mb.get("has_3layer_fuse") and h10_in is not None and h20_in is not None:
            fuse_cat = m5_fuse_h10_h20_rht128(h10_in, h20_in, mb["W_fuse_rht"])
            if use_qmv:
                h_delta = mx.quantized_matmul(fuse_cat, *mb["W_fuse_qmv"], transpose=True, group_size=128, bits=4)
            else:
                h_delta = m5_hw_i4_mm(fuse_cat, mb["W_fuse"], N_tile=32, sg=1, splits=1, T_tile=mt_t)
        cat = m5_mtp_embed_norm_cat_rht128(
            self.embed_w, tok_in, h_in, mb["pre_fc_norm_embedding"], mb["pre_fc_norm_hidden"], mb["fc_rht"],
            h_delta=h_delta,
        )
        if use_qmv:
            fc = mx.quantized_matmul(cat, *mb["fc_qmv"], transpose=True, group_size=128, bits=4)
            x, h = m5_reduce_rmsnorm_rht128(fc, mb["in_norm_w"], mb["W_qkv_rht"], splits=1)
            qkv = mx.quantized_matmul(h, *mb["W_qkv_qmv"], transpose=True, group_size=128, bits=4)
        else:
            fc_sp = m5_hw_i4_mm(cat, mb["fc"], N_tile=32, sg=1, splits=8, T_tile=mt_t)
            x, h = m5_reduce_rmsnorm_rht128(fc_sp, mb["in_norm_w"], mb["W_qkv_rht"], splits=8)
            qkv = m5_hw_i4_mm(h, mb["W_qkv"], N_tile=32, sg=1, splits=1, T_tile=mt_t)

        kn, vn = m5_fullattn_kv_prep(qkv, mb["k_norm_w"], self.cos_tab, self.sin_tab, base_pos, depths)
        if write_to_cache:
            self.mtp_K = mx.concatenate([self.mtp_K, kn], axis=1)
            self.mtp_V = mx.concatenate([self.mtp_V, vn], axis=1)
            core = m5_fullattn_tree_attn_rht128(
                qkv, mb["q_norm_w"], self.cos_tab, self.sin_tab,
                self.mtp_K, self.mtp_V, depths, mb["W_o_rht"],
                base_pos=base_pos, tree_mode=(0 if B == 1 else 2),
            )
            kt_out, vt_out = None, None
        else:
            kt_out = kn if k_tmp_prev is None else mx.concatenate([k_tmp_prev, kn], axis=1)
            vt_out = vn if v_tmp_prev is None else mx.concatenate([v_tmp_prev, vn], axis=1)
            core = m5_fullattn_tree_attn_rht128(
                qkv, mb["q_norm_w"], self.cos_tab, self.sin_tab,
                self.mtp_K, self.mtp_V, depths, mb["W_o_rht"],
                base_pos=base_pos, tree_mode=1, k_tmp=kt_out, v_tmp=vt_out, anc_mask=anc_mask,
            )

        if use_qmv:
            delta = mx.quantized_matmul(core, *mb["W_o_qmv"], transpose=True, group_size=128, bits=4)
            x, h = m5_add_rmsnorm_rht128_split(x, delta, mb["post_norm_w"], mb["W_gate_up_rht"], splits=1)
            gu = mx.quantized_matmul(h, *mb["W_gate_up_qmv"], transpose=True, group_size=128, bits=4)
            act = m5_silu_mul_rht128_split(gu, mb["W_down_rht"], splits=1)
            delta = mx.quantized_matmul(act, *mb["W_down_qmv"], transpose=True, group_size=128, bits=4)
            x, h_fin = m5_add_rmsnorm_rht128_split(x, delta, mb["norm"], self.rht_lm, splits=1)
        else:
            delta = m5_hw_i4_mm(core, mb["W_o"], N_tile=32, sg=1, splits=8, T_tile=mt_t)
            x, h = m5_add_rmsnorm_rht128_split(x, delta, mb["post_norm_w"], mb["W_gate_up_rht"], splits=8)
            gu = m5_hw_i4_mm(h, mb["W_gate_up"], N_tile=32, sg=1, splits=1, T_tile=mt_t)
            act = m5_silu_mul_rht128_split(gu, mb["W_down_rht"], splits=1)
            delta = m5_hw_i4_mm(act, mb["W_down"], N_tile=32, sg=1, splits=6, T_tile=mt_t)
            x, h_fin = m5_add_rmsnorm_rht128_split(x, delta, mb["norm"], self.rht_lm, splits=6)

        h_head = h_fin[B - 1 : B] if only_last else h_fin
        n_head = int(h_head.shape[0])
        if n_head <= 4 or (not self.use_hw_i4):
            lg = mx.quantized_matmul(h_head, *self.short32k_qmv, transpose=True, group_size=128, bits=4)
        else:
            lg = m5_hw_i4_mm(h_head, self.short32k_pack, N_tile=64, sg=1, splits=1, T_tile=(32 if n_head > 16 else 16))
        if top4_logp:
            tk, lp4 = m5_topk4_logp_shortlist_f16(lg, self.sl32_ids)
            self._last_logp4 = lp4
        elif top3 and return_prob:
            tk, pr = m5_topk3_shortlist_f16_prob(lg, self.sl32_ids)
            self._last_step1_prob = pr
        else:
            tk = m5_topk3_shortlist_f16(lg, self.sl32_ids) if top3 else m5_argmax_shortlist_f16(lg, self.sl32_ids)
        x_out = x[B - 1 : B] if only_last else x
        return tk, x_out, kt_out, vt_out

    def _draft_tree(self, root_tok: mx.array, step1_tk: mx.array, h0: mx.array, tree_name: str) -> mx.array:
        mp = self.mtp_pos
        if tree_name == "tree_16_4br":
            h_l1 = mx.concatenate([h0, h0, h0], axis=0)
            tk1_3, h1, kt, vt = self._mtp_step(h_l1, step1_tk[0], mp, self.d_lvl[0][:3], write_to_cache=False, k_tmp_prev=None, v_tmp_prev=None, anc_mask=self.dm["t16_l1"], top3=True, only_last=False)
            t_l2 = mx.concatenate([tk1_3[0, 0:1], tk1_3[0, 1:2], tk1_3[1, 0:1], tk1_3[2, 0:1]], axis=0)
            tk2, h2, kt, vt = self._mtp_step(h1[self.idx_0012], t_l2, mp, self.d_lvl[1][:4], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["t16_l2"], top3=False, only_last=False)
            tk3, h3, kt, vt = self._mtp_step(h2[:3], tk2[:3], mp, self.d_lvl[2][:3], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["t16_l3"], top3=False, only_last=False)
            tk4, _, _, _ = self._mtp_step(h3[:1], tk3[:1], mp, self.d_lvl[3][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["t16_l4"], top3=False, only_last=False)
            return mx.concatenate([
                root_tok,
                step1_tk[0, 0:1], t_l2[0:1], tk2[0:1], tk3[0:1], tk4[0:1],
                t_l2[1:2], tk2[1:2], tk3[1:2],
                step1_tk[0, 1:2], t_l2[2:3], tk2[2:3], tk3[2:3],
                step1_tk[0, 2:3], t_l2[3:4], tk2[3:4],
            ], axis=0)
        if tree_name == "tree_16_d6":
            h_l1 = mx.concatenate([h0, h0, h0], axis=0)
            tk1_3, h1, kt, vt = self._mtp_step(h_l1, step1_tk[0], mp, self.d_lvl[0][:3], write_to_cache=False, k_tmp_prev=None, v_tmp_prev=None, anc_mask=self.dm["d6_l1"], top3=True, only_last=False)
            t_l2 = mx.concatenate([tk1_3[0, 0:1], tk1_3[0, 1:2], tk1_3[1, 0:1], tk1_3[2, 0:1]], axis=0)
            tk2, h2, kt, vt = self._mtp_step(h1[self.idx_0012], t_l2, mp, self.d_lvl[1][:4], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d6_l2"], top3=False, only_last=False)
            tk3, h3, kt, vt = self._mtp_step(h2[:2], tk2[:2], mp, self.d_lvl[2][:2], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d6_l3"], top3=False, only_last=False)
            tk4, h4, kt, vt = self._mtp_step(h3[:1], tk3[:1], mp, self.d_lvl[3][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d6_l4"], top3=False, only_last=False)
            tk5, _, _, _ = self._mtp_step(h4[:1], tk4[:1], mp, self.d_lvl[4][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d6_l5"], top3=False, only_last=False)
            return mx.concatenate([
                root_tok,
                step1_tk[0, 0:1], t_l2[0:1], tk2[0:1], tk3[0:1], tk4[0:1], tk5[0:1],
                t_l2[1:2], tk2[1:2], tk3[1:2],
                step1_tk[0, 1:2], t_l2[2:3], tk2[2:3],
                step1_tk[0, 2:3], t_l2[3:4], tk2[3:4],
            ], axis=0)
        if tree_name == "tree_16_d7":
            h_l1 = mx.concatenate([h0, h0, h0], axis=0)
            tk1_3, h1, kt, vt = self._mtp_step(h_l1, step1_tk[0], mp, self.d_lvl[0][:3], write_to_cache=False, k_tmp_prev=None, v_tmp_prev=None, anc_mask=self.dm["d7_l1"], top3=True, only_last=False)
            t_l2 = mx.concatenate([tk1_3[0, 0:1], tk1_3[0, 1:2], tk1_3[1, 0:1]], axis=0)
            tk2, h2, kt, vt = self._mtp_step(h1[self.idx_001], t_l2, mp, self.d_lvl[1][:3], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d7_l2"], top3=False, only_last=False)
            tk3, h3, kt, vt = self._mtp_step(h2[:2], tk2[:2], mp, self.d_lvl[2][:2], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d7_l3"], top3=False, only_last=False)
            tk4, h4, kt, vt = self._mtp_step(h3[:1], tk3[:1], mp, self.d_lvl[3][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d7_l4"], top3=False, only_last=False)
            tk5, h5, kt, vt = self._mtp_step(h4[:1], tk4[:1], mp, self.d_lvl[4][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d7_l5"], top3=False, only_last=False)
            tk6, _, _, _ = self._mtp_step(h5[:1], tk5[:1], mp, self.d_lvl[5][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d7_l6"], top3=False, only_last=False)
            return mx.concatenate([
                root_tok,
                step1_tk[0, 0:1], t_l2[0:1], tk2[0:1], tk3[0:1], tk4[0:1], tk5[0:1], tk6[0:1],
                t_l2[1:2], tk2[1:2], tk3[1:2],
                step1_tk[0, 1:2], t_l2[2:3], tk2[2:3],
                step1_tk[0, 2:3], tk1_3[2, 0:1],
            ], axis=0)
        if tree_name == "tree_16_d9":
            h_l1 = mx.concatenate([h0, h0, h0], axis=0)
            tk1_3, h1, kt, vt = self._mtp_step(h_l1, step1_tk[0], mp, self.d_lvl[0][:3], write_to_cache=False, k_tmp_prev=None, v_tmp_prev=None, anc_mask=self.dm["d9_l1"], top3=True, only_last=False)
            t_l2 = mx.concatenate([tk1_3[0, 0:1], tk1_3[0, 1:2]], axis=0)
            tk2, h2, kt, vt = self._mtp_step(h1[self.idx_00], t_l2, mp, self.d_lvl[1][:2], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d9_l2"], top3=False, only_last=False)
            tk3, h3, kt, vt = self._mtp_step(h2[:1], tk2[:1], mp, self.d_lvl[2][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d9_l3"], top3=False, only_last=False)
            tk4, h4, kt, vt = self._mtp_step(h3[:1], tk3[:1], mp, self.d_lvl[3][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d9_l4"], top3=False, only_last=False)
            tk5, h5, kt, vt = self._mtp_step(h4[:1], tk4[:1], mp, self.d_lvl[4][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d9_l5"], top3=False, only_last=False)
            tk6, h6, kt, vt = self._mtp_step(h5[:1], tk5[:1], mp, self.d_lvl[5][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d9_l6"], top3=False, only_last=False)
            tk7, h7, kt, vt = self._mtp_step(h6[:1], tk6[:1], mp, self.d_lvl[6][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d9_l7"], top3=False, only_last=False)
            tk8, _, _, _ = self._mtp_step(h7[:1], tk7[:1], mp, self.d_lvl[7][:1], write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt, anc_mask=self.dm["d9_l8"], top3=False, only_last=False)
            return mx.concatenate([
                root_tok,
                step1_tk[0, 0:1], t_l2[0:1], tk2[0:1], tk3[0:1], tk4[0:1], tk5[0:1], tk6[0:1], tk7[0:1], tk8[0:1],
                t_l2[1:2], tk2[1:2],
                step1_tk[0, 1:2], tk1_3[1, 0:1],
                step1_tk[0, 2:3], tk1_3[2, 0:1],
            ], axis=0)
        raise ValueError(f"Unknown tree_name={tree_name!r}")

    def _draft_dyn_beam(
        self,
        root_tok: mx.array,
        step0_tk4: mx.array,
        step0_lp4: mx.array,
        h0: mx.array,
        *,
        depth: int = 6,
        M_tree: int = 16,
        B_max: int = 5,
    ) -> tuple[mx.array, dict[str, Any]]:
        mp = self.mtp_pos
        n_levels = depth - 1
        t0 = step0_tk4[0]
        l0 = step0_lp4[0]
        pool_t = [t0]
        pool_p = [self.zeros_4]
        pool_l = [l0]

        beam_tok = t0
        beam_pid = self.pid_1234
        beam_lp = l0
        beam_mask = self.mask_init4
        beam_h = mx.concatenate([h0, h0, h0, h0], axis=0)
        kt, vt = None, None

        for lv in range(n_levels):
            more = lv + 1 < n_levels
            child_tk4, h_out, kt, vt = self._mtp_step(
                beam_h, beam_tok, mp, self.d_lvl[lv][:4],
                write_to_cache=False, k_tmp_prev=kt, v_tmp_prev=vt,
                anc_mask=beam_mask, top3=False, only_last=False, top4_logp=True,
            )
            child_lp4 = self._last_logp4
            lt, lpp, ll, nxt_tok, nxt_h_src, nxt_pid, nxt_lp, nxt_msk = m5_beam_expand_step(
                beam_pid, beam_lp, beam_mask, child_tk4, child_lp4,
                pool_off=4 + lv * 16, slot_off=(lv + 1) * 4,
            )
            pool_t.append(lt)
            pool_p.append(lpp)
            pool_l.append(ll)
            if more:
                beam_tok, beam_pid, beam_lp, beam_mask = nxt_tok, nxt_pid, nxt_lp, nxt_msk
                beam_h = h_out[nxt_h_src]

        dtok, pnodes, pwr, anc3, ndepth, amask, tchild = m5_build_dynamic_tree(
            root_tok,
            mx.concatenate(pool_t, axis=0),
            mx.concatenate(pool_p, axis=0),
            mx.concatenate(pool_l, axis=0),
            M_tree=M_tree, B_max=B_max, T_max=10, max_deg=8,
        )
        return dtok, {
            "M": M_tree,
            "pad": 0,
            "path_nodes": pnodes,
            "path_wr": pwr,
            "node_anc3": anc3,
            "node_depth": ndepth,
            "anc_mask": amask,
            "tree_children": tchild,
        }

    def _target_prefill_chunk(self, toks_16: mx.array, n_valid: int, need_arg: bool, *, return_h_lm: bool = False):
        tr = self.trees["chain_L15"]
        x = self.embed_w[toks_16]
        h = m5_rmsnorm_rht128(x, self.layers[0]["in_norm_w"], self.layers[0]["rht_attn_in"])
        bp = self.base_pos
        sp8 = 8 if self.use_hw_i4 else 1
        sp6 = 6 if self.use_hw_i4 else 1

        dn_caches: list[tuple[mx.array, mx.array, mx.array, mx.array]] = [None] * 24  # type: ignore
        fa_tmps: list[tuple[mx.array, mx.array]] = [None] * 8  # type: ignore
        for li, rec in enumerate(self.layers):
            if rec["is_fa"]:
                slot = rec["fa_slot"]
                qkv = self._mm_target(h, rec, "W_qkv", splits=1, T_tile=16)
                kt, vt = m5_fullattn_kv_prep(qkv, rec["k_norm_w"], self.cos_tab, self.sin_tab, bp, tr["node_depth"])
                fa_tmps[slot] = (kt, vt)
                kc = self.K_list[slot] if bp > 0 else self.dummy_kv
                vc = self.V_list[slot] if bp > 0 else self.dummy_kv
                core = m5_fullattn_tree_attn_rht128(
                    qkv, rec["q_norm_w"], self.cos_tab, self.sin_tab,
                    kc, vc, tr["node_depth"], rec["rht_attn_out"],
                    base_pos=bp, tree_mode=1, k_tmp=kt, v_tmp=vt, anc_mask=tr["anc_mask"],
                )
                delta = self._mm_target(core, rec, "W_o", splits=sp8, T_tile=16)
            else:
                slot = rec["dn_slot"]
                qkvzba = self._mm_target(h, rec, "W_qkvzba", splits=1, T_tile=16)
                core, ck, cv, cgb, qraw = m5_deltanet_tree_rht128(
                    qkvzba, rec["conv1d_w"], self.conv_list[slot], self.S_list[slot],
                    rec["A_exp_neg"], rec["dt_bias"], rec["dn_norm_w"], rec["rht_attn_out"],
                    tr["path_nodes"], tr["path_wr"], tr["node_anc3"], rec["dn_norm_eps"],
                )
                dn_caches[slot] = (qraw, ck, cv, cgb)
                delta = self._mm_target(core, rec, "W_out", splits=sp8, T_tile=16)

            x, h = m5_add_rmsnorm_rht128_split(x, delta, rec["post_norm_w"], rec["rht_mlp_in"], splits=sp8)
            gu = self._mm_target(h, rec, "W_gate_up", splits=1, T_tile=16)
            act = m5_silu_mul_rht128_split(gu, rec["rht_mlp_down"], splits=1)
            delta = self._mm_target(act, rec, "W_down", splits=sp6, T_tile=16)
            if li + 1 < 32:
                x, h = m5_add_rmsnorm_rht128_split(x, delta, self.layers[li + 1]["in_norm_w"], self.layers[li + 1]["rht_attn_in"], splits=sp6)
                if li == 10:
                    self._last_h10 = x[:n_valid]
                elif li == 20:
                    self._last_h20 = x[:n_valid]
            else:
                x, h = m5_add_rmsnorm_rht128_split(x, delta, self.final_norm_w, self.rht_lm, splits=sp6)

        self._commit_target_states(dn_caches, fa_tmps, self.prefill_win, self.prefill_ks[n_valid - 1], n_valid)
        if not need_arg:
            return x[:n_valid], None
        if return_h_lm:
            return x[:n_valid], h[n_valid - 1 : n_valid]
        arg = self._lm_argmax(h, T_tile=16)[n_valid - 1 : n_valid]
        return x[:n_valid], arg

    def prefill(
        self,
        prompt_ids: list[int],
        *,
        sync_mtp: bool = True,
        return_prob: bool = False,
        top4_logp: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
    ) -> tuple[int, mx.array | None, mx.array | None]:
        self.reset_state()
        T = len(prompt_ids)
        use_3l = bool(sync_mtp and self.mtp is not None and self.mtp.get("has_3layer_fuse"))
        h_list = [] if sync_mtp else None
        h10_list = [] if use_3l else None
        h20_list = [] if use_3l else None
        last_out = None
        for s0 in range(0, T, 16):
            s1 = min(T, s0 + 16)
            cnt = s1 - s0
            chunk = prompt_ids[s0:s1]
            if cnt < 16:
                chunk = chunk + [chunk[-1]] * (16 - cnt)
            x_c, out_c = self._target_prefill_chunk(
                mx.array(chunk, dtype=mx.int32), cnt, need_arg=(s1 == T), return_h_lm=(temp > 0.0),
            )
            if sync_mtp:
                assert h_list is not None
                h_list.append(x_c)
                if use_3l:
                    assert h10_list is not None and h20_list is not None
                    h10_list.append(self._last_h10)
                    h20_list.append(self._last_h20)
            last_out = out_c
        mx.eval(last_out, *self.S_list, *self.conv_list, *self.K_list, *self.V_list)
        if temp > 0.0:
            curr_tok = _sample_from_logits(self._lm_logits_1d(last_out), temp, top_p)
        else:
            curr_tok = int(last_out[0].item())

        step1_tk, h0 = None, None
        if sync_mtp and self.mtp is not None:
            assert h_list is not None
            h_all = mx.concatenate(h_list, axis=0)
            h10_all = mx.concatenate(h10_list, axis=0) if use_3l else None
            h20_all = mx.concatenate(h20_list, axis=0) if use_3l else None
            shifted = mx.array(prompt_ids[1:] + [curr_tok], dtype=mx.int32)
            for s0 in range(0, T, 16):
                s1 = min(T, s0 + 16)
                cnt = s1 - s0
                step1_tk, h0, _, _ = self._mtp_step(
                    h_all[s0:s1], shifted[s0:s1], s0, self.causal_depths[cnt - 1],
                    write_to_cache=True, k_tmp_prev=None, v_tmp_prev=None,
                    anc_mask=None, top3=(not top4_logp), only_last=True,
                    return_prob=(return_prob and s1 == T), top4_logp=(top4_logp and s1 == T),
                    h10_in=(h10_all[s0:s1] if use_3l else None),
                    h20_in=(h20_all[s0:s1] if use_3l else None),
                )
            self.mtp_pos = T
            if top4_logp and self._last_logp4 is not None:
                mx.eval(step1_tk, h0, self.mtp_K, self.mtp_V, self._last_logp4)
            elif return_prob and self._last_step1_prob is not None:
                mx.eval(step1_tk, h0, self.mtp_K, self.mtp_V, self._last_step1_prob)
            else:
                mx.eval(step1_tk, h0, self.mtp_K, self.mtp_V)
        return curr_tok, step1_tk, h0

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        eos_ids: set[int] | None = None,
        mode: str = "autodyn16",
        use_drafter: bool = True,
        temp: float = 0.0,
        top_p: float = 1.0,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[list[int]]:
        """Stream generated token ID chunks live (greedy speculative modes are 100% bit-exact)."""
        ids = [int(x) for x in prompt_ids]
        if not ids or max_tokens <= 0:
            return
        self._ensure_seq(len(ids) + max_tokens + 64)
        eos = set(eos_ids) if eos_ids else set()

        resolved = "autodyn16" if mode in ("linear", "auto", "", None) else mode
        if (not use_drafter) or (self.mtp is None) or (temp > 0.0) or (resolved == "dense"):
            resolved = "dense"

        t_prompt0 = time.perf_counter()
        if resolved == "dense":
            curr_tok, _, _ = self.prefill(ids, sync_mtp=False, temp=temp, top_p=top_p)
            prompt_s = time.perf_counter() - t_prompt0
            yield [curr_tok]
            emitted = 1
            if curr_tok in eos or emitted >= max_tokens:
                if stats_out is not None:
                    stats_out.update(prompt_s=prompt_s, rounds_s=0.0, tokens=emitted, decode_tokens=0, cycles=0, tokens_per_check=1.0, mode=resolved, backend=self.backend_name)
                return
            t_dec0 = time.perf_counter()
            while emitted < max_tokens:
                if temp > 0.0:
                    h_lm, _ = self._target_t1_step(mx.array([curr_tok], dtype=mx.int32), return_h_lm=True)
                    curr_tok = _sample_from_logits(self._lm_logits_1d(h_lm), temp, top_p)
                else:
                    arg, _ = self._target_t1_step(mx.array([curr_tok], dtype=mx.int32))
                    mx.eval(arg)
                    curr_tok = int(arg[0].item())
                yield [curr_tok]
                emitted += 1
                if curr_tok in eos:
                    break
            rounds_s = time.perf_counter() - t_dec0
            if stats_out is not None:
                stats_out.update(
                    prompt_s=prompt_s,
                    rounds_s=rounds_s,
                    tokens=emitted,
                    decode_tokens=max(0, emitted - 1),
                    cycles=max(0, emitted - 1),
                    tokens_per_check=1.0,
                    mode=resolved,
                    backend=self.backend_name,
                )
            return

        if resolved in ("autospec", "autospec_zb_l31"):
            yield from self._stream_autospec_zb(ids, max_tokens=max_tokens, eos=eos, stats_out=stats_out)
            return

        # Default champion: AutoDyn16 (DynBeam16_D6_B5 + zero-draft chain_L31 suffix lookup)
        yield from self._stream_autodyn16(ids, max_tokens=max_tokens, eos=eos, stats_out=stats_out)

    def _stream_autodyn16(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int,
        eos: set[int],
        stats_out: dict[str, Any] | None,
    ) -> Iterator[list[int]]:
        t_p0 = time.perf_counter()
        curr_tok, step0_tk4, h0 = self.prefill(prompt_ids, sync_mtp=True, top4_logp=True)
        step0_lp4 = self._last_logp4
        prompt_s = time.perf_counter() - t_p0
        yield [curr_tok]
        emitted = 1
        if curr_tok in eos or emitted >= max_tokens:
            if stats_out is not None:
                stats_out.update(prompt_s=prompt_s, rounds_s=0.0, tokens=emitted, decode_tokens=0, cycles=0, tokens_per_check=1.0, lookup_hit_pct=0.0, mtp_variant=self.mtp_variant, mode="autodyn16", backend=self.backend_name)
            return

        lookup = _SuffixLookup()
        lookup.reset(prompt_ids + [curr_tok])
        cycles = 0
        fast_hits = 0
        use_3l = bool(self.mtp is not None and self.mtp.get("has_3layer_fuse"))
        root_mx = mx.array([curr_tok], dtype=mx.int32)
        pend_h: list[mx.array] = []
        pend_h10: list[mx.array] = []
        pend_h20: list[mx.array] = []
        pend_t: list[mx.array] = []
        t_dec0 = time.perf_counter()

        try:
            while emitted < max_tokens:
                cycles += 1
                lk_long = lookup.query_long(min_len=6, max_len=31)
                if lk_long is not None:
                    fast_hits += 1
                    n_lk = len(lk_long)
                    if n_lk >= 16:
                        tname = "chain_L31"
                        pad = lk_long + [lk_long[-1]] * (31 - n_lk)
                    elif n_lk >= 9:
                        tname = "chain_L15"
                        pad = lk_long + [lk_long[-1]] * (15 - n_lk)
                    else:
                        tname = "chain_L8"
                        pad = lk_long + [lk_long[-1]] * (8 - n_lk)
                    draft_toks = mx.concatenate([root_mx, mx.array(pad, dtype=mx.int32)], axis=0)
                    x_out, dn_caches, fa_tmps, win_nodes, acc_toks, k_acc_mx = self._target_tree_verify(draft_toks, tname)
                else:
                    if pend_h:
                        h_cat = mx.concatenate(pend_h, axis=0)
                        h10_cat = mx.concatenate(pend_h10, axis=0) if use_3l else None
                        h20_cat = mx.concatenate(pend_h20, axis=0) if use_3l else None
                        t_cat = mx.concatenate(pend_t, axis=0)
                        tot_p = int(t_cat.shape[0])
                        for s0 in range(0, tot_p, 16):
                            s1 = min(tot_p, s0 + 16)
                            cnt = s1 - s0
                            step0_tk4, h0, _, _ = self._mtp_step(
                                h_cat[s0:s1], t_cat[s0:s1], self.mtp_pos, self.causal_depths[cnt - 1],
                                write_to_cache=True, k_tmp_prev=None, v_tmp_prev=None,
                                anc_mask=None, top3=False, only_last=True, top4_logp=(s1 == tot_p),
                                h10_in=(h10_cat[s0:s1] if use_3l else None),
                                h20_in=(h20_cat[s0:s1] if use_3l else None),
                            )
                            self.mtp_pos += cnt
                        step0_lp4 = self._last_logp4
                        pend_h.clear()
                        pend_h10.clear()
                        pend_h20.clear()
                        pend_t.clear()

                    draft_toks, dyn_topo = self._draft_dyn_beam(
                        root_mx, step0_tk4, step0_lp4, h0, depth=6, M_tree=16, B_max=5,
                    )
                    x_out, dn_caches, fa_tmps, win_nodes, acc_toks, k_acc_mx = self._target_tree_verify(draft_toks, dyn_topo=dyn_topo)

                mx.eval(win_nodes, acc_toks, k_acc_mx)
                k_acc = int(k_acc_mx[0].item())
                acc_list = [int(v) for v in acc_toks[:k_acc].tolist()]
                rem = max_tokens - emitted
                if len(acc_list) > rem:
                    acc_list = acc_list[:rem]

                hit_stop = False
                emit_chunk: list[int] = []
                for tok_v in acc_list:
                    emit_chunk.append(tok_v)
                    if tok_v in eos:
                        hit_stop = True
                        break
                if emit_chunk:
                    yield emit_chunk
                    emitted += len(emit_chunk)
                    lookup.extend(emit_chunk)
                if hit_stop or emitted >= max_tokens:
                    break

                self._commit_target_states(dn_caches, fa_tmps, win_nodes, k_acc_mx, k_acc)
                win_sl = win_nodes[:k_acc]
                if lookup.query_long(min_len=6, max_len=31) is not None:
                    pend_h.append(x_out[win_sl])
                    if use_3l:
                        pend_h10.append(self._last_h10[win_sl])
                        pend_h20.append(self._last_h20[win_sl])
                    pend_t.append(acc_toks[:k_acc])
                else:
                    if pend_h:
                        pend_h.append(x_out[win_sl])
                        if use_3l:
                            pend_h10.append(self._last_h10[win_sl])
                            pend_h20.append(self._last_h20[win_sl])
                        pend_t.append(acc_toks[:k_acc])
                        h_cat = mx.concatenate(pend_h, axis=0)
                        h10_cat = mx.concatenate(pend_h10, axis=0) if use_3l else None
                        h20_cat = mx.concatenate(pend_h20, axis=0) if use_3l else None
                        t_cat = mx.concatenate(pend_t, axis=0)
                        tot_p = int(t_cat.shape[0])
                        for s0 in range(0, tot_p, 16):
                            s1 = min(tot_p, s0 + 16)
                            cnt = s1 - s0
                            step0_tk4, h0, _, _ = self._mtp_step(
                                h_cat[s0:s1], t_cat[s0:s1], self.mtp_pos, self.causal_depths[cnt - 1],
                                write_to_cache=True, k_tmp_prev=None, v_tmp_prev=None,
                                anc_mask=None, top3=False, only_last=True, top4_logp=(s1 == tot_p),
                                h10_in=(h10_cat[s0:s1] if use_3l else None),
                                h20_in=(h20_cat[s0:s1] if use_3l else None),
                            )
                            self.mtp_pos += cnt
                        step0_lp4 = self._last_logp4
                        pend_h.clear()
                        pend_h10.clear()
                        pend_h20.clear()
                        pend_t.clear()
                    else:
                        step0_tk4, h0, _, _ = self._mtp_step(
                            x_out[win_sl], acc_toks[:k_acc], self.mtp_pos, self.causal_depths[k_acc - 1],
                            write_to_cache=True, k_tmp_prev=None, v_tmp_prev=None,
                            anc_mask=None, top3=False, only_last=True, top4_logp=True,
                            h10_in=(self._last_h10[win_sl] if use_3l else None),
                            h20_in=(self._last_h20[win_sl] if use_3l else None),
                        )
                        step0_lp4 = self._last_logp4
                        self.mtp_pos += k_acc
                root_mx = acc_toks[k_acc - 1 : k_acc]
        finally:
            rounds_s = time.perf_counter() - t_dec0
            if stats_out is not None:
                dec_toks = max(0, emitted - 1)
                stats_out.update(
                    prompt_s=prompt_s,
                    rounds_s=rounds_s,
                    tokens=emitted,
                    decode_tokens=dec_toks,
                    cycles=cycles,
                    tokens_per_check=round(dec_toks / max(1, cycles), 3) if cycles else 1.0,
                    lookup_hit_pct=round(100.0 * fast_hits / max(1, cycles), 1) if cycles else 0.0,
                    mtp_variant=self.mtp_variant,
                    mode="autodyn16",
                    backend=self.backend_name,
                )

    def _stream_autospec_zb(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int,
        eos: set[int],
        stats_out: dict[str, Any] | None,
    ) -> Iterator[list[int]]:
        t_p0 = time.perf_counter()
        curr_tok, step1_tk, h0 = self.prefill(prompt_ids, sync_mtp=True, return_prob=True)
        prompt_s = time.perf_counter() - t_p0
        yield [curr_tok]
        emitted = 1
        if curr_tok in eos or emitted >= max_tokens:
            if stats_out is not None:
                stats_out.update(prompt_s=prompt_s, rounds_s=0.0, tokens=emitted, decode_tokens=0, cycles=0, tokens_per_check=1.0, lookup_hit_pct=0.0, mtp_variant=self.mtp_variant, mode="autospec", backend=self.backend_name)
            return

        lookup = _SuffixLookup()
        lookup.reset(prompt_ids + [curr_tok])
        lk_slices = {
            "tree_16_4br": (13, 16, 3),
            "tree_16_d6": (13, 16, 3),
            "tree_16_d7": (14, 16, 2),
            "tree_16_d9": (14, 16, 2),
        }
        ema_k = 3.2
        ema_p1 = float(self._last_step1_prob[0, 0].item()) if self._last_step1_prob is not None else 0.70
        prob_pending: mx.array | None = None
        cycles = 0
        fast_hits = 0
        use_3l = bool(self.mtp is not None and self.mtp.get("has_3layer_fuse"))
        root_mx = mx.array([curr_tok], dtype=mx.int32)
        pend_h: list[mx.array] = []
        pend_h10: list[mx.array] = []
        pend_h20: list[mx.array] = []
        pend_t: list[mx.array] = []
        t_dec0 = time.perf_counter()

        try:
            while emitted < max_tokens:
                cycles += 1
                lk_long = lookup.query_long(min_len=6, max_len=31)
                if lk_long is not None:
                    fast_hits += 1
                    n_lk = len(lk_long)
                    if n_lk >= 16:
                        tname = "chain_L31"
                        pad = lk_long + [lk_long[-1]] * (31 - n_lk)
                    elif n_lk >= 9:
                        tname = "chain_L15"
                        pad = lk_long + [lk_long[-1]] * (15 - n_lk)
                    else:
                        tname = "chain_L8"
                        pad = lk_long + [lk_long[-1]] * (8 - n_lk)
                    draft_toks = mx.concatenate([root_mx, mx.array(pad, dtype=mx.int32)], axis=0)
                else:
                    if pend_h:
                        h_cat = mx.concatenate(pend_h, axis=0)
                        h10_cat = mx.concatenate(pend_h10, axis=0) if use_3l else None
                        h20_cat = mx.concatenate(pend_h20, axis=0) if use_3l else None
                        t_cat = mx.concatenate(pend_t, axis=0)
                        tot_p = int(t_cat.shape[0])
                        for s0 in range(0, tot_p, 16):
                            s1 = min(tot_p, s0 + 16)
                            cnt = s1 - s0
                            step1_tk, h0, _, _ = self._mtp_step(
                                h_cat[s0:s1], t_cat[s0:s1], self.mtp_pos, self.causal_depths[cnt - 1],
                                write_to_cache=True, k_tmp_prev=None, v_tmp_prev=None,
                                anc_mask=None, top3=True, only_last=True, return_prob=(s1 == tot_p),
                                h10_in=(h10_cat[s0:s1] if use_3l else None),
                                h20_in=(h20_cat[s0:s1] if use_3l else None),
                            )
                            self.mtp_pos += cnt
                        pend_h.clear()
                        pend_h10.clear()
                        pend_h20.clear()
                        pend_t.clear()
                        prob_pending = self._last_step1_prob

                    if ema_k < 3.65 and ema_p1 < 0.78:
                        tname = "tree_16_4br"
                    elif ema_k < 4.50 and ema_p1 < 0.86:
                        tname = "tree_16_d6"
                    elif ema_k >= 5.15 or (ema_p1 >= 0.90 and ema_k >= 4.25):
                        tname = "tree_16_d9"
                    else:
                        tname = "tree_16_d7"
                    draft_toks = self._draft_tree(root_mx, step1_tk, h0, tname)
                    s0, s1, lkn = lk_slices[tname]
                    lk = lookup.query(lkn)
                    if lk is not None:
                        draft_toks = mx.concatenate([draft_toks[:s0], mx.array(lk, dtype=mx.int32), draft_toks[s1:]], axis=0)

                x_out, dn_caches, fa_tmps, win_nodes, acc_toks, k_acc_mx = self._target_tree_verify(draft_toks, tname)
                if prob_pending is not None:
                    mx.eval(win_nodes, acc_toks, k_acc_mx, prob_pending)
                    ema_p1 = 0.50 * ema_p1 + 0.50 * float(prob_pending[0, 0].item())
                    prob_pending = None
                else:
                    mx.eval(win_nodes, acc_toks, k_acc_mx)
                k_acc = int(k_acc_mx[0].item())
                acc_list = [int(v) for v in acc_toks[:k_acc].tolist()]
                rem = max_tokens - emitted
                if len(acc_list) > rem:
                    acc_list = acc_list[:rem]

                hit_stop = False
                emit_chunk: list[int] = []
                for tok_v in acc_list:
                    emit_chunk.append(tok_v)
                    if tok_v in eos:
                        hit_stop = True
                        break
                if emit_chunk:
                    yield emit_chunk
                    emitted += len(emit_chunk)
                    lookup.extend(emit_chunk)
                ema_k = 0.65 * ema_k + 0.35 * float(k_acc)
                if hit_stop or emitted >= max_tokens:
                    break

                self._commit_target_states(dn_caches, fa_tmps, win_nodes, k_acc_mx, k_acc)
                win_sl = win_nodes[:k_acc]
                if lookup.query_long(min_len=6, max_len=31) is not None:
                    pend_h.append(x_out[win_sl])
                    if use_3l:
                        pend_h10.append(self._last_h10[win_sl])
                        pend_h20.append(self._last_h20[win_sl])
                    pend_t.append(acc_toks[:k_acc])
                else:
                    if pend_h:
                        pend_h.append(x_out[win_sl])
                        if use_3l:
                            pend_h10.append(self._last_h10[win_sl])
                            pend_h20.append(self._last_h20[win_sl])
                        pend_t.append(acc_toks[:k_acc])
                        h_cat = mx.concatenate(pend_h, axis=0)
                        h10_cat = mx.concatenate(pend_h10, axis=0) if use_3l else None
                        h20_cat = mx.concatenate(pend_h20, axis=0) if use_3l else None
                        t_cat = mx.concatenate(pend_t, axis=0)
                        tot_p = int(t_cat.shape[0])
                        for s0 in range(0, tot_p, 16):
                            s1 = min(tot_p, s0 + 16)
                            cnt = s1 - s0
                            step1_tk, h0, _, _ = self._mtp_step(
                                h_cat[s0:s1], t_cat[s0:s1], self.mtp_pos, self.causal_depths[cnt - 1],
                                write_to_cache=True, k_tmp_prev=None, v_tmp_prev=None,
                                anc_mask=None, top3=True, only_last=True, return_prob=(s1 == tot_p),
                                h10_in=(h10_cat[s0:s1] if use_3l else None),
                                h20_in=(h20_cat[s0:s1] if use_3l else None),
                            )
                            self.mtp_pos += cnt
                        pend_h.clear()
                        pend_h10.clear()
                        pend_h20.clear()
                        pend_t.clear()
                    else:
                        step1_tk, h0, _, _ = self._mtp_step(
                            x_out[win_sl], acc_toks[:k_acc], self.mtp_pos, self.causal_depths[k_acc - 1],
                            write_to_cache=True, k_tmp_prev=None, v_tmp_prev=None,
                            anc_mask=None, top3=True, only_last=True, return_prob=True,
                            h10_in=(self._last_h10[win_sl] if use_3l else None),
                            h20_in=(self._last_h20[win_sl] if use_3l else None),
                        )
                        self.mtp_pos += k_acc
                    prob_pending = self._last_step1_prob
                root_mx = acc_toks[k_acc - 1 : k_acc]
        finally:
            rounds_s = time.perf_counter() - t_dec0
            if stats_out is not None:
                dec_toks = max(0, emitted - 1)
                stats_out.update(
                    prompt_s=prompt_s,
                    rounds_s=rounds_s,
                    tokens=emitted,
                    decode_tokens=dec_toks,
                    cycles=cycles,
                    tokens_per_check=round(dec_toks / max(1, cycles), 3) if cycles else 1.0,
                    lookup_hit_pct=round(100.0 * fast_hits / max(1, cycles), 1) if cycles else 0.0,
                    mtp_variant=self.mtp_variant,
                    mode="autospec",
                    backend=self.backend_name,
                )


def load_turbo4_trainable_mlx(model_dir: str | Path, *, verify: bool = True):
    """Load the frozen Turbo4 target into mlx_lm's differentiable Qwen3.5 model."""
    from mlx_lm.models.qwen3_5 import Model, ModelArgs
    from mlx_lm.utils import load_tokenizer

    class Turbo4Model(Model):
        @property
        def layers(self):
            # Checkpointing replaces layers in place. mlx_lm's pipeline_layers is a slice.
            return self.model.layers

        def __call__(self, inputs, cache=None, input_embeddings=None):
            # MLX's vector attention kernel (<= 8 queries) lacks the logsumexp
            # needed for backward. A causal right pad selects the full kernel.
            n = (inputs if input_embeddings is None else input_embeddings).shape[1]
            if self.training and cache is None and n <= 8:
                if input_embeddings is None:
                    inputs = mx.pad(inputs, [(0, 0), (0, 9 - n)])
                else:
                    input_embeddings = mx.pad(input_embeddings, [(0, 0), (0, 9 - n), (0, 0)])
                return super().__call__(inputs, cache, input_embeddings)[:, :n]
            return super().__call__(inputs, cache, input_embeddings)

    path = Path(model_dir)
    manifest = _load_manifest(path, verify)
    config = json.loads((path / "config.json").read_text())
    # The upstream model ties these weights, but Turbo4 packs the output head separately.
    config.get("text_config", config)["tie_word_embeddings"] = False
    model = Turbo4Model(ModelArgs.from_dict(config))
    model.model.embed_tokens.weight = _load_embedding(path / manifest.get("embed_file", "embed_tokens.safetensors"))

    with _SafetensorsReader(path / manifest.get("weights_file", "weights.safetensors")) as f:
        def read(key):
            return mx.array(f.get_numpy(key), dtype=mx.float32)

        def packed(key):
            return f.get_numpy(f"{key}.q"), f.get_numpy(f"{key}.s")

        model.language_model.lm_head = Turbo4LinearMLX(pack_mlx_qmv(*packed("lm_head")), read("rht.lm_head"))
        # Qwen stores RMSNorm offsets, while mlx_lm expects the effective weights.
        model.model.norm.weight = 1 + read("final_norm_w")
        for meta in manifest["layers"]:
            idx = int(meta["idx"])
            layer, p = model.layers[idx], f"L{idx}"
            layer.input_layernorm.weight = 1 + read(f"{p}.in_norm_w")
            layer.post_attention_layernorm.weight = 1 + read(f"{p}.post_norm_w")
            if meta["is_fa"]:
                layer.self_attn.q_norm.weight = 1 + read(f"{p}.q_norm_w")
                layer.self_attn.k_norm.weight = 1 + read(f"{p}.k_norm_w")
            else:
                attn = layer.linear_attn
                attn.conv1d.weight = read(f"{p}.conv1d_w").astype(mx.bfloat16)[..., None]
                attn.A_log = mx.log(-read(f"{p}.A_exp_neg"))
                attn.dt_bias = read(f"{p}.dt_bias")
                attn.norm.weight = read(f"{p}.dn_norm_w")
                attn.norm.eps = float(meta["dn_norm_eps"])

            for key, rotation, projections in _projection_groups(meta["is_fa"]):
                q, s = packed(f"{p}.{key}")
                signs = read(f"rht.{p}.{rotation}")
                lo = 0
                for proj, rows in projections:
                    parent, attr = proj.split(".")
                    w = pack_mlx_qmv(q[lo:lo + rows], s[lo:lo + rows])
                    setattr(getattr(layer, parent), attr, Turbo4LinearMLX(w, signs))
                    lo += rows

    model.freeze()
    model.train()
    mx.eval(model.parameters())
    return model, load_tokenizer(path)


def load_turbo4(
    model_dir: str | Path,
    *,
    verify: bool = True,
    mtp_variant: str = "auto",
) -> tuple[Turbo4MLXEngine, Any]:
    """Load a packed `turbo4-packed-1` model and its tokenizer on Apple Silicon MLX."""
    from mlx_lm.utils import load_tokenizer

    path = Path(model_dir)
    engine = Turbo4MLXEngine(path, verify=verify, mtp_variant=mtp_variant)
    tok = load_tokenizer(path)
    return engine, tok


def stream_turbo4(
    engine: Turbo4MLXEngine,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    eos_ids: set[int] | None = None,
    mode: str = "autodyn16",
    use_drafter: bool = True,
    temp: float = 0.0,
    top_p: float = 1.0,
    stats_out: dict[str, Any] | None = None,
) -> Iterator[list[int]]:
    """Stream token ID chunks from a loaded `Turbo4MLXEngine`."""
    yield from engine.stream_tokens(
        prompt_ids,
        max_tokens=max_tokens,
        eos_ids=eos_ids,
        mode=mode,
        use_drafter=use_drafter,
        temp=temp,
        top_p=top_p,
        stats_out=stats_out,
    )
