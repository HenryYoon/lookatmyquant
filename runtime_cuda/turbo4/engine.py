"""NVIDIA CUDA Turbo4 (`turbo4-packed-1`) 4-Bit LookAtMyQuant Speculative Engine.

Runs 100% CUDA-graphed 4-bit `Qwen/Qwen3.5-4B` speculative decoding on NVIDIA GPUs:
  - Pinned-schedule SM90a Machete (`256x32` / `128x32`) + auto-audited Humming (with automatic
    fallback to Marlin on SM80/SM89 GPUs or when `humming` is absent)
  - Zero-spill 256-thread GatedDeltaNet + Split-KV FullAttn + 128-thread on-GPU dynamic
    32-node probability-pruned beam tree (`DynBeam32_D5/D6/D7/D8` + zero-draft `chain_L31`)
  - Bundled 4-bit EAGLE-3 v5 (3-layer fused `h10+h20+h31`, default on CUDA) and v4 drafters
    + frequency-ranked 32K shortlist
  - 100.00% bit-exact greedy parity against single-token dense 4-bit decode
"""
from __future__ import annotations

import ctypes
import glob
import inspect
import json
import os
import site
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def _fix_nvrtc() -> None:
    """Locate pip-installed NVIDIA NVRTC builtins so CuPy compiles custom CUDA kernels cleanly."""
    search_roots = list(dict.fromkeys([
        *site.getsitepackages(),
        str(Path(sys.prefix) / "lib"),
        "/usr/local/lib",
    ]))
    hits: list[str] = []
    for root in search_roots:
        hits.extend(glob.glob(f"{root}/**/nvidia/*/lib/libnvrtc-builtins*.so*", recursive=True))
    dirs = sorted({str(Path(h).parent) for h in hits})
    if dirs:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        cur_parts = [p for p in cur.split(":") if p]
        merged = list(dict.fromkeys(dirs + cur_parts))
        os.environ["LD_LIBRARY_PATH"] = ":".join(merged)
        for h in sorted(set(hits)):
            if ".so.13" in h or ".so.12" in h:
                try:
                    ctypes.CDLL(h, mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    pass


def _unpack_nibbles_u8(q_pack2: torch.Tensor) -> torch.Tensor:
    N, K2 = q_pack2.shape
    out = torch.empty((N, K2 * 2), dtype=torch.uint8, device=q_pack2.device)
    out[:, 0::2] = q_pack2 & 15
    out[:, 1::2] = (q_pack2 >> 4) & 15
    return out


def _add_loras(rec, stage, x, y):
    """Update only the adapter's rows of a fused projection, preserving the kernel's output buffer."""
    if rec.get("user_loras") and (loras := rec["user_loras"].get(stage)):
        xf = x.float()
        for start, a_rot, b in loras:
            delta = F.linear(F.linear(xf, a_rot), b)
            y[:, start : start + b.shape[0]].add_(delta.to(y.dtype))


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


class Turbo4CUDAEngine:
    """CUDA-Graphed 4-Bit LookAtMyQuant Turbo4 (`turbo4-packed-1`) Speculative Engine."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        device: str | torch.device = "cuda:0",
        mtp_variant: str = "auto",
        max_seq: int = 4096,
    ) -> None:
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        text_config = config.get("text_config") or {}
        self.context_limit = int(
            text_config.get("max_position_embeddings") or config.get("max_position_embeddings") or 262144
        )
        self.max_seq = int(max_seq)
        if not 1 <= self.max_seq <= self.context_limit:
            raise ValueError(f"max_seq must be between 1 and {self.context_limit}, got {max_seq}")
        self.device = torch.device(device)
        self.q_prep_buf = self.split_m = self.split_l = self.split_acc = None
        self._load_cuda(mtp_variant)

    def _load_cuda(self, mtp_variant: str) -> None:
        _fix_nvrtc()
        try:
            from safetensors.torch import safe_open
            from vllm import _custom_ops as ops
            from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
            from vllm.scalar_type import scalar_types
        except ImportError as exc:
            raise ImportError(
                "Turbo4 CUDA inference requires vllm, cupy-cuda12x, and safetensors "
                "(install with `pip install 'lookatmyquant[turbo4-cuda]'` or `pip install vllm cupy-cuda12x safetensors`)."
            ) from exc

        from runtime_mlx.turbo4.tree import preset_trees

        from .deltanet import (
            sm90_add_rmsnorm_rht128,
            sm90_deltanet_commit_all24,
            sm90_deltanet_fused_tree_rht128,
            sm90_silu_mul_rht128_16,
        )
        from .fullattn import (
            sm90_argmax_bf16,
            sm90_beam_expand_step,
            sm90_beam_init_step0,
            sm90_broadcast_h_bf16,
            sm90_build_dynamic_tree_32,
            sm90_fullattn_commit_all8,
            sm90_fullattn_gate_rht128,
            sm90_fullattn_kv_prep,
            sm90_fullattn_q_prep,
            sm90_fullattn_split_kv_rht128,
            sm90_fullattn_tree_attn_rht128,
            sm90_fuse_h10_h20_rht128,
            sm90_gather_h_bf16,
            sm90_mtp_embed_norm_cat_rht128,
            sm90_topk4_logp_shortlist_bf16,
            sm90_tree_verify_accept,
            triton_fullattn_prefill,
        )

        self._ops = ops
        self._scalar_types = scalar_types
        self._k = {
            "add_rmsnorm_rht128": sm90_add_rmsnorm_rht128,
            "dn_commit": sm90_deltanet_commit_all24,
            "dn_tree": sm90_deltanet_fused_tree_rht128,
            "silu_mul_rht128": sm90_silu_mul_rht128_16,
            "argmax_bf16": sm90_argmax_bf16,
            "beam_expand": sm90_beam_expand_step,
            "beam_init0": sm90_beam_init_step0,
            "broadcast_h": sm90_broadcast_h_bf16,
            "build_dyn32": sm90_build_dynamic_tree_32,
            "fa_commit": sm90_fullattn_commit_all8,
            "fa_kv_prep": sm90_fullattn_kv_prep,
            "fa_q_prep": sm90_fullattn_q_prep,
            "fa_prefill": triton_fullattn_prefill,
            "fa_gate": sm90_fullattn_gate_rht128,
            "fa_tree": sm90_fullattn_tree_attn_rht128,
            "fa_split_kv": sm90_fullattn_split_kv_rht128,
            "fuse_h10_h20": sm90_fuse_h10_h20_rht128,
            "gather_h": sm90_gather_h_bf16,
            "mtp_cat": sm90_mtp_embed_norm_cat_rht128,
            "topk4_sl": sm90_topk4_logp_shortlist_bf16,
            "verify_accept": sm90_tree_verify_accept,
        }

        self.manifest = json.loads((self.model_dir / "manifest.json").read_text())
        torch.cuda.set_device(self.device)
        self.H = 2560
        self.M_max = 32
        self.B_dyn_max = 8
        self.T_dyn_max = 10
        self.MAX_DEG = 8
        self.vocab_size = int(self.manifest["vocab_size"])

        self._workspace = mu.marlin_make_workspace_new(self.device)
        self._mu = mu
        self._marlin_sig = set(inspect.signature(ops.marlin_gemm).parameters.keys())
        self._repack_sig = set(inspect.signature(ops.gptq_marlin_repack).parameters.keys())

        cc_major, _ = torch.cuda.get_device_capability(self.device)
        self.use_machete = bool(cc_major >= 9 and hasattr(ops, "machete_mm") and hasattr(ops, "machete_prepack_B"))
        self.sc_gu = "256x32_2x1x1_TmaMI__TmaCoop_streamK"
        self.sc_qkv = "128x32_2x1x1_TmaMI__TmaCoop_streamK"
        self.sc_lm = "256x32_2x1x1_TmaMI__TmaCoop_streamK"

        self._humming = None
        self.use_humming_target = False
        self.use_humming_mtp = False
        try:
            import humming.ops as hops
            from humming.config import ComputeConfig, LayerConfig
            from humming.config.enum import WeightScaleType
            from humming.kernel.humming import HummingKernel
            from humming.transform import transform_humming_tensors

            self._humming = {
                "ops": hops,
                "LayerConfig": LayerConfig,
                "WeightScaleType": WeightScaleType,
                "HummingKernel": HummingKernel,
                "transform": transform_humming_tensors,
                "cc": ComputeConfig(use_f16_accum=False),
                "locks": torch.zeros((65536,), dtype=torch.int32, device=self.device),
                "cfg_cache": {},
            }
            self.use_humming_mtp = True
        except Exception:
            self._humming = None

        embed_file = self.model_dir / str(self.manifest.get("embed_file", "embed_tokens.safetensors"))
        with safe_open(str(embed_file), framework="pt", device="cpu") as fe:
            ek = "embed_tokens" if "embed_tokens" in fe.keys() else next(iter(fe.keys()))
            self.embed_w = fe.get_tensor(ek).to(device=self.device, dtype=torch.bfloat16).contiguous()

        weights_file = self.model_dir / str(self.manifest.get("weights_file", "weights.safetensors"))
        with safe_open(str(weights_file), framework="pt", device="cpu") as fw:
            # Startup bitwise audit for fixed-M=32 Humming (only enable on target if 100% deterministic & row-0 independent)
            if self._humming is not None:
                try:
                    test_hum = self._pack_humming(fw.get_tensor("L0.W_down.q"), fw.get_tensor("L0.W_down.s"))
                    xa = torch.randn((32, 9216), dtype=torch.bfloat16, device=self.device)
                    xb = torch.randn((32, 9216), dtype=torch.bfloat16, device=self.device)
                    xb[0].copy_(xa[0])
                    ya1 = torch.zeros((32, 2560), dtype=torch.bfloat16, device=self.device)
                    ya2 = torch.zeros((32, 2560), dtype=torch.bfloat16, device=self.device)
                    yb = torch.zeros((32, 2560), dtype=torch.bfloat16, device=self.device)
                    self._humming_mm(xa, test_hum, ya1)
                    self._humming_mm(xa, test_hum, ya2)
                    self._humming_mm(xb, test_hum, yb)
                    torch.cuda.synchronize(self.device)
                    self.use_humming_target = bool(torch.equal(ya1, ya2) and torch.equal(ya1[0], yb[0]))
                    del test_hum, xa, xb, ya1, ya2, yb
                except Exception:
                    self.use_humming_target = False
                    self.use_humming_mtp = False

            self.final_norm_w = fw.get_tensor("final_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
            self._inv_freq = fw.get_tensor("inv_freq").to(device=self.device, dtype=torch.float32)
            self._rope_scale = float(self.manifest.get("rope_scale", 1.0))
            self._set_rope_tables(self.max_seq)
            self.rht_lm = fw.get_tensor("rht.lm_head").to(device=self.device, dtype=torch.float32).contiguous()

            self.layers: list[dict[str, Any]] = []
            dn_c, fa_c = 0, 0
            for lrec in self.manifest["layers"]:
                li = int(lrec["idx"])
                is_fa = bool(lrec["is_fa"])
                p = f"L{li}"
                rec: dict[str, Any] = {
                    "idx": li,
                    "is_fa": is_fa,
                    "in_norm_w": fw.get_tensor(f"{p}.in_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                    "post_norm_w": fw.get_tensor(f"{p}.post_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                    "rht_attn_in": fw.get_tensor(f"rht.{p}.attn_in").to(device=self.device, dtype=torch.float32).contiguous(),
                    "rht_attn_out": fw.get_tensor(f"rht.{p}.attn_out").to(device=self.device, dtype=torch.float32).contiguous(),
                    "rht_mlp_in": fw.get_tensor(f"rht.{p}.mlp_in").to(device=self.device, dtype=torch.float32).contiguous(),
                    "rht_mlp_down": fw.get_tensor(f"rht.{p}.mlp_down").to(device=self.device, dtype=torch.float32).contiguous(),
                    "W_gate_up": self._pack_wide(fw.get_tensor(f"{p}.W_gate_up.q"), fw.get_tensor(f"{p}.W_gate_up.s")),
                    "W_down": self._pack_target_out(fw.get_tensor(f"{p}.W_down.q"), fw.get_tensor(f"{p}.W_down.s")),
                }
                if is_fa:
                    rec["fa_slot"] = fa_c
                    fa_c += 1
                    rec["W_qkv"] = self._pack_wide(fw.get_tensor(f"{p}.W_qkv.q"), fw.get_tensor(f"{p}.W_qkv.s"))
                    rec["W_o"] = self._pack_target_out(fw.get_tensor(f"{p}.W_o.q"), fw.get_tensor(f"{p}.W_o.s"))
                    rec["q_norm_w"] = fw.get_tensor(f"{p}.q_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
                    rec["k_norm_w"] = fw.get_tensor(f"{p}.k_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
                else:
                    rec["dn_slot"] = dn_c
                    dn_c += 1
                    rec["W_qkvzba"] = self._pack_wide(fw.get_tensor(f"{p}.W_qkvzba.q"), fw.get_tensor(f"{p}.W_qkvzba.s"))
                    rec["W_out"] = self._pack_target_out(fw.get_tensor(f"{p}.W_out.q"), fw.get_tensor(f"{p}.W_out.s"))
                    rec["conv1d_w"] = fw.get_tensor(f"{p}.conv1d_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
                    rec["A_exp_neg"] = fw.get_tensor(f"{p}.A_exp_neg").to(device=self.device, dtype=torch.float32).contiguous()
                    rec["dt_bias"] = fw.get_tensor(f"{p}.dt_bias").to(device=self.device, dtype=torch.float32).contiguous()
                    rec["dn_norm_w"] = fw.get_tensor(f"{p}.dn_norm_w").to(device=self.device, dtype=torch.float32).contiguous()
                    rec["dn_norm_eps"] = float(lrec["dn_norm_eps"])
                self.layers.append(rec)

            q_lm_p2 = fw.get_tensor("lm_head.q")
            sc_lm = fw.get_tensor("lm_head.s")
            self.lm_head = self._pack_wide(q_lm_p2, sc_lm)
            raw_sl = fw.get_tensor("shortlist_32k").tolist() if "shortlist_32k" in fw.keys() else list(range(32768))

            # Resolve & load MTP drafter (default eagle3_v5 on CUDA!)
            drafters = self.manifest.get("mtp_drafters", {})
            if mtp_variant == "auto":
                pref_cuda = str(self.manifest.get("default_mtp_cuda", "eagle3_v5"))
                mtp_variant = pref_cuda if pref_cuda in drafters else (next(iter(drafters)) if drafters else "none")
            self.mtp_variant = mtp_variant
            self.has_3layer_fuse = False

            sl_use = raw_sl[:32768]
            if mtp_variant != "none" and mtp_variant in drafters:
                dspec = drafters[mtp_variant]
                mtp_path = self.model_dir / dspec["file"]
                pref = str(dspec["prefix"])
                sl_key = dspec.get("shortlist_key")
                with safe_open(str(mtp_path), framework="pt", device="cpu") as fm:
                    if sl_key and sl_key in fm.keys():
                        sl_use = fm.get_tensor(sl_key).tolist()[:32768]
                    self._load_mtp_from_sf(fm, pref, has_3layer_fuse=bool(dspec.get("has_3layer_fuse", False)))
            else:
                self.mtp_variant = "none"

            self.sl32_ids_t = torch.tensor(sl_use, dtype=torch.int32, device=self.device).contiguous()
            sl_cpu = torch.tensor(sl_use, dtype=torch.long)
            self.short32k = self._pack_wide(q_lm_p2.index_select(0, sl_cpu), sc_lm.index_select(0, sl_cpu))

        # Static live states & buffers
        self.S_all = torch.zeros((24, 32, 128, 128), dtype=torch.float32, device=self.device)
        self.conv_all = torch.zeros((24, 12288, 3), dtype=torch.bfloat16, device=self.device)
        self.K_all = torch.zeros((8, 4, self.max_seq, 256), dtype=torch.bfloat16, device=self.device)
        self.V_all = torch.zeros((8, 4, self.max_seq, 256), dtype=torch.bfloat16, device=self.device)
        self.mtp_K = torch.zeros((4, self.max_seq, 256), dtype=torch.bfloat16, device=self.device)
        self.mtp_V = torch.zeros((4, self.max_seq, 256), dtype=torch.bfloat16, device=self.device)

        self.qkv_raw_all = torch.empty((24, self.M_max, 8192), dtype=torch.bfloat16, device=self.device)
        self.cache_k_all = torch.empty((24, self.M_max, 16, 128), dtype=torch.float32, device=self.device)
        self.cache_v_all = torch.empty((24, self.M_max, 32, 128), dtype=torch.float32, device=self.device)
        self.cache_gb_all = torch.empty((24, self.M_max, 32, 2), dtype=torch.float32, device=self.device)
        self.K_tmp_all = torch.empty((8, self.M_max, 4, 256), dtype=torch.bfloat16, device=self.device)
        self.V_tmp_all = torch.empty((8, self.M_max, 4, 256), dtype=torch.bfloat16, device=self.device)
        self.mtp_K_tmp = torch.empty((self.M_max, 4, 256), dtype=torch.bfloat16, device=self.device)
        self.mtp_V_tmp = torch.empty((self.M_max, 4, 256), dtype=torch.bfloat16, device=self.device)

        self.x_buf = torch.empty((self.M_max, self.H), dtype=torch.bfloat16, device=self.device)
        self.h10_buf = torch.empty((self.M_max, self.H), dtype=torch.bfloat16, device=self.device)
        self.h20_buf = torch.empty((self.M_max, self.H), dtype=torch.bfloat16, device=self.device)
        self.h_buf = torch.empty((self.M_max, self.H), dtype=torch.bfloat16, device=self.device)
        self.core_buf = torch.zeros((self.M_max, 4096), dtype=torch.bfloat16, device=self.device)
        self.delta_buf = torch.empty((self.M_max, self.H), dtype=torch.bfloat16, device=self.device)
        self.act_buf = torch.zeros((self.M_max, 9216), dtype=torch.bfloat16, device=self.device)

        self.draft_tok_buf = torch.zeros((self.M_max,), dtype=torch.int32, device=self.device)
        self.argmax_buf = torch.zeros((self.M_max,), dtype=torch.int32, device=self.device)
        self.win_nodes_buf = torch.zeros((32,), dtype=torch.int32, device=self.device)
        self.acc_toks_buf = torch.zeros((32,), dtype=torch.int32, device=self.device)
        self.k_acc_buf = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.last_node_buf = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.sync_pack_buf = torch.zeros((34,), dtype=torch.int32, device=self.device)
        self.base_pos_buf = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.t1_path = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
        self.t1_anc3 = torch.tensor([[-3, -2, -1]], dtype=torch.int32, device=self.device)
        self.t1_depth = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.t1_mask = torch.ones((1,), dtype=torch.uint32, device=self.device)

        self.dyn_path_nodes = torch.full((self.B_dyn_max, self.T_dyn_max), -1, dtype=torch.int32, device=self.device)
        self.dyn_path_wr = torch.zeros((self.B_dyn_max, self.T_dyn_max), dtype=torch.int32, device=self.device)
        self.dyn_anc3 = torch.full((32, 3), -1, dtype=torch.int32, device=self.device)
        self.dyn_depth = torch.zeros((32,), dtype=torch.int32, device=self.device)
        self.dyn_anc_mask = torch.ones((32,), dtype=torch.uint32, device=self.device)
        self.dyn_children = torch.full((32, self.MAX_DEG), -1, dtype=torch.int32, device=self.device)

        self.mtp_cat_buf = torch.empty((self.M_max, 5120), dtype=torch.bfloat16, device=self.device)
        self.mtp_fuse_delta = torch.empty((self.M_max, self.H), dtype=torch.bfloat16, device=self.device)
        self.mtp_x_buf = torch.empty((self.M_max, self.H), dtype=torch.bfloat16, device=self.device)
        self.mtp_qkv_buf = torch.empty((self.M_max, 10240), dtype=torch.bfloat16, device=self.device)
        self.mtp_gu_buf = torch.empty((self.M_max, 18432), dtype=torch.bfloat16, device=self.device)
        self.mtp_pos_buf = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.mtp_h0_buf = torch.empty((1, self.H), dtype=torch.bfloat16, device=self.device)
        self.step0_tok4_buf = torch.zeros((1, 4), dtype=torch.int32, device=self.device)
        self.step0_lp4_buf = torch.zeros((1, 4), dtype=torch.float32, device=self.device)

        self.pool_tok = torch.zeros((128,), dtype=torch.int32, device=self.device)
        self.pool_par = torch.zeros((128,), dtype=torch.int32, device=self.device)
        self.pool_lp = torch.full((128,), -1e9, dtype=torch.float32, device=self.device)
        self.beam_h_a = torch.empty((4, self.H), dtype=torch.bfloat16, device=self.device)
        self.beam_h_b = torch.empty((4, self.H), dtype=torch.bfloat16, device=self.device)
        self.beam_h_tmp = torch.empty((4, self.H), dtype=torch.bfloat16, device=self.device)
        self.beam_tok_a = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self.beam_tok_b = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self.beam_pid_a = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self.beam_pid_b = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self.beam_lp_a = torch.zeros((4,), dtype=torch.float32, device=self.device)
        self.beam_lp_b = torch.zeros((4,), dtype=torch.float32, device=self.device)
        self.beam_mask_a = torch.zeros((4,), dtype=torch.uint32, device=self.device)
        self.beam_mask_b = torch.zeros((4,), dtype=torch.uint32, device=self.device)
        self.beam_h_src = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self.child_tok4 = torch.zeros((4, 4), dtype=torch.int32, device=self.device)
        self.child_lp4 = torch.zeros((4, 4), dtype=torch.float32, device=self.device)
        self.lk_gpu_buf = torch.zeros((32,), dtype=torch.int32, device=self.device)

        self.causal_depths = [torch.arange(k, dtype=torch.int32, device=self.device).contiguous() for k in range(1, 33)]
        self.causal_masks = [
            torch.tensor([(1 << (j + 1)) - 1 for j in range(k)], dtype=torch.uint32, device=self.device).contiguous()
            for k in range(1, 33)
        ]
        self.d_lvl = [torch.full((4,), d, dtype=torch.int32, device=self.device).contiguous() for d in range(14)]

        self.tree_objs = preset_trees()
        self.trees = {k: v.to_tensors(self.device) for k, v in self.tree_objs.items()}
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.dense_graph: torch.cuda.CUDAGraph | None = None
        self.verify_graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.draft_graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.mtp_sync_graphs: dict[int, torch.cuda.CUDAGraph] = {}

        self._capture_default_graphs()

    def _pack_marlin(self, q_p2_cpu: torch.Tensor, sc_cpu: torch.Tensor):
        q_u8 = _unpack_nibbles_u8(q_p2_cpu.to(self.device))
        N, K = q_u8.shape
        q_kn = q_u8.t().contiguous().to(torch.int32).reshape(K // 8, 8, N)
        qw = torch.zeros((K // 8, N), dtype=torch.int32, device=self.device)
        for b in range(8):
            qw |= (q_kn[:, b, :] & 15) << (4 * b)
        b_q = (
            self._ops.gptq_marlin_repack(qw.contiguous(), K, N, 4)
            if "perm" not in self._repack_sig
            else self._ops.gptq_marlin_repack(qw.contiguous(), torch.empty(0, dtype=torch.int32, device=self.device), K, N, 4)
        )
        b_s = self._mu.marlin_permute_scales(
            sc_cpu.to(device=self.device, dtype=torch.bfloat16).t().contiguous(), size_k=K, size_n=N, group_size=128
        )
        return ("marlin", b_q, b_s, N, K)

    def _pack_machete(self, q_p2_cpu: torch.Tensor, sc_cpu: torch.Tensor):
        q_u8 = _unpack_nibbles_u8(q_p2_cpu.to(self.device))
        sc_bf = sc_cpu.to(device=self.device, dtype=torch.bfloat16)
        N, K = q_u8.shape
        if N % 128 != 0:
            N_pad = ((N + 127) // 128) * 128
            pr = N_pad - N
            q_u8 = torch.cat([q_u8, torch.full((pr, K), 8, dtype=torch.uint8, device=self.device)], dim=0)
            sc_bf = torch.cat([sc_bf, torch.zeros((pr, K // 128), dtype=torch.bfloat16, device=self.device)], dim=0)
            N = N_pad
        q_nk = q_u8.to(torch.int32).reshape(N, K // 8, 8)
        qw = torch.zeros((N, K // 8), dtype=torch.int32, device=self.device)
        for b in range(8):
            qw |= (q_nk[..., b] & 15) << (4 * b)
        b_pre = self._ops.machete_prepack_B(
            qw.t(), a_type=torch.bfloat16, b_type=self._scalar_types.uint4b8, group_scales_type=torch.bfloat16
        )
        return ("machete", b_pre, sc_bf.t().contiguous(), N, K)

    def _pack_humming(self, q_p2_cpu: torch.Tensor, sc_cpu: torch.Tensor):
        hm = self._humming
        assert hm is not None
        q_u8 = _unpack_nibbles_u8(q_p2_cpu.to(self.device))
        N, K = q_u8.shape
        N_pad = ((N + 127) // 128) * 128
        pad_n = N_pad - N
        q_nk = q_u8.to(torch.int32).reshape(N, K // 8, 8)
        qw = torch.zeros((N, K // 8), dtype=torch.int32, device=self.device)
        for b in range(8):
            qw |= (q_nk[..., b] & 15) << (4 * b)
        lc = hm["LayerConfig"](
            shape_n=N_pad, shape_k=K, pad_shape_n=pad_n,
            a_dtype="bfloat16", b_dtype="uint4", c_dtype="bfloat16", bs_dtype="bfloat16",
            weight_scale_group_size=128, weight_scale_type=hm["WeightScaleType"].GROUP, has_zero_point=False,
        )
        t_out = hm["transform"](lc, {"weight": qw, "weight_scale": sc_cpu.to(device=self.device, dtype=torch.bfloat16).contiguous()})
        ckey = (N_pad, K, pad_n)
        if ckey not in hm["cfg_cache"]:
            hm["cfg_cache"][ckey] = hm["HummingKernel"].prepare_kernels(lc.to_str(), hm["cc"].to_str(), None, self.device)
        return ("humming", hm["cfg_cache"][ckey], t_out["weight"], t_out["weight_scale"], N, K)

    def _pack_wide(self, q_cpu: torch.Tensor, sc_cpu: torch.Tensor):
        return self._pack_machete(q_cpu, sc_cpu) if self.use_machete else self._pack_marlin(q_cpu, sc_cpu)

    def _pack_target_out(self, q_cpu: torch.Tensor, sc_cpu: torch.Tensor):
        return self._pack_humming(q_cpu, sc_cpu) if self.use_humming_target else self._pack_marlin(q_cpu, sc_cpu)

    def _pack_mtp_out(self, q_cpu: torch.Tensor, sc_cpu: torch.Tensor):
        return self._pack_humming(q_cpu, sc_cpu) if self.use_humming_mtp else self._pack_marlin(q_cpu, sc_cpu)

    def _marlin_mm(self, x: torch.Tensor, pk: tuple, out: torch.Tensor | None = None) -> torch.Tensor:
        _, b_q, b_s, N, K = pk
        mapping = {
            "a": x, "c": out, "b_q_weight": b_q, "b_bias": None, "b_scales": b_s,
            "global_scale": None, "b_zeros": None, "workspace": self._workspace,
            "b_q_type": self._scalar_types.uint4b8, "size_m": x.shape[0], "size_n": N, "size_k": K,
            "use_atomic_add": False, "use_fp32_reduce": False, "is_zp_float": False,
        }
        return self._ops.marlin_gemm(**{k: mapping[k] for k in self._marlin_sig if k in mapping})

    def _humming_mm(self, x: torch.Tensor, pk: tuple, out: torch.Tensor) -> torch.Tensor:
        _, cfgs, hw, hs, _, _ = pk
        hm = self._humming
        assert hm is not None
        hm["ops"].launch_kernel(configs=cfgs, inputs=x, weight=hw, weight_scale=hs, outputs=out, locks=hm["locks"])
        return out

    def _mm_wide(self, x: torch.Tensor, pk: tuple, schedule: str | None = None) -> torch.Tensor:
        if pk[0] == "machete":
            _, b_pre, s_kn, _, _ = pk
            return self._ops.machete_mm(
                a=x, b_q=b_pre, b_type=self._scalar_types.uint4b8, out_type=torch.bfloat16,
                b_group_scales=s_kn, b_group_zeros=None, b_group_size=128,
                b_channel_scales=None, a_token_scales=None, schedule=schedule,
            )
        return self._marlin_mm(x, pk)

    def _mm_target_out(self, x_buf_full: torch.Tensor, M: int, pk: tuple) -> torch.Tensor:
        if pk[0] == "humming":
            self._humming_mm(x_buf_full, pk, out=self.delta_buf)
            return self.delta_buf[:M]
        return self._marlin_mm(x_buf_full[:M], pk, out=self.delta_buf[:M])

    def _mm_mtp_out(self, x: torch.Tensor, pk: tuple, out: torch.Tensor) -> torch.Tensor:
        if pk[0] == "humming":
            return self._humming_mm(x, pk, out=out)
        return self._marlin_mm(x, pk, out=out)

    def _mm_wide_prefill(self, x: torch.Tensor, pk: tuple, schedule: str | None = None) -> torch.Tensor:
        return self._mm_wide(x, pk, schedule=schedule if x.shape[0] <= self.M_max else None)

    def _mm_out_prefill(self, x: torch.Tensor, pk: tuple, out: torch.Tensor | None = None) -> torch.Tensor:
        if pk[0] != "humming":
            return self._marlin_mm(x, pk, out=out)
        if out is None:
            out = x.new_empty((x.shape[0], pk[-2]))
        # The target Humming kernel was audited with exactly 32 rows. Pad only the tail.
        for start in range(0, x.shape[0], self.M_max):
            block = x[start : start + self.M_max]
            dest = out[start : start + self.M_max]
            if block.shape[0] == self.M_max:
                self._humming_mm(block, pk, out=dest)
            else:
                padded = x.new_zeros((self.M_max, x.shape[1]))
                padded[:len(block)].copy_(block)
                self._humming_mm(padded, pk, out=self.delta_buf)
                dest.copy_(self.delta_buf[:len(block)])
        return out

    def _load_mtp_from_sf(self, fm: Any, pref: str, *, has_3layer_fuse: bool) -> None:
        self.has_3layer_fuse = has_3layer_fuse
        if has_3layer_fuse:
            self.mtp_W_fuse = self._pack_mtp_out(fm.get_tensor(f"{pref}.W_fuse.q"), fm.get_tensor(f"{pref}.W_fuse.s"))
            self.mtp_fuse_rht = fm.get_tensor(f"{pref}.W_fuse.rht").to(device=self.device, dtype=torch.float32).contiguous()
        else:
            self.mtp_W_fuse = None
            self.mtp_fuse_rht = None
        self.mtp_pre_e_w = fm.get_tensor(f"{pref}.pre_fc_norm_embedding").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.mtp_pre_h_w = fm.get_tensor(f"{pref}.pre_fc_norm_hidden").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.mtp_norm_w = fm.get_tensor(f"{pref}.norm").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.mtp_in_norm_w = fm.get_tensor(f"{pref}.in_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.mtp_post_norm_w = fm.get_tensor(f"{pref}.post_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.mtp_q_norm_w = fm.get_tensor(f"{pref}.q_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.mtp_k_norm_w = fm.get_tensor(f"{pref}.k_norm_w").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.mtp_fc = self._pack_mtp_out(fm.get_tensor(f"{pref}.fc.q"), fm.get_tensor(f"{pref}.fc.s"))
        self.mtp_fc_rht = fm.get_tensor(f"{pref}.fc.rht").to(device=self.device, dtype=torch.float32).contiguous()
        self.mtp_W_qkv = self._pack_marlin(fm.get_tensor(f"{pref}.W_qkv.q"), fm.get_tensor(f"{pref}.W_qkv.s"))
        self.mtp_qkv_rht = fm.get_tensor(f"{pref}.W_qkv.rht").to(device=self.device, dtype=torch.float32).contiguous()
        self.mtp_W_o = self._pack_mtp_out(fm.get_tensor(f"{pref}.W_o.q"), fm.get_tensor(f"{pref}.W_o.s"))
        self.mtp_o_rht = fm.get_tensor(f"{pref}.W_o.rht").to(device=self.device, dtype=torch.float32).contiguous()
        self.mtp_W_gu = self._pack_marlin(fm.get_tensor(f"{pref}.W_gate_up.q"), fm.get_tensor(f"{pref}.W_gate_up.s"))
        self.mtp_gu_rht = fm.get_tensor(f"{pref}.W_gate_up.rht").to(device=self.device, dtype=torch.float32).contiguous()
        self.mtp_W_down = self._pack_mtp_out(fm.get_tensor(f"{pref}.W_down.q"), fm.get_tensor(f"{pref}.W_down.s"))
        self.mtp_down_rht = fm.get_tensor(f"{pref}.W_down.rht").to(device=self.device, dtype=torch.float32).contiguous()

    def _lora_slices(self):
        """Map HF projections to packed output rows. Machete can pad the end of W_qkvzba."""
        for i, rec in enumerate(self.layers):
            core = rec["rht_attn_out"].numel()
            hidden = rec["rht_attn_in"].numel()
            intermediate = rec["rht_mlp_down"].numel()
            if rec["is_fa"]:
                # Each query head includes its gate. Keys and values follow all query heads.
                kv = (rec["W_qkv"][-2] - 2 * core) // 2
                attn = "self_attn"
                inputs = (("q_proj", 2 * core), ("k_proj", kv), ("v_proj", kv))
                output = "o_proj"
            else:
                heads = rec["dt_bias"].numel()
                attn = "linear_attn"
                inputs = (("in_proj_qkv", 2 * core), ("in_proj_z", core),
                          ("in_proj_b", heads), ("in_proj_a", heads))
                output = "out_proj"
            for stage, group, parts in (
                ("attn_in", attn, inputs),
                ("attn_out", attn, ((output, hidden),)),
                ("mlp_in", "mlp", (("gate_proj", intermediate), ("up_proj", intermediate))),
                ("mlp_down", "mlp", (("down_proj", hidden),)),
            ):
                start = 0
                for proj, rows in parts:
                    name = f"layers.{rec['idx']}.{group}.{proj}"
                    yield name, (i, stage, start, rows)
                    start += rows

    @torch.no_grad()
    def attach_adapter(self, loaded_adapters) -> int:
        """Replace target-model adapters between requests. The speculative drafter stays frozen."""
        from ..lamq_torch import rht128_fwd
        from ..lora import _adapter_pairs

        slices = dict(self._lora_slices())
        targets = {
            name: (self.layers[i]["rht_" + stage].numel(), rows, self.device)
            for name, (i, stage, _, rows) in slices.items()
        }
        pairs = list(_adapter_pairs(loaded_adapters, targets))
        staged = [{} for _ in self.layers]
        for name, _, a, b in pairs:
            i, stage, start, _ = slices[name]
            a_rot = rht128_fwd(a, self.layers[i]["rht_" + stage])
            staged[i].setdefault(stage, []).append((start, a_rot, b))
        self._invalidate_graphs()
        for rec, loras in zip(self.layers, staged):
            rec["user_loras"] = loras
        return len(pairs)

    def clear_adapters(self) -> None:
        """Drop captured pointers before releasing the adapter tensors."""
        if any(rec.get("user_loras") for rec in self.layers):
            self._invalidate_graphs()
            for rec in self.layers:
                rec.pop("user_loras", None)

    def reset_caches(self) -> None:
        self.S_all.zero_()
        self.conv_all.zero_()
        self.base_pos_buf.zero_()
        self.mtp_pos_buf.zero_()

    def _set_rope_tables(self, length: int) -> None:
        positions = torch.arange(length, device=self.device, dtype=torch.float32)
        freqs = torch.outer(positions, self._inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_tab = (emb.cos() * self._rope_scale).contiguous()
        self.sin_tab = (emb.sin() * self._rope_scale).contiguous()

    def _use_split_kv_decode(self, max_seq: int | None = None) -> bool:
        capacity = self.max_seq if max_seq is None else max_seq
        override = os.environ.get("LAMQ_TURBO4_SPLIT_KV")
        return override == "1" or (override != "0" and capacity > 4096)

    def _alloc_split_kv_buffers(self) -> None:
        if self.split_acc is not None:
            return
        from .fullattn import NUM_SPLITS

        shape = (4, NUM_SPLITS, self.M_max, 4)
        self.q_prep_buf, self.split_m, self.split_l, self.split_acc = (
            torch.empty((4, 4 * self.M_max, 256), dtype=torch.bfloat16, device=self.device),
            torch.empty(shape, dtype=torch.float32, device=self.device),
            torch.empty(shape, dtype=torch.float32, device=self.device),
            torch.empty((*shape, 256), dtype=torch.float32, device=self.device),
        )

    def _decode_attention(self, *args, **kwargs) -> None:
        if self._use_split_kv_decode():
            # The first graph warmup allocates these. All layers and later graphs reuse them.
            self._alloc_split_kv_buffers()
            self._k["fa_split_kv"](
                *args, **kwargs, workspace=(self.q_prep_buf, self.split_m, self.split_l, self.split_acc),
            )
        else:
            self._k["fa_tree"](*args, **kwargs)

    def _invalidate_graphs(self) -> None:
        # Graphs embed cache strides and adapter addresses. Release them before either changes.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.dense_graph = None
        self.verify_graphs.clear()
        self.draft_graphs.clear()
        self.mtp_sync_graphs.clear()
        self.graph_pool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None

    def _ensure_seq(self, needed: int, *, preserve: int = 0) -> None:
        if needed <= self.max_seq:
            return
        if needed > self.context_limit:
            raise ValueError(f"Requested sequence length {needed} exceeds Turbo4 context limit {self.context_limit}")
        new_max = min(self.context_limit, max(((needed + 255) // 256) * 256, self.max_seq * 2))

        self._invalidate_graphs()
        self.max_seq = 0  # A subsequent prefill can retry if an allocation fails.
        self._set_rope_tables(new_max)
        cache_names = ("K_all", "V_all", "mtp_K", "mtp_V")
        for name in cache_names:
            old = getattr(self, name)
            if old.shape[-2] == new_max:  # Already resized on a previous allocation attempt.
                continue
            new = old.new_zeros((*old.shape[:-2], new_max, old.shape[-1]))
            if preserve:
                new[..., :preserve, :].copy_(old[..., :preserve, :])
            setattr(self, name, new)
            del old
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        saved = []
        if preserve:
            # Capture starts every warmup at zero and can commit at most M_max tokens.
            prefix = min(preserve, self.M_max)
            live = [
                self.S_all, self.conv_all, self.base_pos_buf, self.mtp_pos_buf,
                self.draft_tok_buf, self.step0_tok4_buf, self.step0_lp4_buf, self.mtp_h0_buf,
                *(getattr(self, name)[..., :prefix, :] for name in cache_names),
            ]
            saved = [(buf, buf.clone()) for buf in live]

        self.max_seq = new_max
        try:
            self._capture_default_graphs()
        except Exception:
            self.max_seq = 0
            raise
        finally:
            if preserve:
                for buf, snapshot in saved:
                    buf.copy_(snapshot)
            else:
                self.reset_caches()

    def _forward_target_body(self, M: int, *, tree_name: str | None, dynamic_32: bool = False, return_logits: bool = False):
        k = self._k
        is_tree = (tree_name is not None) or dynamic_32
        if dynamic_32:
            pn, pwr, anc3, ndepth, amask, tchild = (
                self.dyn_path_nodes, self.dyn_path_wr, self.dyn_anc3,
                self.dyn_depth, self.dyn_anc_mask, self.dyn_children,
            )
        elif is_tree:
            tr = self.trees[tree_name]
            pn, pwr, anc3, ndepth, amask, tchild = (
                tr["path_nodes"], tr["path_write_mask"], tr["node_anc3"],
                tr["node_depth"], tr["anc_mask"], tr["tree_children"],
            )
        else:
            pn = pwr = anc3 = ndepth = amask = tchild = None

        x = self.x_buf[:M]
        torch.index_select(self.embed_w, 0, self.draft_tok_buf[:M].long(), out=x)
        h = self.h_buf[:M]
        k["add_rmsnorm_rht128"](x, None, self.layers[0]["in_norm_w"], self.layers[0]["rht_attn_in"], out=h)

        for li, rec in enumerate(self.layers):
            if rec["is_fa"]:
                slot = rec["fa_slot"]
                qkv = self._mm_wide(h, rec["W_qkv"], schedule=self.sc_qkv)
                _add_loras(rec, "attn_in", h, qkv)
                if is_tree:
                    k["fa_kv_prep"](
                        qkv, rec["k_norm_w"], self.cos_tab, self.sin_tab,
                        self.base_pos_buf, ndepth,
                        self.K_tmp_all[slot, :M], self.V_tmp_all[slot, :M],
                        max_seq=self.max_seq, write_to_cache=False,
                    )
                    self._decode_attention(
                        qkv, rec["q_norm_w"], self.cos_tab, self.sin_tab,
                        self.K_all[slot], self.V_all[slot],
                        self.K_tmp_all[slot, :M], self.V_tmp_all[slot, :M],
                        self.base_pos_buf, ndepth, amask,
                        rec["rht_attn_out"], self.core_buf[:M],
                        max_seq=self.max_seq, tree_mode=1,
                    )
                else:
                    k["fa_kv_prep"](
                        qkv, rec["k_norm_w"], self.cos_tab, self.sin_tab,
                        self.base_pos_buf, self.t1_depth,
                        self.K_all[slot], self.V_all[slot],
                        max_seq=self.max_seq, write_to_cache=True,
                    )
                    self._decode_attention(
                        qkv, rec["q_norm_w"], self.cos_tab, self.sin_tab,
                        self.K_all[slot], self.V_all[slot],
                        None, None, self.base_pos_buf, self.t1_depth, self.t1_mask,
                        rec["rht_attn_out"], self.core_buf[:M],
                        max_seq=self.max_seq, tree_mode=0,
                    )
                delta = self._mm_target_out(self.core_buf, M, rec["W_o"])
            else:
                slot = rec["dn_slot"]
                qkvzba = self._mm_wide(h, rec["W_qkvzba"], schedule=self.sc_qkv)
                _add_loras(rec, "attn_in", h, qkvzba)
                if is_tree:
                    k["dn_tree"](
                        qkvzba, rec["conv1d_w"], self.conv_all[slot], self.S_all[slot],
                        rec["A_exp_neg"], rec["dt_bias"], rec["dn_norm_w"], rec["rht_attn_out"],
                        pn, anc3, path_write_mask=pwr,
                        core_out_fp16=self.core_buf[:M],
                        cache_k=self.cache_k_all[slot, :M],
                        cache_v=self.cache_v_all[slot, :M],
                        cache_gb=self.cache_gb_all[slot, :M],
                        qkv_raw_out=self.qkv_raw_all[slot, :M],
                        update_inplace=False, norm_eps=rec["dn_norm_eps"],
                    )
                else:
                    k["dn_tree"](
                        qkvzba, rec["conv1d_w"], self.conv_all[slot], self.S_all[slot],
                        rec["A_exp_neg"], rec["dt_bias"], rec["dn_norm_w"], rec["rht_attn_out"],
                        self.t1_path, self.t1_anc3, core_out_fp16=self.core_buf[:M],
                        update_inplace=True, norm_eps=rec["dn_norm_eps"],
                    )
                delta = self._mm_target_out(self.core_buf, M, rec["W_out"])

            _add_loras(rec, "attn_out", self.core_buf[:M], delta)
            k["add_rmsnorm_rht128"](x, delta, rec["post_norm_w"], rec["rht_mlp_in"], out=h)
            gu = self._mm_wide(h, rec["W_gate_up"], schedule=self.sc_gu)
            _add_loras(rec, "mlp_in", h, gu)
            k["silu_mul_rht128"](gu, rec["rht_mlp_down"], out=self.act_buf[:M])
            delta = self._mm_target_out(self.act_buf, M, rec["W_down"])
            _add_loras(rec, "mlp_down", self.act_buf[:M], delta)

            if li + 1 < len(self.layers):
                k["add_rmsnorm_rht128"](x, delta, self.layers[li + 1]["in_norm_w"], self.layers[li + 1]["rht_attn_in"], out=h)
                if li == 10:
                    self.h10_buf[:M].copy_(x)
                elif li == 20:
                    self.h20_buf[:M].copy_(x)
            else:
                k["add_rmsnorm_rht128"](x, delta, self.final_norm_w, self.rht_lm, out=h)

        lg = self._mm_wide(h, self.lm_head, schedule=self.sc_lm)
        lg_use = lg if lg.shape[1] == self.vocab_size else lg[:, : self.vocab_size].contiguous()
        if return_logits:
            self.base_pos_buf.add_(1)
            return lg_use
        k["argmax_bf16"](lg_use, self.argmax_buf[:M])

        if is_tree:
            k["verify_accept"](
                self.argmax_buf[:M], self.draft_tok_buf[:M], tchild,
                self.win_nodes_buf, self.acc_toks_buf, self.k_acc_buf, self.last_node_buf,
            )
            k["dn_commit"](
                self.S_all, self.conv_all, self.qkv_raw_all,
                self.cache_k_all, self.cache_v_all, self.cache_gb_all,
                self.win_nodes_buf, self.k_acc_buf,
            )
            k["fa_commit"](
                self.K_all, self.V_all, self.K_tmp_all, self.V_tmp_all,
                self.win_nodes_buf, self.k_acc_buf, self.base_pos_buf,
            )
            self.base_pos_buf.add_(self.k_acc_buf)
            self.sync_pack_buf[0:1].copy_(self.k_acc_buf)
            self.sync_pack_buf[1:33].copy_(self.acc_toks_buf[:32])
        else:
            self.base_pos_buf.add_(1)
        return None

    def _mtp_step_static(
        self,
        h_in: torch.Tensor,
        tok_in: torch.Tensor,
        pos_gpu: torch.Tensor,
        depths: torch.Tensor,
        anc_mask: torch.Tensor,
        *,
        write_to_cache: bool,
        slot_start: int,
        head_mode: str,
        out_tk: torch.Tensor,
        out_h: torch.Tensor | None,
        out_lp: torch.Tensor | None = None,
        h_delta: torch.Tensor | None = None,
        win_nodes: torch.Tensor | None = None,
    ) -> None:
        k = self._k
        B = int(tok_in.shape[0])
        cat = self.mtp_cat_buf[:B]
        k["mtp_cat"](
            self.embed_w, tok_in, h_in,
            self.mtp_pre_e_w, self.mtp_pre_h_w, self.mtp_fc_rht, cat,
            h_delta=h_delta, win_nodes=win_nodes,
        )
        x = self.mtp_x_buf[:B]
        self._mm_mtp_out(cat, self.mtp_fc, out=x)

        h = self.h_buf[:B]
        k["add_rmsnorm_rht128"](x, None, self.mtp_in_norm_w, self.mtp_qkv_rht, out=h)
        qkv = self.mtp_qkv_buf[:B]
        self._marlin_mm(h, self.mtp_W_qkv, out=qkv)

        if write_to_cache:
            k["fa_kv_prep"](
                qkv, self.mtp_k_norm_w, self.cos_tab, self.sin_tab,
                pos_gpu, depths, self.mtp_K, self.mtp_V,
                max_seq=self.max_seq, write_to_cache=True,
            )
            self._decode_attention(
                qkv, self.mtp_q_norm_w, self.cos_tab, self.sin_tab,
                self.mtp_K, self.mtp_V, None, None,
                pos_gpu, depths, anc_mask, self.mtp_o_rht, self.core_buf[:B],
                max_seq=self.max_seq, tree_mode=(0 if B == 1 else 2),
            )
        else:
            k["fa_kv_prep"](
                qkv, self.mtp_k_norm_w, self.cos_tab, self.sin_tab,
                pos_gpu, depths,
                self.mtp_K_tmp[slot_start : slot_start + B],
                self.mtp_V_tmp[slot_start : slot_start + B],
                max_seq=self.max_seq, write_to_cache=False,
            )
            self._decode_attention(
                qkv, self.mtp_q_norm_w, self.cos_tab, self.sin_tab,
                self.mtp_K, self.mtp_V, self.mtp_K_tmp, self.mtp_V_tmp,
                pos_gpu, depths, anc_mask, self.mtp_o_rht, self.core_buf[:B],
                max_seq=self.max_seq, tree_mode=1,
            )

        self._mtp_post_attention(x, head_mode, out_tk, out_h, out_lp)

    def _mtp_post_attention(self, x: torch.Tensor, head_mode: str, out_tk: torch.Tensor,
                            out_h: torch.Tensor | None, out_lp: torch.Tensor | None) -> None:
        B = x.shape[0]
        k = self._k
        h = self.h_buf[:B]
        self._mm_mtp_out(self.core_buf[:B], self.mtp_W_o, out=self.delta_buf[:B])
        k["add_rmsnorm_rht128"](x, self.delta_buf[:B], self.mtp_post_norm_w, self.mtp_gu_rht, out=h)
        self._marlin_mm(h, self.mtp_W_gu, out=self.mtp_gu_buf[:B])
        k["silu_mul_rht128"](self.mtp_gu_buf[:B], self.mtp_down_rht, out=self.act_buf[:B])
        self._mm_mtp_out(self.act_buf[:B], self.mtp_W_down, out=self.delta_buf[:B])
        k["add_rmsnorm_rht128"](x, self.delta_buf[:B], self.mtp_norm_w, self.rht_lm, out=h)

        if head_mode == "sync_top4":
            lg = self._mm_wide(h[-1:], self.short32k)
            k["topk4_sl"](lg, self.sl32_ids_t, out_tk[:1], out_lp[:1])
            if out_h is not None:
                out_h[:1].copy_(x[B - 1 : B])
        else:
            lg = self._mm_wide(h, self.short32k)
            k["topk4_sl"](lg, self.sl32_ids_t, out_tk[:B], out_lp[:B])
            if out_h is not None:
                out_h[:B].copy_(x)

    def _build_draft_graph_body(self, tname: str) -> None:
        k = self._k
        D = int(tname.split("_d")[1])
        n_levels = D - 1
        k["beam_init0"](
            self.step0_tok4_buf[0], self.step0_lp4_buf[0],
            self.pool_tok, self.pool_par, self.pool_lp,
            self.beam_tok_a, self.beam_pid_a, self.beam_lp_a, self.beam_mask_a,
        )
        k["broadcast_h"](self.mtp_h0_buf, self.beam_h_a)

        for lv in range(n_levels):
            is_even = lv % 2 == 0
            h_cur = self.beam_h_a if is_even else self.beam_h_b
            tok_cur = self.beam_tok_a if is_even else self.beam_tok_b
            pid_cur = self.beam_pid_a if is_even else self.beam_pid_b
            lp_cur = self.beam_lp_a if is_even else self.beam_lp_b
            msk_cur = self.beam_mask_a if is_even else self.beam_mask_b

            h_nxt = self.beam_h_b if is_even else self.beam_h_a
            tok_nxt = self.beam_tok_b if is_even else self.beam_tok_a
            pid_nxt = self.beam_pid_b if is_even else self.beam_pid_a
            lp_nxt = self.beam_lp_b if is_even else self.beam_lp_a
            msk_nxt = self.beam_mask_b if is_even else self.beam_mask_a

            more = lv + 1 < n_levels
            self._mtp_step_static(
                h_cur, tok_cur, self.mtp_pos_buf,
                self.d_lvl[lv][:4], msk_cur,
                write_to_cache=False, slot_start=lv * 4,
                head_mode="beam_top4",
                out_tk=self.child_tok4, out_h=(self.beam_h_tmp if more else None),
                out_lp=self.child_lp4,
            )
            k["beam_expand"](
                pid_cur, lp_cur, msk_cur, self.child_tok4, self.child_lp4,
                self.pool_tok, self.pool_par, self.pool_lp,
                tok_nxt, self.beam_h_src, pid_nxt, lp_nxt, msk_nxt,
                pool_off=4 + lv * 16, slot_off=(lv + 1) * 4, do_select_next=more,
            )
            if more:
                k["gather_h"](self.beam_h_tmp, self.beam_h_src, h_nxt)

        k["build_dyn32"](
            self.draft_tok_buf[:1], self.pool_tok, self.pool_par, self.pool_lp,
            self.draft_tok_buf, self.dyn_path_nodes, self.dyn_path_wr,
            self.dyn_anc3, self.dyn_depth, self.dyn_anc_mask, self.dyn_children,
            n_pool=4 + n_levels * 16,
        )

    def _build_mtp_sync_body(self, k_cnt: int) -> None:
        h_delta = None
        if self.has_3layer_fuse:
            self._k["fuse_h10_h20"](
                self.h10_buf, self.h20_buf, self.mtp_fuse_rht, self.mtp_cat_buf[:k_cnt],
                win_nodes=self.win_nodes_buf[:k_cnt],
            )
            self._mm_mtp_out(self.mtp_cat_buf[:k_cnt], self.mtp_W_fuse, out=self.mtp_fuse_delta[:k_cnt])
            h_delta = self.mtp_fuse_delta[:k_cnt]
        self._mtp_step_static(
            self.x_buf, self.acc_toks_buf[:k_cnt], self.mtp_pos_buf,
            self.causal_depths[k_cnt - 1], self.causal_masks[k_cnt - 1],
            write_to_cache=True, slot_start=0, head_mode="sync_top4",
            out_tk=self.step0_tok4_buf, out_h=self.mtp_h0_buf, out_lp=self.step0_lp4_buf,
            h_delta=h_delta, win_nodes=self.win_nodes_buf[:k_cnt],
        )
        self.draft_tok_buf[0:1].copy_(self.acc_toks_buf[k_cnt - 1 : k_cnt])
        self.mtp_pos_buf.add_(k_cnt)

    def _capture_graph(self, body, *args, **kwargs) -> torch.cuda.CUDAGraph:
        self.reset_caches()
        # Start every warmup at zero so it only writes KV entries saved during growth.
        for _ in range(3):
            self.base_pos_buf.zero_()
            self.mtp_pos_buf.zero_()
            body(*args, **kwargs)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        self.reset_caches()
        with torch.cuda.graph(graph, pool=self.graph_pool):
            body(*args, **kwargs)
        return graph

    def _capture_default_graphs(self) -> None:
        capture_spec = self.mtp_variant != "none" and self.max_seq >= self.M_max
        verify_names = ["chain_L8", "chain_L15", "chain_L31", "dyn32"] if capture_spec else []
        draft_names = ["dyn32_d5", "dyn32_d6", "dyn32_d7", "dyn32_d8"] if capture_spec else []

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            self.dense_graph = self._capture_graph(self._forward_target_body, 1, tree_name=None)

            for tname in verify_names:
                is_dyn = tname == "dyn32"
                M_u = 32 if is_dyn else self.tree_objs[tname].M
                if is_dyn:
                    c31 = self.trees["chain_L31"]
                    self.dyn_path_nodes.fill_(-1)
                    self.dyn_path_wr.zero_()
                    self.dyn_path_nodes[0, :10].copy_(torch.arange(10, dtype=torch.int32, device=self.device))
                    self.dyn_path_wr[0, :10].fill_(1)
                    self.dyn_anc3.copy_(c31["node_anc3"])
                    self.dyn_depth.copy_(c31["node_depth"])
                    self.dyn_anc_mask.copy_(c31["anc_mask"])
                    self.dyn_children.fill_(-1)
                    self.dyn_children[:, 0:1].copy_(c31["tree_children"])
                self.verify_graphs[tname] = self._capture_graph(
                    self._forward_target_body, M_u, tree_name=(None if is_dyn else tname), dynamic_32=is_dyn,
                )

            for tname in draft_names:
                self.step0_tok4_buf.fill_(10)
                self.step0_lp4_buf.copy_(torch.tensor([[-0.1, -2.0, -3.0, -4.0]], device=self.device))
                self.draft_graphs[tname] = self._capture_graph(self._build_draft_graph_body, tname)

            if capture_spec:
                for k_cnt in range(1, self.M_max + 1):
                    self.win_nodes_buf[:k_cnt].copy_(torch.arange(k_cnt, dtype=torch.int32, device=self.device))
                    self.acc_toks_buf[:k_cnt].fill_(10)
                    self.mtp_sync_graphs[k_cnt] = self._capture_graph(self._build_mtp_sync_body, k_cnt)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

    def _sample_token(self, logits_1: torch.Tensor, temperature: float, gen: torch.Generator | None) -> int:
        if temperature <= 0.0:
            return int(torch.argmax(logits_1[0]).item())
        probs = torch.softmax(logits_1[0].float() / float(temperature), dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=gen).item())

    def _prefill_target_chunk(self, tokens, start, depths, anc3, *, final, save_taps):
        k = self._k
        x = self.embed_w.index_select(0, tokens.long())
        count = x.shape[0]
        h = torch.empty_like(x)
        delta = torch.empty_like(x)
        core = x.new_empty((count, self.core_buf.shape[1]))
        act = x.new_empty((count, self.act_buf.shape[1]))
        path = depths.unsqueeze(0)
        h10 = h20 = None
        first = self.layers[0]
        k["add_rmsnorm_rht128"](x, None, first["in_norm_w"], first["rht_attn_in"], out=h)

        for li, rec in enumerate(self.layers):
            if rec["is_fa"]:
                slot = rec["fa_slot"]
                keys, values = self.K_all[slot], self.V_all[slot]
                qkv = self._mm_wide_prefill(h, rec["W_qkv"], schedule=self.sc_qkv)
                _add_loras(rec, "attn_in", h, qkv)
                k["fa_kv_prep"](qkv, rec["k_norm_w"], self.cos_tab, self.sin_tab,
                                self.base_pos_buf, depths, keys, values, max_seq=self.max_seq, write_to_cache=True)
                q = k["fa_q_prep"](qkv, rec["q_norm_w"], self.cos_tab, self.sin_tab, start)
                attn = k["fa_prefill"](q, keys, values, start)
                k["fa_gate"](attn, qkv, rec["rht_attn_out"], core)
                del q, attn
                out_weight = rec["W_o"]
            else:
                slot = rec["dn_slot"]
                qkv = self._mm_wide_prefill(h, rec["W_qkvzba"], schedule=self.sc_qkv)
                _add_loras(rec, "attn_in", h, qkv)
                k["dn_tree"](qkv, rec["conv1d_w"], self.conv_all[slot], self.S_all[slot],
                             rec["A_exp_neg"], rec["dt_bias"], rec["dn_norm_w"], rec["rht_attn_out"],
                             path, anc3, core_out_fp16=core, update_inplace=True, norm_eps=rec["dn_norm_eps"])
                out_weight = rec["W_out"]
            del qkv
            delta = self._mm_out_prefill(core, out_weight, out=delta)
            _add_loras(rec, "attn_out", core, delta)
            k["add_rmsnorm_rht128"](x, delta, rec["post_norm_w"], rec["rht_mlp_in"], out=h)
            gu = self._mm_wide_prefill(h, rec["W_gate_up"], schedule=self.sc_gu)
            _add_loras(rec, "mlp_in", h, gu)
            k["silu_mul_rht128"](gu, rec["rht_mlp_down"], out=act)
            del gu
            delta = self._mm_out_prefill(act, rec["W_down"], out=delta)
            _add_loras(rec, "mlp_down", act, delta)

            if li + 1 < len(self.layers):
                nxt = self.layers[li + 1]
                k["add_rmsnorm_rht128"](x, delta, nxt["in_norm_w"], nxt["rht_attn_in"], out=h)
                if save_taps and li == 10:
                    h10 = x.clone()
                elif save_taps and li == 20:
                    h20 = x.clone()

        logits = None
        if final:
            x[:-1].add_(delta[:-1])
            k["add_rmsnorm_rht128"](x[-1:], delta[-1:], self.final_norm_w, self.rht_lm, out=h[-1:])
            logits = self._mm_wide(h[-1:], self.lm_head, schedule=self.sc_lm)[:, :self.vocab_size]
        else:
            x.add_(delta)
        return x, h10, h20, logits

    def _prefill_mtp_chunk(self, x_target, h10, h20, shifted, depths, end, *, final):
        k = self._k
        cat = x_target.new_empty((len(shifted), 2 * self.H))
        h_delta = None
        if self.has_3layer_fuse:
            k["fuse_h10_h20"](h10, h20, self.mtp_fuse_rht, cat)
            h_delta = self._mm_out_prefill(cat, self.mtp_W_fuse)
        k["mtp_cat"](self.embed_w, shifted, x_target, self.mtp_pre_e_w, self.mtp_pre_h_w,
                     self.mtp_fc_rht, cat, h_delta=h_delta)
        x = self._mm_out_prefill(cat, self.mtp_fc)
        h = torch.empty_like(x)
        k["add_rmsnorm_rht128"](x, None, self.mtp_in_norm_w, self.mtp_qkv_rht, out=h)
        qkv = self._marlin_mm(h, self.mtp_W_qkv)
        k["fa_kv_prep"](qkv, self.mtp_k_norm_w, self.cos_tab, self.sin_tab, self.mtp_pos_buf, depths,
                        self.mtp_K, self.mtp_V, max_seq=self.max_seq, write_to_cache=True)

        # This one-layer drafter reads only its keys and values across positions.
        # The final row seeds the first speculative tree with its hidden state and top four tokens.
        if final:
            self.mtp_pos_buf.fill_(end - 1)
            self._decode_attention(
                qkv[-1:], self.mtp_q_norm_w, self.cos_tab, self.sin_tab, self.mtp_K, self.mtp_V,
                None, None, self.mtp_pos_buf, self.t1_depth, self.t1_mask, self.mtp_o_rht,
                self.core_buf[:1], max_seq=self.max_seq, tree_mode=0,
            )
            self._mtp_post_attention(x[-1:], "sync_top4", self.step0_tok4_buf, self.mtp_h0_buf, self.step0_lp4_buf)
        self.mtp_pos_buf.fill_(end)

    def prefill(
        self,
        prompt_ids: list[int],
        *,
        sync_mtp: bool = True,
        temperature: float = 0.0,
        gen: torch.Generator | None = None,
        prefill_chunk: int | None = None,
    ) -> int:
        T = len(prompt_ids)
        if not T:
            raise ValueError("Turbo4 prefill requires a nonempty prompt")
        if T > self.context_limit:
            raise ValueError(f"Requested sequence length {T} exceeds Turbo4 context limit {self.context_limit}")
        if prefill_chunk is None:
            prefill_chunk = int(os.environ.get("LAMQ_TURBO4_PREFILL_CHUNK", "256"))
        chunk = max(1, prefill_chunk)
        self._ensure_seq(min(T + 64, self.context_limit), preserve=0)
        if self.dense_graph is None:
            # Adapter changes invalidate the entire pool. Capture once, after any cache growth.
            try:
                self._capture_default_graphs()
            except Exception:
                self._invalidate_graphs()
                raise
        self.reset_caches()
        sync_mtp = sync_mtp and self.mtp_variant != "none"
        if T == 1 or chunk == 1:
            return self._prefill_sequential(prompt_ids, sync_mtp, temperature, gen)

        depths = torch.arange(min(chunk, T), dtype=torch.int32, device=self.device)
        # One path owns each head. Each step reads the three live convolution slots
        # updated by that same thread at the previous step.
        anc3 = self.t1_anc3.expand(len(depths), 3).contiguous()
        for start in range(0, T, chunk):
            end = min(start + chunk, T)
            count = end - start
            final = end == T
            ids = prompt_ids[start:end]
            if sync_mtp:
                ids.append(0 if final else prompt_ids[end])
            tokens = torch.tensor(ids, dtype=torch.int32, device="cpu").to(self.device, non_blocking=True)
            x, h10, h20, logits = self._prefill_target_chunk(
                tokens[:count], start, depths[:count], anc3[:count], final=final,
                save_taps=sync_mtp and self.has_3layer_fuse,
            )
            self.base_pos_buf.fill_(end)
            if final:
                if temperature > 0.0:
                    curr_tok = self._sample_token(logits, temperature, gen)
                else:
                    self._k["argmax_bf16"](logits, self.argmax_buf[:1])
                    curr_tok = int(self.argmax_buf[0].item())
            if sync_mtp:
                if final:
                    tokens[-1] = curr_tok
                self._prefill_mtp_chunk(x, h10, h20, tokens[1:], depths[:count], end, final=final)
            del x, h10, h20
        if sync_mtp:
            self.draft_tok_buf[0] = curr_tok
        return curr_tok

    def _prefill_sequential(self, prompt_ids, sync_mtp, temperature, gen) -> int:
        T = len(prompt_ids)
        block_size = 16
        if sync_mtp:
            h31_blk = self.x_buf.new_empty((block_size, self.H))
            tok_blk = self.draft_tok_buf.new_empty((block_size,))
            if self.has_3layer_fuse:
                h10_blk = torch.empty_like(h31_blk)
                h20_blk = torch.empty_like(h31_blk)

        last_lg = None
        for s0 in range(0, T, block_size):
            s1 = min(s0 + block_size, T)
            for t in range(s0, s1):
                self.draft_tok_buf[0] = prompt_ids[t]
                if temperature > 0.0 and t == T - 1:
                    last_lg = self._forward_target_body(1, tree_name=None, return_logits=True)
                else:
                    assert self.dense_graph is not None
                    self.dense_graph.replay()
                if sync_mtp:
                    b = t - s0
                    h31_blk[b].copy_(self.x_buf[0])
                    if self.has_3layer_fuse:
                        h10_blk[b].copy_(self.h10_buf[0])
                        h20_blk[b].copy_(self.h20_buf[0])

            if s1 == T:
                curr_tok = (self._sample_token(last_lg, temperature, gen) if last_lg is not None
                            else int(self.argmax_buf[0].item()))
            if sync_mtp:
                cnt = s1 - s0
                shifted = prompt_ids[s0 + 1 : s1 + 1]
                if s1 == T:
                    shifted.append(curr_tok)
                tok_blk[:cnt].copy_(torch.tensor(shifted, dtype=torch.int32, device="cpu"), non_blocking=True)
                self.mtp_pos_buf[0] = s0
                h_delta = None
                if self.has_3layer_fuse:
                    self._k["fuse_h10_h20"](
                        h10_blk[:cnt], h20_blk[:cnt], self.mtp_fuse_rht, self.mtp_cat_buf[:cnt],
                    )
                    self._mm_mtp_out(self.mtp_cat_buf[:cnt], self.mtp_W_fuse, out=self.mtp_fuse_delta[:cnt])
                    h_delta = self.mtp_fuse_delta[:cnt]
                self._mtp_step_static(
                    h31_blk[:cnt], tok_blk[:cnt], self.mtp_pos_buf,
                    self.causal_depths[cnt - 1], self.causal_masks[cnt - 1],
                    write_to_cache=True, slot_start=0, head_mode="sync_top4",
                    out_tk=self.step0_tok4_buf, out_h=self.mtp_h0_buf, out_lp=self.step0_lp4_buf,
                    h_delta=h_delta,
                )
        if sync_mtp:
            self.mtp_pos_buf[0] = T
            self.draft_tok_buf[0] = curr_tok
        return curr_tok

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        eos_ids: set[int] | None = None,
        mode: str = "autospec32",
        temperature: float = 0.0,
        seed: int | None = None,
        stats_out: dict[str, Any] | None = None,
        prefill_chunk: int | None = None,
    ) -> Iterator[int]:
        """Yield generated token IDs live (including EOS when generated)."""
        ids = [int(x) for x in prompt_ids]
        cur_pos = len(ids)
        if not ids or max_tokens < 1:
            raise ValueError("Turbo4 generation requires a nonempty prompt and a positive token count")
        requested = cur_pos + max_tokens
        if requested > self.context_limit:
            raise ValueError(f"Requested sequence length {requested} exceeds Turbo4 context limit {self.context_limit}")
        eos = set(eos_ids) if eos_ids else set()
        use_spec = (mode != "dense") and (self.mtp_variant != "none") and (temperature == 0.0)
        gen = None
        if temperature > 0.0:
            gen = torch.Generator(device=self.device)
            gen.seed() if seed is None else gen.manual_seed(int(seed))

        torch.cuda.synchronize(self.device)
        t_p0 = time.perf_counter()
        curr_tok = self.prefill(ids, sync_mtp=use_spec, temperature=temperature, gen=gen, prefill_chunk=prefill_chunk)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_p0
        if stats_out is not None:
            stats_out.update(prefill_seconds=prefill_s, mtp_variant=self.mtp_variant,
                             mode=("autospec32" if use_spec else "dense"))

        yield curr_tok
        emitted = 1
        if curr_tok in eos or emitted >= max_tokens:
            return

        lookup = _SuffixLookup() if use_spec else None
        if lookup is not None:
            lookup.reset(ids + [curr_tok])
        ema_k = 3.5
        cycles = 0
        fast_hits = 0
        spec_emitted = 0

        growth_headroom = self.M_max + 8
        first_growth_pos = self.max_seq - growth_headroom + 1
        # Only guard bursts when this request will reach a change of attention kernel.
        # The final output token needs no decode step of its own.
        split_at = None
        if (use_spec and first_growth_pos < requested - 1 and not self._use_split_kv_decode()
                and self._use_split_kv_decode(self.context_limit)):
            split_at = first_growth_pos

        try:
            while emitted < max_tokens:
                if cur_pos + growth_headroom > self.max_seq:
                    self._ensure_seq(min(self.context_limit, cur_pos + 4096), preserve=cur_pos)
                    split_at = None
                before_switch = split_at is not None and cur_pos + self.M_max > split_at
                # A full tree can touch 32 slots even when only one more token was requested.
                if lookup is None or cur_pos + self.M_max > self.max_seq or before_switch:
                    self.draft_tok_buf[0] = curr_tok
                    if temperature > 0.0:
                        lg = self._forward_target_body(1, tree_name=None, return_logits=True)
                        curr_tok = self._sample_token(lg, temperature, gen)
                    else:
                        assert self.dense_graph is not None
                        self.dense_graph.replay()
                        curr_tok = int(self.argmax_buf[0].item())
                    cur_pos += 1
                    emitted += 1
                    yield curr_tok
                    if curr_tok in eos:
                        break
                    if before_switch:
                        # The dense graph produced target row 0. Sync it as a one-node win
                        # so the draft can resume with the committed prefix after growth.
                        self.win_nodes_buf[:1].zero_()
                        self.acc_toks_buf[:1].copy_(self.argmax_buf[:1])
                        self.mtp_sync_graphs[1].replay()
                        lookup.extend([curr_tok])
                    continue

                cycles += 1
                lk_long = lookup.query_long(min_len=6, max_len=31)
                if lk_long is not None:
                    fast_hits += 1
                    n_lk = len(lk_long)
                    if n_lk >= 16:
                        pad = lk_long + [lk_long[-1]] * (31 - n_lk)
                        self.lk_gpu_buf[:31].copy_(torch.tensor(pad, dtype=torch.int32), non_blocking=True)
                        self.draft_tok_buf[1:32].copy_(self.lk_gpu_buf[:31])
                        self.verify_graphs["chain_L31"].replay()
                    elif n_lk >= 9:
                        pad = lk_long + [lk_long[-1]] * (15 - n_lk)
                        self.lk_gpu_buf[:15].copy_(torch.tensor(pad, dtype=torch.int32), non_blocking=True)
                        self.draft_tok_buf[1:16].copy_(self.lk_gpu_buf[:15])
                        self.verify_graphs["chain_L15"].replay()
                    else:
                        pad = lk_long + [lk_long[-1]] * (8 - n_lk)
                        self.lk_gpu_buf[:8].copy_(torch.tensor(pad, dtype=torch.int32), non_blocking=True)
                        self.draft_tok_buf[1:9].copy_(self.lk_gpu_buf[:8])
                        self.verify_graphs["chain_L8"].replay()
                else:
                    dn = "dyn32_d5" if ema_k < 3.8 else ("dyn32_d6" if ema_k < 5.0 else ("dyn32_d7" if ema_k < 6.2 else "dyn32_d8"))
                    self.draft_graphs[dn].replay()
                    self.verify_graphs["dyn32"].replay()

                pack = self.sync_pack_buf[:33].tolist()
                k_acc = int(pack[0])
                acc_list = [int(x) for x in pack[1 : 1 + k_acc]]
                cur_pos += k_acc
                curr_tok = acc_list[-1]
                hit_stop = False
                for tok_v in acc_list:
                    yield tok_v
                    emitted += 1
                    spec_emitted += 1
                    if tok_v in eos:
                        hit_stop = True
                        break
                    if emitted >= max_tokens:
                        break
                lookup.extend(acc_list)
                ema_k = 0.65 * ema_k + 0.35 * float(k_acc)
                if hit_stop or emitted >= max_tokens:
                    break
                self.mtp_sync_graphs[k_acc].replay()
        finally:
            if stats_out is not None and use_spec:
                stats_out.update(
                    draft_checks=cycles,
                    accepted_tokens=max(0, spec_emitted - cycles),
                    tokens_per_check=round(spec_emitted / max(1, cycles), 3) if cycles else 1.0,
                    lookup_hit_pct=round(100.0 * fast_hits / max(1, cycles), 1) if cycles else 0.0,
                )
