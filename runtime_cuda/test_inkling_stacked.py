"""Packed CUDA kernels, storage, and CPU reference tests."""

import ast
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from runtime_cuda.inkling.formats import rht_in, rht_in_stack, rht_out
from safetensors.torch import save_file

from .inkling.stacked import model, tiered_store
from .inkling.stacked.cpu_experts import ColdJob, CPUExperts
from .inkling.stacked.model import Inkling2StackedCUDA
from .inkling.stacked.rtr0p5_cuda import route_top8_cuda, rtr0p5_unpack, stacked_moe_gemv
from .inkling.stacked.tiered_store import TieredExpertStore, _Buddy

BUNDLE = os.getenv("LAMQ_STACKED_BUNDLE")
requires_bundle = pytest.mark.skipif(not BUNDLE, reason="set LAMQ_STACKED_BUNDLE to test real weights")


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(min(4, old))
    yield
    torch.set_num_threads(old)


def _layout(h, d, residual):
    fields, end = {}, 0
    for side, m, n in (("gu", 2 * d, h), ("dn", h, d)):
        for name, size in (
            ("codes", m * n // (4 if residual else 16)),
            ("scales", 2 * m),
        ):
            fields[f"{side}_{name}"] = {"offset": end, "nbytes": size}
            end += size
    fields["record_bytes"] = (end + 15) & ~15
    return fields


def _records(rng, layout, count):
    data = rng.integers(0, 256, (count, layout["record_bytes"]), dtype="u1")
    for side in ("gu", "dn"):
        start, size = layout[side + "_scales"].values()
        scales = data[:, start : start + size].view("<f2")
        scales[:] = rng.uniform(0.004, 0.027, scales.shape)
    return torch.from_numpy(data).view(torch.int32)


def _cfg(layers=2, experts=16, k=4):
    return SimpleNamespace(
        num_hidden_layers=layers,
        n_routed_experts=experts,
        num_experts_per_tok=k,
        hidden_size=128,
        intermediate_size=64,
    )


def _expert_files(root, cfg):
    rng = np.random.default_rng(23)
    shape = cfg.num_hidden_layers, cfg.n_routed_experts
    info = {
        "base_fmt": "rtr0p5",
        "res_fmt": "rtr2",
        "layers": [],
        "expert_energy": rng.random(shape).tolist(),
    }
    for i in range(shape[0]):
        row = {"layer_idx": i}
        for kind, name in enumerate(("base", "res")):
            layout = _layout(cfg.hidden_size, cfg.intermediate_size, kind)
            info[name + "_layout"] = layout
            row[name + "_file"] = f"experts_{name}_L{i:02}.bin"
            _records(rng, layout, shape[1]).numpy().tofile(root / row[name + "_file"])
        info["layers"].append(row)
    return info


def _bytes(info):
    return tuple(info[k + "_layout"]["record_bytes"] for k in ("base", "res"))


def _verify(visit, ids, expand, root, layer, info):
    for i, (src, b, ex, r) in enumerate(visit.desc.cpu().tolist()):
        assert src != 2 and ex == expand[i]
        for j, (offset, part) in enumerate(((b, "base"), (r, "res"))):
            if j and not ex:
                continue
            size = _bytes(info)[j]
            tensor = visit.pinned if not j and not src else visit.arena
            path = root / info["layers"][layer][part + "_file"]
            assert (
                tensor[offset : offset + size // 4].cpu().numpy().tobytes()
                == path.read_bytes()[ids[i] * size : (ids[i] + 1) * size]
            )


def test_reversed_paths_and_zero_fill():
    rng = np.random.default_rng(718)
    words = rng.integers(0, 2**32, (5, 36), dtype="u4")
    bits = np.unpackbits(words.view("u1"), axis=1, bitorder="little")[:, ::-1]
    expected = []
    for row in bits:
        state, states = 0, []
        for b in row:
            state = ((state << 1) | int(b)) & 1023
            states.append(state)
        expected.append(states)
    assert (
        rtr0p5_unpack(torch.from_numpy(words).view(torch.int32), 2304).tolist()
        == expected
    )


def _projection_case(device):
    from runtime_cuda.inkling.formats import hadamard_factors_np

    rng = np.random.default_rng(71)
    h, d = 2304, 1152
    layouts = [_layout(h, d, kind) for kind in range(2)]
    offsets = {
        side: tuple(
            layout[f"{side}_{field}"]["offset"]
            for layout in layouts
            for field in ("codes", "scales")
        )
        for side in ("gu", "dn")
    }
    b, r = [_records(rng, layout, 4) for layout in layouts]
    pin = b[:2].reshape(-1)
    arena = torch.cat((b[2:].reshape(-1), r.reshape(-1)))
    bw, rw = b.size(1), r.size(1)
    desc = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, bw, 1, 2 * bw + rw],
            [1, 0, 1, 2 * bw + 2 * rw],
            [1, bw, 0, 0],
            [2, 0, 1, 0],
        ],
        dtype=torch.int32,
    )
    lut = torch.from_numpy(rng.standard_normal((1024, 2)).astype("e"))
    res = torch.from_numpy(rng.standard_normal(4096).astype("e"))
    signs = torch.from_numpy(rng.choice([-1.0, 1.0], (2, d)).astype("f"))
    x = torch.from_numpy(rng.standard_normal((2, 1, h)).astype("f"))
    weights = torch.tensor([1.43, 0.68, 1.12, 0.77, 1.0])
    engine = CPUExperts(*signs, lut, res, offsets)
    assert engine.forward is not None, (
        "native C++ compiler with OpenMP required by this test"
    )
    assert hadamard_factors_np(d)[1].shape == (72, 72)
    jobs = [
        ColdJob(b[i], r[i] if desc[i, 2] else None, float(weights[i]), 4.0, 25.0)
        for i in range(4)
    ]
    native = engine(*x, jobs)

    def project(where):
        args = [t.to(where) for t in (pin, arena, desc, lut, res)]
        if where == "cuda":
            from runtime_cuda.inkling.gemv import rtr_multitable

            args[-2] = args[-2].view(torch.int32)
            args[-1] = rtr_multitable(args[-1], 2, 2).view(torch.int32)
        gu = stacked_moe_gemv(
            *x.to(where), *args, 2 * d, offsets["gu"], x_div=len(desc)
        )
        if where == "cuda":
            from runtime_cuda.inkling.model import softcapped_swiglu

            act = softcapped_swiglu(gu, 4.0, 25.0)
        else:
            g, u = gu.chunk(2, -1)
            act = 4 * (g / 4).tanh() * g.sigmoid() * 25 * (u / 25).tanh()
        rot = [rht_in(act, s.to(where)) for s in signs]
        dn = stacked_moe_gemv(*rot, *args, h, offsets["dn"])
        assert not gu[-1].count_nonzero() and not dn[-1].count_nonzero()
        return gu.cpu(), dn.cpu()

    gu, dn = project(device)
    target = (dn * weights[:, None]).sum(0)
    error = float((native - target).abs().max())
    print(f"{device} weighted native max absolute error {error:.9g}")
    assert error < 1.0e-4
    for i, job in enumerate(jobs):
        assert (engine(*x, [job]) - dn[i] * weights[i]).abs().max() < 1.0e-4
    if device == "cuda":
        gu_ref, dn_ref = project("cpu")
        torch.testing.assert_close(gu, gu_ref, atol=1.0e-4, rtol=0)
        torch.testing.assert_close(dn, dn_ref, atol=1.0e-4, rtol=0)
    else:
        fallback = CPUExperts(*signs, lut, res, offsets, native=False)
        torch.testing.assert_close(
            fallback(*x, jobs[:2]), engine(*x, jobs[:2]), atol=1.0e-4, rtol=0
        )
        with pytest.raises(ValueError, match="truncated"):
            engine(*x, [jobs[0]._replace(base=b[0, :-1])])


def test_native_cpu_experts():
    _projection_case("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_cuda_gemv_native_cpu_parity():
    _projection_case("cuda")


@pytest.mark.parametrize("mode,val", [(0, 1.0), (1, 0.9), (1, 0.0), (2, 4.0)])
def test_stable_paired_router(mode, val):
    logits = torch.zeros(1, 128)
    bias = torch.zeros(128)
    bias[117] = 1
    params = torch.tensor([8.0, mode, val])
    ids, w, ex = route_top8_cuda(logits, bias, params, lookahead=(logits, -bias))
    assert ids[0].tolist() == [117, 0, 1, 2, 3, 4, 5, 6]
    assert ids[1].tolist() == list(range(8))
    assert w.eq(1).all()
    assert (
        ex[0].sum() == {(0, 1.0): 0, (1, 0.9): 6, (1, 0.0): 1, (2, 4.0): 4}[mode, val]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("resident", [False, True])
def test_cuda_router(resident):
    torch.manual_seed(54)
    for mode, val in ((0, 0.92), (1, 0.9), (2, 3)):
        for tied in (False, True):
            x, b, nxt, nb = [
                torch.randn(shape) * (0 if tied else 1)
                for shape in ((1, 128), (128,), (1, 128), (128,))
            ]
            p = torch.tensor([8.0, mode, val, 126976, 500736, 23 * 128])

            results = [
                route_top8_cuda(
                    x.to(device),
                    b.to(device),
                    p.to(device),
                    resident,
                    lookahead=None if resident else (nxt.to(device), nb.to(device)),
                )
                for device in ("cuda", "cpu")
            ]
            for actual, expected in zip(*results, strict=True):
                torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-6)


@pytest.fixture
def records(tmp_path):
    cfg = _cfg()
    return tmp_path, _expert_files(tmp_path, cfg), cfg


def test_full_ram_no_disk_even_at_zero_l1(records, monkeypatch):
    root, info, cfg = records
    with TieredExpertStore(*records, 0.25, 0, 1_000_000, device="cpu") as store:
        assert store.full_ram
        monkeypatch.setattr(
            tiered_store, "_read_into", lambda *a: pytest.fail("decode read")
        )
        for layer in (0, 1):
            for start in range(0, cfg.n_routed_experts, 4):
                ids = list(range(start, start + 4))
                visit = store.prepare(layer, ids, [True] * 4)
                _verify(visit, ids, [True] * 4, root, layer, info)
        assert store.l3_ssd_reads == store.ssd_bytes_read == store.l1.used == 0
        assert store.l1_hits + store.l2_hits == 64


def test_l1_evictions_hit_host(records):
    root, info, _ = records
    b, _ = _bytes(info)
    with TieredExpertStore(*records, 0.0, b, 3 * b, device="cpu") as s:
        for e in [0, 1, 0, 0]:
            _verify(s.prepare(0, [e], [False]), [e], [False], root, 0, info)
        assert s.l1_hits == 1 and s.l2_hits == 1
        assert s.l3_ssd_reads == 2 and s.ssd_bytes_read == 2 * b
        assert s.l1.evictions == 2 and s.l2.evictions == 0


def test_victim_spill_when_host_smaller(records):
    _, info, _ = records
    b, _ = _bytes(info)
    with TieredExpertStore(*records, 0.0, 2 * b, b, device="cpu") as s:
        for e in [0, 1, 2]:
            s.prepare(0, [e], [False])
        assert s.l1.evictions == 1 and s.l2.evictions >= 1
        assert s.l2.used <= b and (0, 0, 0) in s.l2.lru
        s.prepare(0, [0], [False])
        assert s.l3_ssd_reads == 3 and s.l2_hits == 1


def test_prefetch_promotion_and_no_pollution(records):
    _, info, _ = records
    b, r = _bytes(info)
    with TieredExpertStore(*records, 0.0, b + r, b + 2 * r, device="cpu") as s:
        s.prepare(0, [0], [True])
        before = [list(p.lru) for p in (s.l1, s.l2)]
        s.start_prefetch(1, [1, 2], [True, True])
        s.finish_prefetch()
        assert [list(p.lru) for p in (s.l1, s.l2)] == before
        assert s.prefetch_wasted == 4
        s.start_prefetch(1, [3, 2], [True, False])
        off = s.l1.word((1, 1, 3))
        visit = s.prepare(1, [3], [True])
        assert visit.desc[0, 3] == off
        assert (s.prefetch_hits, s.prefetch_wasted) == (2, 5)
        assert all((0, 1, 2) not in p.slots for p in (s.l1, s.l2))
        assert 0 <= s.telemetry()["prefetch_hidden_fraction"] <= 1


def test_compaction_protects_every_record():
    pool = _Buddy((64, 240), 64 * 64, 1, 1000, "cpu", False)
    bases = [(0, 0, e) for e in range(64)]
    for key in (
        bases
        + bases[::4]
        + [k for k in bases if k[2] % 4]
        + [(1, 0, i) for i in range(4)]
    ):
        for miss in pool.reserve([key]):
            pool[miss].fill_(1000 * miss[0] + miss[2])
        for k in pool.lru:
            assert pool[k].eq(1000 * k[0] + k[2]).all()
    assert pool.moves > 0


def _stress(records, device):
    rng = np.random.default_rng(81)
    root, info, _ = records
    b, r = _bytes(info)
    with TieredExpertStore(
        *records, 0.125, 4 * b + 2 * r, 6 * b + 4 * r, device=device
    ) as s:
        if device == "cuda":
            assert s.l2.data.is_pinned()
        for j in range(100):
            ids = rng.choice(16, 4, replace=False).tolist()
            expand = rng.integers(0, 2, 4).tolist()
            if j % 3:
                s.start_prefetch(j % 2, ids[::-1], expand)
            visit = s.prepare(j % 2, ids, expand)
            _verify(visit, ids, expand, root, j % 2, info)
            for p in (s.l1, s.l2):
                assert p.used <= p.limit and set(p.slots) == p.lru.keys() | p.transient
        assert (
            s.prefetch_hits and s.prefetch_wasted and s.l1.evictions and s.l2.evictions
        )
        if device == "cuda":
            assert s.telemetry()["pcie_ms_per_tok"] > 0 and s.pcie_bytes_h2d


def test_rapid_reuse(records):
    _stress(records, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA copy stream")
def test_cuda_rapid_reuse(records):
    _stress(records, "cuda")


@pytest.mark.parametrize("ahead", [False, True])
def test_failed_fill_is_retriable(records, monkeypatch, ahead):
    root, info, _ = records
    with TieredExpertStore(*records, 0.0, 12000, 18000, device="cpu") as s:
        old_read = tiered_store._read_into

        def fail(*args):
            raise OSError("fault injection")

        monkeypatch.setattr(tiered_store, "_read_into", fail)
        if ahead:
            s.start_prefetch(0, [2], [True])
        with pytest.raises(OSError, match="fault injection"):
            s.prepare(0, [2], [True])
        assert s._pending is None and not s.l1.slots and not s.l2.slots
        monkeypatch.setattr(tiered_store, "_read_into", old_read)
        _verify(s.prepare(0, [2], [True]), [2], [True], root, 0, info)
        fds = list(s.fds.values())
    s.close()
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_truncated_cleanup(records, monkeypatch):
    root, info, _ = records
    (root / info["layers"][1]["res_file"]).write_bytes(b"")
    opened = []
    original = os.open

    def watch(*args, **kwargs):
        fd = original(*args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", watch)
    with pytest.raises(ValueError, match="truncated"):
        TieredExpertStore(*records, device="cpu")
    assert len(opened) == 4
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from runtime_cuda.tests.stacked_fixture import write_tokenizer

    root = tmp_path_factory.mktemp("stacked")
    rng = np.random.default_rng(472)
    cfg = _cfg(3, 8, 3)
    h, d, vocab = cfg.hidden_size, cfg.intermediate_size, 128
    info = _expert_files(root, cfg)
    cfg = {
        **vars(cfg),
        "vocab_size": vocab,
        "unpadded_vocab_size": vocab,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "loop_config": {
            "core_start": 1,
            "core_end": 3,
            "num_passes": 2,
            "gate_rank": 16,
        },
        "d_rel": 16,
        "rel_extent": 16,
        "sliding_window_size": 4,
        "local_layer_ids": [0, 1],
        "qk_l2_clip_threshold": 22.0,
        "rel_l2_clip_threshold": 8.0,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 4,
        "n_layers_per_attn_res_block": 1,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "rms_norm_eps": 1.0e-6,
        "route_scale": 3.0,
        "final_logit_softcapping": 30.0,
    }

    def normal(*shape):
        return torch.from_numpy(rng.standard_normal(shape).astype("f"))

    def signs(n):
        return normal(n).sign().to(torch.int8)

    def matrix(m, n, fmt):
        if fmt == "fp16":
            return {"weight": (normal(m, n) * 0.02).half()}
        k = int(fmt[-1])
        raw = torch.from_numpy(rng.integers(0, 256, (m, n * k // 8), dtype="u1"))
        return {
            "codes": raw.view(torch.uint32) if fmt.startswith("rtr") else raw,
            "scales": (normal(m) * 0.018).abs().half(),
            "signs_in": signs(n),
        }

    arrays, metas = {}, {}

    def linear(name, m, n, fmt):
        metas[name] = {"fmt": fmt, "shape": [m, n], "out_rot": False}
        arrays.update(
            {name + "." + key: value for key, value in matrix(m, n, fmt).items()}
        )

    luts = {f"rtr{i}": normal(4096).half() for i in range(1, 5)}
    luts.update(rtr0p5=normal(1024, 2).half(), lm6=normal(64), lm8=normal(256))
    st = {
        "model.embed_tokens.embed_norm.weight": torch.ones(h),
        "model.final_input.query": normal(h),
        "model.norm.weight": torch.ones(h),
        "model.message_input.query": normal(2, 4, h),
    }
    for kind in ("base", "res"):
        for side, n in (("gu", h), ("dn", d)):
            st[f"experts_{kind}_{side}_signs_in"] = signs(n)
    for i in range(3):
        p = f"model.layers.{i}."
        st[p + "mlp.gate.weight"] = normal(8, h) * 0.04
        st[p + "mlp.gate.e_score_correction_bias"] = normal(8) * 0.05
        st[p + "mlp_input.query"] = normal(h)
        if i:
            st[p + "attention_input.query"] = normal(1 if i == 1 else 3, h)
            for part in ("q", "k", "v", "mlp"):
                g = p + part + "_message_gate."
                linear(g + "down_proj", 16, 2 * h, "lm8")
                linear(g + "forget_gate_proj", h, 16, "fp16")
                linear(g + "message_gate_proj", h, 16, "fp16")
        for prefix in ("",) if i < 2 else ("q_", "k_", "v_"):
            st[p + prefix + "input_layernorm.weight"] = torch.ones(h)
        st[p + "post_attention_layernorm.weight"] = torch.ones(h)
        for part in ("attention", "mlp"):
            st[p + f"post_{part}_convolution.conv1d.weight"] = normal(h, 1, 4) * 0.1
        p += "self_attn."
        st[p + "q_proj.norm.scale"] = torch.ones(2, 64)
        st[p + "relative_position_bias.norm.scale"] = torch.ones(2, 16)
        st[p + "relative_position_bias.proj"] = normal(16, 16) * 0.1
        st[p + "sink_proj.weight"] = normal(2, h) * 0.02
        for part in "kv":
            prefix = p + part + "_proj.sconv."
            if i < 2:
                st[prefix + "conv1d.weight"] = normal(64, 1, 4)
            else:
                st[prefix + "static_weight"] = normal(4, 64)
                linear(prefix + "weight_proj", 4, h, "fp16")
        for name, m, fmt in (
            ("q_proj.linear", h, "rtr2"),
            ("k_proj.linear", 64, "rtr4"),
            ("v_proj.linear", 64, "lm8"),
            ("relative_position_bias.linear", 32, "lm6"),
            ("o_proj.gate_proj", h, "rtr1"),
            ("o_proj.linear", h, "rtr3"),
        ):
            linear(p + name, m, h, fmt)
    for name, data in (("steering", st), ("attn_packed", arrays), ("luts", luts)):
        save_file(data, root / (name + ".safetensors"))
    with (root / "embed_int4.bin").open("wb") as f:
        rng.integers(0, 256, (vocab, h // 2), dtype="u1").tofile(f)
        rng.uniform(0.02, 0.1, (vocab, h // 64)).astype("<f2").tofile(f)
    base, res = matrix(vocab, h, "rtr1"), matrix(vocab, h, "rtr3")
    save_file(base, root / "lm_head_rtr1.safetensors")
    save_file(
        {
            "hot_ids": torch.arange(16, dtype=torch.int32),
            "signs_in": res["signs_in"],
            "codes": res["codes"][:16],
            "scales": res["scales"][:16],
        },
        root / "lm_head_hot_rtr3.safetensors",
    )
    row = h * 3 // 8 + 4
    raw = np.zeros((vocab, row), "u1")
    raw[:, :-4] = res["codes"].view(torch.uint8).numpy()
    raw[:, -4:-2] = res["scales"].view(torch.uint8).numpy().reshape(-1, 2)
    raw.tofile(root / "lm_head_rtr3_res.bin")
    manifest = {
        "format": "inkling-stacked-mac-v1",
        "model_config": {"text_config": cfg},
        "luts_file": "luts.safetensors",
        "steering_file": "steering.safetensors",
        "attn_file": "attn_packed.safetensors",
        "non_expert": {"linears": metas},
        "experts": info,
        "embed": {
            "file": "embed_int4.bin",
            "rows": vocab,
            "dim": h,
            "group_size": 64,
            "scales_offset": vocab * h // 2,
        },
        "lm_head": {
            "base_file": "lm_head_rtr1.safetensors",
            "hot_file": "lm_head_hot_rtr3.safetensors",
            "res_file": "lm_head_rtr3_res.bin",
            "res_wpr": h * 3 // 32,
            "res_row_bytes": row,
            "rows": vocab,
            "dim": h,
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    write_tokenizer(root, manifest)
    return root


def test_projection_preserves_mixed_format_order(monkeypatch):
    rng = torch.Generator().manual_seed(81)
    n = 64
    linears = []
    for fmt, m in (("lm8", 16), ("rtr2", 8), ("lm8", 32), ("rtr4", 16), ("rtr2", 16)):
        raw = torch.randint(
            256, (m, n * int(fmt[-1]) // 8), dtype=torch.uint8, generator=rng
        )
        codes = raw if fmt == "lm8" else raw.view(torch.int32)
        lut = torch.randn(256 if fmt == "lm8" else 4096, generator=rng)
        spec = (fmt, m, codes, torch.rand(m, generator=rng), lut)
        out = torch.randn(m, generator=rng).sign() if m == 32 else None
        linears.append((spec, torch.randn(n, generator=rng).sign(), out))

    specs, signs, outputs = zip(*linears)
    original = model._stage(specs, n)
    widths = [s[1] for s in specs]
    groups = []
    stage = model._stage

    def record(specs, n, **kwargs):
        groups.append([s[0] for s in specs])
        return stage(specs, n, **kwargs)

    monkeypatch.setattr(model, "_stage", record)
    projection = model._Projection(linears)
    assert groups == [["lm8", "lm8"], ["rtr2", "rtr2"], ["rtr4"]]
    for t in (1, 2, 16):
        xs = [torch.randn(t, n, generator=rng) for _ in linears]
        actual = projection(*xs)
        # Match the old batched rotation and ungrouped projection exactly.
        rot = rht_in_stack(torch.stack(xs), torch.stack(signs))
        baseline = original(rot[:, 0])[None] if t == 1 else original(rot)
        for expected, out, y in zip(
            baseline.split(widths, -1), outputs, actual, strict=True
        ):
            if out is not None:
                expected = rht_out(expected, out)
            torch.testing.assert_close(y, expected, rtol=0, atol=0)


def test_end_to_end(tiny):
    prompt = [1, 9, 3, 52, 18]
    with Inkling2StackedCUDA(
        tiny, device="cpu", hot_fraction=1.0, head_topk=32
    ) as model:
        assert model.store.resident
        assert [slot for _, slot, _ in model.schedule] == [0, 1, 2, 3, 4]
        ref = model.prefill(prompt, model.make_cache(5))
        assert torch.isfinite(ref).all() and len(ref) == 128
        output = list(model.generate(prompt, 3))
        assert len(output) == 3 and output[0] == int(ref.argmax())
    for budget, hybrid, hot in (
        (0, False, 0.25),
        (16_000, False, 0.0),
        (1_000_000, True, 0.0),
        (1_000_000, False, 0.25),
        (16_000, True, 0.25),
    ):
        with Inkling2StackedCUDA(
            tiny,
            device="cpu",
            hot_fraction=hot,
            head_topk=32,
            cpu_cold_compute=hybrid,
            vram_cache_bytes=0 if not hot else 18000,
            cpu_cache_bytes=budget,
        ) as model:
            cache = model.make_cache(5)
            model.prefill(prompt[:3], cache)
            model.decode_step(prompt[3], cache)
            actual = model.decode_step(prompt[4], cache)
            assert cache.seq_len == 5
            torch.testing.assert_close(actual, ref, atol=1e-4, rtol=0)
            stats = model.store.telemetry()
            assert (stats["l3_ssd_reads"] == 0) == (budget == 1_000_000)
            if hybrid and not hot:
                assert (
                    stats["cpu_computed_experts"] == 5 * 5 * 3
                    and not stats["pcie_bytes_h2d"]
                )
            assert model.memory_report(cache)["kv_mb"] > 0
            with pytest.raises(ValueError, match="capacity"):
                model.decode_step(1, cache)
            with pytest.raises(ValueError, match="gate"):
                model.set_gate("energy", 1.2)
            assert list(model.generate(prompt, 3)) == output


@requires_bundle
def test_real_bundle_load():
    with Inkling2StackedCUDA(
        BUNDLE, device="cpu", hot_fraction=0, cpu_cache_bytes=0, vram_cache_bytes=0
    ) as model:
        assert len(model.layers) == 24 and len(model.schedule) == 48
        assert model.store.sizes == (507904, 2002944)
        assert model.store.total_expert_bytes == 7_713_325_056
        assert model.lm_head.rows == 200058 and model.lm_head.k == 2048
        assert model.embed([200002]).shape == (1, 2304)
        visit = model.store.prepare(23, [127], [True])
        assert visit.desc.tolist()[0][2] == 1
        assert model.store.ssd_bytes_read >= sum(model.store.sizes)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires the real CUDA runtime"
)
@pytest.mark.parametrize(
    "hot,vram,hybrid",
    [(1.0, 7500, False), (0.25, 1000, False), (0.25, 1000, True), (0.0, 0, True)],
)
@requires_bundle
def test_real_cuda_decode(hot, vram, hybrid):
    with Inkling2StackedCUDA(
        BUNDLE,
        hot_fraction=hot,
        vram_cache_bytes=vram * 1_000_000,
        cpu_cold_compute=hybrid,
    ) as model:
        result = model.verify_parity()
        assert set(result["by_mode"]) == {"base_only", "threshold_m4", "cover_90"}
        assert result["top1_match"] and result["top5_overlap"] >= 3
        assert model.gate_kind == "energy" and model.gate_value == 0.9
        cache = model.make_cache(4)
        model.prefill([200002, 200004], cache)
        logits = model.decode_step(34182, cache)
        assert logits.is_cuda and torch.isfinite(logits).all()
        graph = cache._stacked_graph
        assert cache.seq_len == int(cache.pos.item()) == 3
        assert len(graph.visits) == (
            0 if model.store.resident else model.cfg.total_visits
        )
        first = logits.clone()
        params = model.layers[0].moe.params.data_ptr()
        model.set_gate("base_only")
        last = model.decode_step(279, cache)
        assert cache.seq_len == int(cache.pos.item()) == 4
        assert cache._stacked_graph is graph and logits.data_ptr() == last.data_ptr()
        assert model.layers[0].moe.params.data_ptr() == params
        assert torch.isfinite(last).all()
        with pytest.raises(ValueError, match="capacity"):
            model.decode_step(1, cache)
        # Replay and eager should agree for the same placement. In the mixed
        # case a second pass may promote a CPU expert to GPU precision.
        if not hybrid or not hot:
            eager = model.make_cache(4)
            model.set_gate("energy", 0.9)
            model.prefill([200002, 200004], eager)
            torch.testing.assert_close(
                first, model.prefill([34182], eager), atol=1e-4, rtol=0
            )
            model.set_gate("base_only")
            torch.testing.assert_close(
                last, model.prefill([279], eager), atol=1e-4, rtol=0
            )
        assert model.store.l3_ssd_reads == 0
        if hybrid:
            total = (
                model.store.tokens
                * model.cfg.total_visits
                * model.cfg.num_experts_per_tok
            )
            if hot:
                assert 0 < model.store.cpu_computed_experts < total
            else:
                assert model.store.cpu_computed_experts == total
        if hot == 0.25:
            assert model.store.prefetch_hits + model.store.prefetch_wasted > 0
        json.dumps(model.store.telemetry())


def test_release_cuda_contract():
    import runtime_cuda.inkling as ink

    package = Path(ink.__file__).parent
    required = {
        "gemv": {"DenseStageGEMV", "packed_gemv", "rtr_multitable"},
        "rht": {"rht"},
        "fused": {"block_attn_res_fused", "message_gates_fused"},
        "conv": {"conv4_", "dyn_conv4_", "kv_conv_write_"},
        "attention": {"decode_attention", "prefill_attention_kv"},
        "model": {"Inkling2Cache", "Inkling2Config", "rms_norm", "norm_f", "message_gate_3"},
    }
    imported = {}
    for name in ("model", "cpu_experts", "rtr0p5_cuda"):
        tree = ast.parse((package / "stacked" / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "runtime_cuda.inkling."
            ):
                imported.setdefault(node.module.split(".")[-1], set()).update(
                    a.name for a in node.names
                )
    for module, names in required.items():
        assert names <= imported[module]
    # On macOS parse the real Triton modules without importing CUDA. Binding
    # representative calls catches positional, keyword-only and default drift.
    signatures = {}
    for module, names in imported.items():
        tree = ast.parse((package / f"{module}.py").read_text())
        definitions = {
            n.name: n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        }
        assert names <= definitions.keys()
        for name in names:
            node = definitions[name]
            if isinstance(node, ast.ClassDef):
                node = next(
                    (
                        n
                        for n in node.body
                        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
                    ),
                    None,
                )
            if node is None:
                continue
            params = node.args
            defaults = [None] * (len(params.args) - len(params.defaults)) + list(
                params.defaults
            )
            entries = [
                (p.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, d)
                for p, d in zip(params.args, defaults)
            ]
            entries += [
                (p.arg, inspect.Parameter.KEYWORD_ONLY, d)
                for p, d in zip(params.kwonlyargs, params.kw_defaults)
            ]
            signatures[name] = inspect.Signature(
                [
                    inspect.Parameter(
                        n, k, default=None if d else inspect.Parameter.empty
                    )
                    for n, k, d in entries
                    if n != "self"
                ]
            )
    for name, count, kwargs in (
        ("DenseStageGEMV", 2, ["x_rows", "split_k"]),
        ("packed_gemv", 7, ["expert_ids", "x_div"]),
        ("packed_matmul", 6, ["levels", "lut"]),
        ("rtr_multitable", 3, []),
        ("rht", 3, []),
        ("block_attn_res_fused", 4, []),
        ("message_gates_fused", 5, []),
        ("norm_f", 3, []),
        ("rms_norm", 3, []),
        ("conv4_", 3, []),
        ("dyn_conv4_", 5, []),
        ("kv_conv_write_", 9, ["dyn", "ring"]),
        ("prefill_attention_kv", 8, ["ring"]),
        ("decode_attention", 7, ["proj", "nsplit", "block_k", "ring"]),
        ("Inkling2Cache", 3, ["global_kv_mode", "shared_loop_kv", "prefill_chunk"]),
    ):
        signatures[name].bind(*([None] * count), **dict.fromkeys(kwargs))


def test_cli_info(tiny, capsys):
    from runtime_cuda import cli

    assert cli.main(["info", str(tiny)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["path"] == str(tiny) and info["format"] == "inkling-stacked-mac-v1"
    assert info["default_preset"] == "1.6gb"
    assert info["presets"] == ["0.6gb", "1.6gb", "2.1gb", "3.4gb", "all", "d24"]
    assert info["base_fmt"] == "rtr0p5" and info["res_fmt"] == "rtr2"
    assert info["packed_bytes"] == sum(f.stat().st_size for f in tiny.iterdir() if f.is_file())


@pytest.mark.parametrize("options,flag", [
    ({"device": "cpu"}, "CUDA"), ({"engine": "native"}, "--engine"),
    ({"adapter": "weights"}, "--adapter"), ({"codec": "latin"}, "--codec"),
    ({"drafter": "draft"}, "--drafter"), ({"global_kv": "k2v1_disk"}, "--global-kv"),
    ({"memory_preset": "missing"}, "Available presets"), ({"head_topk": -1}, "--head-topk"),
    ({"hot_fraction": -1}, "--hot-fraction"), ({"cpu_cache_mb": -1}, "--cpu-cache-mb"),
])
def test_open_rejects_invalid_options(tiny, options, flag):
    from runtime_cuda import open_model

    with pytest.raises(ValueError, match=flag), open_model(tiny, **options):
        pytest.fail("invalid options should fail before model loading")


@pytest.mark.parametrize("options", [
    {"memory_preset": "all"}, {"cache_mb": 0}, {"hot_fraction": 0}, {"cpu_cache_mb": 0},
    {"cpu_cold_compute": True}, {"head_topk": 777}, {"prefetch": False},
])
def test_non_stacked_rejects_overrides(tmp_path, options):
    from runtime_cuda import open_model
    from runtime_mlx import Runtime

    (tmp_path / "manifest.json").write_text(json.dumps({"format": "turbo4-packed-1"}))
    with pytest.raises(ValueError, match="stacked Inkling"), open_model(tmp_path, **options):
        pytest.fail("expected a stacked model error")
    with pytest.raises(ValueError, match="stacked Inkling|require CUDA"):
        Runtime.load(tmp_path, **options)


@pytest.fixture
def reference_backend(monkeypatch):
    """Exercise the public CUDA path with real packed CPU math on a non-CUDA machine."""
    from runtime_cuda.inkling import stacked

    calls = []

    def build(path, **kwargs):
        calls.append(kwargs)
        return Inkling2StackedCUDA(path, **{**kwargs, "device": "cpu"})

    monkeypatch.setattr(stacked, "Inkling2StackedCUDA", build)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return calls


def test_open_and_stream(tiny, reference_backend):
    from runtime_cuda import eos_ids, open_model, stream_tokens

    with open_model(tiny, device="cuda:2", memory_preset="D24", cache_mb=0, cpu_cache_mb=0,
                    head_topk=16, cpu_cold_compute=True, hot_fraction=0, prefetch=False) as (loaded, tok):
        assert reference_backend == [dict(device="cuda:2", global_kv_mode=None, vram_cache_bytes=0, cpu_cache_bytes=0,
                                          hot_fraction=0, cpu_cold_compute=True, head_topk=16,
                                          gate_kind="energy", gate_value=0.9, prefetch=False)]
        assert loaded.engine == "inkling_stacked" and loaded.target.active_memory_preset == "d24"
        assert tok.chat_template and tok.eos_token_id in eos_ids(loaded, SimpleNamespace(eos_token_id=99))
        model = loaded.target
        prompt = [1, 5, 8]
        greedy = list(model.generate(prompt, 3))
        assert list(stream_tokens(loaded, prompt, max_tokens=3)) == greedy
        assert list(stream_tokens(loaded, prompt, eos_ids=[greedy[0]], max_tokens=3)) == greedy[:1]
        assert list(stream_tokens(loaded, prompt, blocked_token=greedy[0], max_tokens=1)) != greedy[:1]
        kwargs = dict(temperature=0.95, top_k=9, top_p=0.8, seed=321, max_tokens=4)
        outputs = []
        for _ in range(2):
            stats = {}
            before = model.store.ssd_bytes_read
            outputs.append(list(stream_tokens(loaded, prompt, stats_out=stats, **kwargs)))
            assert stats["engine"] == "inkling_stacked" and stats["memory_preset"] == "d24"
            assert stats["prefill_seconds"] > 0 and stats["decode_tokens_per_second"] > 0
            assert stats["generated_tokens"] == 4 and stats["peak_gb"] == stats["pcie_mb_per_tok"] == 0
            assert stats["ssd_mb_per_tok"] == pytest.approx((model.store.ssd_bytes_read - before) / 4e6)
            assert 0 <= stats["l1_hit_rate"] <= 1
        assert outputs[0] == outputs[1]
        for bad in ([], [-1], [model.embed.rows]):
            with pytest.raises(ValueError):
                list(stream_tokens(loaded, bad, max_tokens=1))
        store = model.store
    assert loaded.target is None and store._closed


def test_static_buffer_and_cancellation(tiny, monkeypatch):
    from .inkling.stacked import stream_stacked_cuda

    with Inkling2StackedCUDA(tiny, device="cpu", hot_fraction=1) as model:
        logits = torch.tensor([0.0, 10.0, 3.0])
        monkeypatch.setattr(model, "prefill", lambda *args, **kwargs: logits)
        monkeypatch.setattr(model, "decode_step", lambda *args: logits)
        with pytest.raises(ValueError, match="prompt"):
            list(stream_stacked_cuda(model, [], max_tokens=1))
        stats = {}
        tokens = stream_stacked_cuda(model, [1], max_tokens=4, blocked_token=1, temperature=0.7,
                                     top_k=1, top_p=0.95, seed=2, stats_out=stats)
        assert next(tokens) == next(tokens) == 2
        tokens.close()
        assert logits.tolist() == [0, 10, 3]
        assert stats["prefill_seconds"] > 0 and stats["pcie_mb_per_tok"] == stats["ssd_mb_per_tok"] == 0


def test_cuda_commands(tiny, reference_backend, capsys, monkeypatch):
    from runtime_cuda import cli

    options = [str(tiny), "--memory-preset", "0.6gb", "--cache-mb", "0", "--cpu-cache-mb", "0",
               "--no-prefetch", "--head-topk", "12", "--max-tokens", "2", "--top-k", "5", "--seed", "1",
               "--global-kv", "q8_0", "--prefill-chunk", "1"]
    assert cli.main(["generate", *options, "--prompt", "42", "--stats"]) == 0
    err = capsys.readouterr().err
    assert all(key in err for key in ("preset=0.6gb", "ssd=", "pcie=", "hit="))
    replies = iter(["1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    assert cli.main(["chat", *options, "--stats"]) == 0
    assert "preset=0.6gb" in capsys.readouterr().err
    assert cli.main(["benchmark", *options, "--tokens", "1", "2", "--temperature", "0.8"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["engine"] == "inkling_stacked" and result["memory_preset"] == "0.6gb"
    assert result["prompt_tokens"] == [1, 2] and len(result["generated_tokens"]) == 2
    assert all(opt["vram_cache_bytes"] == opt["cpu_cache_bytes"] == 0 and
               opt["head_topk"] == 12 and opt["global_kv_mode"] == "q8_0" and not opt["prefetch"]
               for opt in reference_backend)


def test_cuda_server(tiny, reference_backend):
    from contextlib import closing
    from runtime_cuda.server import Engine
    from runtime_mlx.cli import build_parser

    args = build_parser().parse_args(["serve", str(tiny), "--device", "cuda", "--no-thinking",
                                      "--cpu-cache-mb", "0", "--prompt-cache", "1", "--top-k", "12",
                                      "--global-kv", "k2v1", "--prefill-chunk", "16",
                                      "--top-p", "0.95", "--seed", "42", "--max-tokens", "3"])
    with closing(Engine(args)) as engine:
        assert engine.is_inkling and engine.supports_sampling_filters and engine.prompt_cache is None
        assert reference_backend[0]["global_kv_mode"] == "k2v1"
        assert engine.model.target.active_memory_preset == "1.6gb"
        request = {"messages": [{"role": "user", "content": "42"}], "temperature": 0.8}
        assert "Thinking effort level: 0" in engine.render(request)
        job = engine.prepare(request)
        assert job["blocked_token"] == engine.ids["thinking"] and job["seed"] == 42
        assert job["top_k"] == 12 and job["top_p"] == 0.95
        events = []
        usage, finish = engine.run(job, lambda *event: events.append(event), lambda: False)
        assert usage["completion_tokens"] > 0 and finish in ("stop", "length")
        store = engine.model.target.store
    assert store._closed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@requires_bundle
def test_cuda_public_bundle():
    from runtime_cuda import open_model, stream_tokens

    with open_model(BUNDLE, memory_preset="1.6gb") as (model, _):
        stats = {}
        output = list(stream_tokens(model, [200002, 200004], max_tokens=3, temperature=0.8,
                                    top_p=0.9, top_k=8, seed=42, stats_out=stats))
        assert len(output) == 3 and stats["peak_gb"] > 0 and stats["pcie_mb_per_tok"] > 0
        assert 0 <= stats["l1_hit_rate"] <= 1


def test_prefill_positions_across_chunks(tiny, monkeypatch):
    """Check the CUDA cache interface on CPU, including a final single-token chunk."""
    with Inkling2StackedCUDA(tiny, device="cpu", hot_fraction=1) as engine:
        cache = engine.make_cache(20)
        cache.pos = torch.zeros(1, dtype=torch.int32)
        positions = []

        def body(embedding, cache, pos):
            assert pos.dtype == torch.int32
            positions.append(pos.tolist())
            return embedding[-1]

        monkeypatch.setattr(engine, "cuda", True)
        monkeypatch.setattr(engine, "_body", body)
        engine.prefill([1, 2], cache)
        engine.prefill([3] * 17, cache, prefill_chunk=16)
        assert positions == [[0, 1], list(range(2, 18)), [18]]
        assert cache.seq_len == cache.pos.item() == 19


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("hot,budget", [(0, 0), (0.25, 16_000_000), (1, 16_000_000)])
def test_grouped_prefill(tiny, device, hot, budget, monkeypatch):
    """One read/copy per distinct record per visit, even with no expert cache."""
    with Inkling2StackedCUDA(
        tiny, device=device, hot_fraction=hot, vram_cache_bytes=budget, cpu_cache_bytes=0,
        prefetch=False, global_kv_mode="fp16",
    ) as model:
        prompt = [i % 120 for i in range(128)]
        cache = model.make_cache(len(prompt))
        reference = {}
        for n, token in enumerate(prompt, 1):
            logits = model.decode_step(token, cache)
            if n in (1, 7, 32, 128):
                reference[n] = logits.clone()
        store = model.store
        assert store.resident == (hot == 1)
        copies, reads = [], []
        original = store._copies
        read = store._read

        def read_records(keys):
            reads.extend(keys)
            return read(keys)

        def copy_records(keys):
            copies.extend(keys)
            return original(keys)

        monkeypatch.setattr(store, "_copies", copy_records)
        monkeypatch.setattr(store, "_read", read_records)
        for n, expected in reference.items():
            copies.clear()
            reads.clear()
            actual = model.prefill(prompt[:n], model.make_cache(n))
            assert (actual - expected).abs().max().item() < 1e-3
            assert actual.argmax() == expected.argmax()
            assert len(reads) <= len(copies) <= 2 * model.cfg.n_routed_experts * model.cfg.total_visits
            visits = [i for i, _, _ in model.schedule]
            for records in (reads, copies):
                assert all(records.count(key) <= visits.count(key[1]) for key in set(records))
            if hot == 0:
                assert copies


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length,offload,slots", [(64, False, 128), (512, True, 4096), (512, True, 128)])
def test_cuda_two_tier_prefill(tiny, length, offload, slots, monkeypatch):
    from .inkling.k2v1_cache import CudaK2V1Slot

    monkeypatch.setenv("LAMQ_CUDA_KV_OFFLOAD_K2V1_PREFILL", "1" if offload else "0")
    monkeypatch.setenv("LAMQ_CUDA_KV_LRU_SLOTS", str(slots))
    monkeypatch.setenv("LAMQ_CUDA_KV_PREFETCH_TOPK", "64")
    monkeypatch.setenv("LAMQ_CUDA_KV_RECENT_EXACT", "16")
    calls = []
    for name in ("offload_k2v1_for_prefill", "restore_k2v1_after_prefill", "start_prefetch"):
        original = getattr(CudaK2V1Slot, name)

        def track(self, *args, _fn=original, **kwargs):
            calls.append(_fn.__name__)
            return _fn(self, *args, **kwargs)

        monkeypatch.setattr(CudaK2V1Slot, name, track)

    def run(mode):
        with Inkling2StackedCUDA(tiny, global_kv_mode=mode, hot_fraction=0, vram_cache_bytes=0) as m:
            # Leave a singleton after a full chunk during forced offload.
            cache = m.make_cache(length + 3, prefill_chunk=73 if offload else 32)
            assert cache.global_kv_mode == mode
            prompt = [i % 120 for i in range(length)]
            logits = [m.prefill(prompt, cache).clone()]
            if mode == "k2v1":
                assert cache.prefill_slabs._kv is None
                for slot in cache.k2v1_slots:
                    if slot is not None:
                        assert slot.host_q8_kv.is_pinned() and slot.k2_buf.is_cuda
                        assert slot.kv_len == length and not slot.offloaded_prefill
            for token in (3, 6, 9):
                logits.append(m.decode_step(token, cache).clone())
            assert cache.seq_len == cache.pos.item() == length + 3
            assert hasattr(cache, "_stacked_graph")
            return torch.stack(logits)

    expected = run("fp16")
    actual = run("k2v1")
    assert calls.count("offload_k2v1_for_prefill") == calls.count("restore_k2v1_after_prefill") == (2 if offload else 0)
    assert ("start_prefetch" in calls) == (length > slots)
    # Prefill always uses Q8. Once evicted, older tokens use approximate
    # two-bit keys and one-bit values during decode.
    torch.testing.assert_close(actual[0], expected[0], atol=1e-2, rtol=0)
    if length <= slots:
        torch.testing.assert_close(actual[1:], expected[1:], atol=1e-2, rtol=0)
    else:
        assert torch.all(torch.nn.functional.cosine_similarity(actual[1:], expected[1:]) > 0.95)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["auto", "q8_0", "q4_0", "lm4", "lm4_3", "lm3_2", "lm2", "lm2_1"])
def test_cuda_stacked_graph_modes(tiny, mode):
    from .inkling.stacked import stream_stacked_cuda

    hot = 0 if mode in ("q8_0", "lm4_3") else 1
    with Inkling2StackedCUDA(tiny, global_kv_mode=mode, hot_fraction=hot, vram_cache_bytes=0 if not hot else 16_000_000) as m:
        stats = {}
        prompt = [i % 120 for i in range(72)]
        tokens = list(stream_stacked_cuda(m, prompt, max_tokens=3, prefill_chunk=32, stats_out=stats))
        assert stats["graph_setup_seconds"] > 0
        assert stats["global_kv_mode"] == ("fp16" if mode == "auto" else mode)
        cache = m.make_cache(75, prefill_chunk=32)
        logits = m.prefill(prompt, cache)
        for i, token in enumerate(tokens):
            assert int(logits.argmax()) == token
            if i < 2:
                logits = m.prefill([token], cache)


@pytest.mark.parametrize("mode", ["auto", "fp16", "k2v1", "q8_0", "q4_0", "lm4_3"])
def test_stacked_kv_forwarding(tiny, reference_backend, mode, monkeypatch):
    from runtime_cuda import open_model, stream_tokens

    with open_model(tiny, device="cuda", global_kv=mode) as (loaded, _):
        assert reference_backend[0]["global_kv_mode"] == mode
        model = loaded.target
        calls = []
        original = model._hidden

        def trace(ids, cache):
            calls.append(len(ids))
            return original(ids, cache)

        monkeypatch.setattr(model, "_hidden", trace)
        for chunk in (None, -1, 0, 16, 64, 512):
            calls.clear()
            list(stream_tokens(loaded, list(range(17)), max_tokens=1, prefill_chunk=chunk))
            assert calls == ([16, 1] if chunk == 16 else [17])
        with pytest.raises(ValueError, match="prefill-chunk"):
            list(stream_tokens(loaded, [1], max_tokens=1, prefill_chunk=-2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_auto_kv_budget(tiny, monkeypatch):
    from .inkling.kv_policy import GIB, estimate_kv_bytes

    with Inkling2StackedCUDA(tiny, global_kv_mode="auto") as m:
        limit = estimate_kv_bytes(m.cfg, 8192, 512, element_bytes=2) + int(1.5 * GIB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (limit, limit))
        cache = m.make_cache(8192)
        assert cache.global_kv_mode == "fp16" and cache.prefill_chunk == 512
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (limit - 1, limit))
        cache = m.make_cache(8192)
        assert cache.global_kv_mode == "k2v1" and cache.prefill_chunk == 2048
        assert cache.kv[0].size(2) == m.cfg.sliding_window_size + cache.prefill_chunk


def test_grouped_prefill_small_host_cache(tmp_path):
    """Spilled GPU records must yield to demand when host staging is smaller."""
    from .inkling.stacked.prefill import expert_batches

    cfg = _cfg(layers=2, experts=64, k=8)
    info = _expert_files(tmp_path, cfg)
    base, _ = _bytes(info)
    rng = np.random.default_rng(201)
    with TieredExpertStore(tmp_path, info, cfg, 0.25, 29 * base, 5 * base, prefetch=False, device="cpu") as s:
        for layer in (0, 1, 0, 1):
            ids = rng.integers(0, 64, (512, 8))
            mask = rng.random(ids.shape) < 0.04
            seen = set()
            for experts, needs, pairs, rows in expert_batches(ids, mask, s.hot[layer], s.batch_units):
                assert not seen.intersection(experts)
                seen.update(experts)
                np.testing.assert_array_equal(np.asarray(experts)[rows], ids.flatten()[pairs])
                visit = s.prepare(layer, experts, needs, batch=True)
                _verify(visit, experts, needs, tmp_path, layer, info)
            assert seen == set(ids.flatten())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["fp16", "k2v1"])
def test_cuda_graph_setup_timing(tiny, monkeypatch, mode):
    from runtime_cuda import open_model, stream_tokens

    with open_model(tiny, device="cuda", global_kv=mode, memory_preset="0.6gb") as (loaded, _):
        steps = []
        original = loaded.target.prepare_decode

        def capture(cache):
            if not hasattr(cache, "_stacked_graph"):
                steps.append("capture")
            original(cache)

        monkeypatch.setattr(loaded.target, "prepare_decode", capture)
        stats = {}
        tokens = stream_tokens(loaded, [1, 2, 3], max_tokens=3, prefill_chunk=2, stats_out=stats)
        next(tokens)
        assert steps == ["capture"]
        assert len(list(tokens)) == 2 and steps == ["capture"]
        assert 0 < stats["graph_setup_seconds"] < stats["time_to_first_token_seconds"]
        assert stats["prefill_seconds"] + stats["graph_setup_seconds"] <= stats["time_to_first_token_seconds"]
        assert stats["decode_tokens_per_second"] > 0


@pytest.mark.parametrize("override", [None, 0])
def test_all_residency(tiny, reference_backend, override):
    from runtime_cuda import open_model
    from .inkling.stacked.presets import resolve_stacked_preset

    manifest = json.loads((tiny / "manifest.json").read_text())
    opts = resolve_stacked_preset(manifest, memory_preset="all", cache_mb=override)
    with open_model(tiny, memory_preset="all", cache_mb=override) as (loaded, _):
        store = loaded.target.store
        assert store.resident == (override is None)
        needed = store.hot.size * store.sizes[1]
        assert opts["cache_bytes"] == (needed if override is None else 0)
        assert opts["cpu_cache_bytes"] == (0 if override is None else 9_200_000_000)
    del manifest["experts"]["expert_energy"]
    assert resolve_stacked_preset(manifest, memory_preset="all")["cache_bytes"] == needed
    assert resolve_stacked_preset(manifest, hot_fraction=1, cache_mb=0)["cpu_cache_bytes"] == 9_200_000_000
    assert resolve_stacked_preset(manifest, hot_fraction=1, cache_mb=0, cpu_cache_mb=0)["cpu_cache_bytes"] == 0
    manifest["presets"] = {"all": {"cache_bytes": 0}}
    assert resolve_stacked_preset(manifest, memory_preset="all")["cache_bytes"] == 0
    manifest["presets"]["all"].update(hot_fraction=1.0, cpu_cache_bytes=0)
    legacy = resolve_stacked_preset(manifest, memory_preset="all", cache_mb=override)
    assert legacy["cache_bytes"] == opts["cache_bytes"]
    assert legacy["cpu_cache_bytes"] == opts["cpu_cache_bytes"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_decode_expert_fp16(device):
    from .inkling.formats import trellis_states
    from .inkling.stacked.rtr0p5_cuda import decode_rtr0p5_f16, decode_rtr2_f16

    rng = np.random.default_rng(813)
    h, d = 2304, 1152
    scratch = torch.empty(2 * d, h, device=device, dtype=torch.float16)
    for residual, unpack in enumerate((decode_rtr0p5_f16, decode_rtr2_f16)):
        layout = _layout(h, d, residual)
        records = _records(rng, layout, 2)
        table = torch.from_numpy(rng.standard_normal(4096 if residual else (1024, 2)).astype("e"))
        buf = records.flatten().to(device)
        for side, m, n in (("gu", 2 * d, h), ("dn", h, d)):
            co, size = layout[side + "_codes"].values()
            so = layout[side + "_scales"]["offset"]
            codes = records[1, co // 4:][:size // 4].view(m, -1)
            scales = records[1].view(torch.float16)[so // 2:][:m]
            if residual:
                w = table[trellis_states(codes, n, 2, 1)]
            else:
                w = table[rtr0p5_unpack(codes, n)].flatten(1)
            y = unpack(buf, records.size(1), co, so, table.to(device), m, n, out=scratch[:m, :n])
            assert y.data_ptr() == scratch.data_ptr()
            torch.testing.assert_close(y.cpu(), w * scales[:, None], atol=1e-5, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["lm4", "lm8", "rtr2", "rtr4"])
def test_cuda_projection_matmul(fmt):
    rng = torch.Generator().manual_seed(523)
    m, n, t = 128, 256, 35
    raw = torch.randint(256, (m, n * int(fmt[-1]) // 8), dtype=torch.uint8, generator=rng)
    codes = raw if fmt.startswith("lm") else raw.view(torch.int32)
    lut = torch.randn(2 ** int(fmt[-1]) if fmt.startswith("lm") else 4096, generator=rng).half()
    scales = (torch.rand(m, generator=rng) / 32).half()
    spec = (fmt, m, codes, scales, lut)
    gpu = (fmt, m, codes.cuda(), scales.cuda(), lut.cuda())
    signs = torch.randn(n, generator=rng).sign()
    x = torch.randn(t, n, generator=rng)
    expected, = model._Projection([(spec, signs, None)])(x)
    actual, = model._Projection([(gpu, signs.cuda(), None)])(x.cuda())
    rot = rht_in_stack(x.cuda()[None], signs.cuda()[None])[0]
    reference = model.packed_gemv(rot, gpu[2], gpu[3], fmt, m, n, gpu[4],
                                  expert_ids=torch.zeros(t, device="cuda", dtype=torch.int32), x_div=1)
    torch.testing.assert_close(actual, reference, rtol=0, atol=1e-4)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("preset", ["1.6gb", "all"])
@pytest.mark.parametrize("length", [65, 193])
def test_hybrid_decode(tiny, preset, length, monkeypatch):
    from runtime_cuda import open_model

    monkeypatch.setenv("LAMQ_CUDA_KV_LRU_SLOTS", "128")
    monkeypatch.setenv("LAMQ_CUDA_KV_PREFETCH_TOPK", "64")
    monkeypatch.setenv("LAMQ_CUDA_KV_RECENT_EXACT", "16")
    with open_model(tiny, device="cuda", global_kv="k2v1", memory_preset=preset) as (loaded, _):
        m = loaded.target
        assert m.store.resident == (preset == "all")
        eager, live = (m.make_cache(length + 5) for _ in range(2))
        prompt = [i % 120 for i in range(length)]
        m.prefill(prompt, eager)
        m.prefill(prompt, live)
        slots = [s for s in live.k2v1_slots if s is not None]
        assert slots
        state = [x for row in live.conv_state for x in row]
        state.extend(x for x in live.kv if x is not None)
        state.extend(x for ks in slots for x in (ks.k2_buf, ks.v1_buf, ks.lru_pos_gpu))
        before = [x.clone() for x in state]
        m.prepare_decode(live)
        assert live.seq_len == live.pos.item() == length
        assert all(ks.kv_len == length and ks.prefetch_misses == 0 for ks in slots)
        for x, y in zip(state, before, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)
        for n, token in enumerate((9, 7, 11, 8, 14), 1):
            expected = m.prefill([token], eager)
            actual = m.decode_step(token, live)
            assert (actual - expected).abs().max().item() < 1e-4
            assert actual.argmax() == expected.argmax()
            assert live.seq_len == live.pos.item() == length + n
            assert all(ks.kv_len == live.seq_len for ks in slots)
        assert any(ks.prefetch_misses for ks in slots) == (length > 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_mixed_expert_prefill(tiny, monkeypatch):
    """One hot path, one partial expansion and a vector tail sharing two tokens."""
    with Inkling2StackedCUDA(tiny, hot_fraction=0, vram_cache_bytes=0) as m:
        moe = m.layers[0].moe
        scratch = torch.empty((128, 128), device="cuda", dtype=torch.float16)
        ids = torch.tensor([[0, 1, 2]] * 30 + [[3, 4, 5], [6, 4, 7]], dtype=torch.int32, device="cuda")
        weights = torch.full((32, 3), 1.0 / 3, device="cuda")
        expand = torch.zeros_like(ids, dtype=torch.bool)
        expand[:7, 0] = True
        expand[:, 1] = True
        x = torch.randn(32, 128, device="cuda", generator=torch.Generator(device="cuda").manual_seed(17))
        rot = model._rotate(x, moe.gu)
        expected = moe._prefill(ids, weights, expand, rot, None)
        records = []
        for name in ("decode_rtr0p5_f16", "decode_rtr2_f16"):
            decode = getattr(model, name)

            def track(*args, _decode=decode, **kwargs):
                records.append((_decode.__name__, kwargs["out"].data_ptr()))
                return _decode(*args, **kwargs)

            monkeypatch.setattr(model, name, track)
        actual = moe._prefill(ids, weights, expand, rot, scratch)
        assert {ptr for _, ptr in records} == {scratch.data_ptr()}
        assert [name for name, _ in records].count("decode_rtr0p5_f16") == 6
        assert [name for name, _ in records].count("decode_rtr2_f16") == 4
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)
        torch.testing.assert_close(moe._prefill(ids, weights, expand, rot, scratch), actual, rtol=0, atol=0)
