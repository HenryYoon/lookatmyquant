"""Compressed text models for PyTorch, Transformers and PEFT.

Only the activation participates in autograd. A product and its transpose visit
the same packed rows, decoding a bounded tile at a time even for a vocabulary
projection. No decoded weights are saved on the autograd tape.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runtime_mlx.lora_io import canonical_module_name

from .downloads import resolve_path
from .inkling.formats import _is_prime, _paley_np


def _tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    # read_artifact returns read-only NumPy views into the verified bytes.
    return torch.from_numpy(value.copy() if not value.flags.writeable else value)


def _gaussian_centroids(bounds: torch.Tensor) -> torch.Tensor:
    a, b = bounds[:-1], bounds[1:]
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)
    pa = torch.where(torch.isinf(a), torch.zeros_like(a), torch.exp(-0.5 * a * a) * inv_sqrt_2pi)
    pb = torch.where(torch.isinf(b), torch.zeros_like(b), torch.exp(-0.5 * b * b) * inv_sqrt_2pi)
    phi_a = 0.5 * (1.0 + torch.erf(a * inv_sqrt_2))
    phi_b = 0.5 * (1.0 + torch.erf(b * inv_sqrt_2))
    return (pa - pb) / (phi_b - phi_a)


@lru_cache(maxsize=8)
def _levels(bits):
    ref = Path(__file__).resolve().parents[1] / "runtime_mlx" / "ref" / f"lloyd_max_{bits}.npy"
    if ref.is_file():
        return torch.from_numpy(np.load(ref)).float()
    # Self-contained unit-Gaussian Lloyd-Max levels (identical to opgraph.nested.lloyd_max,
    # avoiding importing opgraph.model which requires a local SmolLM2 cache).
    n = 1 << int(bits)
    lv = _gaussian_centroids(torch.special.ndtri(torch.arange(n + 1, dtype=torch.float64) / n) * math.sqrt(3.0))
    neg_inf = torch.tensor([-math.inf], dtype=torch.float64)
    pos_inf = torch.tensor([math.inf], dtype=torch.float64)
    for _ in range(500):
        mid = (lv[1:] + lv[:-1]) * 0.5
        lv = _gaussian_centroids(torch.cat([neg_inf, mid, pos_inf]))
    return lv.float()


@lru_cache(maxsize=64)
def _factor(n, device, dtype):
    a = n & -n
    while a:
        p = n // a
        if p == 1:
            return a, None
        if (p - 1) % 4 == 3 and _is_prime(p - 1):
            return a, torch.as_tensor(_paley_np(p - 1), device=device, dtype=dtype)
        a //= 2
    raise ValueError(f"No Hadamard construction for width {n}")


def _work(x):
    return x if x.dtype == torch.float64 else x.float()


def _rotate(x, signs, transpose=False):
    """Apply H diag(signs) or its transpose, including non-symmetric Paley factors."""
    if signs is None:
        return x
    x = _work(x)
    shape = x.shape
    n = shape[-1]
    a, p = _factor(n, x.device, x.dtype)
    if x.is_cuda and p is None and x.dtype == torch.float32 and x.numel():
        from .inkling.rht import rht

        # Signs can be shared, or independent for each slice of a table.
        s = signs.reshape(-1, n)
        rows = x.reshape(-1, len(s), n).transpose(0, 1)
        return rht(rows, s, out=transpose).transpose(0, 1).reshape(shape)
    if not transpose:
        x = x * signs
    x = x.reshape(-1, a, n // a)
    h = 1
    while h < a:
        lo, hi = x.reshape(-1, 2, h, n // a).unbind(1)
        x = torch.stack((lo + hi, lo - hi), 1)
        h *= 2
    x = x.reshape(-1, n // a)
    if p is not None:
        x = x @ (p if transpose else p.T)
    x = x.reshape(shape) * (1 / math.sqrt(n))
    return x * signs if transpose else x


def rht128_fwd(x, signs):
    """Rotate each 128-column Turbo4 block independently."""
    return _rotate(x.unflatten(-1, (-1, 128)), signs.reshape(-1, 128)).reshape_as(x)


def rht128_bwd(x, signs):
    return _rotate(x.unflatten(-1, (-1, 128)), signs.reshape(-1, 128), True).reshape_as(x)


def _tiles(count, width, *, whole_vocab=False):
    # Keep temporary unpacked indices and values bounded for large output heads.
    step = max(1, (1 << 21) // width)
    if whole_vocab:
        step = min(step, (count + 1) // 2 or 1)
    for start in range(0, count, step):
        yield slice(start, min(count, start + step))


class _PackedState(nn.Module):
    """Storage precision is a property of the file, independent of compute dtype."""

    def _apply(self, fn, recurse=True):
        # Probe the destination on an empty tensor. Casting to half and back
        # would permanently round LUT values and can overflow row scales.
        fixed = {
            k: v for k, v in self._buffers.items() if k != "_weight_anchor" and v is not None and v.is_floating_point()
        }
        for k in fixed:
            del self._buffers[k]
        try:
            super()._apply(fn, recurse=recurse)
            for k, v in fixed.items():
                fixed[k] = v.to(device=fn(v.new_empty(0)).device)
        finally:
            self._buffers.update(fixed)
        return self

    @property
    def weight(self):
        return self._weight_anchor


@lru_cache(maxsize=128)
def _offsets(n, bits, reverse_width, device):
    col = torch.arange(n, device=device)
    bit = (reverse_width - 1 - col if reverse_width else col) * bits
    return bit >> 5, bit & 31


class _CodeRows(_PackedState):
    """One row group in packed order. Each slice starts a new bit stream."""

    def __init__(
        self, rows, codes, scales, bits, width, levels=None, *, trellis=False, signs=None, padded=False, state_bits=12
    ):
        super().__init__()
        self.bits, self.width = int(bits), int(width)
        if not 1 <= bits <= 8:
            raise ValueError(f"Invalid code width {bits}")
        if trellis and levels is None:
            raise ValueError("Missing trellis lookup table")
        self.mask = (1 << (state_bits if trellis else bits)) - 1
        self.reverse_width = ((width + 31) // 32 * 32 if padded else width) if trellis else 0
        words = (width + 31) // 32 * bits
        codes = _tensor(codes)
        self.slices = codes.shape[-1] // words
        self.n = width * self.slices
        self.register_buffer("rows", _tensor(rows).long())
        self.register_buffer("codes", codes.view(torch.int32).reshape(len(rows), self.slices, words))
        self.register_buffer("scales", _tensor(scales).reshape(len(rows), self.slices, 1))
        self.register_buffer("levels", (_levels(bits) if levels is None else _tensor(levels).float()).reshape(-1))
        self.register_buffer("signs", None if signs is None else _tensor(signs).float().reshape(self.slices, width))

    def decode(self, rows):
        # Consecutive little-endian words form a 64-bit window. The sentinel
        # zero prevents the final trellis state reading into the next row.
        words = self.codes[rows].long() & 0xFFFFFFFF
        windows = words | (F.pad(words[..., 1:], (0, 1)) << 32)
        index, shift = _offsets(self.width, self.bits, self.reverse_width, words.device)
        states = (windows.index_select(-1, index) >> shift) & self.mask
        return (self.levels[states] * self.scales[rows]).flatten(1)

    def rotate(self, x, transpose=False):
        if self.signs is None:
            return x
        return _rotate(x.unflatten(-1, (self.slices, self.width)), self.signs, transpose).reshape_as(x)


class _DenseRows(_PackedState):
    def __init__(self, rows, dense):
        super().__init__()
        self.register_buffer("rows", _tensor(rows).long())
        self.register_buffer("dense", _tensor(dense))

    def decode(self, rows):
        return self.dense[rows]

    def rotate(self, x, transpose=False):
        return x


def _opgraph_groups(arrays, meta, tokens=None):
    for group in meta["groups"]:
        key = group["key"]
        rows = _tensor(arrays[key + ".rows"]).long()
        yield _CodeRows(
            rows if tokens is None else tokens[rows],
            arrays[key + ".codes"],
            arrays[key + ".scales"],
            group["bits"],
            meta["shape"][1],
            arrays[key + ".table"],
            trellis=group["kind"] == "trellis",
            signs=None if tokens is None else arrays[meta["signs"]],
            padded=True,
            state_bits=group.get("state_bits", 12),
        )


def _check_rows(groups, size):
    rows = torch.cat([g.rows.cpu() for g in groups])
    if len(rows) != size or not torch.equal(rows.sort().values, torch.arange(size)):
        raise ValueError("Packed row groups must cover every row exactly once")


def _group_product(x, groups, m, n, transpose, *, vocabulary=False):
    """Apply row permutations and sum the adjoints of independently rotated buckets."""
    y = x.new_zeros(*x.shape[:-1], n if transpose else m)
    for group in groups:
        if transpose:
            acc = torch.zeros_like(y)
        else:
            rotated = group.rotate(x)
        for sl in _tiles(len(group.rows), n, whole_vocab=vocabulary and len(groups) == 1):
            rows = group.rows[sl]
            w = group.decode(sl).to(x.dtype)
            if transpose:
                acc.add_(x.index_select(-1, rows) @ w)
            else:
                y.index_copy_(-1, rows, F.linear(rotated, w))
            del w
        if transpose:
            y.add_(group.rotate(acc, True))
    return y


class _FrozenProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        with torch.autocast(x.device.type, enabled=False):
            return module._product(_work(x), False).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        with torch.autocast(dy.device.type, enabled=False):
            return ctx.module._product(_work(dy), True).to(dy.dtype), None


class _PackedLinear(_PackedState, nn.Linear):
    """A Linear interface for PEFT with a zero-element weight anchor."""

    def __init__(self, m, n, dtype, bias=None, device=None):
        nn.Module.__init__(self)
        self.in_features, self.out_features = int(n), int(m)
        self.register_parameter("bias", None if bias is None else nn.Parameter(_tensor(bias).to(dtype), False))
        self.register_buffer("_weight_anchor", torch.empty(0, device=device, dtype=dtype), persistent=False)

    def forward(self, x):
        y = _FrozenProduct.apply(x, self)
        return y if self.bias is None else y + self.bias.to(y.dtype)

    def _product(self, x, transpose):
        x = _rotate(x, self.s_out if transpose else self.s_in)
        y = _group_product(x, self.groups, self.out_features, self.in_features, transpose)
        return _rotate(y, self.s_in if transpose else self.s_out, True)


class LAMQLinear(_PackedLinear):
    def __init__(
        self,
        codes,
        scales,
        s_in,
        s_out=None,
        bits=4,
        trellis=None,
        *,
        family="lm",
        lut=None,
        bias=None,
        dtype=torch.float32,
    ):
        m, n = len(scales), len(s_in)
        super().__init__(m, n, dtype, bias, _tensor(s_in).device)
        if family not in ("lm", "tr"):
            raise ValueError(f"Unknown LAMQ family {family}")
        self.register_buffer("s_in", _tensor(s_in).float())
        self.register_buffer("s_out", None if s_out is None else _tensor(s_out).float())
        values = trellis if trellis is not None else lut
        group = _CodeRows(torch.arange(m), codes, scales, bits, n, values, trellis=family == "tr" or values is not None)
        self.groups = nn.ModuleList([group.to(self.weight.device)])

    @property
    def codes(self):
        return self.groups[0].codes[:, 0]

    @property
    def scales(self):
        return self.groups[0].scales[:, 0, 0]

    @property
    def levels(self):
        return self.groups[0].levels


class OpGraphLinear(_PackedLinear):
    def __init__(self, arrays, meta, *, bias=None, dtype=torch.float32):
        super().__init__(*meta["shape"], dtype, bias)
        self.register_buffer("s_in", _tensor(arrays[meta["signs"]]).float())
        self.register_buffer("s_out", None)
        self.groups = nn.ModuleList(_opgraph_groups(arrays, meta))
        _check_rows(self.groups, self.out_features)


class _Turbo4Rows(_PackedState):
    def __init__(self, q, s, signs):
        super().__init__()
        m, k2 = q.shape
        self.register_buffer("rows", torch.arange(m, device=_tensor(q).device), persistent=False)
        if k2 % 64 or tuple(s.shape) != (m, k2 // 64):
            raise ValueError("Expected a Turbo4 scale per 128 weights")
        self.register_buffer("q", _tensor(q))
        self.register_buffer("s", _tensor(s))
        self.register_buffer("signs", _tensor(signs).float().flatten())

    def decode(self, rows):
        q = self.q[rows]
        pair = torch.stack((q & 15, q >> 4), -1)
        w = (pair.reshape(len(q), -1, 128).float() - 8) * self.s[rows, :, None]
        return w.flatten(1)

    def rotate(self, x, transpose=False):
        return (rht128_bwd if transpose else rht128_fwd)(x, self.signs)


class Turbo4Linear(_PackedLinear):
    def __init__(self, q, s, signs, *, bias=None, dtype=torch.float32):
        super().__init__(len(q), q.shape[1] * 2, dtype, bias, _tensor(q).device)
        self.s_in = self.s_out = None
        self.groups = nn.ModuleList([_Turbo4Rows(q, s, signs)])

    @property
    def q(self):
        return self.groups[0].q

    @property
    def s(self):
        return self.groups[0].s

    @property
    def signs(self):
        return self.groups[0].signs


class _Table(_PackedState):
    def __init__(self, shape, buckets, embed_scale, dtype):
        super().__init__()
        self.num_embeddings, self.embedding_dim = shape
        self.buckets = nn.ModuleList(buckets)
        _check_rows(self.buckets, self.num_embeddings)
        self.register_buffer("_weight_anchor", torch.empty(0, dtype=dtype), persistent=False)
        self.register_buffer("embed_scale", torch.as_tensor(embed_scale, dtype=torch.float32), persistent=False)
        bucket_of = torch.empty(self.num_embeddings, dtype=torch.long)
        local_of = torch.empty_like(bucket_of)
        for i, bucket in enumerate(self.buckets):
            rows = bucket.rows.cpu()
            bucket_of[rows] = i
            local_of[rows] = torch.arange(len(rows))
        self.register_buffer("bucket_of", bucket_of, persistent=False)
        self.register_buffer("local_of", local_of, persistent=False)

    def rows(self, input_ids):
        ids = input_ids.reshape(-1)
        buckets = self.bucket_of.index_select(0, ids)
        local = self.local_of.index_select(0, ids)
        result = self.weight.new_empty(len(ids), self.embedding_dim)
        for i, bucket in enumerate(self.buckets):
            pos = (buckets == i).nonzero().flatten()
            for sl in _tiles(len(pos), self.embedding_dim):
                at = pos[sl]
                rows = bucket.decode(local[at])
                result[at] = bucket.rotate(rows, True).to(result.dtype)
        return result.reshape(*input_ids.shape, self.embedding_dim)

    def forward(self, input_ids):
        rows = self.rows(input_ids)
        return rows * self.embed_scale.to(rows.dtype)

    def _product(self, x, transpose):
        return _group_product(x, self.buckets, self.num_embeddings, self.embedding_dim, transpose, vocabulary=True)

    def as_linear(self, h):
        return _FrozenProduct.apply(h, self)


class LAMQTable(_Table):
    def __init__(self, arrays, name, meta, trellis=None, *, embed_scale=1.0, dtype=torch.float32):
        block = meta.get("block") or meta["shape"][1]
        buckets = []
        for i, b in enumerate(meta["buckets"]):
            key = f"{name}.b{i}"
            rows = arrays[key + ".rows"]
            if b["kind"] == "dense":
                buckets.append(_DenseRows(rows, arrays[key + ".dense"]))
            else:
                tr, bits = b.get("family") == "tr", b["bits"]
                values = (trellis[bits] if trellis is not None else arrays[f"trellis.k{bits}"]) if tr else None
                buckets.append(
                    _CodeRows(
                        rows,
                        arrays[key + ".codes"],
                        arrays[key + ".scales"],
                        bits,
                        block,
                        values,
                        signs=arrays[key + ".signs"],
                        trellis=tr,
                    )
                )
        super().__init__(meta["shape"], buckets, embed_scale, dtype)


class OpGraphTable(_Table):
    def __init__(self, arrays, meta, *, embed_scale=1.0, dtype=torch.float32):
        buckets = []
        for b in meta["buckets"]:
            tokens = _tensor(arrays[b["rows"]]).long()
            if "dense" in b:
                buckets.append(_DenseRows(tokens, arrays[b["dense"]]))
            else:
                buckets.extend(_opgraph_groups(arrays, b["matrix"], tokens))
        super().__init__(meta["shape"], buckets, embed_scale, dtype)


class _HeadWeight(torch.Tensor):
    """Storage-free vocabulary projection for losses that read weight tiles directly.

    TRL uses weight[start:end] in both passes of its fused loss. For a whole
    vocabulary tile (e.g. small models), dispatch the matmul to the packed
    product itself. No global hooks or changes to the trainer are needed.
    """

    @staticmethod
    def __new__(cls, head, dtype=None, transposed=False):
        anchor = head.table.weight
        shape = (head.out_features, head.in_features)
        obj = torch.Tensor._make_wrapper_subclass(
            cls,
            shape[::-1] if transposed else shape,
            device=anchor.device,
            dtype=dtype or anchor.dtype,
            requires_grad=False,
        )
        obj.head, obj.transposed = head, transposed
        return obj

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        aten = torch.ops.aten
        kwargs = kwargs or {}
        weight = next(v for v in args if isinstance(v, cls))
        head, transposed = weight.head, weight.transposed
        if func in (aten.detach.default, aten.alias.default, aten._to_copy.default, aten.t.default):
            return cls(head, kwargs.get("dtype", weight.dtype), transposed ^ (func == aten.t.default))
        if func == aten.slice.Tensor and not transposed:
            _, dim, start, end, *step = args
            if dim == 0 and (not step or step == [1]):
                lo, hi, _ = slice(start, end).indices(head.out_features)
                if lo == 0 and hi == head.out_features:
                    return cls(head, weight.dtype)
                ids = torch.arange(lo, hi, device=weight.device)
                return head.table.rows(ids).to(weight.dtype)
        if func in (aten.mm.default, aten.mm.out, aten.addmm_.default, aten.addmm.out):
            x = args[-2]
            result = head.table._product(_work(x), not transposed)
            if func in (aten.addmm_.default, aten.addmm.out):
                out = kwargs.get("out", args[0])
                return out.copy_(args[0] * kwargs.get("beta", 1) + result * kwargs.get("alpha", 1))
            if "out" in kwargs:
                return kwargs["out"].copy_(result)
            return result.to(x.dtype)
        raise NotImplementedError(f"{func} is not a packed vocabulary projection")


class LAMQTiedLMHead(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table
        self.in_features = table.embedding_dim
        self.out_features = table.num_embeddings
        self.register_parameter("bias", None)

    @property
    def weight(self):
        return _HeadWeight(self)

    def forward(self, h):
        return _FrozenProduct.apply(h, self.table)


def _replace(model, path, layer):
    parent, _, name = path.rpartition(".")
    original = model.get_submodule(path)
    if isinstance(original, nn.Linear) and (
        original.out_features != layer.out_features or original.in_features != layer.in_features
    ):
        raise ValueError(f"Packed shape disagrees with {path}")
    if isinstance(original, nn.Embedding) and (
        original.num_embeddings != layer.num_embeddings or original.embedding_dim != layer.embedding_dim
    ):
        raise ValueError(f"Packed embedding shape disagrees with {path}")
    setattr(model.get_submodule(parent), name, layer)


def _load_coded(model, path, dtype, verify):
    if (path / "artifact.json").is_file():
        from compiler_artifact import read_artifact

        arrays, meta = read_artifact(path, verify=verify)
        # Release the read-only backing bytes as each tensor is converted.
        for name, spec in meta["tensors"].items():
            tensor = _tensor(arrays.pop(name))
            arrays[name] = tensor.view(torch.bfloat16) if spec["dtype"] == "BF16" else tensor
        dense = {k: arrays[k] for k in meta["dense"]}
        for alias, owner in meta.get("aliases", {}).items():
            if owner in dense:
                dense[alias] = dense[owner]
        tables, matrices = {}, {}
        for name, entry in meta["matrices"].items():
            (tables if entry["kind"] == "table" else matrices)[name] = entry
        lamq = False
    else:
        from safetensors.torch import load_file

        meta = json.loads((path / "lamq.json").read_text())
        if meta["format"] != "lamq-1":
            raise ValueError(f"Unsupported LAMQ format {meta['format']}")
        arrays = load_file(path / "model.safetensors")
        if (path / "buffers.safetensors").is_file():
            arrays.update(load_file(path / "buffers.safetensors"))
        tables, matrices = meta.get("tables", {}), meta["matrices"]
        dense, lamq = arrays, True

    paths = {canonical_module_name(k): k for k, _ in model.named_modules()}
    for name, entry in matrices.items():
        at = paths[canonical_module_name(name)]
        bias = model.get_submodule(at).bias
        if lamq:
            bits = entry["bits"]
            family = entry.get("family", "lm")
            if entry.get("out_rot") and name + ".s_out" not in arrays:
                raise ValueError(f"Missing output rotation for {name}")
            linear = LAMQLinear(
                arrays[name + ".codes"],
                arrays[name + ".scales"],
                arrays[name + ".s_in"],
                arrays.get(name + ".s_out"),
                bits,
                family=family,
                lut=arrays[f"trellis.k{bits}"] if family == "tr" else None,
                bias=bias,
                dtype=dtype,
            )
        else:
            linear = OpGraphLinear(arrays, entry, bias=bias, dtype=dtype)
        _replace(model, at, linear)
    for name, entry in tables.items():
        at = paths[canonical_module_name(name)]
        original = model.get_submodule(at)
        scale = getattr(original, "scalar_embed_scale", 1.0)
        table = (
            LAMQTable(arrays, name, entry, embed_scale=scale, dtype=dtype)
            if lamq
            else OpGraphTable(arrays, entry, embed_scale=scale, dtype=dtype)
        )
        _replace(model, at, LAMQTiedLMHead(table) if isinstance(original, nn.Linear) else table)
    return dense


def _load_turbo4(model, path, dtype):
    """Split fused row ranges by the dimensions of the instantiated HF modules."""
    from safetensors.torch import load_file

    meta = json.loads((path / "manifest.json").read_text())
    if meta["format"] != "turbo4-packed-1":
        raise ValueError(f"Unsupported Torch text model format {meta['format']}")
    embed = load_file(path / meta.get("embed_file", "embed_tokens.safetensors"))
    arrays = load_file(path / meta.get("weights_file", "weights.safetensors"))
    dense = {
        "model.embed_tokens.weight": embed.get("embed_tokens", next(iter(embed.values()))),
        "model.norm.weight": arrays["final_norm_w"],
    }

    def split(key, signs, owner, projections):
        q, s, start = arrays[key + ".q"], arrays[key + ".s"], 0
        for proj in projections:
            name = owner + proj
            module = model.get_submodule(name)
            end = start + module.out_features
            _replace(model, name, Turbo4Linear(q[start:end], s[start:end], arrays[signs], dtype=dtype))
            start = end
        if start != len(q):
            raise ValueError(f"Unexpected number of rows in {key}")

    for layer in meta["layers"]:
        i = layer["idx"]
        base, p = f"model.layers.{i}.", f"L{i}."
        dense[base + "input_layernorm.weight"] = arrays[p + "in_norm_w"]
        dense[base + "post_attention_layernorm.weight"] = arrays[p + "post_norm_w"]
        if layer["is_fa"]:
            owner = base + "self_attn."
            split(p + "W_qkv", "rht." + p + "attn_in", owner, ("q_proj", "k_proj", "v_proj"))
            split(p + "W_o", "rht." + p + "attn_out", owner, ("o_proj",))
            for side in ("q", "k"):
                dense[owner + side + "_norm.weight"] = arrays[p + side + "_norm_w"]
        else:
            owner = base + "linear_attn."
            split(p + "W_qkvzba", "rht." + p + "attn_in", owner, ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"))
            split(p + "W_out", "rht." + p + "attn_out", owner, ("out_proj",))
            attn = model.get_submodule(owner[:-1])
            dense[owner + "conv1d.weight"] = arrays[p + "conv1d_w"].reshape(attn.conv1d.weight.shape)
            dense[owner + "A_log"] = (-arrays[p + "A_exp_neg"].float()).log()
            dense[owner + "dt_bias"] = arrays[p + "dt_bias"]
            dense[owner + "norm.weight"] = arrays[p + "dn_norm_w"]
            if "dn_norm_eps" in layer:
                attn.norm.variance_epsilon = layer["dn_norm_eps"]
        split(p + "W_gate_up", "rht." + p + "mlp_in", base + "mlp.", ("gate_proj", "up_proj"))
        split(p + "W_down", "rht." + p + "mlp_down", base + "mlp.", ("down_proj",))
    vocab = _Turbo4Rows(arrays["lm_head.q"], arrays["lm_head.s"], arrays["rht.lm_head"])
    shape = (len(vocab.rows), 2 * vocab.q.shape[1])
    _replace(model, "lm_head", LAMQTiedLMHead(_Table(shape, [vocab], 1.0, dtype)))
    if "inv_freq" in arrays:
        rotary = model.model.rotary_emb
        rotary.inv_freq = arrays["inv_freq"].float()
        rotary.original_inv_freq = rotary.inv_freq.clone()
        rotary.attention_scaling = meta.get("rope_scale", 1.0)
    # The compressed head is stored separately even on originally tied models.
    model.config.tie_word_embeddings = False
    return dense


def _materialize(model, dense, device, dtype):
    by_name = {canonical_module_name(k): v for k, v in dense.items()}
    tied = model.config.tie_word_embeddings
    if tied and isinstance(model.get_input_embeddings(), _Table):
        model.set_output_embeddings(LAMQTiedLMHead(model.get_input_embeddings()))
    for path, module in model.named_modules():
        rotary = None
        for key, old in [*module._parameters.items(), *module._buffers.items()]:
            if old is None or not old.is_meta:
                continue
            name = f"{path}.{key}" if path else key
            if tied and module is model.get_output_embeddings() and key == "weight":
                continue
            if key in module._non_persistent_buffers_set:
                if key.endswith("inv_freq"):
                    # Re-run only the tiny rotary constructor. Its config owns
                    # per-layer frequencies and any architecture-specific scaling.
                    if rotary is None:
                        rotary = type(module)(module.config)
                    value = getattr(rotary, key)
                elif key == "embed_scale" and hasattr(module, "scalar_embed_scale"):
                    value = torch.tensor(module.scalar_embed_scale)
                else:
                    continue
            else:
                value = by_name.get(canonical_module_name(name))
                if value is None:
                    continue
                if value.is_floating_point():
                    value = value.to(dtype=dtype)
            if old.shape != value.shape:
                raise ValueError(f"{name} expects {tuple(old.shape)}, found {tuple(value.shape)}")
            if key in module._parameters:
                value = nn.Parameter(value, requires_grad=False)
            setattr(module, key, value)
    if tied and not isinstance(model.get_input_embeddings(), _Table):
        model.get_output_embeddings().weight = model.get_input_embeddings().weight
    missing = [k for k, v in (*model.named_parameters(), *model.named_buffers()) if v.is_meta]
    if missing:
        raise ValueError(f"Missing packed model tensors ({len(missing)}): {', '.join(missing[:8])}")
    model.requires_grad_(False).to(device=device).eval()


def load_lamq_torch(path_or_repo, *, device="cuda", dtype=torch.bfloat16, verify=True, adapter=None):
    """Load a frozen, compressed LAMQ, OpGraph or Turbo4 causal LM and tokenizer."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    path = resolve_path(path_or_repo)
    cfg = AutoConfig.from_pretrained(path)
    cfg = getattr(cfg, "text_config", cfg)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    if (path / "lamq.json").is_file() or (path / "artifact.json").is_file():
        dense = _load_coded(model, path, dtype, verify)
    else:
        dense = _load_turbo4(model, path, dtype)
    _materialize(model, dense, device, dtype)
    del dense
    if adapter is not None:
        from .lora import attach_adapter

        attach_adapter(model, adapter)
    return model, AutoTokenizer.from_pretrained(path)
