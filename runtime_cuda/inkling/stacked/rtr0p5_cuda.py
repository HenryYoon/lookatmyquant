"""The stacked trellises run backwards and restart from zero at every row."""

import torch
from runtime_cuda.inkling.formats import trellis_states

if torch.cuda.is_available():
    import triton
    import triton.language as tl
    from runtime_cuda.inkling.gemv import rtr_multitable


def rtr0p5_unpack(codes, n_cols=None):
    """Return the 10-bit state of each adjacent pair, in forward column order."""
    n = n_cols if n_cols is not None else codes.shape[-1] * 64
    if n <= 0 or n % 64 or codes.shape[-1] != n // 64:
        raise ValueError("invalid rtr0p5 row length")
    return trellis_states(codes, n // 2, 1, 1) & 1023


def _pairs(lut):
    if lut.dtype == torch.int32:
        lut = lut.view(torch.float16)
    return lut.reshape(-1, 2)


def _reference(xb, xr, pinned, arena, desc, base, res, m, offsets, div):
    n = xb.size(-1)
    y = xb.new_zeros((len(desc), m), dtype=torch.float32)
    base = _pairs(base).float()
    if res.dtype == torch.int32 or res.numel() == 32768:
        res = _pairs(res)[:4096, 1]
    res = res.float().reshape(-1)
    for i, (src, bo, expand, ro) in enumerate(desc.tolist()):
        if src == 2:
            continue
        for j, (buf, off, x, width) in enumerate(
            ((arena if src else pinned, bo, xb, n // 64), (arena, ro, xr, n // 16))
        ):
            if j and not expand:
                break
            field, scale = offsets[2 * j : 2 * j + 2]
            start = off + field // 4
            codes = buf[start : start + m * width].reshape(m, width)
            s = buf.view(torch.float16)[2 * off + scale // 2 : 2 * off + scale // 2 + m]
            # Bound scratch even for the full-sized 2304 x 2304 projections.
            for row in range(0, m, 256):
                sl = slice(row, row + 256)
                w = (
                    res[trellis_states(codes[sl], n, 2, 1)]
                    if j
                    else base[rtr0p5_unpack(codes[sl], n)].flatten(1)
                )
                y[i, sl].add_((w @ x[i // div].float()) * s[sl].float())
    return y


if torch.cuda.is_available():

    @triton.jit
    def _dot_pairs(table, idx, x, col, valid):
        v = tl.load(table + idx)
        a = (v & 65535).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        b = (v >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        u = tl.load(x + 2 * col, valid, 0.0).to(tl.float32)
        w = tl.load(x + 2 * col + 1, valid, 0.0).to(tl.float32)
        return a * u[None, :] + b * w[None, :]

    @triton.jit
    def _stacked(
        XB,
        XR,
        PIN,
        ARENA,
        DESC,
        LB,
        LR,
        Y,
        M: tl.constexpr,
        N: tl.constexpr,
        DIV: tl.constexpr,
        BC: tl.constexpr,
        BS: tl.constexpr,
        RC: tl.constexpr,
        RS: tl.constexpr,
        BM: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        slot = tl.program_id(1)
        row = tl.program_id(0) * BM + tl.arange(0, BM)
        dst = Y + slot * M + row
        d = DESC + 4 * slot
        src = tl.load(d)
        if src == 2:
            tl.store(dst, tl.full((BM,), 0.0, tl.float32), row < M)
            return
        base = tl.where(src == 0, PIN, ARENA) + tl.load(d + 1).to(tl.int64)
        res = ARENA + tl.load(d + 3).to(tl.int64)
        expanded = tl.load(d + 2) != 0
        x = (slot // DIV) * N
        # One lane consumes 32 forward columns. The start of its reversed
        # stream is a half-word in the base and two words in the residual.
        a = tl.full((BM, BLOCK_C), 0.0, tl.float32)
        b = tl.full((BM, BLOCK_C), 0.0, tl.float32)
        for i in range(tl.cdiv(N // 32, BLOCK_C)):
            c = i * BLOCK_C + tl.arange(0, BLOCK_C)
            valid = c < N // 32
            ok = (row[:, None] < M) & valid[None, :]
            chunk = N // 32 - 1 - c
            bw = chunk >> 1
            bp = base + BC // 4 + row[:, None] * (N // 64) + bw[None, :]
            lo = tl.load(bp, ok, 0).to(tl.uint32)
            hi = tl.load(bp + 1, ok & (bw[None, :] + 1 < N // 64), 0).to(tl.uint32)
            bits = tl.where((chunk[None, :] & 1) == 0, lo, (lo >> 16) | (hi << 16))
            for p in tl.static_range(16):
                idx = (bits >> (15 - p)) & 1023
                a += _dot_pairs(LB, idx, XB + x, 16 * c + p, valid)
            if expanded:
                rp = res + RC // 4 + row[:, None] * (N // 16) + 2 * chunk[None, :]
                r0 = tl.load(rp, ok, 0).to(tl.uint32)
                r1 = tl.load(rp + 1, ok, 0).to(tl.uint32)
                r2 = tl.load(rp + 2, ok & (chunk[None, :] + 1 < N // 32), 0).to(
                    tl.uint32
                )
                # Each half-word starts four pairs. The high word supplies
                # context for the crossing states, zero at the row boundary.
                for p in tl.static_range(16):
                    if p < 4:
                        window = (r1 >> 16) | (r2 << 16)
                    elif p < 8:
                        window = r1
                    elif p < 12:
                        window = (r0 >> 16) | (r1 << 16)
                    else:
                        window = r0
                    state = (window >> (12 - 4 * (p % 4))) & 16383
                    b += _dot_pairs(LR, state, XR + x, 16 * c + p, valid)
        sb = tl.load(base.to(tl.pointer_type(tl.float16)) + BS // 2 + row, row < M, 0.0)
        y = tl.sum(a, axis=1) * sb.to(tl.float32)
        if expanded:
            sr = tl.load(
                res.to(tl.pointer_type(tl.float16)) + RS // 2 + row, row < M, 0.0
            )
            y += tl.sum(b, axis=1) * sr.to(tl.float32)
        tl.store(dst, y, row < M)

    @triton.jit
    def _router(
        L, B, P, PL, PB, IDS, W, EX, PAIRED: tl.constexpr, RESIDENT: tl.constexpr
    ):
        t = tl.program_id(0)
        e = tl.arange(0, 128)
        if PAIRED:
            lp = tl.where(t == 0, L, PL)
            bp = tl.where(t == 0, B, PB)
        else:
            lp = L + 128 * t
            bp = B
        scores = tl.sigmoid(tl.load(lp + e).to(tl.float32))
        corrected = scores + tl.load(bp + e)
        k = tl.arange(0, 8)
        ids = tl.full((8,), 0, tl.int32)
        raw = tl.full((8,), 0.0, tl.float32)
        for j in tl.static_range(8):
            best = tl.max(corrected, 0)
            eid = tl.min(tl.where(corrected == best, e, 128), 0)
            v = tl.sum(tl.where(e == eid, scores, 0.0), 0)
            ids = tl.where(k == j, eid, ids)
            raw = tl.where(k == j, v, raw)
            corrected = tl.where(e == eid, -float("inf"), corrected)
        weights = raw / (tl.sum(raw, 0) + 1.0e-20) * tl.load(P)
        prior = (weights[None, :] > weights[:, None]) | (
            (weights[None, :] == weights[:, None]) & (k[None, :] < k[:, None])
        )
        rank = tl.sum(prior.to(tl.int32), 1)
        w2 = weights * weights
        before = tl.sum(tl.where(prior, w2[None, :], 0.0), 1)
        mode, val = tl.load(P + 1), tl.load(P + 2)
        energy = (rank == 0) | ((rank < 6) & (before < val * tl.sum(w2, 0)))
        expand = tl.where(
            mode == 0, weights > val, tl.where(mode == 1, energy, rank < val)
        )
        i = 8 * t + rank
        tl.store(W + i, weights)
        tl.store(EX + i, expand)
        if RESIDENT:
            tl.store(IDS + 4 * i, 0)
            tl.store(IDS + 4 * i + 1, ids * tl.load(P + 3).to(tl.int32))
            tl.store(IDS + 4 * i + 2, expand.to(tl.int32))
            tl.store(
                IDS + 4 * i + 3,
                (ids + tl.load(P + 5).to(tl.int32)) * tl.load(P + 4).to(tl.int32),
            )
        else:
            tl.store(IDS + i, ids)


def stacked_moe_gemv(
    x_base_rot,
    x_res_rot,
    pinned_vram_u32,
    vram_arena_u32,
    desc_u32,
    lut_rtr0p5,
    lut_rtr2,
    m,
    offsets,
    x_div=1,
):
    """Project gu or dn. Descriptor offsets count words, manifest offsets count bytes."""
    n, slots = x_base_rot.shape[-1], len(desc_u32)
    if (
        n <= 0
        or n % 64
        or m <= 0
        or x_div < 1
        or x_base_rot.shape != x_res_rot.shape
        or slots * n > x_base_rot.numel() * x_div
        or desc_u32.shape != (slots, 4)
        or any(
            t.dtype != torch.int32 or not t.is_contiguous()
            for t in (pinned_vram_u32, vram_arena_u32, desc_u32)
        )
        or any(o < 0 or o % a for o, a in zip(offsets, (4, 2, 4, 2), strict=True))
        or _pairs(lut_rtr0p5).numel() != 2048
        or _pairs(lut_rtr2).numel() not in (4096, 32768)
    ):
        raise ValueError("invalid stacked GEMV layout")
    xb, xr = (x.reshape(-1, n).contiguous() for x in (x_base_rot, x_res_rot))
    pin, arena = pinned_vram_u32.view(-1), vram_arena_u32.view(-1)
    if not xb.is_cuda:
        return _reference(
            xb, xr, pin, arena, desc_u32, lut_rtr0p5, lut_rtr2, m, offsets, x_div
        )
    if lut_rtr2.numel() == 4096:
        lut_rtr2 = rtr_multitable(lut_rtr2, 2, 2)
    lb, lr = (
        t if t.dtype == torch.int32 else t.half().contiguous().view(torch.int32)
        for t in (lut_rtr0p5, lut_rtr2)
    )
    y = xb.new_empty((slots, m), dtype=torch.float32)
    if slots:
        with torch.cuda.device(xb.device):
            # Eight chunks divide the 2304-wide input exactly, with only
            # four masked chunks in the last tile at width 1152.
            bm, block_c = 16, 8
            _stacked[(triton.cdiv(m, bm), slots)](
                xb,
                xr,
                pin,
                arena,
                desc_u32,
                lb,
                lr,
                y,
                m,
                n,
                x_div,
                *offsets,
                bm,
                block_c,
                num_warps=4,
            )
    return y


def route_top8_cuda(logits, bias, params, resident=False, *, lookahead=None, k=8):
    """Stable corrected selection followed by unbiased ranking. Row 1 is a prediction only."""
    paired = lookahead is not None
    if paired and (resident or len(logits) != 1):
        raise ValueError("lookahead requires one streaming token")
    t = len(logits) + int(paired)
    if logits.is_cuda and logits.shape[1] == 128 and k == 8:
        ids = torch.empty(
            (t * 8, 4) if resident else (t, 8), device=logits.device, dtype=torch.int32
        )
        w = logits.new_empty((t, 8), dtype=torch.float32)
        ex = torch.empty_like(w, dtype=torch.bool)
        with torch.cuda.device(logits.device):
            _router[(t,)](
                logits,
                bias,
                params,
                *(lookahead or (logits, bias)),
                ids,
                w,
                ex,
                paired,
                resident,
                num_warps=1,
            )
        return ids, w, ex
    if paired:
        logits = torch.cat((logits, lookahead[0]))
        bias = torch.stack((bias, lookahead[1]))
    score = logits.float().sigmoid()
    ids = (score + bias).argsort(dim=-1, descending=True, stable=True)[:, :k]
    w = score.gather(1, ids)
    w = w / (w.sum(1, keepdim=True) + 1e-20) * params[0]
    order = w.argsort(dim=-1, descending=True, stable=True)
    w, ids = w.gather(1, order), ids.gather(1, order).int()
    rank = torch.arange(k, device=w.device)
    mode, val = params[1:3]
    before = torch.nn.functional.pad(w.square().cumsum(1)[:, :-1], (1, 0))
    energy = (rank == 0) | (
        (rank < 6) & (before < val * w.square().sum(1, keepdim=True))
    )
    ex = torch.where(mode == 0, w > val, torch.where(mode == 1, energy, rank < val))
    if resident:
        ids = torch.stack(
            (
                torch.zeros_like(ids),
                ids * params[3].int(),
                ex.int(),
                (ids + params[5].int()) * params[4].int(),
            ),
            dim=-1,
        ).reshape(-1, 4)
    return ids, w, ex
