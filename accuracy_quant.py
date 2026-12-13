"""Accuracy-first calibration weighting and exact-byte matrix format selection.

The caller supplies teacher logits, probe measurements and physical byte costs.
Nominal bits per weight describe the distortion curve only. All allocation
decisions use the actual packed sizes, including headers, scales and padding.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import torch

DEFAULT_FORMAT_RATES = {
    "rtr1": 1.0,
    "rtr1p5": 1.5,
    "rtr2": 2.0,
    "rtr2p25": 2.25,
    "rtr2p5": 2.5,
    "rtr2p75": 2.75,
    "rtr3": 3.0,
    "rtr3p5": 3.5,
    "rtr4": 4.0,
    "lm4": 4.0,
    "lm5": 5.0,
    "lm6": 6.0,
    "lm8": 8.0,
    "fp16": 16.0,
}
_ATTN_ROLES = ("attn_k", "attn_v", "attn_o")


@torch.no_grad()
def token_features_from_logits(
    logits: torch.Tensor,
    *,
    attention_mask=None,
    is_think=None,
    is_post_think=None,
    is_special_boundary=None,
    is_digit_or_code=None,
    is_response=None,
) -> dict[str, torch.Tensor]:
    """Build per-token features for teacher scores shaped (..., time, vocabulary).

    Flags broadcast to the token shape. Positions count unmasked tokens and
    lengths are relative to the padded width. As in calibration, apply the
    attention mask separately when consuming the positive weights. Without
    labels or gradients the corresponding two contract fields stay zero.
    """
    if logits.ndim == 0:
        raise ValueError("Expected a vocabulary dimension")
    single = logits.ndim == 1
    if single:
        logits = logits.unsqueeze(0)
    shape = logits.shape[:-1]
    width, vocab = logits.shape[-2:]
    device = logits.device

    def feature(value=None, default=0.0):
        if value is None:
            value = default
        return torch.as_tensor(value, device=device, dtype=torch.float32).expand(shape)

    mask = feature(attention_mask, 1.0).bool()
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    entropy = torch.zeros(shape, device=device, dtype=torch.float32)
    top1 = torch.zeros_like(entropy)
    margin = torch.zeros_like(entropy)
    # Bound temporary float32 vocabulary tensors even on long sequences.
    for start in range(0, width if vocab else 0, 128):
        sl = slice(start, start + 128)
        z = logits[..., sl, :].float().nan_to_num(nan=-math.inf, neginf=-math.inf)
        # Treat NaNs as excluded words and entirely masked rows as uniform.
        logp = z.log_softmax(-1).nan_to_num_(nan=-math.log(vocab))
        entropy[..., sl] = -logp.exp().mul_(logp).sum(-1)
        top, indices = z.topk(min(2, vocab), dim=-1)
        # Preserve the original log-sum-exp calculation for finite scores.
        # At +inf the float32 sentinel loses the log of the number of ties.
        top.masked_fill_(top == torch.finfo(z.dtype).max, math.inf)
        best = top[..., 0]
        log_prob = torch.where(
            best.isfinite(),
            best - z.logsumexp(-1),
            logp.gather(-1, indices[..., :1]).squeeze(-1),
        )
        top1[..., sl] = log_prob.exp()
        margin[..., sl] = (
            (best - top[..., 1]).nan_to_num_(posinf=40.0) if vocab > 1 else 40.0
        )

    features = {
        "entropy": entropy,
        "top1_prob": top1,
        "margin_12": margin,
        "pos_frac": (mask.cumsum(-1) - 1).clamp_min(0) / (lengths - 1).clamp_min(1),
        "seq_len_norm": (lengths / max(1, width)).expand(shape),
        "is_think": feature(is_think),
        "is_post_think": feature(is_post_think),
        "is_special_boundary": feature(is_special_boundary),
        "is_digit_or_code": feature(is_digit_or_code),
        "is_response": feature(is_response, mask),
        "teacher_nll": feature(),
        "grad_norm": feature(),
    }
    if single:
        return {key: value.squeeze(0) for key, value in features.items()}
    return features


def focused_contest_token_weights(
    token_features: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Give extra weight to close two-way decisions after a long context."""
    f = token_features
    margin = f["margin_12"].float().clamp_min(0.0)
    entropy = f["entropy"].float().clamp_min(0.0)
    if entropy.numel() == 0:
        return entropy

    difficulty = 1.0 + 0.45 / (0.3 + margin) + 0.12 * entropy
    phase = (
        1.0
        + 0.4 * f["is_think"]
        + 0.85 * f["is_special_boundary"]
        + 0.14 * f["is_post_think"]
    )
    precision = f["is_digit_or_code"].float()
    position = f["pos_frac"].float().clamp(0.0, 1.0)
    response = f["is_response"].float()
    continuity = (
        1.0 + 0.09 * precision / (1.0 + margin) + 0.055 * response * position * position
    )

    def unit_interval(x):
        return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(
            0.0, 1.0
        )

    context = unit_interval(f["seq_len_norm"]) * position
    top1 = unit_interval(f["top1_prob"])
    # The logit gap recovers p2 / p1. Discount ties spread over many tokens.
    relative = torch.exp(-margin.clamp_max(40.0))
    runner = torch.minimum(top1 * relative, 1.0 - top1)
    tail = (1.0 - top1 - runner).clamp_min(0.0)
    concentration = (runner - tail).clamp_min(0.0) / (runner + tail + 1e-8)
    contest = relative * concentration
    dependency = context * context * contest
    continuity = continuity + dependency * (0.28 + 0.12 * response + 0.08 * precision)

    weights = torch.nan_to_num(
        difficulty * phase * continuity, nan=1.0, posinf=8.0, neginf=1.0
    )
    weights = weights.clamp(0.1, 12.0)
    return weights / weights.mean().clamp_min(1e-8)


def accuracy_first_sensitivity(spec: Mapping[str, Any]) -> float:
    """Estimate the cost of damaging this matrix at two bits per weight."""
    s = spec["stats"]
    loss = (
        0.4 * max(0.0, s["probe_kl_2b"])
        + max(0.0, s["probe_kl_3b"])
        + 2.0 * max(0.0, s["probe_fork_flip_2b"])
        + max(0.0, s["probe_margin_erosion_2b"])
        + 0.5 * math.sqrt(max(0.0, s["fisher_energy"]))
        + 1e-10 * spec["numel"]
    )
    depth, role = spec["rel_depth"], spec["role_family"]
    if 0.25 <= depth < 0.75:
        loss *= 1.35
    if spec["layer_kind"] == "full_attn" and role in _ATTN_ROLES:
        loss *= 1.5
    if role == "ssm_out":
        loss *= 1.10
    loss *= 1.0 + 0.18 * depth**4
    close = abs(s["probe_close_drift_2b"])
    if math.isfinite(close):
        loss += min(0.15 * loss, 0.30 * close)
    return max(1e-12, loss)


def empirical_residual_curve(
    spec: Mapping[str, Any], rates: Mapping[str, float], log_ratio: float
) -> tuple[list[float], list[float], float]:
    """Fit deviations from the log-linear loss curve near the two-bit anchor."""
    points = []
    for fmt, m in spec.get("probe_curves", {}).items():
        if fmt not in rates or fmt == "fp16":
            continue
        error = (
            max(0.0, m["kl"])
            + 2.0 * max(0.0, m["fork_flip"])
            + 0.75 * max(0.0, m["margin_erosion"])
            + 1.25 * abs(m["close_drift"])
        )
        if math.isfinite(error) and error > 1e-12:
            points.append((rates[fmt], math.log(error)))
    if len(points) < 2:
        return [], [], 0.0

    points.sort()
    xs = [x for x, _ in points]
    anchor_x, anchor_y = min(points, key=lambda point: abs(point[0] - 2.0))
    if abs(anchor_x - 2.0) > 0.51:
        return [], [], 0.0

    reversals, roughness = 0, 0.0
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        slope = (y1 - y0) / max(x1 - x0, 1e-8)
        reversals += slope > 0.0
        roughness += min(2.0, abs(slope - log_ratio))

    intervals = len(points) - 1
    confidence = min(1.0, intervals / 3.0)
    confidence /= 1.0 + 0.55 * reversals
    confidence /= 1.0 + 0.18 * roughness / intervals
    base = anchor_y + (2.0 - anchor_x) * log_ratio
    residuals = [
        max(-1.1, min(1.1, y - base - (x - 2.0) * log_ratio)) for x, y in points
    ]
    return xs, residuals, confidence


def curve_correction(
    rate: float, xs: Sequence[float], residuals: Sequence[float], confidence: float
) -> float:
    """Interpolate measured log-loss corrections and decay beyond the last probe."""
    if confidence <= 0.0 or not xs:
        return 0.0
    if rate <= xs[0]:
        correction = residuals[0]
    elif rate >= xs[-1]:
        correction = residuals[-1] / (1.0 + 0.4 * (rate - xs[-1]))
    else:
        j = bisect.bisect_left(xs, rate)
        t = (rate - xs[j - 1]) / (xs[j] - xs[j - 1])
        correction = (1.0 - t) * residuals[j - 1] + t * residuals[j]
    return confidence * correction


# Menus have strictly increasing byte costs and strictly decreasing losses.
_Option = tuple[int, float, str]  # packed bytes, predicted loss, format
_Menu = list[list[_Option]]


def _format_menu(
    spec: Mapping[str, Any], costs: Mapping[str, int], rates: Mapping[str, float]
) -> list[_Option]:
    stats = spec["stats"]
    importance = accuracy_first_sensitivity(spec)
    k2 = max(0.0, stats["probe_kl_2b"])
    k3 = max(0.0, stats["probe_kl_3b"])
    ratio = min(0.65, max(0.12, k3 / k2)) if k2 > 0.0 and k3 > 0.0 else 0.25
    log_ratio = math.log(ratio)
    curve = empirical_residual_curve(spec, rates, log_ratio)

    fork = max(0.0, stats["probe_fork_flip_2b"])
    erosion = max(0.0, stats["probe_margin_erosion_2b"])
    branch_share = (2.0 * fork + erosion) / (2.0 * fork + erosion + k2 + 1e-12)
    empirical_weight = 0.38 - 0.13 * branch_share
    if spec["role_family"] in (*_ATTN_ROLES, "ssm_out"):
        empirical_weight += 0.08

    options = []
    for fmt, size in costs.items():
        if fmt not in rates:
            continue
        size = operator.index(size)
        if size < 0:
            raise ValueError("Packed byte costs must be nonnegative")
        if fmt == "fp16":
            loss = 0.0
        else:
            rate = rates[fmt]
            log_loss = (rate - 2.0) * log_ratio
            log_loss += empirical_weight * curve_correction(rate, *curve)
            loss = importance * math.exp(log_loss)
        options.append((size, loss, fmt))
    if not options:
        raise ValueError("No supported matrix format")

    # Prefer rtr4 over lm4 on an exact tie, independent of input order.
    options.sort(key=lambda z: (z[0], z[1], z[2] != "rtr4", z[2]))
    choices = []
    for option in options:
        if not choices or option[1] < choices[-1][1]:
            choices.append(option)
    return choices


def greedy_fill(menu: _Menu, chosen: list[int], remaining: int) -> int:
    """Buy the best available loss reduction per byte, including multi-step jumps."""
    queue = []

    def schedule(i):
        choices = menu[i]
        start = chosen[i]
        cost, loss, _ = choices[start]
        best = 0.0
        pick = start
        for j in range(start + 1, len(choices)):
            extra = choices[j][0] - cost
            if extra > remaining:
                break
            density = (loss - choices[j][1]) / extra
            if density > best:
                best, pick = density, j
        if pick != start:
            heapq.heappush(queue, (-best, i, pick))

    for i in range(len(menu)):
        schedule(i)

    # Another matrix may have spent the bytes a queued upgrade needed.
    for _ in range(2 * sum(map(len, menu))):
        if not queue:
            break
        _, i, j = heapq.heappop(queue)
        delta = menu[i][j][0] - menu[i][chosen[i]][0]
        if delta <= remaining:
            remaining -= delta
            chosen[i] = j
        schedule(i)
    return remaining


def exchange_repair(menu: _Menu, chosen: list[int], remaining: int) -> int:
    """Fund an upgrade with at most one downgrade from a different matrix."""
    for _ in range(5):
        donors, upgrades = [], []
        for i, choices in enumerate(menu):
            cur = chosen[i]
            cost, loss, _ = choices[cur]
            for j in range(cur):
                donors.append((choices[j][0] - cost, choices[j][1] - loss, i, j))
            for j in range(cur + 1, len(choices)):
                upgrades.append((choices[j][0] - cost, loss - choices[j][1], i, j))
        if not upgrades:
            break

        # In descending order of bytes saved, cache the two least costly
        # distinct donors. A buyer can exclude itself with a single lookup.
        negative_savings, prefixes = [], []
        first = second = None
        for delta, penalty, i, j in sorted(donors):
            candidate = (penalty, delta, i, j)
            if first is None or candidate < first:
                if first is not None and first[2] != i:
                    second = first
                first = candidate
            elif first[2] != i and (second is None or candidate < second):
                second = candidate
            negative_savings.append(delta)
            prefixes.append((first, second))

        best_gain, best_left = 0.0, -1
        best_move = None
        for extra, benefit, i, j in upgrades:
            left = remaining - extra
            donor = None
            gain = benefit
            if left < 0:
                pos = bisect.bisect_right(negative_savings, left) - 1
                if pos < 0:
                    continue
                first, second = prefixes[pos]
                donor = first if first[2] != i else second
                if donor is None:
                    continue
                gain -= donor[0]
                left -= donor[1]
                if gain <= 0.025 * benefit:
                    continue
            if gain > best_gain or (
                gain == best_gain and gain > 0.0 and left > best_left
            ):
                best_gain, best_left = gain, left
                best_move = (i, j, donor)

        if best_move is None:
            break
        i, j, donor = best_move
        if donor is not None:
            chosen[donor[2]] = donor[3]
        chosen[i] = j
        remaining = best_left
    return remaining


class _Move(NamedTuple):
    delta: int  # extra bytes, negative for a downgrade
    gain: float  # reduction in predicted loss
    choice: int
    density: float


class _State(NamedTuple):
    used: int
    score: float  # gain after charging for changes
    path: tuple[int, ...]
    gain: float


def _frontier_groups(
    menu: _Menu, chosen: list[int]
) -> tuple[float, list[tuple[int, list[_Move]]]]:
    """Choose nearby upgrades and downgrades around an estimated price per byte."""
    buyers, sellers, moves = [], [], []
    for i, choices in enumerate(menu):
        cost, loss, _ = choices[chosen[i]]
        local = []
        for j, (size, new_loss, _) in enumerate(choices):
            if j == chosen[i]:
                continue
            delta, gain = size - cost, loss - new_loss
            density = gain / delta
            if math.isfinite(density) and density > 0.0:
                local.append(_Move(delta, gain, j, density))
        moves.append(local)
        buys = [(-m.density, -m.gain, i, m.choice) for m in local if m.delta > 0]
        sells = [(m.density, -m.delta, i, m.choice) for m in local if m.delta < 0]
        if buys:
            buyers.append(min(buys))
        if sells:
            sellers.append(min(sells))

    if not buyers or not sellers:
        return 0.0, []
    width = min(12, max(4, int(math.sqrt(len(menu))) + 2))
    buyers = sorted(buyers)[:width]
    sellers = sorted(sellers)[:width]
    buy_price = -buyers[(len(buyers) - 1) // 3][0]
    sell_price = sellers[(len(sellers) - 1) // 3][0]
    price = math.sqrt(buy_price * sell_price)
    if not math.isfinite(price) or price <= 0.0:
        return 0.0, []

    # Include a few small trades that may use otherwise stranded bytes.
    selected = {item[2] for item in buyers + sellers}
    fillers = []
    for i, local in enumerate(moves):
        if i in selected:
            continue
        nearby = []
        for m in local:
            if m.delta > 0 and m.density >= 0.72 * price:
                nearby.append((m.delta, -m.density, i))
            elif m.delta < 0 and m.density <= 1.32 * price:
                nearby.append((-m.delta, m.density, i))
        if nearby:
            fillers.append(min(nearby))
    selected.update(item[2] for item in sorted(fillers)[: min(5, width)])

    # Each matrix may stay put, take the best net gain or take the shortest
    # step in either direction. Sort by cost to preserve deterministic ties.
    def rank(move):
        return (-(move.gain - price * move.delta), abs(move.delta), move.choice)

    groups = []
    for i in selected:
        candidates = {_Move(0, 0.0, chosen[i], 0.0)}
        lower = [m for m in moves[i] if m.delta < 0]
        upper = [m for m in moves[i] if m.delta > 0]
        for side in (lower, upper):
            if side:
                candidates.add(min(side, key=rank))
                candidates.add(min(side, key=lambda m: abs(m.delta)))
        groups.append((i, sorted(candidates)))
    groups.sort(key=lambda group: (group[1][0].delta, group[0]))
    return price, groups


def _prune_frontier(
    merged: dict[int, _State], cap: int, price: float, remaining: int
) -> list[_State]:
    """Discard dominated states, then keep high surplus and a spread of costs."""
    frontier = []
    for used in sorted(merged):
        state = merged[used]
        if not frontier or state.score > frontier[-1].score:
            frontier.append(state)
    if len(frontier) <= cap:
        return frontier

    def rank(k):
        state = frontier[k]
        return (-(state.score - price * state.used), abs(state.used - remaining), k)

    ranked = sorted(range(len(frontier)), key=rank)
    keep = set(ranked[: cap * 2 // 3])
    spread = max(2, cap // 4)
    keep.update(k * (len(frontier) - 1) // (spread - 1) for k in range(spread))
    pivot = bisect.bisect_right(frontier, remaining, key=lambda state: state.used)
    if pivot:
        keep.add(pivot - 1)
    if pivot < len(frontier):
        keep.add(pivot)
    return [frontier[k] for k in sorted(keep)]


def frontier_repair(menu: _Menu, chosen: list[int], remaining: int) -> int:
    """Use bounded dynamic programming to trade bytes across several matrices."""
    if len(menu) < 2:
        return remaining
    price, groups = _frontier_groups(menu, chosen)
    count = len(groups)
    if count < 2:
        return remaining

    # Permit an intermediate overspend only if later downgrades can cover it.
    suffix = [0] * (count + 1)
    for p in range(count - 1, -1, -1):
        suffix[p] = suffix[p + 1] + groups[p][1][0].delta

    cap = min(384, max(112, 8192 // count))
    states = [_State(0, 0.0, (), 0.0)]
    for p, (_, options) in enumerate(groups):
        limit = remaining - suffix[p + 1]
        merged = {}
        for state in states:
            for move in options:
                used = state.used + move.delta
                if used > limit:
                    continue
                benefit = move.gain - 0.0125 * abs(move.gain)
                score = state.score + benefit
                if used not in merged or score > merged[used].score:
                    merged[used] = _State(
                        used, score, (*state.path, move.choice), state.gain + move.gain
                    )
        if not merged:
            return remaining
        states = _prune_frontier(merged, cap, price, remaining)

    feasible = (
        s for s in states if s.used <= remaining and s.score > 0.0 and s.gain > 0.0
    )
    best = max(feasible, key=lambda s: (s.score, -s.used), default=None)
    if best is None:
        return remaining

    # Recompute raw improvements and sizes before committing the entire trade.
    cost, gain, gross = 0, 0.0, 0.0
    for (i, _), j in zip(groups, best.path, strict=True):
        old, new = menu[i][chosen[i]], menu[i][j]
        cost += new[0] - old[0]
        gain += old[1] - new[1]
        gross += max(0.0, old[1] - new[1])
    if (
        cost != best.used
        or cost > remaining
        or not math.isfinite(gain)
        or gain <= 0.025 * gross
    ):
        return remaining
    for (i, _), j in zip(groups, best.path, strict=True):
        chosen[i] = j
    return remaining - cost


def allocate_accuracy_first(
    tensor_specs: Sequence[Mapping[str, Any]],
    budget_bytes: int,
    format_costs: Mapping[str, Mapping[str, int]],
    *,
    rates: Mapping[str, float] | None = None,
) -> dict[str, dict[str, str]]:
    """Select one format per matrix under a hard packed-byte limit.

    The search is approximate. Byte accounting is exact, including for
    non-convex menus where an upgrade may skip several cheaper formats.
    """
    if rates is None:
        rates = DEFAULT_FORMAT_RATES
    budget_bytes = operator.index(budget_bytes)
    keys = [s["key"] for s in tensor_specs]
    if len(set(keys)) != len(keys):
        raise ValueError("Matrix keys must be unique")
    menu = [_format_menu(s, format_costs[s["key"]], rates) for s in tensor_specs]
    chosen = [0] * len(menu)
    remaining = budget_bytes - sum(choices[0][0] for choices in menu)
    if remaining < 0:
        raise ValueError("Byte budget below minimum encoded size")
    if not menu:
        return {}

    remaining = greedy_fill(menu, chosen, remaining)
    remaining = exchange_repair(menu, chosen, remaining)
    remaining = greedy_fill(menu, chosen, remaining)
    baseline = chosen.copy()
    for _ in range(2 if len(menu) >= 24 else 1):
        before = chosen.copy()
        remaining = frontier_repair(menu, chosen, remaining)
        if chosen == before:
            break
        remaining = greedy_fill(menu, chosen, remaining)

    cost = sum(choices[chosen[i]][0] for i, choices in enumerate(menu))
    improvement = sum(
        choices[baseline[i]][1] - choices[chosen[i]][1]
        for i, choices in enumerate(menu)
    )
    if (
        cost > budget_bytes
        or budget_bytes - cost != remaining
        or not math.isfinite(improvement)
        or improvement < 0.0
    ):
        chosen = baseline

    return {key: {"fmt": menu[i][chosen[i]][2]} for i, key in enumerate(keys)}


class AccuracyFirstPolicy:
    """Stateless policy compatible with the LookAtMyQuant calibration contract."""

    split = False
    transform_hessian = refine_matrix_scales = polish_loss = None

    def configure(self, model_info, budget_info):
        return {
            "calib_batch_limit": 64,
            "collect_fisher": True,
            "cross_alpha_default": 0.5,
            "polish_time_frac": 0.25,
            "cd_iters": 1,
            "viterbi_look": 32,
            "enable_layer_polish": False,
            "enable_model_polish": False,
            "smoothing_strength": 0.0,
        }

    def quantize_matrix_params(self, tensor_spec, alloc, layer_diag):
        return {
            "damping_mode": "rmt",
            "damping": 0.01,
            "cross_alpha": 0.5,
            "scale_mode": "dual_pass",
            "scale_shrink": 0.3,
            "cd_iters": 1,
            "viterbi_look": 32,
            "coupled_comp": True,
            "row_fisher_power": 0.0,
        }

    weight_calibration_tokens = staticmethod(focused_contest_token_weights)
    sensitivity = staticmethod(accuracy_first_sensitivity)
    allocate_formats = staticmethod(allocate_accuracy_first)

    def polish_layer_plan(self, layer_idx, layer_info, layer_diag):
        return {}

    def polish_model_plan(self, calib_diag, remaining_wall_s):
        return {}
