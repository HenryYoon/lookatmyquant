"""Shared planning for stacked MLX and CUDA prefill. No GPU framework imports."""

import numpy as np

GEMM_MIN_TOKENS = 16
GEMM_MIN_PAIRS = 4
PAIR_CHUNK = 256
RESIDENT_CHUNK = 64


def prefill_size(requested: int | None, length: int, default: int) -> int:
    if requested is not None and (type(requested) is not int or requested < -1):
        raise ValueError("--prefill-chunk must be -1, 0, or a positive token count")
    if requested in (None, -1):
        return min(length, default)
    return min(length, requested or 2048)


def expert_batches(ids, expand, hot, units):
    """Group flat route positions by expert, keeping all uses in one reservation.

    Each base occupies one unit unless pinned. A residual occupies four if
    *any* route needs it. Return the row mapping to replicate descriptors,
    leaving each pair's expansion decision to the caller.
    """
    ids = ids.ravel()
    # Expanded rows form a contiguous prefix of each expert's inputs.
    order = np.argsort(ids * 2 + np.logical_not(expand.ravel()), kind="stable").astype(np.int32)
    sorted_ids = ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1, len(order)]
    active = sorted_ids[starts[:-1]]
    needs = np.logical_or.reduceat(expand.ravel()[order], starts[:-1])
    costs = (~hot[active]).astype(np.int32) + 4 * needs
    first = used = 0
    for end in range(len(active) + 1):
        if end == len(active) or (end > first and used + costs[end] > units):
            rows = np.repeat(np.arange(end - first, dtype=np.int32), np.diff(starts[first : end + 1]))
            yield active[first:end].tolist(), needs[first:end].tolist(), order[starts[first] : starts[end]], rows
            first, used = end, 0
        if end < len(active):
            used += costs[end]
