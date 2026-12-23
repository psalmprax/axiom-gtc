"""Finite minimax planning for heterogeneous, closed observation intervals."""
from bisect import bisect_left
from functools import lru_cache
import math
import numpy as np


def bounds(lower, upper):
    lo, hi = np.asarray(lower), np.asarray(upper)
    if (lo.shape != hi.shape or lo.ndim != 2 or not 1 <= lo.shape[0] <= 4096
            or not 1 <= lo.shape[1] <= 64 or any(
                a.dtype.kind not in 'iu' or int(a.min()) < -2**31 or int(a.max()) >= 2**31
                for a in (lo, hi)) or (lo > hi).any()):
        raise ValueError("use ordered int32 boxes for 1..4096 actions, 1..64 states")
    return tuple(np.ascontiguousarray(a, dtype=np.int32) for a in (lo, hi))


def broadcast_masks(lo, hi, xp=np):
    """Reference backend. Each endpoint owns one 64-bit set of possible states."""
    left = lo[:, :, None]
    hits = (lo[:, None, :] <= left) & (left <= hi[:, None, :])
    bits = xp.uint64(1) << xp.arange(lo.shape[1], dtype=xp.uint64)
    return xp.sum(hits*bits, axis=-1, dtype=xp.uint64)


# Four warps/block. Each warp loads its row in two coalesced tiles. Ballots
# construct the result in registers without a [actions,states,states] tensor.
_SOURCE = r"""
extern "C" __global__ void interval_masks(const int* lo, const int* hi,
                                          unsigned long long* out, int m, int n) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= m) return;
    const int lane = threadIdx.x % 32, k = row*n + lane;
    const int a = lane < n ? lo[k] : 0, b = lane < n ? hi[k] : 0;
    const int c = lane+32 < n ? lo[k+32] : 0, d = lane+32 < n ? hi[k+32] : 0;
    unsigned long long value0 = 0, value1 = 0;
    for (int j = 0; j < n; ++j) {
        const int x = __shfl_sync(0xffffffffu, j < 32 ? a : c, j%32);
        const unsigned int u = __ballot_sync(0xffffffffu, lane < n && a <= x && x <= b);
        const unsigned int v = __ballot_sync(0xffffffffu, lane+32 < n && c <= x && x <= d);
        const unsigned long long mask = u | ((unsigned long long)v << 32);
        if (j == lane) value0 = mask;
        if (j == lane+32) value1 = mask;
    }
    if (lane < n) out[k] = value0;
    if (lane+32 < n) out[k+32] = value1;
}
"""


# For short rows, two or four independent rows share one physical warp.
# Inactive tail lanes still participate in every shuffle and ballot.
_TILED = r"""
extern "C" __global__ void tiled_masks(const int* lo, const int* hi,
                                        unsigned long long* out, int m, int n) {
    const int tile = n <= 8 ? 8 : n <= 16 ? 16 : 32;
    const int lane = threadIdx.x % 32, local = lane % tile, start = lane - local;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / tile;
    const int k = row*n + local;
    const bool live = row < m && local < n;
    const int a = live ? lo[k] : 0, b = live ? hi[k] : 0;
    unsigned int result = 0;
    const unsigned int valid = 0xffffffffu >> (32-tile);
    for (int j = 0; j < n; ++j) {
        const int x = __shfl_sync(0xffffffffu, a, start+j);
        const unsigned int votes = __ballot_sync(0xffffffffu, live && a <= x && x <= b);
        if (j == local) result = (votes >> start) & valid;
    }
    if (live) out[k] = result;
}
"""


def cuda_masks(lo, hi, *, tiled=False):
    """On-device path. Use bounds() before transfer. No implicit copies."""
    import cupy as cp
    if (lo.shape != hi.shape or lo.ndim != 2 or not 1 <= lo.shape[1] <= 64
            or not 1 <= lo.shape[0] <= 4096 or cp.cuda.runtime.is_hip or
            any(not isinstance(a, cp.ndarray) or a.dtype != cp.int32 or
                not a.flags.c_contiguous or a.device.id != cp.cuda.Device().id for a in (lo, hi))):
        raise ValueError("expected contiguous int32 buffers on the current CUDA device")
    m, n = lo.shape
    out = cp.empty((m, n), dtype=cp.uint64)
    if type(tiled) is not bool or (tiled and n > 32):
        raise ValueError("tiled schedule requires 1..32 states")
    tile = (8 if n <= 8 else 16 if n <= 16 else 32) if tiled else 32
    _kernel(cp.cuda.Device().id, tiled)(((m*tile+127)//128,), (128,),
                                        (lo, hi, out, np.int32(m), np.int32(n)))
    return out


@lru_cache(maxsize=16)
def _kernel(device, tiled=False):
    import cupy as cp
    if tiled:
        return cp.RawKernel(_TILED, 'tiled_masks')
    return cp.RawKernel(_SOURCE, 'interval_masks')


def _maximal(masks):
    keep = []
    for m in sorted(set(masks), key=lambda x: (-x.bit_count(), x)):
        if m.bit_count() <= 1:
            break
        if not any(m & k == m for k in keep):
            keep.append(m)
    return tuple(keep)


class _Limit(Exception):
    pass


def solve(lower, upper, costs, *, depth=3, budget=250000, backend="numpy", indexed=False):
    """Minimize worst total integer cost within depth. Budget counts action visits.

    Set indexed=True to accelerate terminal searches. A trusted callable
    backend receives validated int32 arrays and returns endpoint masks in
    the same format as broadcast_masks. Use only a verified implementation.
    Each reading may be any real point in its interval, independently per probe.
    A maximal overlap occurs at a left endpoint. A valid policy on a superset
    works on every subset, so retain only inclusion-maximal nontrivial sets.
    """
    lo, hi = bounds(lower, upper)
    m, n = lo.shape
    if (len(costs) != m or any(type(c) is not int or c <= 0 for c in costs)
            or type(depth) is not int or not 0 <= depth <= 8 or type(budget) is not int or budget < 1):
        raise ValueError("invalid costs, depth or search budget")
    if type(indexed) is not bool:
        raise ValueError('indexed must be boolean')
    if callable(backend):
        masks = backend(lo, hi)
        if not isinstance(masks, np.ndarray) or masks.shape != lo.shape or masks.dtype != np.uint64:
            raise ValueError("invalid backend mask shape or dtype")
    elif backend in ('cuda', 'cuda_tiled'):
        import cupy as cp
        masks = cp.asnumpy(cuda_masks(cp.asarray(lo), cp.asarray(hi), tiled=backend == 'cuda_tiled'))
    elif backend == 'numpy':
        masks = broadcast_masks(lo, hi)
    else:
        raise ValueError("unsupported backend")
    groups = [_maximal(row) for row in masks.tolist()]
    order = sorted(range(m), key=lambda a: (costs[a], a))
    visits = 0
    prices = [costs[a] for a in order]
    # Each bit denotes an action rank in (price, id) order. A set of live
    # states can be identified in one shot exactly when an action separates
    # every live pair. Construct this index lazily for states actually visited.
    @lru_cache(maxsize=64)
    def pair_bits(i):
        lhs = lo[:, i, None] <= hi
        rhs = lo <= hi[:, i, None]
        packed = np.packbits((lhs & rhs)[order, :].T, axis=1, bitorder='little')
        return [int.from_bytes(row.tobytes(), 'little') for row in packed]

    @lru_cache(maxsize=None)
    def first_separator(live):
        choices = (1 << m)-1
        while live & (live-1):
            first = live & -live
            live ^= first
            forbidden = pair_bits(first.bit_length()-1)
            others = live
            while others:
                bit = others & -others
                choices &= ~forbidden[bit.bit_length()-1]
                if not choices:
                    return m
                others ^= bit
        return (choices & -choices).bit_length()-1


    @lru_cache(maxsize=None)
    def optimize(live, left):
        nonlocal visits
        if live.bit_count() <= 1:
            return 0, None
        if not left:
            return math.inf, None
        best, node = math.inf, None
        for rank, a in enumerate(order):
            visits += 1
            if visits > budget:
                raise _Limit
            if costs[a] >= best:
                break
            if indexed and (left == 1 or costs[a]+prices[0] >= best):
                # No multi-step continuation can improve the incumbent.
                # Preserve the baseline's action-visit budget and tie order
                # even though we skip the intervening comparisons.
                direct = first_separator(live)
                cutoff = bisect_left(prices, best, lo=rank)
                last = min(direct, cutoff, m-1)
                visits += last-rank
                if visits > budget:
                    raise _Limit
                if direct < cutoff:
                    return prices[direct], dict(action=order[direct], branches=[])
                break
            subsets = _maximal(s & live for s in groups[a])
            if not subsets:
                best, node = costs[a], dict(action=a, branches=[])
                break
            if live in subsets or left == 1 or costs[a]+costs[order[0]] >= best:
                continue
            worst, branches = 0, []
            for group in subsets:
                price, policy = optimize(group, left-1)
                worst = max(worst, price)
                if costs[a]+worst >= best:
                    break
                branches.append(dict(mask=group, policy=policy))
            else:
                best, node = costs[a]+worst, dict(action=a, branches=branches)
        return best, node

    try:
        cost, policy = optimize((1 << n)-1, depth)
    except _Limit:
        return dict(status="unresolved", visits=budget, cost=None, policy=None)
    if cost == math.inf:
        return dict(status="infeasible_at_depth", visits=visits, cost=None, policy=None)
    return dict(status="solved", visits=visits, cost=cost, policy=policy)


def choose(node, live):
    """Route a non-empty observed subset to a covering continuation."""
    if type(live) is not int or live <= 0:
        raise ValueError("reading outside model")
    if live.bit_count() == 1:
        return None
    for b in node['branches']:
        if live & b['mask'] == live:
            return b['policy']
    raise ValueError("uncovered observation")


def replay(lower, upper, costs, policy, *, depth):
    """Independently verify feasibility and upper cost on all real response cells."""
    lo, hi = (a.tolist() for a in bounds(lower, upper))
    if (len(costs) != len(lo) or any(type(c) is not int or c <= 0 for c in costs)
            or type(depth) is not int or not 0 <= depth <= 8):
        raise ValueError("invalid costs or depth")
    cells = 0

    def visit(live, node, left):
        nonlocal cells
        if len(live) == 1:
            return 0, 0
        if left <= 0 or not isinstance(node, dict):
            raise ValueError("unresolved state")
        a = node['action']
        if type(a) is not int or not 0 <= a < len(lo):
            raise ValueError("unknown probe")
        edges = sorted({row[i] for row in (lo[a], hi[a]) for i in live})
        points = [2*x for x in edges]+[x+y for x, y in zip(edges, edges[1:])]
        cells += len(points)
        children = {tuple(i for i in live if 2*lo[a][i] <= x <= 2*hi[a][i]) for x in points}
        price, steps = 0, 0
        for group in children:
            if len(group) > 1:
                child = choose(node, sum(1 << i for i in group))
                c, d = visit(group, child, left-1)
                price, steps = max(price, c), max(steps, d)
        return costs[a]+price, steps+1

    cost, readings = visit(tuple(range(len(lo[0]))), policy, depth)
    return dict(cost=cost, readings=readings, cells=cells)
