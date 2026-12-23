"""Large finite experiment designs with bounded search and independent replay."""
from functools import lru_cache
import numpy as np
from .interval_policy import solve, choose


def inputs(lower, upper, prices, depth, *, max_states=1024):
    lo, hi = np.asarray(lower), np.asarray(upper)
    if (lo.ndim != 2 or lo.shape != hi.shape or not 1 <= lo.shape[0] <= 4096
            or not 1 <= lo.shape[1] <= max_states or len(prices) != len(lo)
            or any(q.dtype.kind not in 'iu' or int(q.min()) < -2**31 or int(q.max()) >= 2**31
                   for q in (lo, hi)) or np.any(lo > hi)
            or type(depth) is not int or not 1 <= depth <= 32
            or any(type(c) is not int or c <= 0 for c in prices)):
        raise ValueError('invalid finite experiment')
    return lo, hi


def overlaps(a, b, states):
    """Sweep closed intervals. Entries at a touching endpoint precede exits."""
    active, sets = 0, []
    events = [(int(a[i]), 0, i) for i in states]+[(int(b[i]), 1, i) for i in states]
    added = False
    for _, end, i in sorted(events):
        if end:
            if added and active.bit_count() > 1:
                sets.append(active)
            active ^= 1 << i
            added = False
        else:
            active |= 1 << i
            added = True
    # Maxima at transitions from starts to ends cannot contain one another.
    return tuple(sets)


def members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def remap(node, states):
    if node is None:
        return None
    return dict(action=node['action'], branches=[
        dict(mask=sum(1 << states[j] for j in members(b['mask'])),
             policy=remap(b['policy'], states)) for b in node['branches']])


def check(lower, upper, prices, plan, *, depth):
    """Independently enumerate endpoints and open cells, following actual live sets."""
    lo, hi = inputs(lower, upper, prices, depth)
    cells = 0
    cache = {}

    def visit(node, states, left):
        nonlocal cells
        if len(states) <= 1:
            return 0
        key = id(node), states, left
        if key in cache:
            return cache[key]
        if not left or not isinstance(node, dict):
            raise ValueError('missing continuation')
        action = node.get('action')
        if type(action) is not int or not 0 <= action < len(prices):
            raise ValueError('invalid experiment')
        edges = sorted({int(row[i]) for row in (lo[action], hi[action]) for i in states})
        points = [2*x for x in edges]+[x+y for x, y in zip(edges, edges[1:])]
        cells += len(points)
        worst = 0
        a, b = [row[list(states)].astype(np.int64)*2 for row in (lo[action], hi[action])]
        for x in points:
            indices = np.flatnonzero((a <= x) & (x <= b))
            if len(indices) <= 1:
                continue
            child = tuple(states[i] for i in indices)
            mask = sum(1 << j for j in child)
            worst = max(worst, visit(choose(node, mask), child, left-1))
        cache[key] = prices[action]+worst
        return cache[key]

    cost = visit(plan, tuple(range(lo.shape[1])), depth)
    return dict(cost=cost, cells=cells)


def plan(lower, upper, prices, *, depth=12, budget=250000, alternatives=3, leaf=32):
    """Split large sets, then use the exact indexed planner on small leaves.

    Returns a feasible upper bound only. A failed heuristic or budget exhaustion
    cannot establish impossibility. Budget includes action scans in both stages.
    """
    lo, hi = inputs(lower, upper, prices, depth)
    if (type(budget) is not int or budget <= 0 or type(leaf) is not int or not 2 <= leaf <= 64
            or type(alternatives) is not int or not 1 <= alternatives <= 32):
        raise ValueError('invalid search limits')
    remaining = budget

    @lru_cache(maxsize=8192)
    def split(mask, left):
        nonlocal remaining
        states = list(members(mask))
        if len(states) == 1:
            return 0, None
        if not left or remaining == 0:
            return None
        if len(states) <= leaf and left <= 8:
            r = solve(lo[:, states], hi[:, states], prices, depth=left,
                      indexed=True, budget=remaining)
            remaining -= r['visits']
            if r['status'] != 'solved':
                return None
            return r['cost'], remap(r['policy'], states)
        options = []
        for j, c in enumerate(prices):
            if not remaining:
                break
            remaining -= 1
            subsets = overlaps(lo[j], hi[j], states)
            worst = max(map(int.bit_count, subsets), default=1)
            if worst < len(states):
                options.append((c/(len(states)-worst), worst, j, subsets))
                if len(options) > alternatives:
                    options.remove(max(options))
        for _, _, j, subsets in sorted(options):
            branches, worst = [], 0
            for group in sorted(subsets, key=int.bit_count, reverse=True):
                child = split(group, left-1)
                if child is None:
                    break
                worst = max(worst, child[0])
                branches.append(dict(mask=group, policy=child[1]))
            else:
                return prices[j]+worst, dict(action=j, branches=branches)
        return None

    result = split((1 << lo.shape[1])-1, depth)
    if result is None:
        return dict(status='unresolved', cost=None, visits=budget-remaining, policy=None)
    cost, policy = result
    verified = check(lo, hi, prices, policy, depth=depth)
    if verified['cost'] > cost:
        raise ArithmeticError('cost underestimated')
    return dict(status='feasible', cost=verified['cost'], visits=budget-remaining,
                cells=verified['cells'], policy=policy)
