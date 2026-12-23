"""Finite two-measurement identification with bounded error and optional CUDA.

Each row represents one action. Values are signed integer predictions.
Radii are symmetric, common across states for each action. Observations
are assumed to have independent, adversarial errors inside closed intervals.
"""
from collections import defaultdict

import numpy as np

from .discrimination import scores, _array


def maximal_groups(row, radius):
    """Sweep sorted predictions. Every maximal overlap has a leftmost centre."""
    order = sorted(range(len(row)), key=row.__getitem__)
    end = last = 0
    for start, k in enumerate(order):
        while end < len(row) and int(row[order[end]]) - int(row[k]) <= 2*int(radius):
            end += 1
        # The same endpoint as before yields a contained set. With a
        # later endpoint, no earlier window contains the new right edge.
        if end > last:
            yield tuple(sorted(order[start:end]))
            last = end


def solve_two(predictions, radii, *, plan="numpy"):
    """Find all first actions admitting guaranteed identification in two reads.

    Pack subproblems of equal width to avoid one launch per branch. The
    output includes an obstruction for each impossible first action.
    No expected-value objective or prior over hidden states is used.
    """
    t = _array(predictions, 2, -(2**31), 2**31-1, np.int32)
    r = _array(radii, 1, 0, 2**31-1, np.uint32)
    m, n = t.shape
    if not 2 <= n <= 64 or m > 256 or len(r) != m:
        raise ValueError("use 2..64 hypotheses and up to 256 experiments")
    d = r * np.uint32(2)
    root = scores(t, d, plan=plan)
    groups = [tuple(g for g in maximal_groups(row, gap) if len(g) > 1)
              for row, gap in zip(t, r)]
    bins = defaultdict(list)
    for group in sorted({g for batch in groups for g in batch}):
        bins[len(group)].append(group)
    answer = {}
    calls, tested = 1, 0
    for size, family in sorted(bins.items()):
        chunk = min(65535//m, 2**20//(size*m))
        for lo in range(0, len(family), chunk):
            subset = family[lo:lo+chunk]
            # One contiguous row per (survivor set, second action).
            data = t.T[np.asarray(subset)].transpose(0, 2, 1).reshape(-1, size)
            trials = scores(data, np.tile(d, len(subset)), plan=plan)
            calls += 1
            tested += len(trials)
            for i, group in enumerate(subset):
                # The first experiment cannot separate its own overlap.
                good = [j for j, score in enumerate(trials[i*m:(i+1)*m]) if score[0] == 1]
                answer[group] = good[0] if good else None
    blocked, valid = {}, []
    for i, batch in enumerate(groups):
        failed = next((g for g in batch if answer[g] is None), None)
        if failed is None:
            valid.append(i)
        else:
            blocked[str(i)] = list(failed)
    first = min(valid, key=lambda i: (root[i], i), default=None)
    branches = [] if first is None else [
        {"live": list(g), "second": answer[g]} for g in groups[first]]
    return dict(first=first, branches=branches, valid_first=valid, blocked=blocked,
                score_batches=calls, distinct_groups=len(answer), second_scores=tested)


def next_action(policy, live):
    """Consume only the compatible state indices after the first observation."""
    if policy["first"] is None or not live:
        raise ValueError("no guaranteed policy or inconsistent measurement")
    if len(live) == 1:
        return None
    for branch in policy["branches"]:
        if set(live) <= set(branch["live"]):
            return branch["second"]
    raise ValueError("the survivors contradict this experiment")
