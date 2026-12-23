"""Plan for a bounded range of answers when unique identification is impossible."""
from functools import lru_cache
import numpy as np
from .hierarchical_design import inputs, members, overlaps
from .interval_policy import choose


def _problem(lower, upper, prices, targets, depth):
    lo, hi = inputs(lower, upper, prices, depth, max_states=4096)
    t = np.asarray(targets)
    if (t.shape != (lo.shape[1], 2) or t.dtype.kind not in 'iu'
            or int(t.min()) < -2**31 or int(t.max()) >= 2**31 or (t[:, 0] > t[:, 1]).any()):
        raise ValueError('one ordered integer target interval per state')
    return lo, hi, t.astype(np.int64)


def _range(t, states):
    return int(t[states, 0].min()), int(t[states, 1].max())


def diameter_floor(lo, hi, t):
    """Minimum worst diameter with unlimited observations in the box model.

    Two states can coexist iff their intervals intersect in every action.
    Only the pair contributing the two extremes of the hull matters. A state
    paired with itself accounts for uncertainty inside a single state.
    """
    n = len(t)
    best = -1
    # Keep temporary storage linear in the number of expanded worlds.
    for start in range(0,n,128):
        end=min(start+128,n)
        compatible=np.ones((end-start,n),dtype=bool)
        for left,right in zip(lo,hi):
            compatible &= left[start:end,None]<=right[None,:]
            compatible &= right[start:end,None]>=left[None,:]
        d=np.where(compatible,t[start:end,1,None]-t[None,:,0],-1)
        u,v=map(int,np.unravel_index(d.argmax(),d.shape))
        if d[u,v]>best:
            best,i,j=int(d[u,v]),start+u,v
    return dict(diameter=best, pair=[i, j],
                readings=np.maximum(lo[:, i], lo[:, j]).tolist())


def replay(lower, upper, prices, targets, policy, *, depth, tolerance):
    """Verify all reachable real observations using independent endpoint cells."""
    lo, hi, t = _problem(lower, upper, prices, targets, depth)
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError('invalid tolerance')
    memo = {}
    cells = 0

    def visit(node, live, left):
        nonlocal cells
        key = (id(node), live, left)
        if key in memo:
            return memo[key]
        states = list(members(live))
        a, b = _range(t, states)
        if b-a <= tolerance:
            return 0, b-a, 0
        if not left or not isinstance(node, dict):
            raise ValueError('unresolved answer')
        j = node.get('action')
        if type(j) is not int or not 0 <= j < len(prices):
            raise ValueError('invalid action')
        low, high = (v[j, states].astype(np.int64) for v in (lo, hi))
        edges = np.unique(np.concatenate([low, high]))
        points = np.r_[edges*2, edges[1:]+edges[:-1]]
        cells += len(points)
        groups = set()
        for start in range(0,len(points),128):
            block=points[start:start+128,None]
            mask=(2*low<=block) & (block<=2*high)
            groups.update(int.from_bytes(row.tobytes(),'little')
                          for row in np.packbits(mask,axis=1,bitorder='little'))
        costs, widths, levels = [], [], []
        for bits in groups:
            if not bits:
                continue
            group = [states[i] for i in members(bits)]
            x, y = _range(t, group)
            if y-x <= tolerance:
                cost, width, level = 0, y-x, 0
            else:
                child = sum(1 << i for i in group)
                cost, width, level = visit(choose(node, child), child, left-1)
            costs.append(cost)
            widths.append(width)
            levels.append(level)
        memo[key] = prices[j]+max(costs), max(widths), 1+max(levels)
        return memo[key]

    cost, diameter, readings = visit(policy, (1 << len(t))-1, depth)
    return dict(cost=cost, diameter=diameter, readings=readings, cells=cells)


def plan(lower, upper, prices, targets, *, depth=4, tolerance=None, budget=20000):
    """Bounded search for a sufficient policy. Never infer impossibility from timeout."""
    lo, hi, t = _problem(lower, upper, prices, targets, depth)
    if type(budget) is not int or budget < 1:
        raise ValueError('invalid action budget')
    limit = diameter_floor(lo, hi, t)
    if tolerance is None:
        tolerance = limit['diameter']
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError('invalid tolerance')
    info = dict(floor=limit, tolerance=tolerance, visits=0, policy=None)
    if tolerance < limit['diameter']:
        return dict(**info, status='impossible_in_box_model')

    @lru_cache(maxsize=16384)
    def span(mask):
        a, b = _range(t, list(members(mask)))
        return b-a

    @lru_cache(maxsize=8192)
    def split(mask, left):
        if span(mask) <= tolerance:
            return True, None
        if left <= 0:
            return False, None
        states = list(members(mask))
        choices = []
        for j, price in enumerate(prices):
            if info['visits'] >= budget:
                break
            info['visits'] += 1
            children = tuple(s for s in overlaps(lo[j], hi[j], states) if span(s)>tolerance)
            if not children:
                choices.append(((0, price, 0, 0), j, children))
            elif left > 1 and mask not in children:
                # A useful calibration may shrink only nuisance uncertainty.
                rank = (1, max(map(span, children)), max(map(int.bit_count, children)), price)
                choices.append((rank, j, children))
        for _, j, children in sorted(choices):
            branches = []
            for group in sorted(children, key=span, reverse=True):
                ok, child = split(group, left-1)
                if not ok:
                    break
                branches.append(dict(mask=group, policy=child))
            else:
                return True, dict(action=j, branches=branches)
        return False, None

    ok, policy = split((1 << len(t))-1, depth)
    if not ok:
        return dict(**info, status='unresolved')
    info['policy'] = policy
    report = replay(lo, hi, prices, t, policy, depth=depth, tolerance=tolerance)
    return dict(**info, status='feasible', checked=report)


def infer(lower, upper, prices, targets, result, observe, *, depth):
    """Follow a policy, returning the entire remaining target hull in input ticks."""
    lo, hi, t = _problem(lower, upper, prices, targets, depth)
    if result['status'] != 'feasible':
        raise ValueError('no policy')
    states, log, node = list(range(len(t))), [], result['policy']
    for _ in range(depth+1):
        a, b = _range(t, states)
        if b-a <= result['tolerance']:
            return dict(interval=[a, b], observations=log)
        if len(log) >= depth or not node:
            raise ValueError('incomplete policy')
        j = node['action']
        if type(j) is not int or not 0 <= j < len(prices):
            raise ValueError('bad action')
        value = observe(j)
        if type(value) is not int:
            raise ValueError('expected integer measurement ticks')
        log.append((j, value))
        states = [i for i in states if lo[j, i] <= value <= hi[j, i]]
        if not states:
            raise ValueError('measurement outside model')
        a, b = _range(t, states)
        if b-a > result['tolerance']:
            node = choose(node, sum(1 << i for i in states))
