"""Bounded research probe, not a production optimizer or Lean proof.

All coefficient identities are over Z, hence valid over commutative rings.
Search is deterministic and uses no neural model or seeded decomposition.
"""
from itertools import product
import json
from math import prod


def tensor(terms, dims):
    return tuple(sum(u[i]*v[j]*w[k] for u,v,w in terms)
                 for i,j,k in product(*(range(d) for d in dims)))


def matmul_target():
    return tuple(int(i//2 == k//2 and j%2 == k%2 and i%2 == j//2)
                 for i,j,k in product(range(4), repeat=3))


def strassen():
    # Row-major inputs/outputs: a,b,c,d and e,f,g,h.
    return (
        ((1,0,0,1),(1,0,0,1),(1,0,0,1)),
        ((0,0,1,1),(1,0,0,0),(0,0,1,-1)),
        ((1,0,0,0),(0,1,0,-1),(0,1,0,1)),
        ((0,0,0,1),(-1,0,1,0),(1,0,1,0)),
        ((1,1,0,0),(0,0,0,1),(-1,1,0,0)),
        ((-1,0,1,0),(1,1,0,0),(0,0,0,1)),
        ((0,1,0,-1),(0,0,1,1),(1,0,0,0)),
    )


def convolution_target():
    return tuple(int(i+j == k) for i,j,k in product(range(2),range(2),range(3)))


def vectors(n, normalized=False):
    for v in product((-1,0,1), repeat=n):
        if any(v) and (not normalized or next(x for x in v if x) == 1):
            yield v


def discover_convolution(max_pairs=173056):
    # Absorb the signs of u and v into w, avoiding duplicate rank-one tensors.
    dims = (2,2,3)
    target = convolution_target()
    terms = list(product(vectors(2, True), vectors(2, True), vectors(3)))
    candidates = {tensor((t,), dims): t for t in terms}
    if len(candidates) != len(terms):
        raise RuntimeError('unexpected duplicate candidate')
    pairs = 0
    for a, ta in candidates.items():
        for b, tb in candidates.items():
            if pairs == max_pairs:
                raise RuntimeError('search budget exhausted; no infeasibility claim')
            pairs += 1
            residual = tuple(t-x-y for t,x,y in zip(target,a,b))
            if residual in candidates:
                return (ta,tb,candidates[residual]), len(candidates), pairs
    raise RuntimeError('no witness in the bounded dictionary')


def mutation_checks(terms, dims, expected):
    count = 0
    for t, term in enumerate(terms):
        for axis, vec in enumerate(term):
            for i in range(len(vec)):
                changed = [[list(v) for v in item] for item in terms]
                changed[t][axis][i] += 1
                if tensor(changed, dims) == expected:
                    raise RuntimeError('corrupted certificate accepted')
                count += 1
    return count


def addition_count(terms, dims):
    # +/-1 linear forms: count binary sums/subtractions; sign flips free.
    return (sum(max(0,sum(x!=0 for x in v)-1) for t in terms for v in t[:2])
            + sum(max(0,sum(t[2][k]!=0 for t in terms)-1) for k in range(dims[2])))


def run():
    s = strassen()
    mm = matmul_target()
    if tensor(s,(4,4,4)) != mm:
        raise RuntimeError('Strassen certificate mismatch')
    c, candidates, pairs = discover_convolution()
    cv = convolution_target()
    if tensor(c,(2,2,3)) != cv:
        raise RuntimeError('convolution certificate mismatch')
    # Output flattening has three independent rows: columns (0,0),(0,1),(1,1)
    # give the identity minor, proving any rank-one sum needs at least 3 terms.
    minor = [[cv[(i*2+j)*3+k] for i,j in ((0,0),(0,1),(1,1))]
             for k in range(3)]
    if minor != [[1,0,0],[0,1,0],[0,0,1]]:
        raise RuntimeError('rank lower-bound certificate mismatch')
    # Negative control: fail distinctly when the bounded search cannot run.
    try:
        discover_convolution(0)
    except RuntimeError as exc:
        if 'budget exhausted' not in str(exc):
            raise
    else:
        raise RuntimeError('zero search budget accepted')
    return {
        'strassen': {'terms': len(s), 'standard_terms': 8, 'coefficients_checked': prod((4,4,4)),
                     'additions': addition_count(s,(4,4,4)), 'standard_additions': 4,
                     'corruptions_rejected': mutation_checks(s,(4,4,4),mm)},
        'convolution': {'terms': len(c), 'standard_terms': 4, 'coefficients_checked': prod((2,2,3)),
                        'rank_lower_bound': 3, 'candidate_dictionary': candidates, 'pairs_examined': pairs,
                        'additions': addition_count(c,(2,2,3)), 'standard_additions': 1,
                        'corruptions_rejected': mutation_checks(c,(2,2,3),cv), 'certificate': c},
        'budget_exhaustion_control': 'passed',
        'scope': 'exact finite coefficient identities; no timing, general tensor rank or Lean claim',
    }


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
