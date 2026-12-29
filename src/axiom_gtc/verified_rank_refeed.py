"""Finite exact nonlinear tensor-support refinement; no global optimality claim.

A proposed replacement is accepted only if it represents the independently
computed field multiplication on every basis pair and uses strictly fewer
rank-one products (one CCX per emitted product). The incumbent remains frozen.
"""
import random
from collections import Counter

from .omega_tower_field import tensor, MOD
from .r46_projected_tensor import control_rows
from .r45_projective import frame, _linear


class Basis:
    def __init__(self):
        self.rows = {}

    def reduce(self, value):
        coords = 0
        for bit, (v, c) in self.rows.items():
            if value >> bit & 1:
                value ^= v
                coords ^= c
        return value, coords

    def add(self, value, coord=0):
        v, c = self.reduce(value)
        if not v:
            return False
        p = v.bit_length() - 1
        self.rows[p] = v, c ^ coord
        self.rows = dict(sorted(self.rows.items(), reverse=True))
        return True

    def __len__(self):
        return len(self.rows)


def outer(a, b, d):
    return sum((b << (i * d)) for i in range(d) if a >> i & 1)


def field_oracle(a, b, d):
    # Independent textbook convolution followed by polynomial long division.
    z = 0
    for i in range(d):
        for j in range(d):
            if (a >> i & 1) and (b >> j & 1):
                z ^= 1 << (i+j)
    while z.bit_length() > d:
        z ^= MOD[d] << (z.bit_length() - d - 1)
    return z


def verify(terms, d):
    if any(not (0 < a < 1<<d and 0 < b < 1<<d and 0 < c < 1<<d)
           for a,b,c in terms):
        return False
    for i in range(d):
        for j in range(d):
            z = 0
            for a,b,c in terms:
                if a >> i & 1 and b >> j & 1:
                    z ^= c
            if z != field_oracle(1<<i,1<<j,d):
                return False
    return True


def output_matrices(d):
    return tuple(sum(((field_oracle(1<<i,1<<j,d)>>k)&1) << (i*d+j)
                     for i in range(d) for j in range(d)) for k in range(d))


def nullspace(columns):
    B = Basis()
    vectors = []
    for i, v in enumerate(columns):
        residual, coord = B.reduce(v)
        if not residual:
            vectors.append(coord ^ (1<<i))
        else:
            B.add(v, 1<<i)
    return vectors


def synthesize(outputs, rows):
    B = Basis()
    for i, (_, _, v) in enumerate(rows):
        B.add(v, 1<<i)
    coeffs = [0]*len(rows)
    for k,out in enumerate(outputs):
        residual, c = B.reduce(out)
        if residual:
            return None
        while c:
            bit = c & -c
            coeffs[bit.bit_length()-1] ^= 1<<k
            c ^= bit
    return tuple((a,b,c) for (a,b,_),c in zip(rows,coeffs) if c)


def discover(incumbent, d, *, right_cap=1024, hyperplane_cap=2048, seed=4401):
    if not verify(incumbent,d):
        raise ValueError("incumbent failed independent field identity")
    if min(right_cap, hyperplane_cap) < 1:
        raise ValueError("positive finite bounds required")
    base = [(a,b,outer(a,b,d)) for a,b,c in incumbent]
    B = Basis()
    for _,_,v in base:
        B.add(v)
    outputs = output_matrices(d)
    E = Basis()
    for v in outputs:
        E.add(v)
    residual = [[B.reduce(1 << (i*d+j))[0] for j in range(d)] for i in range(d)]
    atoms = {v:(a,b,v) for a,b,v in base}
    complete = max_kernel = kernels = 0
    for a in range(1,1<<d):
        cols = [0]*d
        for i in range(d):
            if a>>i&1:
                cols = [x^y for x,y in zip(cols,residual[i])]
        K = nullspace(cols)
        max_kernel = max(max_kernel,len(K))
        if not K:
            continue
        kernels += 1
        if (1<<len(K))-1 <= right_cap:
            masks = [0]
            for k in K:
                masks += [k^x for x in masks]
            complete += 1
        else:
            masks = (K+[x^y for i,x in enumerate(K) for y in K[:i]])[:right_cap]
        for b in masks:
            if b:
                v = outer(a,b,d)
                if B.reduce(v)[0]:
                    raise AssertionError("invalid discovered rank-one atom")
                atoms[v] = (a,b,v)
    rows = list(atoms.values())
    Q = Basis()
    remainders = [E.reduce(v)[0] for _,_,v in rows]
    for v in remainders:
        Q.add(v,1<<len(Q))
    coords = [Q.reduce(v)[1] for v in remainders]
    qdim = len(Q)
    rng = random.Random(seed)
    total = (1<<qdim)-1
    if total <= hyperplane_cap:
        hs = list(range(1,total+1))
    else:
        hs = [1<<i for i in range(min(qdim,hyperplane_cap))]
        seen = set(hs)
        while len(hs) < hyperplane_cap:
            h = rng.randrange(1,total+1)
            if h not in seen:
                hs.append(h);seen.add(h)
    best = incumbent
    # In a frequently occurring direct-sum dependency structure, all exact
    # decompositions over the discovered support differ by one independent
    # output-word offset per nullspace vector. Disjoint supports make each
    # local modal coefficient an exact minimum; no output search is needed.
    seed_terms = synthesize(outputs,rows)
    if seed_terms is None:
        raise AssertionError("discovered support lost the output span")
    deps = nullspace([v for _,_,v in rows])
    used = 0
    disjoint = True
    for dep in deps:
        if used & dep:
            disjoint = False
        used |= dep
    if disjoint:
        coeff = {(a,b):c for a,b,c in seed_terms}
        words = [coeff.get((a,b),0) for a,b,v in rows]
        for dep in deps:
            group = [i for i in range(len(rows)) if dep>>i&1]
            mode = Counter(words[i] for i in group).most_common(1)[0][0]
            for i in group:
                words[i] ^= mode
        exact = tuple((a,b,c) for (a,b,_),c in zip(rows,words) if c)
        if not verify(exact,d):
            raise AssertionError("exact dependency minimization violated identity")
        if len(exact)<len(best):
            best=exact
    admissible = 0
    # Compare complete discovered support and each retained output-compatible
    # quotient hyperplane in both deterministic orderings.
    for h in [0]+hs:
        subset = [row for row,c in zip(rows,coords) if not ((h&c).bit_count()&1)]
        for order in (subset, subset[::-1]):
            cand = synthesize(outputs,order)
            if cand is not None:
                admissible += 1
                if len(cand) < len(best):
                    if not verify(cand,d):
                        raise AssertionError("candidate failed independent identity")
                    best = cand
    return best, dict(left_directions=(1<<d)-1, nonzero_right_kernels=kernels,
                      complete_right_kernels=complete,max_kernel_dim=max_kernel,
                      atoms=len(rows), incumbent_span_rank=len(B), output_rank=len(E),
                      quotient_dim=qdim, hyperplanes=len(hs), possible_hyperplanes=total,
                      disjoint_dependency_optimum=disjoint and complete==kernels, dependency_dimension=len(deps),
                      admissible_trials=admissible, search_trials=2*(1+len(hs)))


def refine(d, *, initial=None, max_rounds=8, **kwargs):
    if max_rounds < 1:
        raise ValueError("max_rounds must be positive")
    initial = tuple(tensor(d) if initial is None else initial)
    current = initial
    rounds = []
    for index in range(max_rounds):
        candidate,stats = discover(current,d,**kwargs)
        accepted = len(candidate)<len(current)
        rounds.append(dict(round=index+1,before=len(current),after=len(candidate),
                           accepted=accepted,independent_basis_pairs=d*d,**stats))
        if not accepted:
            break
        current = candidate
    return current, dict(degree=d, initial_terms=initial, final_terms=current, rounds=rounds,
                         plateau=not rounds[-1]["accepted"],
                         final_rank=len(current), initial_rank=len(initial),
                         limits="Fixed incumbent product span; exact left sweep; bounded right kernels and sampled quotient hyperplanes; greedy basis orderings; disjoint complete-support nullspace dependencies yield an exact minimum within that support. Not global optimum.")


def projector(terms):
    """Emit the same R46 runtime-mask projection, with explicitly supplied verified terms."""
    terms=tuple(terms)
    if not verify(terms,12):
        raise ValueError("projector terms failed exact multiplication check")

    def emit(builder,a,b,target,mask,helper):
        for branch in range(2):
            A=a[12*branch:12*branch+12]
            for u,v,c in terms:
                x,X=frame(u,A)
                fan=[target[j] for j in range(12) if c>>j&1]
                C=[('CX',(fan[0],z),()) for z in fan[1:]]
                Y=[('PCX',(b[i],helper),tuple(mask[j] for j in row))
                   for i,row in enumerate(control_rows(v,branch)) if row]
                yield from ((o,q,()) for o,q in _linear(X)); yield from Y; yield from C
                yield 'CCX',(x,helper,fan[0]),()
                yield from C[::-1]; yield from Y[::-1]; yield from ((o,q,()) for o,q in _linear(X[::-1]))
    return emit
