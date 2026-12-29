"""Distance-qualified CSS shortening and physical check selection.

A Z measurement of coordinate q removes one X-stabilizer generator:
multiply all other X rows containing q by a chosen pivot containing q,
discard that pivot, and puncture q from Z rows. The transposed rule holds
for X measurement. Because X pivot anticommutes with Z_q, no Z stabilizer
can equal Z_q; the opposite rank is preserved. The resulting commuting
CSS code has n-1 data and the same k. Distance must be checked afresh.

The procedure is a finite geometry search seeded from the published
BB72 code. It does not claim a new code family or global optimum.
"""
from random import Random
from itertools import combinations
from .css_code_sector import rank
from .external_bicycle_qec import bb_reference
from .sparse_geometry_qec import independent_rows,span_basis,reduce_word,distance_certificate,exact_distance_through,css_from_rows,support

def _compact(m,q):
    return (m&((1<<q)-1))|((m>>(q+1))<<q)

def shorten(sx,sz,n,q,axis,pivot):
    """Exact one-qubit shortening relative to a physical Pauli measurement.

    The pivot is an actual supplied stabilizer row on the opposite axis;
    rows are redundant if desired. All zero rows and duplicates are removed.
    """
    if axis not in ("X","Z") or type(q) is not int or not 0<=q<n:raise ValueError("shorten parameters")
    u,v=(tuple(sx),tuple(sz)) if axis=="Z" else (tuple(sz),tuple(sx))
    if pivot not in u or not pivot>>q&1:raise ValueError("invalid anticommuting pivot")
    if any((a&b).bit_count()&1 for a in u for b in v):raise ValueError("noncommuting input")
    if any(type(x) is not int or not 0<x<1<<n for x in (*u,*v)):raise ValueError("row bounds")
    a=tuple(sorted(set(_compact(x^pivot if x>>q&1 else x,q) for x in u)-{0}))
    b=tuple(sorted(set(_compact(x,q) for x in v)-{0}))
    if any((x&y).bit_count()&1 for x in a for y in b):raise ArithmeticError("shortening broke CSS")
    if rank(a)!=rank(u)-1 or rank(b)!=rank(v):raise ArithmeticError("shortening rank")
    return (a,b) if axis=="Z" else (b,a)

def _quick_step(sx,sz,q,axis,pivot):
    u,v=(sx,sz) if axis=="Z" else (sz,sx)
    a=tuple(sorted(set(_compact(x^pivot if x>>q&1 else x,q) for x in u)-{0}))
    b=tuple(sorted(set(_compact(x,q) for x in v)-{0}))
    return (a,b) if axis=="Z" else (b,a)

def _weight_score(sx,sz,n):
    weights=[x.bit_count() for x in (*sx,*sz)]
    # Penalize high-degree check ancillas and expensive hook-producing rows.
    return (sum(w*w for w in weights)+3*max(weights)**2,total_weight(sx,sz),max(weights))

def total_weight(sx,sz):return sum(x.bit_count() for x in (*sx,*sz))

def geometry_trial(seed):
    """Deterministic random coordinate neighbourhood, greedy pivot selection."""
    _,sx,sz=bb_reference(72);active=list(range(72));rng=Random(seed);axes=["X"]*4+["Z"]*4;rng.shuffle(axes)
    history=[]
    for i,axis in enumerate(axes):
        n=len(active);candidates=[]
        for q in rng.sample(range(n),min(8,n)):
            u=sx if axis=="Z" else sz
            for pivot in u:
                if not pivot>>q&1:continue
                a,b=_quick_step(sx,sz,q,axis,pivot)
                score=_weight_score(a,b,n-1)
                # Independent seeded perturbation permits non-greedy paths.
                candidates.append((score[0]+rng.randrange(0,20),score[1:],q,pivot,a,b))
        if not candidates:raise ValueError("no shortening pivot")
        _,_,q,pivot,a,b=min(candidates)
        # Validate chosen step independently, not all score-only proposals.
        checked=shorten(sx,sz,n,q,axis,pivot)
        if checked!=(a,b):raise ArithmeticError("pivot replay")
        history.append({"axis":axis,"q":q,"original_q":active[q],"pivot":pivot})
        del active[q];sx,sz=a,b
    if len(active)!=64 or rank(sx)!=26 or rank(sz)!=26:raise ArithmeticError("target rank")
    return sx,sz,tuple(history),tuple(active)

def select_rows(rows,n=64,keep=30):
    """Minimum-weight independent pool plus deterministic redundant coverage.

    Pool expands each explicit row by pair XORs only if no heavier than
    the current maximum. All selected rows are certified in original span.
    """
    if keep<rank(rows):raise ValueError("insufficient check budget")
    weight=max(x.bit_count() for x in rows)
    pool=set(rows)
    pool.update(a^b for a,b in combinations(rows,2) if 0<(a^b).bit_count()<=weight)
    basis=independent_rows(tuple(pool))
    if len(basis)!=rank(rows):raise ArithmeticError("pool rank")
    chosen=set(basis);coverage=[0]*n
    for m in chosen:
        for q in support(m):coverage[q]+=1
    while len(chosen)<keep:
        if not pool-chosen:raise ValueError("insufficient redundant checks")
        def key(m):
            # Cost + coverage imbalance, both evaluated before noisy shots.
            return (2*m.bit_count()+sum(2*coverage[q]+1 for q in support(m)),m.bit_count(),m)
        m=min(pool-chosen,key=key);chosen.add(m)
        for q in support(m):coverage[q]+=1
    b=span_basis(rows)
    if any(reduce_word(m,b) for m in chosen):raise ArithmeticError("selected outside stabilizer span")
    return tuple(sorted(chosen)),tuple(coverage)

def distance_screen(sx,sz):
    return distance_certificate(sx,sz,64,2),distance_certificate(sz,sx,64,2)

def score_geometry(x,z,xc,zc):
    """Resource score for fixed 60-check budget."""
    weights=[m.bit_count() for m in (*x,*z)]
    local=max(a+b for a,b in zip(xc,zc))
    return (max(max(weights),local), sum(weights), max(weights),sum((a+b)**2 for a,b in zip(xc,zc)))

def full_distance(sx,sz):
    return exact_distance_through(sx,sz,64,6),exact_distance_through(sz,sx,64,6)
