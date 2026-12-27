"""Exact bounded block-pattern row/column synthesis for ancilla-free CX maps.

This module is intentionally an independent synthesis family beside pivot-order
elimination. Equal nonzero signatures on a column block cancel in a single
row addition. The first pass reduces the arbitrary invertible map to upper
triangular form; the transpose pass reduces its transpose to identity while
preserving triangularity. Transposition and inversion give four dual forms.
No approximation, ancilla, zero-input or measurement premise is used.
"""
from random import Random

from .axiom_ir_linear_network import matrix, transpose, inverse, commute_cancel


def _forward(rows, block, rng, *, triangular=False, representative="first"):
    n = len(rows)
    m = list(rows)
    ops = []

    def cx(a, b):
        if a == b:
            raise ValueError("self-add")
        m[b] ^= m[a]
        ops.append(("CX", a, b))

    for start in range(0, n, block):
        end = min(start + block, n)
        mask = ((1 << (end - start)) - 1) << start
        groups = {}
        for i in range(start, n):
            pattern = m[i] & mask
            if pattern:
                groups.setdefault(pattern, []).append(i)
        for group in groups.values():
            if len(group) < 2:
                continue
            if triangular or representative == "first":
                a = group[0]
            elif representative == "light":
                a = min(group, key=lambda x: (m[x].bit_count(),x))
            elif representative == "lookahead":
                a = min(group, key=lambda x:(sum((m[y]^m[x]).bit_count() for y in group if y!=x)+m[x].bit_count(),rng.random()))
            elif representative == "random":
                a = rng.choice(group)
            else:
                raise ValueError("representative")
            for b in group:
                if b != a:
                    cx(a,b)
        for j in range(start,end):
            choices = [i for i in range(j,n) if m[i] >> j & 1]
            if not choices:
                raise ValueError("singular")
            if triangular:
                if j not in choices:
                    raise ValueError("triangular invariant")
                a = j
            elif representative == "first":
                a = choices[0]
            elif representative == "light":
                a=min(choices,key=lambda i:(m[i].bit_count()+3*(i!=j),i))
            elif representative == "lookahead":
                a=min(choices,key=lambda i:(sum((m[y]^m[i]).bit_count()-m[y].bit_count() for y in choices if y!=i)+3*(i!=j),rng.random()))
            else:
                a = rng.choice(choices)
            if a != j:
                cx(a,j);cx(j,a);cx(a,j)
            for i in range(j+1,n):
                if m[i]>>j&1:
                    cx(j,i)
    if any((row & ((1 << i)-1)) != 0 or not row>>i&1 for i,row in enumerate(m)):
        raise ValueError("upper triangular invariant")
    if triangular and m != [1 << i for i in range(n)]:
        raise ValueError("triangular restore")
    return tuple(m),tuple(ops)


def block_network(rows, block, *, seed=0, representative="lookahead"):
    """Build the exact map, first in the second-pass transposed order.

    If A M = U and B U^T = I, then M = A^-1 B^-T. CX is self-inverse.
    Hence first emit the second pass with every pair transposed (same order),
    then the first pass in reversed order.
    """
    n = len(rows)
    if not 1<=n<=24 or not 1<=block<=min(n,8):
        raise ValueError("bounds")
    if any(type(x) is not int or not 0<x<1<<n for x in rows):
        raise ValueError("row")
    if representative not in ("first","light","lookahead","random"):
        raise ValueError("representative")
    rng=Random(seed)
    upper,a=_forward(rows,block,rng,representative=representative)
    _,b=_forward(transpose(upper),block,rng,triangular=True)
    ops=tuple((op,j,i) for op,i,j in b)+a[::-1]
    if matrix(ops,n)!=tuple(rows):
        raise ValueError("block synthesis mismatch")
    return ops


def search(gates,width,offset=0,*,seed=0,trials=8,min_run=3,permute=False):
    """Preserve the exact source sequence unless a shorter valid map is found.

    Gate support compression is a coordinate relabel, not hidden ancilla.
    Search is bounded by the active subset and explicitly counted candidates.
    """
    if type(width) is not int or not 1<=width<=24 or type(offset) is not int or offset<0 or type(trials) is not int or not 1<=trials<=64:
        raise ValueError("bounds")
    orig=tuple(map(tuple,gates))
    source=matrix(orig,width,offset)
    active=sorted({q for g in orig for q in g[1:]})
    n=len(active)
    if len(orig)<min_run or n<2:
        return orig,{"attempts":0,"source":len(orig),"selected":len(orig)}
    lookup={w:i for i,w in enumerate(active)}
    local=tuple((op,lookup[a],lookup[b]) for op,a,b in orig)
    rows=matrix(local,n)
    families=((rows,False,False),(transpose(rows),True,False),(inverse(rows),False,True),(transpose(inverse(rows)),True,True))
    rng=Random(seed);best=orig;winner=None;attempts=0
    for degree in range(1,min(6,n)+1):
        for m,tr,iv in families:
            for t in range(trials):
                representative=("first","light","lookahead","random")[t%4]
                trial_seed=rng.randrange(1<<32)
                # The same permutation of rows/columns is only a synthesis
                # coordinate change. Undo it on the gate labels; hardware
                # needs neither swaps nor a free wire.
                order=list(range(n))
                if permute and t>=1:
                    if t==1:order.reverse()
                    else:Random(trial_seed).shuffle(order)
                perm=tuple(sum(((m[old]>>col)&1)<<i for i,col in enumerate(order)) for old in order)
                g=block_network(perm,degree,seed=trial_seed,representative=representative)
                g=tuple((op,order[a],order[b]) for op,a,b in g)
                if tr:g=tuple((op,b,a) for op,a,b in reversed(g))
                if iv:g=g[::-1]
                attempts+=1
                if len(g)<len(best):
                    p=tuple((op,active[a],active[b]) for op,a,b in g)
                    if matrix(p,width,offset)!=source:
                        raise ValueError("dual mismatch")
                    best=p;winner={"block":degree,"transpose":tr,"inverse":iv,"representative":representative,"seed":trial_seed,"coordinate_order":order}
    return best,{"attempts":attempts,"source":len(orig),"selected":len(best),"winner":winner}


def optimize_block(gates,n,*,seed=0,trials=8,permute=False):
    """Strictly monotone resynthesis of maximal independent-bank CX regions."""
    if type(n) is not int or not 1<=n<=24:
        raise ValueError("bounds")
    out=[];banks=[[],[],[]];stats=[]
    def flush():
        for i,g in enumerate(banks):
            if g:
                p,r=search(g,n,i*n,seed=seed+3*len(stats)+i,trials=trials,permute=permute)
                out.extend(p);stats.append({"bank":i,**r});g.clear()
    for gate in gates:
        g=tuple(gate)
        if not g or g[0] not in ("CX","CCX") or len(g)!=(3 if g[0]=="CX" else 4) or any(type(q) is not int or not 0<=q<3*n for q in g[1:]) or len(set(g[1:]))!=len(g[1:]):
            raise ValueError("gate range or arity")
        if g[0]=="CX":
            if g[1]//n!=g[2]//n:raise ValueError("cross bank")
            banks[g[1]//n].append(g)
        else:
            flush();out.append(g)
    flush();h,removed=commute_cancel(out)
    return h,{"regions":stats,"attempts":sum(r["attempts"] for r in stats),"commute_canceled":removed,"seed":seed,"trials_per_family":trials,"permute":permute}
