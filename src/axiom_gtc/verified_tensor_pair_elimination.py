"""Bounded exact pair elimination for binary symmetric third moments.

The underlying duplicate-and-destroy move is TODD (Heyfron & Campbell,
arXiv:1712.01557). This independent bitset implementation derives the
necessary and sufficient constraints by moving the pair difference to a
single coordinate; no external source code is copied.
"""
from collections import defaultdict,Counter
from .intrinsic_phase_rank import _odd_tensor,phase_moments,_coefficients,_even_parity_residual,stream_phase_signature,fast_phase_certificate
from .continuous_heisenberg import PhaseAngle as A

def _odd_masks(values):
    counts=Counter(values);return tuple(sorted(v for v,k in counts.items() if v and k&1))

def _reduce(v,piv):
    while v:
        p=v.bit_length()-1
        if p not in piv:break
        v^=piv[p]
    return v

def _remainder(v,piv):
    for p,r in sorted(piv.items(),reverse=True):
        if v>>p&1:v^=r
    return v

def _insert(v,piv):
    v=_reduce(v,piv)
    if v:piv[v.bit_length()-1]=v;return True
    return False

def _dual(piv,free):
    # Each pivot is highest set bit: ascending back-substitution.
    v=1<<free
    for p,r in sorted(piv.items()):
        if (r&v).bit_count()&1:v^=1<<p
    return v

def _constraints(rows,z,m):
    """Align difference z to coordinate p by x'_i=x_i+z_i x_p.

    Flipping column pivot bits by selection vector v leaves all moments
    invariant iff v annihilates 1, all remaining coordinate rows, and their
    pairwise products. These are precisely degree<=3 moments involving p.
    """
    p=(z&-z).bit_length()-1;anchor=rows[p]
    # Transform row i, excluding changed coordinate p. Bitsets encode columns.
    other=[(r^anchor if z>>i&1 else r) for i,r in enumerate(rows) if i!=p]
    piv={};_insert((1<<m)-1,piv)
    for r in other:
        _insert(r,piv)
        if len(piv)==m:return piv
    for i,r in enumerate(other):
        for s in other[i+1:]:
            _insert(r&s,piv)
            if len(piv)==m:return piv
    return piv

def pair_eliminate(n,masks,*,max_pairs=6000,max_rounds=16,witness_cap=8,lookahead=4):
    if type(n) is not int or not 1<=n<=256 or not 1<=max_pairs<=200000 or not 1<=max_rounds<=128 or not 1<=witness_cap<=64 or not 1<=lookahead<=128:raise ValueError('scope')
    masks=tuple(masks)
    if any(type(m) is not int or not 0<=m<1<<n for m in masks):raise ValueError('factor mask')
    current=_odd_masks(masks);target=_odd_tensor(current);initial=len(current);records=[];attempts=0
    for _ in range(max_rounds):
        cols=list(current)+[0];m=len(cols);rows=[sum(1<<j for j,v in enumerate(cols) if v>>i&1) for i in range(n)]
        groups=defaultdict(list)
        for i,a in enumerate(cols):
            for j in range(i+1,m):
                z=a^cols[j]
                if z:groups[z].append((i,j))
        best=None;after=0
        for z,pairs in sorted(groups.items(),key=lambda item:(-len(item[1]),item[0].bit_count(),item[0])):
            if attempts>=max_pairs:break
            attempts+=1;piv=_constraints(rows,z,m)
            if len(piv)<m:
                for i,j in pairs:
                    rem=_remainder((1<<i)^(1<<j),piv)
                    for f in [k for k in range(m) if rem>>k&1][:witness_cap]:
                        v=_dual(piv,f)
                        if not (((v>>i)^(v>>j))&1) or any((p&v).bit_count()&1 for p in piv.values()):raise ArithmeticError('dual constraint replay')
                        new=_odd_masks(c^(z if v>>k&1 else 0) for k,c in enumerate(cols))
                        if len(new)<len(current) and (best is None or len(new)<len(best[0])):best=(new,z,v,i,j)
            if best is not None:
                after+=1
                if after>=lookahead:break
        if best is None:break
        new,z,v,i,j=best
        if _odd_tensor(new)!=target:raise ArithmeticError('independent third moment certificate')
        records.append(dict(before=len(current),after=len(new),difference=z,selection=v,pair=(i,j)))
        current=new
        if attempts>=max_pairs:break
    return {'masks':current,'original_t':initial,'t':len(current),'moves':records,'attempted_differences':attempts,'budget_hit':attempts>=max_pairs}

def restore_phase(n,program,masks):
    """Exact even Clifford correction for an already certified parity target."""
    sig=stream_phase_signature(n,program);original=_coefficients(sig.phases)
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)):raise ValueError('diagonal phase scope')
    coeff={m:1 for m in _odd_masks(masks)}
    even,_=_even_parity_residual(n,original,coeff)
    for m,k in even.items():coeff[m]=(coeff.get(m,0)+k)%8
    out=tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(coeff.items()) if k)
    if fast_phase_certificate(stream_phase_signature(n,out))!=fast_phase_certificate(sig):raise ArithmeticError('full phase certificate')
    return out
