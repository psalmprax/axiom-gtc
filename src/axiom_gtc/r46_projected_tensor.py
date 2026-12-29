"""Exact rank projection for R45 runtime-mask correction, no extra wire.

The 24-bit extension multiplication projected onto GF4096 by classical
trace duals p,q factors via two GF4096 products. Inspired by the bilinear
CP formulation of Khoruzhii et al., arXiv:2602.15285v2, not their algorithm.
"""
from functools import lru_cache
from .r45_projective import F, MASK, DELTA, ftensor, frame, _linear, projected_forms, ktensor
from .r42_syndrome_character import dual_tables

@lru_cache(None)
def control_rows(form, branch):
    """Rows of mask coefficients for the right parity, on 24 source bits."""
    _, rv = dual_tables(12)
    rows = []
    for i in range(24):
        c, d = (1 << i, 0) if i < 12 else (0, 1 << (i-12))
        bits = []
        for j in range(24):
            p, q = (rv[1<<j], 0) if j < 12 else (0, rv[1<<(j-12)])
            if branch == 0:
                x = F.mul(p,c) ^ F.mul(q,d)
            else:
                x = F.mul(q,c) ^ F.mul(F.mul(DELTA,p)^q,d)
            if (form & x).bit_count() & 1:
                bits.append(j)
        rows.append(tuple(bits))
    return tuple(rows)

def projected_product84(builder,a,b,target,mask,helper):
    """XOR projected product into arbitrary target, preserve all inputs.

    Helper is clean at entry and exit. It is an exact classically-selected
    parity, not a measured nonlinear value; no extra HMR debt or outcome.
    Uses the existing R45 PCX parity-control primitive. No branch tables.
    """
    for branch in range(2):
        A=a[12*branch:12*branch+12]
        for u,v,c in ftensor(12):
            x,X=frame(u,A)
            fan=[target[j] for j in range(12) if c>>j&1]
            C=[('CX',(fan[0],z),()) for z in fan[1:]]
            Y=[('PCX',(b[i],helper),tuple(mask[j] for j in row))
               for i,row in enumerate(control_rows(v,branch)) if row]
            yield from ((o,q,()) for o,q in _linear(X)); yield from Y; yield from C
            yield 'CCX',(x,helper,fan[0]),()
            yield from C[::-1]; yield from Y[::-1]; yield from ((o,q,()) for o,q in _linear(X[::-1]))


def certify_projection():
    """Independent exhaustive trilinear basis identity, 24^3 coefficients.
    Compare rank-99 contraction against newly generated rank-84 controls.
    The R45 projected target is linear in both quantum operands and mask.
    """
    for i in range(24):
        for j in range(24):
            old = [0]*24
            for u,v,c in ktensor():
                if u>>i&1 and v>>j&1:
                    for k,row in enumerate(projected_forms(c)):
                        for b in row: old[b] ^= 1<<k
            new = [0]*24
            for u,v,c in ftensor(12):
                if u>>(i%12)&1:
                    for b in control_rows(v,i//12)[j]: new[b] ^= c
            if old != new: raise AssertionError((i,j,old,new))
    return 24**3
