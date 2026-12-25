"""Bounded overcomplete ensemble search, no guarantee of global optimality."""
import numpy as np
from scipy.optimize import linprog

def optimize_frame(a,V):
    """Minimize L1-column-norm-squared over a finite tight-frame direction set.
    Exact Gram identity in mathematics, checked to floating-point tolerance.
    """
    a,V=np.asarray(a,dtype=float),np.asarray(V,dtype=float)
    if a.ndim!=2 or V.ndim!=2 or a.shape[1]!=V.shape[0] or not np.isfinite(a).all() or not np.isfinite(V).all():raise ValueError("invalid frame inputs")
    d=len(a.T);upper=np.triu_indices(d);M=np.einsum('in,jn->ijn',V,V)[upper];target=np.eye(d)[upper];f=np.abs(a@V).sum(axis=0)**2
    opt=linprog(f,A_eq=M,b_eq=target,bounds=(0,None),method='highs')
    if not opt.success:raise RuntimeError(opt.message)
    keep=opt.x>1e-10
    q=V[:,keep]*np.sqrt(opt.x[keep])
    assert np.max(abs(q@q.T-np.eye(d)))<1e-7
    gain=float(np.sum(np.abs(a).sum(axis=0)**2)-np.sum(np.abs(a@q).sum(axis=0)**2))
    return gain,q
