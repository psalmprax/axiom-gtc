"""Geometry-only detector traversal for a fixed independent search budget.

These permutations do not change detector information, code, noise model,
or objective.  They change which fault branches a bounded search explores
first.  No labels or physical trial results enter order construction.
"""
import math

ORDERS=("index","rare","minfill","time-reverse")

def detector_order(dem,mode):
    if mode not in ORDERS:raise ValueError("detector order")
    n=dem.num_detectors
    if mode=="index":return tuple(range(n))
    if mode=="time-reverse":
        coords=dem.get_detector_coordinates()
        if any(len(coords.get(i,()))<2 for i in range(n)):raise ValueError("coordinates unavailable")
        return tuple(sorted(range(n),key=lambda i:(-coords[i][1],i)))
    adj=[set() for _ in range(n)]
    incident=[0]*n
    mass=[0.]*n
    for ins in dem.flattened():
        if ins.type!="error":continue
        p=ins.args_copy()[0]
        if not math.isfinite(p) or not 0<=p<=1:raise ValueError("fault probability")
        if not p:continue
        # Identical detector support with different logical effects still
        # comprises distinct physical model alternatives.
        q=set()
        for t in ins.targets_copy():
            if t.is_relative_detector_id():
                if t.val in q:q.remove(t.val)
                else:q.add(t.val)
        # Match the sparse-search mandatory degree-3 geometry.
        if len(q)>3:continue
        for i in q:
            incident[i]+=1;mass[i]+=p;adj[i].update(q-{i})
    if mode=="rare":
        return tuple(sorted(range(n),key=lambda i:(incident[i],mass[i],i)))
    remaining=set(range(n));out=[]
    while remaining:
        def score(i):
            ns=sorted(adj[i]&remaining)
            fill=sum(1 for j,u in enumerate(ns) for v in ns[j+1:] if v not in adj[u])
            return (fill,len(ns),incident[i],mass[i],i)
        i=min(remaining,key=score);remaining.remove(i);out.append(i)
        ns=adj[i]&remaining
        for j in ns:
            adj[j].update(ns-{j})
    if len(set(out))!=n:raise ArithmeticError("order not permutation")
    return tuple(out)


def decode_order(dem,syndromes,mode):
    """Literal index/geometry order with identical R34 bounded settings."""
    import numpy as np
    import tesseract_decoder as td
    import time
    x=np.asarray(syndromes,dtype=bool)
    if x.ndim!=2 or x.shape[1]!=dem.num_detectors:raise ValueError("syndrome dimensions")
    start=time.perf_counter();order=detector_order(dem,mode)
    cfg=td.tesseract.TesseractConfig(dem=dem,det_orders=[list(order)],
        det_beam=10,beam_climbing=True,no_revisit_dets=True,merge_errors=True,
        pqlimit=5000,sparsify_errors=True,sparsify_base_degree=3,sparsify_reactivate_limit=-1)
    decoder=td.tesseract.TesseractDecoder(cfg);setup=time.perf_counter()-start
    start=time.perf_counter();pred=decoder.decode_batch(x);elapsed=time.perf_counter()-start
    if pred.shape!=(x.shape[0],dem.num_observables):raise ArithmeticError("pred shape")
    return pred,setup,elapsed,order
