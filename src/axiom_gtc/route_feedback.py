"""Opt-in measured route selection with independent admission and timing."""
import math,platform,statistics,time
from dataclasses import dataclass

@dataclass(frozen=True)
class RouteEvidence:
    route:str
    median_ns:float
    max_abs_error:float
    admitted:bool
    extra_bytes:int=0
    rejection:str|None=None

def calibrate_routes(reference,candidates,calibration,holdout,*,atol=2e-4,rtol=3e-4,rounds=7,min_gain=1.05,extra_bytes=None,max_extra_bytes=None):
    import torch
    if not isinstance(calibration,torch.Tensor) or not isinstance(holdout,torch.Tensor) or calibration.shape!=holdout.shape or torch.equal(calibration,holdout) or type(candidates) is not dict or not 1<=len(candidates)<=8 or 'reference' in candidates or any(type(k) is not str or not callable(v) for k,v in candidates.items()) or type(rounds) is not int or not 3<=rounds<=31 or not all(math.isfinite(x) and x>=0 for x in (atol,rtol)) or not math.isfinite(min_gain) or min_gain<1:raise ValueError('calibration contract')
    routes={'reference':reference,**candidates};evidence=[];times={}
    if extra_bytes is None:extra_bytes={k:0 for k in routes}
    if type(extra_bytes) is not dict or set(extra_bytes)!=set(routes) or any(type(v) is not int or v<0 for v in extra_bytes.values()) or max_extra_bytes is not None and (type(max_extra_bytes) is not int or max_extra_bytes<extra_bytes['reference']):raise ValueError('route storage budget')
    if calibration.device.type!='cpu' or holdout.device.type!='cpu':raise ValueError('CPU timing only')
    with torch.inference_mode():
        a,b=reference(calibration),reference(holdout)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('reference nonfinite')
        for key,fn in routes.items():
            if max_extra_bytes is not None and extra_bytes[key]>max_extra_bytes:
                evidence.append((key,math.inf,False,'retained-memory-budget'));continue
            try:
                u,v=fn(calibration),fn(holdout)
                if u.shape!=a.shape or v.shape!=b.shape:raise ValueError('route shape')
                err=max(float((u-a).abs().max()),float((v-b).abs().max()))
                good=math.isfinite(err) and torch.allclose(u,a,atol=atol,rtol=rtol) and torch.allclose(v,b,atol=atol,rtol=rtol)
            except (RuntimeError,ValueError,TypeError):
                good=False;err=math.inf
            evidence.append((key,err,good,None if good else 'numerical-admission'))
            if good:times[key]=[]
        if 'reference' not in times:raise ValueError('reference not repeatable')
        active=list(times)
        for i in range(rounds):
            order=active[i%len(active):]+active[:i%len(active)]
            for key in order:
                t=time.perf_counter_ns();routes[key](calibration if i%2 else holdout);times[key].append(time.perf_counter_ns()-t)
    med={k:statistics.median(v) for k,v in times.items()};best=min(med,key=med.get)
    if med['reference']<med[best]*min_gain:best='reference'
    records=tuple(RouteEvidence(k,float(med[k]) if good else math.inf,err,good,extra_bytes[k],rejection) for k,err,good,rejection in evidence)
    return routes[best],{'selected':best,'shape':tuple(calibration.shape),'dtype':str(calibration.dtype),'device':str(calibration.device),'platform':platform.platform(),'threads':torch.get_num_threads(),'max_extra_bytes':max_extra_bytes,'records':records}
