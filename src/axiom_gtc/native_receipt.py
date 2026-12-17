"""Independent a posteriori mathematical receipt for actual native logits.

For a fixed bounded input/model, compare observed IEEE binary32 values as
exact rationals with certified intervals enclosing the exact-real model.
This proves an error bound on that particular recorded output, not on all
future compiled executions or the compiler implementation.
"""
from fractions import Fraction as F
import hashlib
from pathlib import Path
import numpy as np
from .interval_sequence import certify_sequence
def check_output(intervals,output,budget):
    if type(budget) not in (int,F) or budget<0 or type(output) is not np.ndarray or output.dtype!=np.float32 or output.ndim!=2 or len(intervals)!=len(output) or any(len(z)!=output.shape[1] for z in intervals) or not np.isfinite(output).all():raise ValueError('output receipt domain')
    bounds=[]
    for row,values in zip(intervals,output):
        bounds.append(tuple(max(abs(F(float(v))-a.lo),abs(F(float(v))-a.hi)) for a,v in zip(row,values)))
    err=max(e for row in bounds for e in row)
    winners=[]
    for row,values in zip(intervals,output):
        k=int(np.argmax(values));winners.append(k if all(row[k].lo>a.hi for j,a in enumerate(row) if j!=k) else None)
    return dict(error_upper_bound=err,admitted=err<=budget,certified_native_argmax=tuple(winners))
def certify_native(model,ids,library,*,budget=F(1,10000)):
    from .native_latent_lm import NativeLatentLM
    intervals,_=certify_sequence(model,ids)
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode()+b'\0');h.update(str(tuple(p.shape)).encode()+b'\0');h.update(p.detach().contiguous().numpy().tobytes())
    source=h.hexdigest();binary=hashlib.sha256(Path(library).read_bytes()).hexdigest()
    a=NativeLatentLM(model,library)
    try:out=a.run(np.array(ids,dtype=np.int64))
    finally:a.close()
    r=check_output(intervals,out,budget)
    return dict(**r,model_sha256=source,library_sha256=binary,output_sha256=hashlib.sha256(out.tobytes()).hexdigest(),tokens=ids,budget=F(budget),scope='observed native output versus exact-real rational interval, fixed sequence only'),out
