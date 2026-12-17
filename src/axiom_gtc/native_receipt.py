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
from .interval_transformer import Interval
import copy,json
def check_output(intervals,output,budget):
    if type(budget) not in (int,F) or budget<0 or type(output) is not np.ndarray or output.dtype!=np.float32 or output.ndim!=2 or not output.size or type(intervals) is not tuple or len(intervals)!=len(output) or any(type(z) is not tuple or len(z)!=output.shape[1] or any(type(a) is not Interval for a in z) for z in intervals) or not np.isfinite(output).all():raise ValueError('output receipt domain')
    bounds=[]
    for row,values in zip(intervals,output):
        bounds.append(tuple(max(abs(F(float(v))-a.lo),abs(F(float(v))-a.hi)) for a,v in zip(row,values)))
    err=max(e for row in bounds for e in row)
    winners=[]
    for row,values in zip(intervals,output):
        k=int(np.argmax(values));winners.append(k if all(row[k].lo>a.hi for j,a in enumerate(row) if j!=k) else None)
    return dict(error_upper_bound=err,admitted=err<=budget,certified_native_argmax=tuple(winners))
def model_digest(model):
    # Include architecture and non-tensor normalization configuration.
    meta=dict(schema='latent-real-v1',width=model.latent_width,reference_width=model.reference_width,max_tokens=model.max_tokens,depth=len(model.blocks),eps=model.norm.eps,blocks=[dict(rank=b.attention.rank,mlp_rank=b.up.down.out_features,down_rank=b.down.down.out_features,eps1=b.norm1.eps,eps2=b.norm2.eps) for b in model.blocks])
    h=hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    for name,p in model.named_parameters():
        h.update(name.encode()+b'\0');h.update(str(tuple(p.shape)).encode()+b'\0');h.update(str(p.dtype).encode()+b'\0');h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

def _output_digest(out):
    return hashlib.sha256(out.tobytes()).hexdigest()

def certify_native(model,ids,library,*,budget=F(1,10000)):
    """Diagnostic receipt, including rejected output for investigation."""
    from .native_latent_lm import NativeLatentLM
    snapshot=copy.deepcopy(model)
    intervals,_=certify_sequence(snapshot,ids)
    source=model_digest(snapshot);path=Path(library);binary=hashlib.sha256(path.read_bytes()).hexdigest()
    a=NativeLatentLM(snapshot,library)
    try:out=a.run(np.array(ids,dtype=np.int64))
    finally:a.close()
    if hashlib.sha256(path.read_bytes()).hexdigest()!=binary:raise RuntimeError('library file changed')
    r=check_output(intervals,out,budget)
    return dict(**r,model_sha256=source,library_sha256=binary,output_sha256=_output_digest(out),tokens=ids,budget=F(budget),scope='observed native output versus exact-real rational interval, fixed sequence only'),out

def verify_native_receipt(model,ids,output,receipt,*,max_budget=F(1,10000)):
    """Recompute independently; do not trust claimed admission or bound.
    Library digest is descriptive provenance, not a proof of code execution."""
    if type(receipt) is not dict or type(max_budget) not in (int,F) or max_budget<0:return False
    try:
        snapshot=copy.deepcopy(model)
        if receipt['tokens']!=ids or receipt['model_sha256']!=model_digest(snapshot) or receipt['output_sha256']!=_output_digest(output) or type(receipt['budget']) is not F or not 0<=receipt['budget']<=max_budget:return False
        intervals,_=certify_sequence(snapshot,ids);r=check_output(intervals,output,receipt['budget'])
        return r['admitted'] and all(receipt[k]==v for k,v in r.items())
    except (AttributeError,KeyError,ValueError,TypeError,OverflowError):return False

def run_certified(model,ids,library,*,budget=F(1,10000)):
    """Fail closed: only expose an output whose exact-real error is admitted."""
    r,out=certify_native(model,ids,library,budget=budget)
    if not r['admitted']:raise ArithmeticError('native output exceeds certified error budget')
    # Immutable receipt-associated array: callers cannot mutate its bytes.
    return r,np.frombuffer(out.tobytes(),dtype=out.dtype).reshape(out.shape)
