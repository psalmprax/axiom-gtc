"""Fresh engine-route selection on unlabeled contexts then held-out full language replay."""
import json,time,sys,hashlib,statistics,gzip
from pathlib import Path
import numpy as np
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel,select_frozen_model
ROOT=Path(__file__).resolve().parents[1]
def data():
    p=ROOT/'benchmarks/data/qtoken_alice_normalized.txt.gz';raw=gzip.decompress(p.read_bytes());assert hashlib.sha256(raw).hexdigest()=='d241af228e7dbb1a5a19c336132bf1569cba0199cfd99e73d03e23338f6277e0';alphabet=' abcdefghijklmnopqrstuvwxyz';ids=np.array([alphabet.index(c) for c in raw.decode()]);return ids[115170:]
def blocks(ids):
    n=len(ids)-1;count=(n+23)//24;x=np.zeros((count,24),int);y=x.copy();m=np.zeros(x.shape,bool)
    x.ravel()[:n]=ids[:-1];y.ravel()[:n]=ids[1:];m.ravel()[:n]=True;return x,y,m

def evaluate(model,x,y,m):
    s=time.perf_counter();logits=np.concatenate([model(x[i:i+16]) for i in range(0,len(x),16)]);elapsed=time.perf_counter()-s
    p=logits-logits.max(-1,keepdims=True);loss=np.log(np.exp(p).sum(-1))-np.take_along_axis(p,y[:,:,None],axis=-1).squeeze(-1)
    return logits,{'seconds':elapsed,'nll':float(loss[m].mean()),'perplexity':float(np.exp(loss[m].mean())),'accuracy':float((logits.argmax(-1)[m]==y[m]).mean()),'targets':int(m.sum())}

def run():
    x,y,m=blocks(data());rows=[]
    raw=gzip.decompress((ROOT/'benchmarks/data/qtoken_alice_normalized.txt.gz').read_bytes()).decode();alpha=' abcdefghijklmnopqrstuvwxyz';v=np.array([alpha.index(c) for c in raw[94846:115170]]);vx,_,_=blocks(v)
    for folder in ('qtransformer-checkpoints','qtransformer-native','qtransformer-sparse','qtransformer-sparse-second'):
        base=ROOT/'benchmarks/data'/folder;path=next(base.glob('hybrid-matched-*.npz'));classical=next(base.glob('classical-matched-*.npz'));extended=next(base.glob('classical-wall-*.npz'))
        # Sparse variant has different model architecture; fail closed if unsupported.
        try:chosen,cal=select_frozen_model(path,calibration_tokens=vx)
        except (ValueError,KeyError) as e:
            rows.append({'folder':folder,'status':'refused','reason':str(e)});continue
        native=FrozenCausalModel(path,'native');cl=FrozenCausalModel(classical,'classical');ext=FrozenCausalModel(extended,'classical');routes={'native':native,'compiled-selected':chosen,'classical':cl,'classical-extended':ext};receipts={k:[] for k in routes};err=0;agree=0
        for k in range(3):
            v={}
            for key in (list(routes) if k%2==0 else list(reversed(routes))):v[key],q=evaluate(routes[key],x,y,m);receipts[key].append(q)
            err=max(err,float(np.max(abs(v['native']-v['compiled-selected']))));agree=int(np.count_nonzero(v['native'].argmax(-1)[m]==v['compiled-selected'].argmax(-1)[m]));assert err<1e-10 and agree==int(m.sum())
        med={k:statistics.median(r['seconds'] for r in v) for k,v in receipts.items()};rows.append({'folder':folder,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'status':'admitted','calibration':cal,'trials':receipts,'median_s':med,'speedup':med['native']/med['compiled-selected'],'max_logit_error':err,'predictions_agree':agree})
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
