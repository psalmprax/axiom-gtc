"""Actual trained model replay using parity-extended syndrome-only BCH decoding."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures,QUBITS
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64,SPECTATOR
from axiom_gtc.packed_z_ml import PackedZML,ParityPhysicalMLDecoder
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261231

def replay(code,decoder,x,theta,weight,rng,T,physical):
    q=MultiCSSSector(code);ref=QuantumFeatures();count=0
    def ry(t):
        c,s=np.cos(t/2),np.sin(t/2)
        return np.array([[c,-s],[s,c]],complex)
    cx=np.eye(4)[[0,3,2,1]]
    def step(u,sites):
        nonlocal count
        q.logical(u,sites)
        if weight:
            # Inject a conditioned effective X weight and active Z weight. A
            # random extra stabilizer toggles spectator-X together with T.
            # The physical error is not iid gate noise.
            if physical:
                xerr=sum(1<<int(i) for i in rng.choice(64,weight,replace=False))
                zerr=sum(1<<int(i) for i in rng.choice(64,3,replace=False))
            else:
                xerr=sum(1<<int(i) for i in rng.choice(63,weight,replace=False))
                if rng.integers(2):xerr ^= SPECTATOR|T
                zerr=sum(1<<int(i) for i in rng.choice(63,3,replace=False))
                if rng.integers(2):zerr ^= SPECTATOR
            q.pauli(xerr,zerr);rep=decoder.representative(q.syndrome())
            if rep is None:raise AssertionError("bounded BCH abstention")
            if code.logical_masks(xerr^rep[0],zerr^rep[1])!=(0,0):raise AssertionError("residual logical error")
            if decoder.correct(q) is None:raise AssertionError("recovery failed")
            count+=1
    for j in range(QUBITS):step(ry(np.pi*x[j]/2),(QUBITS-1-j,))
    for layer in range(2):
        for j in range(QUBITS):step(ry(theta[layer*QUBITS+j]),(QUBITS-1-j,))
        for start in (layer%2,1-layer%2):
            for j in range(start,QUBITS-1,2):step(cx,(QUBITS-1-j,QUBITS-2-j))
    assert np.all(q.state[1<<QUBITS:]==0)
    v=q.state[:1<<QUBITS]
    return np.concatenate(((abs(v)**2)@ref.diagonal,[np.vdot(v,v[p]).real for p in ref.flip])),count

def run(mask,physical=False):
    c=parity_highrate_css64(mask);d=BCHMultiCSSDecoder(c,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=physical)
    if physical:d=ParityPhysicalMLDecoder(d,PackedZML(c))
    checkpoint=ROOT/'benchmarks/qtoken-alice-receipt.json';r=json.loads(checkpoint.read_text())
    theta,w,b=map(np.asarray,r["arms"]["quantum"]["checkpoint"])
    (_,_,_ ),(_,_,_),(ctx,x,y)=data()[0]
    rng=np.random.default_rng(SEED);ids=np.sort(rng.choice(len(x),32,replace=False));ctx,x,y=ctx[ids],x[ids],y[ids]
    features=QuantumFeatures().features(x,theta);p=softmax(features@w+b);panels={}
    for weight in ((0,1,4,5) if physical else (0,4,5,6)):
        t=time.perf_counter();val=[];total=0
        for row in x:
            a,n=replay(c,d,row,theta,weight,rng,mask,physical);val.append(a);total+=n
        val=np.array(val);pred=softmax(val@w+b);err=float(np.max(abs(pred-p)))
        assert err<2e-14 and np.all(pred.argmax(1)==p.argmax(1))
        panels[str(weight)]={"x_component_weight":weight,"z_component_weight":3 if weight else 0,"physical_weight":physical,"contexts":len(x),"steps_per_context":38,"ideal_recovery_rounds":total,"max_feature_error":float(np.max(abs(val-features))),"max_probability_error":err,"argmax_matches":int((pred.argmax(1)==p.argmax(1)).sum()),"metrics":metric(pred,y),"seconds":time.perf_counter()-t}
    paths=["src/axiom_gtc/bch_css_decoder.py","src/axiom_gtc/parity_highrate_css64.py","src/axiom_gtc/multi_css_sector.py","src/axiom_gtc/quantum_next_token.py","benchmarks/parity_bch_model_replay.py","src/axiom_gtc/packed_z_ml.py"]
    return {"seed":SEED,"target_mask":str(mask),"exact_masks":{k:[str(v) for v in getattr(c,k)] for k in ("sx","sz","lx","lz")},"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"contexts":ctx.tolist(),"baseline":metric(p,y),"panels":panels,
      "scope":("Actual trained 8-logical circuit in 64/12 parity CSS; after each abstract gate uniformly choose conditioned physical X weight 1/4/5 and Z weight 3, ideal syndrome, physical minweight X and packed truncated Z ML." if physical else "Actual trained 8-logical circuit in 64/12 parity CSS; conditioned effective active X weight 4/5/6 and active Z weight 3 plus spectator toggles with ideal BCH syndrome correction.")+" Not iid physical gate noise, fault-tolerant logical gates or hardware."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--target-mask",type=int,default=5123);p.add_argument("--physical",action="store_true");p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.target_mask,a.physical),indent=2)+"\n")
