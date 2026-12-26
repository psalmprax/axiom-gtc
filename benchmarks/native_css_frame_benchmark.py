"""Opt-in matched exact frame and trained-model recovery replay."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.native_css_frame import NativeFrameCSSSector,NATIVE_LIBRARY
from axiom_gtc.batched_css_sector import BatchedCSSSector,NativeBatchParityDecoder
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.quantum_next_token import QuantumFeatures
from factorized_css_model import gates
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261244
ARMS={'numpy':BatchedCSSSector,'native':NativeFrameCSSSector}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def masks(rng,rows,w):
    return np.array([sum(1<<int(i) for i in rng.choice(64,w,replace=False)) for _ in range(rows)],np.uint64)
def compare(a,b):return float(np.max(np.abs(a-b)))
def close(q):
    if hasattr(q,'close'):q.close()
def trial(arms,fn):
    times={a:[] for a in arms};maxerr=0.
    for i in range(3):
        v={}
        for arm in (list(arms) if i%2==0 else list(reversed(arms))):
            t=time.perf_counter();v[arm]=fn(arms[arm]);times[arm].append(time.perf_counter()-t)
        for f,g in zip(v['numpy'],v['native']):
            if np.issubdtype(f.dtype,np.complexfloating):maxerr=max(maxerr,compare(f,g))
            else:np.testing.assert_array_equal(f,g)
    return {'seconds':times,'speedup':statistics.median(times['numpy'])/statistics.median(times['native']),'max_state_error':maxerr},v['native']

def run(mask,high):
    code=parity_highrate_css64(mask);rng=np.random.default_rng(SEED)
    with NativeBCHX(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True) as nx,NativePackedZML(code) as nz:
        dec=NativeBatchParityDecoder(nx,nz);panels={}
        for rows in (32,256,1024):
            fixed=rng.integers(0,16,rows,dtype=np.uint64)<<np.uint64(8)
            state=rng.normal(size=(rows,256))+1j*rng.normal(size=(rows,256));state/=np.linalg.norm(state,axis=1)[:,None]
            # Exact physical frame inputs plus signed composition, and random
            # logical-coset modifications to admitted representatives.
            pairs=[(masks(rng,rows,3),masks(rng,rows,3)) for _ in range(16)]
            class Rep:
                def representative_batch(self,*syn):return self.x,self.z,np.ones(rows,bool)
            reps=[]
            for x,z in pairs:
                a,b,valid=dec.representative_batch(*BatchedCSSSector(code,rows).pauli(x,z).syndrome())
                assert np.all(valid)
                r=Rep();r.code=code;r.x=a^np.uint64(code.lx[0]);r.z=b^np.uint64(code.lz[-1]);reps.append(r)
            setups={};payload={}
            for arm,cls in ARMS.items():
                setups[arm]=[]
                for _ in range(3):
                    t=time.perf_counter();q=cls(code,rows,tuple(range(8)),state,fixed=fixed);setups[arm].append(time.perf_counter()-t)
                    payload[arm]=sum(t.nbytes for group in q._tabs for t in group) if arm=='numpy' else q.frame_payload_bytes
                    close(q)
            def frame(cls):
                q=cls(code,rows,tuple(range(8)),state,fixed=fixed)
                for (x,z),r in zip(pairs,reps):
                    q.pauli(x,z);s=q.syndrome();assert q.correct(r) is not None
                v=q.state.copy(),q.fixed.copy(),*s;close(q);return v
            def full(cls):
                q=cls(code,rows,tuple(range(8)),state,fixed=fixed)
                for x,z in pairs:
                    q.pauli(x,z);assert q.correct(dec) is not None
                v=q.state.copy(),q.fixed.copy();close(q);return v
            panels[str(rows)]={'setup_seconds':setups,'retained_frame_payload_bytes':payload,'rounds':len(pairs),'physical_rows':rows,
                               'frame_with_supplied_verified_representatives':trial(ARMS,frame)[0],'actual_native_x_z_recovery':trial(ARMS,full)[0]}
        checkpoint=ROOT/'benchmarks/qtoken-alice-receipt.json';r=json.loads(checkpoint.read_text());theta,w,b=map(np.asarray,r['arms']['quantum']['checkpoint'])
        ctx,x,y=data()[0][2];ids=np.sort(rng.choice(len(x),32,replace=False));ctx,x,y=ctx[ids],x[ids],y[ids]
        ref=QuantumFeatures();expected=softmax(ref.features(x,theta)@w+b)
        plans=[tuple(gates(row,theta)) for row in x];plan=[(np.stack([p[j][0] for p in plans]),plans[0][j][1]) for j in range(len(plans[0]))]
        model={}
        for weight in (0,1,high):
            faults=[(masks(rng,32,weight),masks(rng,32,3 if weight else 0)) for _ in plan]
            def replay(cls):
                q=cls(code,32,tuple(range(8)))
                for (u,sites),(mx,mz) in zip(plan,faults):
                    q.logical(u,sites)
                    if weight:
                        q.pauli(mx,mz);assert q.correct(dec) is not None
                v=q.state.copy(),q.fixed.copy();close(q);return v
            result,(v,f)=trial(ARMS,replay)
            diag=(abs(v)**2)@ref.diagonal;flips=np.stack([np.sum((v.conj()*v[:,p]).real,axis=1) for p in ref.flip],axis=1)
            assert not np.any(f)
            pred=softmax(np.concatenate((diag,flips),axis=1)@w+b)
            result.update({'physical_x_weight':weight,'physical_z_weight':3 if weight else 0,'contexts':32,'abstract_gates_each':len(plan),
                           'max_probability_error_vs_clean':compare(pred,expected),'argmax_matches_clean':int(np.sum(pred.argmax(1)==expected.argmax(1))),
                           'test_metrics':metric(pred,y)})
            model[str(weight)]=result
        paths=['src/axiom_gtc/native_css_frame.py','src/axiom_gtc/batched_css_sector.py','native/cssframe/cssframe.c','native/cssframe/build.sh','benchmarks/native_css_frame_benchmark.py','src/axiom_gtc/native_bchx.py','src/axiom_gtc/native_zml32.py']
        return {'source_base':'5577a8186013c30c3fd43feb57fab21f2eda3378','seed':SEED,'mask':str(mask),'exact_masks':{k:[str(v) for v in getattr(code,k)] for k in ('sx','sz','lx','lz')},
                'source_sha256':{p:digest(ROOT/p) for p in paths},'binary_sha256':digest(NATIVE_LIBRARY),'binary_size':NATIVE_LIBRARY.stat().st_size,
                'checkpoint_sha256':digest(checkpoint),'contexts':ctx.tolist(),'frame_panels':panels,'model':model,'baseline':metric(expected,y),
                'scope':'Three repeated wall timings, alternating order; shared decoder setup and input/plan construction excluded, sector setup and output included. Same decoder representatives and abstract gates. Payload is per-sector copied/combined table plus native zero vector, excludes immutable code tables/other arrays/runtime/RSS. Ideal syndrome and conditioned data-error weights; no hardware or arbitrary-noise claim.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target-mask',type=int,default=137441055771);p.add_argument('--high-weight',type=int,default=5);p.add_argument('--out',required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.target_mask,a.high_weight),indent=2)+'\n')
