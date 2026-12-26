"""Exact matched native X7 fallback comparison on actual CSS geometries."""
import argparse,hashlib,itertools,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_physical_x7 import NativePhysicalX7
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7,NATIVE_LIBRARY

ROOT=Path(__file__).resolve().parents[1]
SEED=261248

def work(rng,code,weights):
    masks=[sum(1<<int(i) for i in rng.choice(64,int(w),replace=False)) for w in weights]
    syn=np.array([code.syndrome(m,0)[0] for m in masks],np.uint64)
    return masks,syn

def run(mask):
    rng=np.random.default_rng(SEED);code=parity_highrate_css64(mask)
    arms={'reference':NativePhysicalX7,'fused':NativeFusedPhysicalX7}
    setup={a:[] for a in arms};retained={}
    for _ in range(3):
        for a,cls in arms.items():
            t=time.perf_counter();q=cls(code,mask);setup[a].append(time.perf_counter()-t)
            retained[a]=q.context_bytes+sum(getattr(q,x,np.empty(0,np.uint64)).nbytes for x in ('_bits','_syndrome_columns'))
            q.close()
    with NativePhysicalX7(code,mask) as ref,NativeFusedPhysicalX7(code,mask) as fused,NativeBCHX(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True) as six:
        specs={str(w):[w]*512 for w in (0,1,3,5,6,7,8,12)}
        specs['mixed_low_faults']=rng.choice([0,1,2,3,5,6,7,8],4096,p=[.15,.4,.2,.1,.05,.04,.05,.01])
        specs['mixed_high_faults']=rng.integers(5,13,4096)
        panels={}
        for name,weights in specs.items():
            original,syn=work(rng,code,weights);times={a:[] for a in arms};r={}
            for i in range(3):
                for key,dec in ((('reference',ref),('fused',fused)) if i%2==0 else (('fused',fused),('reference',ref))):
                    t=time.perf_counter();r[key]=dec.decode_x_batch(syn);times[key].append(time.perf_counter()-t)
                for a,b in zip(r['reference'],r['fused']):np.testing.assert_array_equal(a,b)
            low,lvalid=six.decode_x_batch(syn);out,valid=r['fused']
            failures=0;hist={}
            for m,s,v,ok in zip(original,syn,out,valid):
                if not ok:assert not v;continue
                v=int(v);assert code.syndrome(v,0)[0]==int(s) and v.bit_count()<=min(m.bit_count(),7)
                failures+=code.logical_masks(m^v,0)!=(0,0);hist[v.bit_count()]=hist.get(v.bit_count(),0)+1
            np.testing.assert_array_equal(low[lvalid],out[lvalid]);assert np.all(valid[lvalid])
            panels[name]={'rows':len(syn),'input_weight_histogram':{str(int(w)):int(sum(np.asarray(weights)==w)) for w in np.unique(weights)},'old_radius6_admitted':int(lvalid.sum()),'admitted':int(valid.sum()),'residual_logical_failures':int(failures),'representative_weight_histogram':hist,'seconds':times,'speedup':statistics.median(times['reference'])/statistics.median(times['fused']),'exact_masks_and_validity_match':True}
        physical=[sum(1<<i for i in p) for w in range(4) for p in itertools.combinations(range(64),w)]
        syn=np.array([code.syndrome(m,0)[0] for m in physical],np.uint64)
        a,av=ref.decode_x_batch(syn);b,bv=fused.decode_x_batch(syn)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(av,bv);assert np.all(av)
        assert all(code.logical_masks(x^int(y),0)==(0,0) for x,y in zip(physical,b))
        # Uniform syndrome controls have no actual error-mask provenance;
        # verify exact abstention/output, no logical-success assumption.
        control=rng.integers(0,1<<len(code.sz),512,dtype=np.uint64)
        a,av=ref.decode_x_batch(control);b,bv=fused.decode_x_batch(control)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(av,bv)
        assert all(code.syndrome(int(v),0)[0]==int(s) for s,v in zip(control[bv],b[bv]))
        return {'target_mask':str(mask),'exact_masks':{k:[str(v) for v in getattr(code,k)] for k in ('sx','sz','lx','lz')},'setup_seconds':setup,'retained_decoder_payload_bytes':retained,'panels':panels,'exhaustive_weight_le3':{'rows':len(physical),'exact_representatives':True,'all_correct_logical_classes':True},'uniform_syndrome_negative_controls':{'rows':len(control),'admitted':int(bv.sum()),'exact_match':True}}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target-mask',type=int,default=8865237303809);p.add_argument('--out',required=True);a=p.parse_args()
    paths=['native/bchx/bchx.c','native/bchx7/bchx7.c','native/bchx7/build.sh','src/axiom_gtc/native_bchx.py','src/axiom_gtc/native_physical_x7.py','src/axiom_gtc/native_fused_x7.py','benchmarks/native_fused_x7_benchmark.py']
    r={'base':'0dfb14fe847f94d8e83e3d916a67e7f916d93d7f','seed':SEED,'source_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},'binary_sha256':hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),'binary_size':NATIVE_LIBRARY.stat().st_size,
       'scope':'Three alternating-order wall timings; setup separate, equal precomputed measured syndrome input, exact representative and validity output. Bounded physical X<=7 minimum weight; admitted does not mean original error was correctable. Conditioned physical error panels, no hardware or arbitrary-noise claims.',
       'results':run(a.target_mask)}
    Path(a.out).write_text(json.dumps(r,indent=2)+'\n')
