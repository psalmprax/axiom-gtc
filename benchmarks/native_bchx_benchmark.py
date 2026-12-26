"""Matched Python/native graph-X syndrome outputs and measured decoder setup."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import random
import statistics
import time
import tracemalloc
import numpy as np
from axiom_gtc.bch_css_decoder import BCHAxis,BCHMultiCSSDecoder
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.native_bchx import NativeBCHX,NATIVE_LIBRARY,NATIVE_SHA256

ROOT=Path(__file__).resolve().parents[1];SEED=261226;TARGET=5123

def timed(f):
    start=time.perf_counter();v=f();return v,time.perf_counter()-start

def direct(mask,rows):return sum(((mask&r).bit_count()%2)<<j for j,r in enumerate(rows))

def measured_setup(factory,native=False):
    obj,seconds=timed(factory)
    tracemalloc.start();copy=factory();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    r={'setup_seconds':seconds,'incremental_python_traced_retained_bytes':current,'incremental_python_traced_peak_bytes':peak}
    if native:r.update({'native_context_bytes':obj.context_bytes,'native_cache_entries':obj.cache_entries,'retained_python_plus_native_bytes':current+obj.context_bytes});copy.close()
    return obj,r

def py_array(decoder,syndromes):
    out=np.zeros(len(syndromes),np.uint64);valid=np.zeros(len(syndromes),bool)
    for i,s in enumerate(syndromes):
        rep=decoder.decode_x(int(s))
        if rep is not None:out[i]=rep;valid[i]=True
    return out,valid

def run_panel(syndromes,methods):
    ref=methods['python_hybrid2'](syndromes);results={k:[] for k in methods};count=len(syndromes)
    names=list(methods)
    for trial in range(5):
        order=names[trial%len(names):]+names[:trial%len(names)]
        if trial%2:order=order[::-1]
        for name in order:
            got,t=timed(lambda:methods[name](syndromes));np.testing.assert_array_equal(got[0],ref[0]);np.testing.assert_array_equal(got[1],ref[1]);results[name].append(t)
    med={k:statistics.median(v) for k,v in results.items()}
    return {'queries':count,'admitted':int(ref[1].sum()),'abstentions':int(count-ref[1].sum()),'all_outputs_identical':True,'trial_seconds':results,'medians_seconds':med,'speedup_vs_python_hybrid2':{k:med['python_hybrid2']/v for k,v in med.items()}}

def run():
    code=parity_highrate_css64(TARGET);rng=random.Random(SEED);setups={};d={}
    # Native artifact integrity/load cost is separated from per-decoder setup.
    from axiom_gtc.native_bchx import _load
    _,load_seconds=timed(_load)
    for h in (0,2):
        label='pure' if h==0 else 'hybrid2';k='python_'+label
        d[k],setups[k]=measured_setup(lambda:BCHMultiCSSDecoder(code,spectator_x_mask=TARGET,hybrid_radius=h,physical_min_weight=True))
        # X-only Python construction avoids counting the Z axis against native X-only setup.
        _,xsetup=measured_setup(lambda:BCHAxis(code.sz,1,6,'effective_x',TARGET,h));setups[k]['X_only_axis_setup']=xsetup
        k='native_'+label
        d[k],setups[k]=measured_setup(lambda:NativeBCHX(code,spectator_x_mask=TARGET,hybrid_radius=h,physical_min_weight=True),True)
    methods={k:(lambda syn,decoder=v:py_array(decoder,syn)) for k,v in d.items()}
    methods.update({k+'_batch':v.decode_x_batch for k,v in d.items() if k.startswith('native')})
    panels={}
    for name,maxw in [('dominant_0_2',2),('mixed_0_10',10)]:
        errors=[]
        for i in range(4096):
            w=i%(maxw+1)
            if i%2 and w:errors.append((1<<63)|sum(1<<j for j in rng.sample(range(63),w-1)))
            else:errors.append(sum(1<<j for j in rng.sample(range(63),w)))
        syn=np.array([direct(e,code.sz) for e in errors],np.uint64);panels[name]=run_panel(syn,methods)
    # Known selected-geometry weight5/6 logical ambiguity; deterministic physical min chooses smaller error.
    a,b=20401356804,9944247181835763712;shared=direct(a,code.sz);assert shared==direct(b,code.sz)==2909136036
    reps={k:v.decode_x(shared) for k,v in d.items()};assert set(reps.values())=={a}
    residual=[code.logical_masks(a^e,0)[0] for e in (a,b)];assert residual==[0,178]
    # Independent exhaustive all physical <=3 masks (not just random syndromes).
    errors=[sum(1<<q for q in pos) for w in range(4) for pos in combinations(range(64),w)]
    syn=np.array([direct(e,code.sz) for e in errors],np.uint64)
    ref,t1=timed(lambda:py_array(d['python_hybrid2'],syn));got,t2=timed(lambda:d['native_hybrid2'].decode_x_batch(syn));np.testing.assert_array_equal(ref[0],got[0]);np.testing.assert_array_equal(ref[1],got[1]);assert got[1].all()
    for e,m in zip(errors,got[0]):assert direct(int(m),code.sz)==direct(e,code.sz) and int(m).bit_count()<=e.bit_count() and code.logical_masks(e^int(m),0)==(0,0)
    controls=[]
    for target in (1,3,7,63,5123):
        c=parity_highrate_css64(target);py=BCHMultiCSSDecoder(c,spectator_x_mask=target,hybrid_radius=2,physical_min_weight=True)
        with NativeBCHX(c,spectator_x_mask=target,hybrid_radius=2,physical_min_weight=True) as n:
            syn=np.array([direct(sum(1<<q for q in rng.sample(range(64),i%11)),c.sz) for i in range(512)],np.uint64)
            ref=py_array(py,syn);got=n.decode_x_batch(syn);np.testing.assert_array_equal(ref[0],got[0]);np.testing.assert_array_equal(ref[1],got[1]);controls.append({'target_mask':target,'queries':len(syn),'identical':True})
    for k,v in d.items():
        if k.startswith('native'):v.close()
    files=['src/axiom_gtc/native_bchx.py','src/axiom_gtc/bch_css_decoder.py','src/axiom_gtc/parity_highrate_css64.py','native/bchx/bchx.c','native/bchx/build.sh','native/bchx/bin/linux-x86_64/libbchx.so','benchmarks/native_bchx_benchmark.py']
    return {'source_GTC_commit':'5b08c3b78c4671a0a1ac918f090cc4f2beff0beb','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},'target_graph_mask':TARGET,'seed':SEED,'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'native_binary_sha256':NATIVE_SHA256,'native_binary_bytes':NATIVE_LIBRARY.stat().st_size,'native_verified_load_seconds':load_seconds,'setup':setups,'matched_panels':panels,'logical_ambiguity':{'errors':[a,b],'shared_syndrome':shared,'chosen':a,'residual_logical_X_masks':residual},'exhaustive_weight_le3':{'physical_masks':len(errors),'all_exact_logical_classes':True,'python_seconds':t1,'native_batch_seconds':t2,'ratio':t1/t2},'generic_graph_controls':controls,'scope':'Same physical minimum-weight X syndrome-only queries, identical uint64 outputs and bool validity, includes Python conversion or native array output allocation; setup excluded from warm queries, reported separately. Native C context bytes exact allocated sizeof+hash table capacity, excludes allocator overhead and shared/library/Python/code objects. No Z, physical gate extraction or hardware claim. No whole-process RSS claimed.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
