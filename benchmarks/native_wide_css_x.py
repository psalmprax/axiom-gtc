"""Matched native X decoder query benchmark on the exact selected wide code."""
import argparse,hashlib,itertools,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.parity_wide_css64 import parity_wide_css64,WIDE_TARGET_MASK
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
from axiom_gtc.native_bchx import NativeBCHX,NATIVE_LIBRARY

ROOT=Path(__file__).resolve().parents[1]
SEED=261234
def python_batch(d,sy):
    values=np.zeros(len(sy),np.uint64);valid=np.zeros(len(sy),bool)
    for i,s in enumerate(sy):
        v=d.decode_x(int(s))
        if v is not None:values[i]=v;valid[i]=True
    return values,valid

def run():
    code=parity_wide_css64();py=BCHMultiCSSDecoder(code,spectator_x_mask=WIDE_TARGET_MASK,hybrid_radius=2,physical_min_weight=True)
    rng=np.random.default_rng(SEED);panels={}
    with NativeBCHX(code,spectator_x_mask=WIDE_TARGET_MASK,hybrid_radius=2,physical_min_weight=True) as n:
        for name,max_weight in (("low",2),("mixed",10)):
            masks=[sum(1<<int(i) for i in rng.choice(64,j%(max_weight+1),replace=False)) for j in range(4096)]
            syn=np.array([code.syndrome(m,0)[0] for m in masks],np.uint64);ts={"python":[],"native":[]}
            for trial in range(5):
                results={}
                for arm in (("python","native") if trial%2==0 else ("native","python")):
                    t=time.perf_counter();val=python_batch(py,syn) if arm=="python" else n.decode_x_batch(syn);ts[arm].append(time.perf_counter()-t);results[arm]=val
                np.testing.assert_array_equal(results["python"][0],results["native"][0]);np.testing.assert_array_equal(results["python"][1],results["native"][1])
            got=results["native"];panels[name]={"queries":len(syn),"admitted":int(got[1].sum()),"abstained":int((~got[1]).sum()),"times":ts,"median_speedup":statistics.median(ts["python"])/statistics.median(ts["native"]),"matched":True}
        physical=[sum(1<<i for i in pos) for w in range(4) for pos in itertools.combinations(range(64),w)]
        syn=np.array([code.syndrome(m,0)[0] for m in physical],np.uint64)
        t=time.perf_counter();ref=python_batch(py,syn);tp=time.perf_counter()-t
        t=time.perf_counter();actual=n.decode_x_batch(syn);tn=time.perf_counter()-t
        np.testing.assert_array_equal(ref[0],actual[0]);np.testing.assert_array_equal(ref[1],actual[1]);assert actual[1].all()
        for e,v in zip(physical,actual[0]):
            v=int(v);assert code.syndrome(e^v,0)==(0,0) and code.logical_masks(e^v,0)==(0,0) and v.bit_count()<=e.bit_count()
        context=n.context_bytes
    paths=["src/axiom_gtc/parity_wide_css64.py","src/axiom_gtc/parity_highrate_css64.py","src/axiom_gtc/native_bchx.py","src/axiom_gtc/bch_css_decoder.py","benchmarks/native_wide_css_x.py"]
    return {"target_mask":str(WIDE_TARGET_MASK),"exact_masks":{k:[str(v) for v in getattr(code,k)] for k in ("sx","sz","lx","lz")},"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"native_library_sha256":hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),"context_bytes":context,"panels":panels,"exhaustive_le3":{"patterns":len(physical),"python_seconds":tp,"native_seconds":tn,"speedup":tp/tn,"correct_logical_classes":True},
    "scope":"Actual selected six-site code, equal physical-minimum-weight X syndrome decisions and validity; setup excluded, matched output allocations included; all 43,745 physical <=3 masks checked for logical correction. Ideal syndrome only, not a physical threshold."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
