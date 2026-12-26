"""Matched physical-minimum-weight X radius-six/radius-seven decoder study."""
import argparse,hashlib,itertools,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.parity_ten_css64 import parity_ten_css64,TEN_TARGET_MASK
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_physical_x7 import NativePhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.packed_z_ml import PackedZML

ROOT=Path(__file__).resolve().parents[1]
SEED=261237
def run():
    code=parity_ten_css64();rng=np.random.default_rng(SEED);panels={}
    with NativeBCHX(code,spectator_x_mask=TEN_TARGET_MASK,hybrid_radius=2,physical_min_weight=True) as r6,NativePhysicalX7(code,TEN_TARGET_MASK) as r7:
        for weight in range(8):
            masks=[sum(1<<int(i) for i in rng.choice(64,weight,replace=False)) for _ in range(512)]
            sy=np.array([code.syndrome(m,0)[0] for m in masks],np.uint64);times={"radius6":[],"radius7":[]}
            for trial in range(3):
                results={}
                for name,decoder in (("radius6",r6),("radius7",r7)) if trial%2==0 else (("radius7",r7),("radius6",r6)):
                    t=time.perf_counter();results[name]=decoder.decode_x_batch(sy);times[name].append(time.perf_counter()-t)
                a,av=results["radius6"];b,bv=results["radius7"]
                assert bv.all() and np.array_equal(a[av],b[av])
            failed={};admitted={};weights={}
            for name,(masks_out,valid) in results.items():
                failures=0;ws={}
                for orig,s,rec,ok in zip(masks,sy,masks_out,valid):
                    if not ok:continue
                    rec=int(rec);assert rec.bit_count()<=weight and code.syndrome(rec,0)[0]==int(s)
                    ws[str(rec.bit_count())]=ws.get(str(rec.bit_count()),0)+1
                    failures+=code.logical_masks(orig^rec,0)!=(0,0)
                failed[name]=int(failures);admitted[name]=int(valid.sum());weights[name]=ws
            assert failed["radius7"]==0 if weight<=5 else True
            panels[str(weight)]={"physical_X_weight":weight,"cases":512,"admitted":admitted,"residual_logical_failures":failed,"recovery_weight_histogram":weights,"times":times}
        e5,e6=1226834432,9304757887542755328
        syn=code.syndrome(e6,0)[0];assert code.syndrome(e5,0)[0]==syn
        rep=r7.decode_x(syn);assert rep.bit_count()==5 and code.logical_masks(e6^rep,0)!=(0,0)
        physical=[sum(1<<i for i in pos) for w in range(4) for pos in itertools.combinations(range(64),w)]
        sy=np.array([code.syndrome(m,0)[0] for m in physical],np.uint64);a,av=r6.decode_x_batch(sy);b,bv=r7.decode_x_batch(sy)
        assert np.array_equal(a,b) and np.array_equal(av,bv) and bv.all()
        assert all(code.logical_masks(x^int(y),0)==(0,0) for x,y in zip(physical,b))
    pz=PackedZML(code)
    with NativePackedZML(code) as nz:
        assert pz.failure_units==nz.failure_units==330859
        np.testing.assert_array_equal(pz._table,nz.table_masks())
    paths=["src/axiom_gtc/parity_ten_css64.py","src/axiom_gtc/native_physical_x7.py","src/axiom_gtc/native_bchx.py","src/axiom_gtc/native_zml32.py","benchmarks/native_physical_x7.py"]
    return {"target_mask":str(TEN_TARGET_MASK),"exact_masks":{k:[str(v) for v in getattr(code,k)] for k in ("sx","sz","lx","lz")},"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"z_failure_units":pz.failure_units,"panels":panels,"exhaustive_le3":{"patterns":len(physical),"identical":True,"correct_logical_classes":True},"logical_ambiguity":{"errors":[e5,e6],"selected_mask":str(rep),"logical_difference":list(code.logical_masks(e5^e6,0))},
      "scope":"Actual selected ten-site CSS. Physical minimum-weight <=7 via exhaustive one-site syndrome removals after <=6 abstention; no seven-root BCH claim. Equal syndrome, returned masks and physical weight verified. Seeded panels report admissions and logical failures separately; only physical X<=5 guaranteed, no universal 6/7 correction. Z packed table matches full exact reference. Ideal independent data errors/syndromes only."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
