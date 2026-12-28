"""Reproduce the upstream surface-code README experiment on fresh shots.

Reference https://github.com/quantumlib/tesseract-decoder#using-tesseract-with-sinter
uses rotated_memory_x, 3 rounds, p=0.005 (Clifford depolarization only).
Published illustrative 10k-shot default counts: d3=42, d5=10, d7=5.
A statistical comparison, not a byte-identical reproduction.
"""
import argparse,json,time,math,importlib.metadata
from pathlib import Path
import numpy as np
import stim,pymatching,tesseract_decoder

def interval(f,n):
    p=f/n;z=1.959963984540054;q=1+z*z/n
    v=(p+z*z/(2*n))/q;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/q
    return [max(0.,v-w),min(1.,v+w)]

def run(shots,seed):
    rows=[]
    for d,reported in ((3,42),(5,10),(7,5)):
        c=stim.Circuit.generated("surface_code:rotated_memory_x",distance=d,rounds=3,after_clifford_depolarization=.005)
        dem=c.detector_error_model();sd,truth=c.compile_detector_sampler(seed=seed+d).sample(shots,separate_observables=True)
        a=tesseract_decoder.make_tesseract_sinter_decoders_dict()["tesseract"].compile_decoder_for_dem(dem=dem)
        start=time.perf_counter();raw=a.decode_shots_bit_packed(bit_packed_detection_event_data=np.packbits(sd,axis=1,bitorder="little"))
        pred=np.unpackbits(raw,axis=1,count=c.num_observables,bitorder="little").astype(bool);elapsed=time.perf_counter()-start
        f=int(np.count_nonzero(np.any(pred!=truth,axis=1)))
        b=pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        start=time.perf_counter();pred2=b.decode_batch(sd);et=time.perf_counter()-start;f2=int(np.count_nonzero(np.any(pred2!=truth,axis=1)))
        ci=interval(f,shots);ci0=interval(reported,10000)
        row={"distance":d,"shots":shots,"seed":seed+d,"reference_reported_failures":reported,"reference_shots":10000,"reference_wilson_95":ci0,
             "tesseract":{"failures":f,"wilson_95":ci,"seconds":elapsed},
             "pymatching":{"failures":f2,"wilson_95":interval(f2,shots),"seconds":et},
             "tesseract_reference_intervals_overlap":max(ci[0],ci0[0])<=min(ci[1],ci0[1])}
        rows.append(row);print(row,flush=True)
    return {"scope":"upstream README public surface-code example; statistical replication on independent samples, matched shots both decoders","versions":{k:importlib.metadata.version(k) for k in ("tesseract-decoder","stim","pymatching")},"rows":rows}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--shots",type=int,default=30000);p.add_argument("--seed",type=int,default=290101);a=p.parse_args();a.out.write_text(json.dumps(run(a.shots,a.seed),indent=2)+"\n")
