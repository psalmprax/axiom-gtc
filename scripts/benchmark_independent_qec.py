"""Independent Stim physical trajectories; Tesseract, PyMatching, AXIOM decode.

Same shot array for every decoder. Joint versus split views are projections of
that same data, not separate draws. No ideal terminal syndrome. Non-graphlike
PyMatching refusal is recorded, never silently approximated. Optional wider
comparison with explicit noise rates; no hardware claim.
"""
import argparse,json,time,math,hashlib,importlib.metadata
from pathlib import Path
import numpy as np
import pymatching,tesseract_decoder
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection
from axiom_gtc.information_css_schedule import event_signatures
from benchmark_correlated_detector_r18 import setup_arm,Decoder
from benchmark_tesseract_reference import interval
def integers(rows):
    return [int.from_bytes(row.tobytes(),"little") for row in np.packbits(rows,axis=1,bitorder="little")]
def hash_array(x):return hashlib.sha256(np.packbits(x,axis=1,bitorder="little").tobytes()).hexdigest()
def outcome(pred,truth,n,elapsed):
    diff=np.asarray(pred,dtype=bool)^truth
    f=int(np.count_nonzero(np.any(diff,axis=1)))
    return {"failures":f,"logical_bit_failures":int(diff.sum()),"shots":n,"wilson_95":interval(f,n),"decode_seconds":elapsed,
            "prediction_sha256":hash_array(pred)}
def tesseract_predict(dem,d,mode):
    if mode=="bounded":
        a=tesseract_decoder.TesseractSinterDecoder(det_beam=10,beam_climbing=True,no_revisit_dets=True,merge_errors=True,
            pqlimit=5000,num_det_orders=1,det_order_method=tesseract_decoder.utils.DetectorOrderMethod.Index,
            seed=293031,sparsify_errors=True,sparsify_base_degree=3,sparsify_reactivate_limit=-1)
    else:a=tesseract_decoder.make_tesseract_sinter_decoders_dict()[mode]
    start=time.perf_counter();dec=a.compile_decoder_for_dem(dem=dem);setup=time.perf_counter()-start
    start=time.perf_counter();raw=dec.decode_shots_bit_packed(bit_packed_detection_event_data=np.packbits(d,axis=1,bitorder="little"))
    elapsed=time.perf_counter()-start
    return np.unpackbits(raw,axis=1,count=dem.num_observables,bitorder="little").astype(bool),setup,elapsed
def one(arm,axis,rate,rounds,shots,seed,schedseed=0,mode="tesseract",native_mode="split",correlated=0.,save_shots=None,views=("joint","split")):
    s,r=setup_arm(arm,schedseed);p={k:rate for k in ("cnot","prep","readout","idle")};p["correlated_idle"]=correlated
    joint=export_stim_memory(s,axis,rounds,p);split=export_stim_memory(s,axis,rounds,p,joint=False)
    m1=joint.circuit.detector_error_model(approximate_disjoint_errors=bool(correlated))
    m2=split.circuit.detector_error_model(approximate_disjoint_errors=bool(correlated))
    d,truth=joint.circuit.compile_detector_sampler(seed=seed).sample(shots,separate_observables=True)
    split_d=d[:,split_projection(joint,split)]
    row={"arm":arm,"axis":axis,"rounds":rounds,"seed":seed,"schedule_seed":schedseed,"profile":p,"data":s.n,"logical":s.code.k,"total_wires":s.max_wire,
         "shots":shots,"joint_detectors":m1.num_detectors,"split_detectors":m2.num_detectors,
         "detector_sha256":hash_array(d),"truth_sha256":hash_array(truth),
         "stim_circuit_sha256":hashlib.sha256(str(joint.circuit).encode()).hexdigest(),"results":{},"paired_vs_native":{}}
    if save_shots:
        save_shots.mkdir(parents=True,exist_ok=True)
        name=f"{arm}-{axis}-{rate}-{correlated}-{rounds}-{seed}.npz"
        np.savez_compressed(save_shots/name,detectors=np.packbits(d,axis=1,bitorder="little"),truth=np.packbits(truth,axis=1,bitorder="little"),split_columns=np.array(split_projection(joint,split),np.int32),detector_count=np.array(m1.num_detectors),logical_count=np.array(s.code.k))
        row["sample_file"]=name
    # Native decoder uses its independently constructed approximate detector
    # likelihoods but the identical Stim outcomes and only split information.
    es=event_signatures(s)
    start=time.perf_counter();native=Decoder(s,r,axis,rounds,p,es,native_mode);setup=time.perf_counter()-start
    preds=[];invalid=[];start=time.perf_counter()
    for x in integers(split_d):
        v,valid,_=native.decode(x);preds.append(v);invalid.append(not valid)
    elapsed=time.perf_counter()-start
    npred=np.array([[(v>>i)&1 for i in range(s.code.k)] for v in preds],dtype=bool)
    result=outcome(npred,truth,shots,elapsed);result["setup_seconds"]=setup;result["invalid_syndromes"]=sum(invalid)
    native_fail=np.any(npred!=truth,axis=1)|np.asarray(invalid)
    result["failures"]=int(native_fail.sum());result["wilson_95"]=interval(result["failures"],shots)
    row["results"]["axiom_"+native_mode]=result
    print(arm,axis,rate,"native",result["failures"],round(elapsed,2),flush=True)
    for name,dem,arr in (("tesseract_joint",m1,d),("tesseract_split",m2,split_d)):
        if name.rsplit("_",1)[1] not in views:continue
        try:
            pred,setup,dt=tesseract_predict(dem,arr,mode)
            assert pred.shape==truth.shape
        except (ValueError,RuntimeError) as e:
            row["results"][name]={"status":"refused","reason":str(e)[:400]}
            continue
        row["results"][name]={**outcome(pred,truth,shots,dt),"setup_seconds":setup,"config":mode}
        fail=np.any(pred!=truth,axis=1)
        row["paired_vs_native"][name]={"rescued":int(np.count_nonzero(native_fail&~fail)),"regressed":int(np.count_nonzero(~native_fail&fail))}
        print(arm,axis,rate,name,row["results"][name]["failures"],round(dt,2),flush=True)
    for name,export,arr in (("pymatching_joint",joint,d),("pymatching_split",split,split_d)):
        if name.rsplit("_",1)[1] not in views:continue
        try:
            dem=export.circuit.detector_error_model(decompose_errors=True,approximate_disjoint_errors=bool(correlated))
            start=time.perf_counter();dec=pymatching.Matching.from_detector_error_model(dem);setup=time.perf_counter()-start
            start=time.perf_counter();pred=dec.decode_batch(arr);dt=time.perf_counter()-start
            assert pred.shape==truth.shape
        except (ValueError,RuntimeError) as e:
            row["results"][name]={"status":"refused","reason":str(e)[:400]};continue
        row["results"][name]={**outcome(pred,truth,shots,dt),"setup_seconds":setup}
        fail=np.any(pred!=truth,axis=1)
        row["paired_vs_native"][name]={"rescued":int(np.count_nonzero(native_fail&~fail)),"regressed":int(np.count_nonzero(~native_fail&fail))}
    return row
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--arm",default="parallel-shear8-64-full-cross2");p.add_argument("--rate",type=float,default=.002);p.add_argument("--shots",type=int,default=300);p.add_argument("--rounds",type=int,default=3);p.add_argument("--seed",type=int,default=291001);p.add_argument("--mode",default="tesseract");p.add_argument("--native-mode",default="split");p.add_argument("--correlated",type=float,default=0.);p.add_argument("--save-shots",type=Path);p.add_argument("--axis",choices=("X","Z"));p.add_argument("--views",nargs="+",choices=("joint","split"),default=["joint","split"]);a=p.parse_args()
    rows=[]
    for i,axis in enumerate(("X","Z")):
        if a.axis and a.axis!=axis:continue
        rows.append(one(a.arm,axis,a.rate,a.rounds,a.shots,a.seed+i,mode=a.mode,native_mode=a.native_mode,correlated=a.correlated,save_shots=a.save_shots,views=tuple(a.views)))
        a.out.write_text(json.dumps({"scope":"independent Stim fixed CSS circuit memory, matched joint/split shots","versions":{k:importlib.metadata.version(k) for k in ("tesseract-decoder","stim","pymatching","ldpc")},"rows":rows},indent=2)+"\n")
