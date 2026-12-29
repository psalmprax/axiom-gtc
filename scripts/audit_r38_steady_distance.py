"""Physical finite-memory fault-distance audit via independent Stim explanation.

All nonzero projected single-fault signatures come from Stim's explicit
physical error alternatives.  Two-signature collision absence implies no
undetectable logical fault using at most four distinct physical locations.
Collision witnesses require distinct actual locations; proof excludes
arbitrary logical gate circuits and does not establish a threshold.
"""
import argparse,json,hashlib,time
from pathlib import Path
from itertools import product
from benchmark_r38_codesign import physical,profile, R18,IBM,IBMF
from axiom_gtc.independent_stim_memory import export_stim_memory,projected_dem_marginals
from axiom_gtc.r38_steady_memory import export_steady_memory

def signature(targets):
    d=l=0
    for t in targets:
        if t.is_relative_detector_id():d^=1<<t.val
        elif t.is_logical_observable_id():l^=1<<t.val
        elif not t.is_separator():raise ValueError("unexpected term")
    return d,l

def census(circuit):
    where={}
    for e in circuit.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
        k=signature(t.dem_target for t in e.dem_error_terms)
        if k==(0,0):continue
        row=where.setdefault(k,{})
        for l in e.circuit_error_locations:
            stack=l.stack_frames
            if len(stack)!=1:raise ValueError("flattened circuit required")
            t=l.instruction_targets
            pos=(stack[0].instruction_offset,t.target_range_start,t.target_range_end)
            row.setdefault(pos,str(l))
    marginal=projected_dem_marginals(circuit.detector_error_model())
    if set(marginal)!=set(where):raise ArithmeticError("physical signature/DEM mismatch")
    if any(not v for v in where.values()):raise ArithmeticError("empty physical location")
    return where

def audit(circuit):
    t0=time.monotonic();where=census(circuit);keys=sorted(where);seen={0:(0,())}
    conflicts=0;bad=None
    def add(d,v,path):
        nonlocal conflicts,bad
        old=seen.get(d)
        if old is None:seen[d]=(v,path);return
        if old[0]==v:return
        conflicts+=1;ids=tuple(sorted(set(old[1])^set(path)))
        if not ids or bad is not None and len(ids)>=bad["weight"]:return
        # A distinct physical instruction/range is one stochastic fault location;
        # two different Pauli alternatives at that same location cannot co-occur.
        for places in product(*(where[keys[i]] for i in ids)):
            if len(places)!=len(set(places)):continue
            ds=ls=0
            for i in ids:ds^=keys[i][0];ls^=keys[i][1]
            assert ds==0 and ls
            bad={"weight":len(ids),"logical_mask":ls,"signatures":[keys[i] for i in ids],
                "locations":[list(p) for p in places],"physical_alternatives":[where[keys[i]][p] for i,p in zip(ids,places)]}
            break
    for i,(d,v) in enumerate(keys):add(d,v,(i,))
    singles_conflicts=conflicts;pair_count=0
    if conflicts==0:
        for i,(d,v) in enumerate(keys):
            for j in range(i+1,len(keys)):
                dd,vv=keys[j];add(d^dd,v^vv,(i,j));pair_count+=1
    return {"lower":5 if not conflicts else None,"upper":None if bad is None else bad["weight"],
            "witness":bad,"unique_signatures":len(keys),"distinct_location_signature_pairs":sum(len(v) for v in where.values()),
            "single_conflicts":singles_conflicts,"total_conflicts":conflicts,"pair_count":pair_count,"seconds":time.monotonic()-t0}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);a=parser.parse_args()
    selected="R38-cross2-60checks-fused";rows=[]
    for arm in (R18,IBM,IBMF,selected):
        s,_,fused=physical(arm)
        for axis in ("X","Z"):
            if fused:obj,_=export_steady_memory(s,axis,3,profile(.005))
            else:obj=export_stim_memory(s,axis,3,profile(.005),joint=False)
            c=obj.circuit
            row={"arm":arm,"axis":axis,"circuit_sha256":hashlib.sha256(str(c).encode()).hexdigest(),**audit(c)}
            rows.append(row);a.out.write_text(json.dumps({"scope":"finite physical split-memory under positive depolarizing/prep/readout/idle noise, distinct location witness", "rows":rows},indent=2)+"\n")
            print(arm,axis,row["lower"],row["upper"],row["total_conflicts"],row["pair_count"],round(row["seconds"],2),flush=True)
if __name__=="__main__":main()
