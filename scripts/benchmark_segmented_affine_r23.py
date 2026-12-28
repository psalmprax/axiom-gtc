"""Frozen-R22 replay with certified affine state and partial frame candidates."""
import argparse,collections,gzip,json,math,time,tracemalloc
from pathlib import Path
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Pauli as QPauli,Statevector
from qiskit.transpiler import CouplingMap
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.continuous_heisenberg import expectation
from axiom_gtc.segmented_observable_compiler import segmented_slice,candidate_cuts
from axiom_gtc.joint_observable_compiler import commuting_readout,group_observables,plan_score,select_resource_plan,primitive_operator_cone
from axiom_gtc.pauli_subspace_compiler import compact_pauli_blocks
from benchmark_joint_observable_r22 import (
    Case,family,targets,gate_program,qlabel,counts,plan_metrics,BASIS
)

ROOT=Path(__file__).resolve().parents[1]

class SegmentCase(Case):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.seg_cache={}
    def run_segment(self,group,cut,compact=False):
        key=(tuple(group),cut,compact)
        if key in self.seg_cache:return self.seg_cache[key]
        n=self.n;obs=tuple(self.obs[i] for i in group)
        if cut==len(self.primitive):
            assert compact
            prefix=primitive_operator_cone(n,self.primitive,obs)["program"]
            plan={"program":prefix,"readouts":tuple((p,1) for p in obs),
                  "prefix_retained":len(prefix),"suffix_rotations":0,"prefix_word_span_rank":0,
                  "prefix_fallback":False}
        else:plan=segmented_slice(n,self.primitive,obs,cut)
        if compact:
            block=compact_pauli_blocks(n,plan["program"],max_candidate_checks=1024)
            if not block["blocks"]:
                self.seg_cache[key]=None
                return None
            program=block["program"]
        else:block=None;program=plan["program"]
        q=gate_program(n,program)
        chart=commuting_readout(n,plan["readouts"])
        for op,*w in chart.gates:getattr(q,op.lower())(*w)
        start=time.perf_counter()
        args={"basis_gates":BASIS,"optimization_level":3,"seed_transpiler":self.seed}
        if self.line:
            args.update(coupling_map=CouplingMap([[i,i+1] for i in range(n-1)]+[[i+1,i] for i in range(n-1)]),
                        layout_method="trivial",initial_layout=list(range(n)))
        compiled=transpile(q,**args);compile_seconds=time.perf_counter()-start
        m=counts(compiled)
        layout=list(compiled.layout.final_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
        initial=list(compiled.layout.initial_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
        assert sorted(layout)==list(range(n)) and sorted(initial)==list(range(n))
        if self.line:
            assert all(abs(compiled.find_bit(inst.qubits[0]).index-compiled.find_bit(inst.qubits[1]).index)==1
                       for inst in compiled.data if inst.operation.name=="cx")
        ts,refs,rrefs=self.references(group)
        expected=[]
        for bits,x,z,s in ts:
            mask=0;sign=1
            for i in bits:mask^=chart.z_masks[i];sign*=chart.signs[i]
            mapped=sum(1<<layout[i] for i in range(n) if mask>>i&1)
            expected.append((mapped,sign))
        err=[];start=time.perf_counter()
        if n<=14:
            v=Statevector.from_instruction(compiled)
            for (mask,sign),ref in zip(expected,refs):
                err.append(abs(sign*float(v.expectation_value(QPauli(qlabel(n,0,mask))).real)-ref))
            if self.reference_random is not None:
                init=self.init
                if initial!=list(range(n)):
                    v0=np.empty(1<<n,complex)
                    for x,amp in enumerate(self.init.data):
                        y=sum(1<<initial[i] for i in range(n) if x>>i&1);v0[y]=amp
                    init=Statevector(v0)
                v=init.evolve(compiled)
                for (mask,sign),ref in zip(expected,rrefs):
                    err.append(abs(sign*float(v.expectation_value(QPauli(qlabel(n,0,mask))).real)-ref))
        else:
            q=compiled.copy()
            for i,(mask,sign) in enumerate(expected):q.save_expectation_value(QPauli(qlabel(n,0,mask)),list(range(n)),label=f"p{i}")
            res=self.sim.run(q).result();assert res.success
            for i,((mask,sign),ref) in enumerate(zip(expected,refs)):
                err.append(abs(sign*float(res.data(0)[f"p{i}"])-ref))
        m.update(route=f"{'block_' if compact else ''}segment_{cut}",cut=cut,group=list(group),readout_gates=len(chart.gates),
                 prefix_retained=plan["prefix_retained"],suffix_rotations=plan["suffix_rotations"],
                 prefix_word_span_rank=plan["prefix_word_span_rank"],prefix_fallback=plan["prefix_fallback"],
                 compile_seconds=compile_seconds,validation_seconds=time.perf_counter()-start,
                 verified_products=len(err),max_error=max(err,default=0.),verified=max(err,default=0.)<1e-7,
                 localized_blocks=block["blocks"] if block else [],
                 block_proxy={"original":block["original_proxy"],"new":block["optimized_proxy"]} if block else None)
        if not m["verified"]:raise AssertionError((n,group,cut,m["max_error"]))
        self.seg_cache[key]=m
        return m

def outcome(a,b,obj):
    k="cx" if obj=="cx" else "max_depth"
    return "win" if a[k]<b[k] else "loss" if a[k]>b[k] else "tie"

def state_panel(case,old):
    n=case.n;p=case.compiled
    caps=(512,4096)
    prepared={}
    for cap in caps:
        t=time.perf_counter()
        s=prepare_affine(p,max_coefficients=cap,max_work=10_000_000)
        prep_seconds=time.perf_counter()-t
        vals=[]
        t=time.perf_counter()
        for i,(x,z) in enumerate(case.obs):
            _,ref,_=case.references((i,))
            ret=s.expectation(x,z,tolerance=1e-6)
            assert ret["lower"]-2e-8<=ref[0]<=ret["upper"]+2e-8,(n,cap,i,ret,ref)
            vals.append({**ret,"reference":ref[0],"verified":True})
        prepared[str(cap)]={"route":s.route,"rank":len(s.generators),"peak_coefficients":s.peak_coefficients,
                           "contributions":s.contributions,"state_error":s.error,"discarded":s.discarded,
                           "refusal":s.refusal,"build_seconds":prep_seconds,"query_seconds":time.perf_counter()-t,
                           "observables":vals}
    union={}
    for cap in caps:
        vals=[]
        for i,(prev,new) in enumerate(zip(old["certified_observables"],prepared[str(cap)]["observables"])):
            vals.append({"observable":list(case.obs[i]),"prior_admitted":prev["admitted"],
                         "state_admitted":new["admitted"],"admitted":prev["admitted"] or new["admitted"],
                         "verified":prev["verified"] and new["verified"],"reference":new["reference"]})
        union[str(cap)]=vals
    # Match the larger budget against the old Heisenberg route on a fixed
    # previously refused observable, including both actual work and error.
    # This is not a blanket 4096-term benchmark on every case.
    rejected=[i for i,d in enumerate(old["certified_observables"]) if not d["admitted"]]
    matched=None
    if rejected and n<=12:
        i=rejected[0];x,z=case.obs[i];t=time.perf_counter()
        h=expectation(p,x,z,max_terms=4096,tolerance=1e-6,max_work=500_000)
        t1=time.perf_counter()-t
        assert h["lower"]-2e-8<=prepared["4096"]["observables"][i]["reference"]<=h["upper"]+2e-8
        matched={"observable_index":i,"heisenberg_4096":h,"heisenberg_seconds":t1,
                 "affine_4096":prepared["4096"]["observables"][i]}
    return {"by_cap":prepared,"union":union,"larger_matched_probe":matched}

def compare_case(old):
    qc=family(old["family"],old["input_wires"],old["seed"])
    obs=targets(qc.num_qubits,old["seed"])
    assert qc.num_qubits==old["input_wires"] and [list(v) for v in obs]==old["observables"]
    case=SegmentCase(qc,obs,old["seed"],line=old["line"])
    cuts=candidate_cuts(case.primitive)
    singles=[]
    for i,prev in enumerate(old["single"]):
        partial=[case.run_segment((i,),cut) for cut in cuts]
        blocks=[case.run_segment((i,),cut,True) for cut in (0,*cuts,len(case.primitive))]
        blocks=[k for k in blocks if k is not None]
        routes=[prev["slice"],*partial,*blocks]
        row={"observable":list(obs[i]),"partial_candidates":partial,"block_candidates":blocks,"frozen_r21":prev["slice"]}
        for obj in ("cx","depth"):
            best=min(routes,key=lambda m:plan_score(m,obj))
            base=prev[obj]["base"]
            row[obj]={"base":base,"chosen":best,"outcome":outcome(best,base,obj)}
        singles.append(row)
    old_cache={(tuple(v["group"]),v["route"]):v for v in old["all_routes"]}
    joint={}
    for objective in ("cx","depth"):
        prev=old["joint"][objective]
        groups=(group_observables(obs),group_observables(obs,commuting=True))
        plans=[]
        for grouping in groups:
            chosen=[]
            for g in grouping:
                opts=[old_cache[(tuple(g),k)] for k in ("full","wire_cone","operator_cone","r22_joint")]
                opts += [case.run_segment(g,cut) for cut in cuts]
                opts += [r for cut in (0,*cuts,len(case.primitive)) if (r:=case.run_segment(g,cut,True)) is not None]
                chosen.append(min(opts,key=lambda m:plan_score(m,objective)))
            plans.append({**plan_metrics(chosen),"routes":[v["route"] for v in chosen],
                          "groups":[list(g) for g in grouping]})
        strict_single=[]
        for i in range(len(obs)):
            p=singles[i][objective]["chosen"];strict_single.append(p)
        plans.append({**plan_metrics(strict_single),"routes":[v["route"] for v in strict_single],
                      "groups":[[i] for i in range(len(obs))]})
        plans += [prev["r22_matched_settings"],prev["r22_strict_pareto"]]
        base=prev["conventional"]
        matched=select_resource_plan(base,plans,objective=objective)
        pareto=select_resource_plan(base,plans,objective=objective,strict_pareto=True)
        joint[objective]={"conventional":base,"frozen_r22":prev["r22_matched_settings"],
                          "r23_matched_settings":matched,"r23_strict_pareto":pareto,
                          "matched_outcome":outcome(matched,base,objective),
                          "pareto_outcome":outcome(pareto,base,objective),
                          "versus_r22":outcome(matched,prev["r22_matched_settings"],objective),
                          "candidates":plans}
    state=state_panel(case,old) if not old["line"] else None
    all_routes=[v for v in case.seg_cache.values() if v is not None]
    return {"family":old["family"],"input_wires":old["input_wires"],"seed":old["seed"],"line":old["line"],
            "cuts":cuts,"single":singles,"joint":joint,"state":state,"new_routes":all_routes}

def memory_probe(frozen):
    from benchmark_joint_observable_r22 import primitive
    old=next(c for c in frozen["cases"] if c["family"]=="dense_noncommuting" and c["input_wires"]==12)
    q=family(old["family"],12,old["seed"])
    from axiom_gtc.continuous_heisenberg import compile_continuous
    p=compile_continuous(12,primitive(q));x,z=old["observables"][0]
    # Traced allocation includes array allocations reported to Python;
    # not process RSS or a guarantee about native allocator behavior.
    def measure(f):
        tracemalloc.start();a=time.perf_counter();result=f();seconds=time.perf_counter()-a
        peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        return {"traced_peak_bytes":peak,"seconds":seconds,"outcome":result}
    return {"family":old["family"],"input_wires":12,
            "heisenberg_512":measure(lambda:expectation(p,x,z,max_terms=512,tolerance=1e-6)),
            "affine_4096":measure(lambda:prepare_affine(p,max_coefficients=4096).expectation(x,z,tolerance=1e-6))}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True);parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--limit",type=int);parser.add_argument("--skip-line",action="store_true")
    args=parser.parse_args();args.out.parent.mkdir(parents=True,exist_ok=True)
    frozen=json.loads(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt").read())
    out={"scope":"R23 partial frame versus frozen R22 comparator; bounded certified affine forward route",
         "frozen_R22_sha":"5fe54a7a97394dfd0fbfdc40e59bf812ed3dac47","cases":[]}
    for i,old in enumerate(frozen["cases"]):
        if i<args.start:continue
        if args.limit is not None and i>=args.limit:break
        row=compare_case(old);out["cases"].append(row)
        print(i,old["family"],old["input_wires"],"CX",collections.Counter(x["cx"]["outcome"] for x in row["single"]),
              "joint",row["joint"]["cx"]["matched_outcome"],
              "cert",[(cap,sum(v["admitted"] for v in a)) for cap,a in row["state"]["union"].items()],flush=True)
        args.out.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
    if not args.skip_line:
        out["line_cases"]=[compare_case(c) for c in frozen["line_cases"]]
        out["memory_probe"]=memory_probe(frozen)
        args.out.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
