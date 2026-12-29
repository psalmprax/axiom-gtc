"""Fair native-stream equivalence and privileged external factor baseline."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from axiom_gtc.continuous_heisenberg import compile_continuous,certified_trig
from axiom_gtc.r37_external_factored import prepare_factored_affine,verify_factor_plan
from benchmark_r37_external import fixture,_groups,_aer_circuit

def raw_native(ops):
    out=[]
    for op,*w in ops:
        if op!="R":out.append((op,*w));continue
        x,z,a=w;sites=[q for q in range(max(x,z).bit_length()) if (x|z)>>q&1]
        for q in sites:
            if x>>q&1:
                if z>>q&1:out.append(("SDG",q))
                out.append(("H",q))
        p=sites[-1]
        out.extend(("CX",q,p) for q in sites[:-1]);out.append(("RZ",p,a))
        out.extend(("CX",q,p) for q in reversed(sites[:-1]))
        for q in reversed(sites):
            if x>>q&1:
                out.append(("H",q))
                if z>>q&1:out.append(("S",q))
    return out

def _restrict(mask,group):return sum(((mask>>q)&1)<<i for i,q in enumerate(group))

def privileged_factor_dense(f):
    from qiskit import transpile
    from qiskit.quantum_info import Pauli
    from qiskit_aer import AerSimulator
    groups=_groups(f["n"]);values=np.ones(len(f["obs"]));start=time.perf_counter();ct=0.;et=0.
    backend=AerSimulator(method="statevector",max_parallel_threads=1)
    for g in groups:
        mask=sum(1<<q for q in g);local=[]
        for _,x,z,a in f["latent"]:
            if (x|z)&mask:
                assert (x|z)&~mask==0
                local.append(("R",_restrict(x,g),_restrict(z,g),a))
        t=time.perf_counter();qc=_aer_circuit(len(g),local)
        for j,(x,z) in enumerate(f["latent_obs"]):
            x,z=_restrict(x,g),_restrict(z,g)
            label=''.join('IXZY'[((x>>q)&1)+2*((z>>q)&1)] for q in reversed(range(len(g))))
            qc.save_expectation_value(Pauli(label),list(range(len(g))),label=f"o{j}")
        tq=transpile(qc,backend,optimization_level=1,seed_transpiler=f["seed"]);ct+=time.perf_counter()-t
        t=time.perf_counter();r=backend.run(tq,shots=None).result();et+=time.perf_counter()-t
        assert r.success
        values*=np.array([float(r.data(0)[f"o{j}"].real) for j in range(len(values))])
    values*=np.array(f["obs_signs"])
    return dict(status="ok",values=values.tolist(),seconds=time.perf_counter()-start,compile_seconds=ct,simulation_seconds=et,
                groups=[len(g) for g in groups])

def child(seed):
    f=fixture(seed);n=f["n"];native=raw_native(f["ops"])
    high=compile_continuous(n,f["ops"])
    certified_trig.cache_clear();t=time.perf_counter();p=compile_continuous(n,native);ct=time.perf_counter()-t
    assert (p.rotations,p.ximages,p.zimages)==(high.rotations,high.ximages,high.zimages)
    t=time.perf_counter();s=prepare_factored_affine(p);prep=time.perf_counter()-t
    distinct=len({tuple((op,((w[0]>>q)&1)+2*((w[1]>>q)&1)) if op=="R" else (op,tuple(i for i,v in enumerate(w) if v==q and type(v)==int)) for op,*w in f["ops"]) for q in range(n)})
    assert distinct==n
    row=dict(seed=seed,n=n,source_ops=len(f["ops"]),native_ops=len(native),exact_frame_and_rotation_match=True,unique_ordered_site_signatures=distinct,compile_seconds=ct,prepare_seconds=prep,status="refused" if s.refusal else "ok")
    if s.refusal:return row
    assert verify_factor_plan(p,s.plan)
    t=time.perf_counter();v=[s.expectation(*q) for q in f["obs"]];qt=time.perf_counter()-t
    assert all(r["admitted"] for r in v)
    highstate=prepare_factored_affine(high);ref=[highstate.expectation(*q)["estimate"] for q in f["obs"]]
    err=max(abs(r["estimate"]-x) for r,x in zip(v,ref));assert err<1e-10
    row.update(seconds=ct+prep+qt,query_seconds=qt,max_error_vs_high_level=err,
               values=[x["estimate"] for x in v],intervals=[[x["lower"],x["upper"]] for x in v])
    if seed<37004:
        ref=privileged_factor_dense(f);err=max(abs(a-b) for a,b in zip(row["values"],ref["values"]));assert err<1e-10
        ref["max_error"]=err;row["privileged_factor_dense"]=ref
    return row

def main(out):
    rows=[]
    for seed in range(37000,37012):
        t=time.perf_counter()
        try:
            p=subprocess.run([sys.executable,__file__,"--child",str(seed)],capture_output=True,text=True,timeout=20,
                             env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
            row=json.loads(p.stdout) if p.returncode==0 else dict(seed=seed,status="failure",error=p.stderr[-250:].replace(str(Path.cwd()),"[checkout]"))
        except subprocess.TimeoutExpired:row=dict(seed=seed,status="timeout",cap_seconds=20)
        row["wall_seconds"]=time.perf_counter()-t;rows.append(row);out.write_text(json.dumps(dict(rows=rows),indent=2)+"\n")
        print(seed,row["status"],row.get("seconds"),row.get("compile_seconds"),row.get("privileged_factor_dense",{}).get("seconds"),flush=True)
if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path);q.add_argument("--child",type=int)
    a=q.parse_args()
    if a.child is not None:print(json.dumps(child(a.child)))
    else:main(a.out)
