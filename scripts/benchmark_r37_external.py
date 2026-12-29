"""Frozen non-symmetric circuit validation against independent Aer backends."""
import argparse,json,math,os,random,subprocess,sys,time
from pathlib import Path
import numpy as np
from axiom_gtc.continuous_heisenberg import compile_continuous,expectation,certified_trig
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.exact_symmetry_gate_filter import conjugate_forward
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.r37_external_factored import prepare_factored_affine,verify_factor_plan

WIDTHS=(12,20,32,64,12,20,24,48,12,16,20,24)
ANGLES=(-.83,-.51,-.29,.17,.37,.61,.92,1.14)


def _groups(n):
    out=[];start=0;widths=(3,5,4,6)
    while start<n:
        k=min(widths[len(out)%len(widths)],n-start);out.append(tuple(range(start,start+k)));start+=k
    return out


def _word(rng,group):
    x=z=0
    for q in rng.sample(list(group),rng.randint(1,min(3,len(group)))):
        a,b=rng.choice(((1,0),(0,1),(1,1)));x|=a<<q;z|=b<<q
    return x,z


def _forward(x,z,gates):
    p=Pauli(x,z,(x&z).bit_count())
    for op,*w in gates:p=conjugate_forward(p,op,*w)
    sign=-1 if (p.p-(p.x&p.z).bit_count())&3==2 else 1
    return p.x,p.z,sign


def fixture(seed):
    i=seed-37000;n=WIDTHS[i];rng=random.Random(seed);family=("hidden-factors" if i<4 else "hidden-bridges" if i<8 else "irregular")
    if i<8:
        groups=_groups(n)
        transport=[("CX",*rng.sample(range(n),2)) for _ in range(5*n)]
        latent=[("R",1<<q,0,rng.choice(ANGLES)) for q in range(n)]
        for g in groups:
            latent.extend(("R",*_word(rng,g),rng.choice(ANGLES)) for _ in range(3*len(g)))
        if i>=4:
            bridges=min(3,i-3)
            for _ in range(bridges):
                a,b=rng.sample(groups,2);x,z=_word(rng,(rng.choice(a),rng.choice(b)))
                # Guarantee both groups occur in the bridge.
                x|=(1<<rng.choice(a))|(1<<rng.choice(b))
                latent.append(("R",x,z,rng.choice(ANGLES)))
                for g in (a,b):latent.extend(("R",*_word(rng,g),rng.choice(ANGLES)) for _ in range(3))
        ops=[]
        for _,x,z,a in latent:
            xx,zz,sign=_forward(x,z,transport);ops.append(("R",xx,zz,sign*a))
        # Nontrivial independent output stabilizer frame entangles physical
        # coordinates further. Random local rotations already create states.
        terminal=[]
        for _ in range(2*n):
            op=rng.choice(("H","S","CX","CZ"))
            terminal.append((op,rng.randrange(n)) if op in ("H","S") else (op,*rng.sample(range(n),2)))
        ops+=terminal
        latent_obs=[];obs=[]
        for j in range(12):
            num=1+j%min(3,len(groups));x=z=0
            for g in rng.sample(groups,num):
                xx,zz=_word(rng,g);x|=xx;z|=zz
            latent_obs.append((x,z));xx,zz,sign=_forward(x,z,transport+terminal);obs.append((xx,zz))
        signs=[_forward(x,z,transport+terminal)[2] for x,z in latent_obs]
        return dict(n=n,seed=seed,family=family,ops=ops,obs=obs,latent=latent,latent_obs=latent_obs,obs_signs=signs,hidden_sizes=[len(g) for g in groups])
    # Irregular random native/Pauli circuit on connected ring plus nonlocal
    # edges, distinct independently selected phases. No hidden factor promise.
    ops=[("RY",q,rng.choice(ANGLES)) for q in range(n)]
    for k in range(6*n):
        if k%4==0:
            q=rng.randrange(n);ops.append(("CX",q,(q+1)%n))
        elif k%4==1:ops.append(("H",rng.randrange(n)))
        elif k%4==2:ops.append(("R",*_word(rng,tuple(rng.sample(range(n),3))),rng.choice(ANGLES)))
        else:ops.append(("RZ",rng.randrange(n),rng.choice(ANGLES)))
    obs=[_word(rng,tuple(rng.sample(range(n),1+j%5))) for j in range(12)]
    return dict(n=n,seed=seed,family=family,ops=ops,obs=obs)


def _aer_circuit(n,ops):
    from qiskit import QuantumCircuit
    qc=QuantumCircuit(n)
    for op,*w in ops:
        if op=="R":
            x,z,a=w;sites=[q for q in range(n) if (x|z)>>q&1]
            for q in sites:
                if x>>q&1:
                    if z>>q&1:qc.sdg(q)
                    qc.h(q)
            p=sites[-1]
            for q in sites[:-1]:qc.cx(q,p)
            qc.rz(a,p)
            for q in reversed(sites[:-1]):qc.cx(q,p)
            for q in reversed(sites):
                if x>>q&1:
                    qc.h(q)
                    if z>>q&1:qc.s(q)
        elif op in ("RX","RY","RZ"):getattr(qc,op.lower())(w[1],w[0])
        else:getattr(qc,op.lower())(*w)
    return qc


def _aer_child(f,route):
    import resource
    # Independent child process, explicit memory limit to avoid exhausting shared host.
    resource.setrlimit(resource.RLIMIT_AS,(3<<30,3<<30))
    from qiskit import transpile
    from qiskit.quantum_info import Pauli as QPauli
    from qiskit_aer import AerSimulator
    n=f["n"];latent=route=="privileged-mps"
    ops,obs=(f["latent"],f["latent_obs"]) if latent else (f["ops"],f["obs"])
    method="statevector" if route=="aer-dense" else "matrix_product_state"
    start=time.perf_counter();qc=_aer_circuit(n,ops)
    for j,(x,z) in enumerate(obs):
        label=''.join('IXZY'[((x>>q)&1)+2*((z>>q)&1)] for q in reversed(range(n)))
        qc.save_expectation_value(QPauli(label),list(range(n)),label=f"o{j}")
    # Reordering/decomposition is the ordinary external route, not a crafted
    # equivalent circuit unless explicitly labelled privileged MPS control.
    backend=AerSimulator(method=method,max_parallel_threads=1,max_parallel_experiments=1,max_memory_mb=2048,
                         matrix_product_state_truncation_threshold=0.0)
    native_count=qc.size();tq=transpile(qc,backend,optimization_level=1,seed_transpiler=f["seed"]);compile_time=time.perf_counter()-start
    t=time.perf_counter();res=backend.run(tq,shots=None).result();elapsed=time.perf_counter()-t
    if not res.success:raise RuntimeError(str(res.status))
    values=[float(res.data(0)[f"o{j}"].real) for j in range(len(obs))]
    if latent:values=[a*b for a,b in zip(values,f["obs_signs"])]
    return dict(status="ok",values=values,compile_seconds=compile_time,simulation_seconds=elapsed,seconds=compile_time+elapsed,
                native_ops=native_count,transpiled_ops=tq.size(),method=method)


def _child(seed,route):
    f=fixture(seed);start=time.perf_counter()
    if route.startswith("aer-") or route=="privileged-mps":return _aer_child(f,route)
    certified_trig.cache_clear();p=compile_continuous(f["n"],f["ops"]);compile_time=time.perf_counter()-start
    t=time.perf_counter()
    if route=="factored":
        state=prepare_factored_affine(p)
        prep=time.perf_counter()-t
        if state.refusal:return dict(status="refused",reason=state.refusal,seconds=time.perf_counter()-start)
        assert verify_factor_plan(p,state.plan)
        result=[state.expectation(*q) for q in f["obs"]]
        extra=dict(rank=len(state.plan.generators),factors=[len(g) for g in state.plan.groups],cuts=state.plan.cuts,declared_slots=state.plan.slots,preparation_work=state.work,
                   query_work=sum(v.get("overlap_work",0) for v in result))
    elif route=="monolithic":
        state=prepare_affine(p,max_coefficients=1<<20,max_work=100_000_000,sparse_fallback=False)
        prep=time.perf_counter()-t
        if state.refusal:return dict(status="refused",reason=state.refusal,rank=len(state.generators),seconds=time.perf_counter()-start)
        result=[state.expectation(*q) for q in f["obs"]]
        extra=dict(rank=len(state.generators),declared_slots=state.peak_coefficients,preparation_work=state.contributions)
    elif route=="heisenberg":
        prep=0.;result=[expectation(p,*q,max_terms=4096,tolerance=1e-8,max_work=5_000_000) for q in f["obs"]]
        extra=dict(peak_terms=max(v["peak_retained"] for v in result),query_work=sum(v["contributions"] for v in result))
    else:raise ValueError("route")
    return dict(status="ok" if all(v["admitted"] for v in result) else "refused",admitted=sum(v["admitted"] for v in result),
                values=[v["estimate"] for v in result],intervals=[[v["lower"],v["upper"]] for v in result],
                compile_seconds=compile_time,prepare_seconds=prep,seconds=time.perf_counter()-start,**extra)


def run_route(seed,route,timeout=20):
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","RAYON_NUM_THREADS":"1"}
    t=time.perf_counter()
    try:
        p=subprocess.run([sys.executable,__file__,"--child",str(seed),route],capture_output=True,text=True,timeout=timeout,env=env)
        if p.returncode:return dict(status="failure",error=p.stderr[-300:].replace(str(Path.cwd()),"[checkout]"),wall_seconds=time.perf_counter()-t)
        d=json.loads(p.stdout);d["wall_seconds"]=time.perf_counter()-t;return d
    except subprocess.TimeoutExpired:return dict(status="timeout",cap_seconds=timeout,wall_seconds=time.perf_counter()-t)
    except Exception as e:return dict(status="failure",error=type(e).__name__)


def main(out):
    rows=[]
    for seed in range(37000,37012):
        f=fixture(seed);n=f["n"];routes={}
        # Cap expensive physical MPS on wider instances rather than pretending
        # to run an impossible full statevector. Privileged profile on all structured.
        todo=["factored","monolithic","heisenberg"] if n<=24 else ["factored","monolithic"]
        if n<=20:todo.append("aer-dense")
        if n<=24:todo.append("aer-mps")
        if "latent" in f:todo.append("privileged-mps")
        for route in todo:
            d=run_route(seed,route);routes[route]=d
            print(seed,n,route,d["status"],round(d.get("seconds",d.get("wall_seconds",0)),4),flush=True)
        reference=next((routes[k] for k in ("aer-dense","aer-mps","privileged-mps") if routes.get(k,{}).get("status")=="ok"),None)
        for k,r in routes.items():
            if reference and r["status"]=="ok":
                err=max(abs(a-b) for a,b in zip(r["values"],reference["values"]))
                r["max_error_vs_external"]=err
                if "intervals" in r:r["external_enclosed_with_1e-10"]=all(l-1e-10<=x<=h+1e-10 for (l,h),x in zip(r["intervals"],reference["values"]))
                assert err<1e-8,(seed,k,err)
                if "intervals" in r:assert r["external_enclosed_with_1e-10"],(seed,k,r)
        def site_signature(q):
            a=[]
            for op,*w in f["ops"]:
                if op=="R":a.append(((w[0]>>q)&1)+2*((w[1]>>q)&1))
                elif op in ("RX","RY","RZ","H","S"):a.append(int(w[0]==q))
                else:a.append(sum((j+1) for j,k in enumerate(w) if k==q))
            return tuple(a)
        distinct=len({site_signature(q) for q in range(n)})
        assert distinct==n
        row=dict(seed=seed,n=n,family=f["family"],rotations=len(f["ops"]),hidden_sizes=f.get("hidden_sizes"),
                 unique_ordered_site_signatures=distinct,routes=routes)
        rows.append(row);out.write_text(json.dumps(dict(rows=rows,scope="fresh structured and generic non-symmetric circuits; fixed timeouts; no universal speedup"),indent=2)+"\n")
    print("completed",len(rows),flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path);q.add_argument("--child",nargs=2);a=q.parse_args()
    if a.child:
        seed,route=a.child
        try:print(json.dumps(_child(int(seed),route)))
        except Exception as e:
            print(json.dumps(dict(status="failure",error=type(e).__name__+": "+str(e)[:200])))
    else:main(a.out)
