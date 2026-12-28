"""Fresh structured and dense-reference test of proof-guided refinement."""
import json, time, argparse, statistics
from pathlib import Path
import numpy as np
from axiom_gtc.proof_guided_geometry import ProofGeometry,occupation_dimension

def random_unitary(rng,d):
    q,r=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))
    return q*(np.diag(r)/np.abs(np.diag(r))).conj()

def small_ops(seed,n,d):
    rng=np.random.default_rng(seed);sites=tuple(range(n));out=[]
    for i in range(12):
        if i%3==0: out.append(("collective",sites,random_unitary(rng,d)))
        else:
            ss=tuple(sorted(rng.choice(n,size=int(rng.integers(1,n+1)),replace=False).tolist()))
            if i%3==1:out.append(("phase",ss,int(rng.integers(d)),float(rng.uniform(-1,1)),float(rng.uniform(-1,1))))
            else:out.append(("collective",ss,random_unitary(rng,d)))
    return out

def wide_ops(seed,n,d):
    rng=np.random.default_rng(seed); ss=tuple(range(n)); out=[]
    for i in range(12):
        if i%2==0: out.append(("collective",ss,random_unitary(rng,d)))
        else: out.append(("phase",ss,int(rng.integers(d)),float(rng.uniform(-1,1)),float(rng.uniform(-1,1))))
    a,b=tuple(int(i) for i in rng.choice(n,2,replace=False))
    for j in (a,b):
        out.extend([("collective",(j,),random_unitary(rng,d)),("phase",ss,int(rng.integers(d)),.123,.013),
                    ("collective",ss,random_unitary(rng,d))])
    return out

def dense_step(state,op):
    if op[0]=="collective":
        for i in op[1]:state=np.moveaxis(np.tensordot(op[2],state,axes=(1,i)),0,i)
        return state
    _,sites,level,linear,quadratic=op
    idx=np.indices(state.shape);k=np.sum(idx[list(sites)]==level,axis=0)
    return state*np.exp(1j*(linear*k+quadratic*k*(k-1)/2))

def run(n,d,ops,static=False):
    a=ProofGeometry(n,d)
    if static:
        for op in ops:a.refine(op[1])
        a.trace=[a.state.size]
    t=time.perf_counter()
    for op in ops:a.apply(op)
    return a,time.perf_counter()-t

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    small=[]
    for i in range(24):
        d=(2,3,4)[i%3];n={2:8,3:5,4:4}[d];seed=35000+i
        ops=small_ops(seed,n,d);a=ProofGeometry(n,d);ref=np.zeros((d,)*n,complex);ref[(0,)*n]=1
        errs=[];norms=[]
        for op in ops:
            a.apply(op);ref=dense_step(ref,op);errs.append(float(np.max(abs(a.amplitudes()-ref))));norms.append(float(abs(np.vdot(a.state,a.state)-1)))
        assert max(errs)<=1e-10 and max(norms)<=1e-10
        b,_=run(n,d,ops,True)
        groups,x=a.canonical();g2,y=b.canonical()
        assert groups==g2 and np.max(abs(x-y))<1e-10
        small.append(dict(seed=seed,n=n,d=d,per_step_amplitude_error=errs,per_step_norm_error=norms,dynamic_trace=a.trace,static_trace=b.trace))
    wide=[]
    for n,d,seed in [(64,2,35064),(64,2,35065),(18,3,35018),(18,3,35019)]:
        ops=wide_ops(seed,n,d);dt=[];st=[]
        for _ in range(3):
            a,x=run(n,d,ops);b,y=run(n,d,ops,True);dt.append(x);st.append(y)
            ga,xa=a.canonical();gb,xb=b.canonical()
            assert ga==gb
            err=float(np.max(abs(xa-xb)));norm=float(abs(np.vdot(xa,xa)-1))
            assert err<1e-10 and norm<1e-10
        wide.append(dict(n=n,d=d,seed=seed,dense_entries=d**n,dynamic_trace=a.trace,static_trace=b.trace,
                         dynamic_peak_entries=max(a.trace),static_peak_entries=max(b.trace),
                         dynamic_total_entries=sum(a.trace),static_total_entries=sum(b.trace),
                         dynamic_matrix_peak=a.max_gate_matrix_entries,static_matrix_peak=b.max_gate_matrix_entries,
                         dynamic_seconds=dt,static_seconds=st,median_ratio=statistics.median(st)/statistics.median(dt),
                         max_final_error=err,normalization_error=norm))
        print(n,d,seed,wide[-1],flush=True)
    # Strict controls, including unsupported operators and budget refusal.
    controls=[]
    for op,budget in [(("collective",(0,),np.ones((2,2))),1000),(("phase",(9,),0,.2,.3),1000),
                      (("arbitrary",(0,),np.eye(2)),1000),(("collective",(0,2,4,6),np.eye(2)),10),
                      (("collective",(0,),np.array([[np.nan,0],[0,1]])),1000),
                      (("phase",(0,),0,np.inf,0),1000),(("phase",(0,),1,1j,0),1000)]:
        a=ProofGeometry(8,2,max_entries=budget);before=a.state.copy();gr=a.groups.copy()
        try:a.apply(op);raise AssertionError("invalid input accepted")
        except (ValueError,MemoryError) as e:
            assert a.groups==gr and np.array_equal(a.state,before)
            controls.append(str(e))
    # No-symmetry adversarial workload: every site gets a distinct unitary at the beginning.
    rng=np.random.default_rng(35099);ops=[("collective",(i,),random_unitary(rng,2)) for i in range(8)]
    a,_=run(8,2,ops);b,_=run(8,2,ops,True);assert np.max(abs(a.amplitudes()-b.amplitudes()))<1e-10
    # F_d followed by F_d† exactly returns initial basis; classical dephasing after F_d loses phase.
    inter=[]
    for d in (2,3,4):
        n=5;f=np.exp(2j*np.pi*np.arange(d)[:,None]*np.arange(d)[None,:]/d)/np.sqrt(d)
        a=ProofGeometry(n,d);a.collective(range(n),f);a.collective(range(n),f.conj().T)
        p=float(abs(a.state[0])**2);assert abs(p-1)<1e-10
        inter.append(dict(d=d,n=n,coherent_return=p,dephased_return=d**(-n)))
    data=dict(scope="synthetic structured circuits; no claim of general quantum or LLM superiority",small=small,wide=wide,negative_controls=controls,
              no_symmetry=dict(dynamic_trace=a.trace if False else run(8,2,ops)[0].trace,final_dimension=256),interference=inter,
              numpy=np.__version__)
    args.out.write_text(json.dumps(data,indent=2)+"\n")
    print("24 small x 12 steps",max(max(r["per_step_amplitude_error"]) for r in small), "controls",len(controls), "interference",inter)
if __name__=="__main__":main()
