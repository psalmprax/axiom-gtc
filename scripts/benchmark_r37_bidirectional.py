"""Frozen R37 mixed-cut observable experiments with independent primitive dense oracle."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from axiom_gtc.continuous_heisenberg import PhaseAngle as A,compile_continuous,expectation
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.streamed_affine_state import prepare_streamed_affine
from axiom_gtc.r37_bidirectional import plan,execute,verify_plan,correlation_batch

def parity(idx,m):
    v=idx&np.uint64(m)
    for k in (32,16,8,4,2,1):v^=v>>np.uint64(k)
    return (v&1).astype(np.int8)

def dense_ref(n,ops,obs,basis):
    q=np.zeros(1<<n,complex);q[basis]=1;idx=np.arange(len(q),dtype=np.uint64)
    def pauli(v,x,z):
        source=idx^np.uint64(x)
        return (1j**((x&z).bit_count()))*(1-2*parity(source,z))*v[source]
    for op,*w in ops:
        if op=='R':
            x,z,a=w;a=a.as_float();q=np.cos(a/2)*q-1j*np.sin(a/2)*pauli(q,x,z)
        elif op=='H':
            b=np.uint64(1<<w[0]);left=idx&~b;right=left|b
            q=(q[left]+(1-2*((idx&b)!=0).astype(np.int8))*q[right])/np.sqrt(2)
        elif op=='CX':
            a,b=w;q=q[idx^(((idx>>np.uint64(a))&1)<<np.uint64(b))]
        elif op=='CZ':
            a,b=w;q=q*(1-2*(((idx>>np.uint64(a))&(idx>>np.uint64(b))&1).astype(np.int8)))
        elif op=='S':
            q=q* np.where((idx&np.uint64(1<<w[0]))!=0,1j,1)
        else:raise ValueError(op)
    return [float(np.vdot(q,pauli(q,x,z)).real) for x,z in obs]

def mask(rng,n,prob=.3):
    return sum(int(v)<<(i) for i,v in enumerate(rng.random(n)<prob))
def angle(rng):return A.pi(int(rng.choice([-5,-3,-2,-1,1,2,3,5])),int(rng.choice([7,9,11,13,17])))

def case(seed,n,family,wide=False):
    rng=np.random.default_rng(seed);ops=[]
    for i in range(min(n,8)):
        if rng.random()<.5:ops.append(("H",i))
        if i and rng.random()<.5:ops.append(("CX",i-1,i))
    if family in (0,1,3):
        r=min(n-2,6+int(wide));base=[mask(rng,n,.2) or 1<<j for j in range(r)]
        # hidden nonexchangeable X span; independent Z masks break permutation symmetry.
        for i in range(35 if wide else 30):
            c=rng.integers(0,2,r);x=0
            for b,v in zip(base,c):
                if v:x^=b
            z=mask(rng,n,.25);ops.append(("R",x,z,angle(rng)))
        if family==1:
            for i in range(12):
                x=1<<int(rng.integers(n));z=mask(rng,n,.15);ops.append(("R",x,z,angle(rng)))
        if family==3:
            for i in range(8):ops.append(("R",0,mask(rng,n,.4) or 1,angle(rng)))
    else:
        for i in range(38 if wide else 45):
            a=int(rng.integers(n));b=int(rng.integers(n-1));b+=b>=a
            if i%5==1:ops.append(("CX",a,b))
            elif i%5==2:ops.append(("H",a))
            else:ops.append(("R",1<<a,int(rng.integers(2))<<a,angle(rng)))
    for i in range(3):ops.append(("S",int(rng.integers(n))))
    obs=[]
    for i in range(24 if wide else 32+(seed%3)*8):
        if family==0 and base and i%2==0:
            x=base[i%len(base)]
        else:x=mask(rng,n,.2) if i%3 else 0
        z=mask(rng,n,.2);obs.append((x,z))
    # include identity and multiple Zs
    obs[-1]=(0,0)
    return ops,obs,mask(rng,n,.2)

def run_case(seed,n,family,wide=False):
    ops,obs,basis=case(seed,n,family,wide);t=time.perf_counter();p=compile_continuous(n,ops);compile_sec=time.perf_counter()-t
    oracle=None if wide else dense_ref(n,ops,obs,basis)
    t=time.perf_counter();cut,fail=plan(p,obs,basis=basis);plan_sec=time.perf_counter()-t
    r={}
    if cut is not None:
        t=time.perf_counter();v=verify_plan(p,obs,cut);verify_sec=time.perf_counter()-t;assert v
        t=time.perf_counter();result=execute(cut);exec_sec=time.perf_counter()-t
        r=dict(result,plan_seconds=plan_sec,verify_seconds=verify_sec,execute_seconds=exec_sec,total_seconds=plan_sec+verify_sec+exec_sec)
    else:r=dict(admitted=False,plan_seconds=plan_sec,total_seconds=plan_sec,**fail)
    rows={"new":r}
    for name in ("heisenberg","affine","streamed"):
        t=time.perf_counter()
        if name=="heisenberg":
            vals=[expectation(p,x,z,basis=basis,max_terms=4096,max_work=10_000_000//len(obs)) for x,z in obs]
        else:
            fn=prepare_affine if name=="affine" else prepare_streamed_affine
            state=fn(p,basis=basis,max_coefficients=4096,max_work=10_000_000)
            vals=[state.expectation(x,z) for x,z in obs]
        rows[name]=dict(admitted=all(v['admitted'] for v in vals),admitted_count=sum(v['admitted'] for v in vals),results=vals,total_seconds=time.perf_counter()-t)
    if oracle is not None:
        for name,val in rows.items():
            for i,x in enumerate(val.get('results',[])):
                if not x['lower']-2e-12<=oracle[i]<=x['upper']+2e-12:raise AssertionError((seed,name,i,oracle[i],x))
    else:
        for i in range(len(obs)):
            available=[val['results'][i] for val in rows.values() if 'results'in val and val['results'][i]['admitted']]
            if len(available)>1:
                assert max(x['lower'] for x in available)<=min(x['upper'] for x in available)+2e-12
    eligible=[(val['total_seconds'],name) for name,val in rows.items() if name!='new' and val['admitted']]
    fastest=min(eligible) if eligible else None
    return dict(seed=seed,n=n,family=family,obs_count=len(obs),rotations=len(p.rotations),compile_seconds=compile_sec,
                reference='dense primitive' if oracle is not None else 'independent certified route intersection',
                routes=rows,strongest_baseline=fastest[1] if fastest else None,
                speedup_vs_strongest=fastest[0]/r['total_seconds'] if fastest and r['admitted'] else None)

def walsh_panel():
    rows=[]
    for i,seed in enumerate(range(38100,38104)):
        n=8+i;rng=np.random.default_rng(seed);ops=[("R",1<<j,mask(rng,n,.2),angle(rng)) for j in range(n)]
        ops.extend(("R",mask(rng,n,.4),mask(rng,n,.3),angle(rng)) for _ in range(20))
        p=compile_continuous(n,ops);state=prepare_affine(p,max_coefficients=4096,sparse_fallback=False)
        paulis=[(u,z) for u in range(1,5) for z in range(16*(i+1))]
        direct_times=[];walsh_times=[]
        for _ in range(3):
            t=time.perf_counter();d,dd=correlation_batch(state,paulis,force_direct=True);direct_times.append(time.perf_counter()-t)
            t=time.perf_counter();w,wd=correlation_batch(state,paulis);walsh_times.append(time.perf_counter()-t)
            assert all(max(d[k][0],w[k][0])<=min(d[k][1],w[k][1])+2e-12 for k in d)
        ref=dense_ref(n,ops,paulis,0)
        assert all(w[p][0]-2e-12<=v<=w[p][1]+2e-12 for p,v in zip(paulis,ref))
        rows.append(dict(seed=seed,n=n,observations=len(paulis),direct=dd,walsh=wd,direct_seconds=direct_times,walsh_seconds=walsh_times,
                         speedup=statistics.median(direct_times)/statistics.median(walsh_times)))
        print('walsh',rows[-1],flush=True)
    return rows

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);q.add_argument("--start",type=int,default=0);q.add_argument("--limit",type=int,default=36);q.add_argument("--walsh",action="store_true");a=q.parse_args()
    cases=[(37000+i,(8,10,12)[i%3],i%4,False) for i in range(24)]+[(37100+i,(64,96,128)[i%3],i%4,True) for i in range(12)]
    rows=[]
    for seed,n,f,w in cases[a.start:a.start+a.limit]:
        row=run_case(seed,n,f,w);rows.append(row)
        print(seed,n,f,[(k,v['admitted'],round(v['total_seconds'],4)) for k,v in row['routes'].items()],row['routes']['new'].get('cut'),row['speedup_vs_strongest'],flush=True)
        a.out.write_text(json.dumps(dict(rows=rows),indent=2)+"\n")
    if a.walsh:
        a.out.write_text(json.dumps(dict(rows=rows,walsh=walsh_panel()),indent=2)+"\n")
if __name__=="__main__":main()
