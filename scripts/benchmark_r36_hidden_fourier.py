"""Fresh proof-guided Abelian hidden-subgroup Fourier experiments."""
import argparse,json,math,random,time,itertools
from pathlib import Path
import numpy as np
from axiom_gtc.r36_hidden_fourier import HiddenFourierChart,verify_smith
from dataclasses import replace

def subgroup(m,n,g):
    h={(0,)*n}
    for v in g:
        h={tuple((a[i]+k*int(v[i]))%m for i in range(n)) for a in h for k in range(m)}
    return h

def dense_state(m,n,h,cosets):
    a=np.zeros((m,)*n,np.complex128)
    for shift,w in cosets:
        for x in h:a[tuple((x[i]+shift[i])%m for i in range(n))]+=w
    return a/np.linalg.norm(a)

def dense_fourier(m,n,h,cosets):
    return np.fft.ifftn(dense_state(m,n,h,cosets),norm="ortho")

def small_panel():
    rows=[];mods=[2,3,4,6,8,9,10,12,15,18]
    for i,seed in enumerate(range(36000,36040)):
        m=mods[i%10];n=2+(i//10)%2;rng=np.random.default_rng(seed)
        if i%7==0:g=np.zeros((0,n),int)
        elif i%7==1:g=np.eye(n,dtype=int)
        else:g=rng.integers(0,m,(1+i%n,n));g[0]*=2;g%=m
        cs=[(rng.integers(0,m,n),w) for w in (1,-1,2)]
        h=subgroup(m,n,g);a=HiddenFourierChart(m,n,g,cs);ref=dense_fourier(m,n,h,cs)
        pred=np.zeros_like(ref);zeros=0
        for k in np.ndindex(ref.shape):
            p=a.phase_polynomial(k);zeros+=not any(p);pred[k]=a.amplitude(k)
        err=float(np.max(abs(pred-ref)));norm=float(abs(np.vdot(pred,pred)-1))
        assert err<1e-10 and norm<1e-10 and a.subgroup_size==len(h)
        assert np.count_nonzero(abs(ref)<1e-10)==zeros
        rows.append(dict(seed=seed,n=n,m=m,group_size=m**n,subgroup_size=len(h),support_bound=a.support_size,exact_zeros=zeros,max_error=err,norm_error=norm))
    return rows

def oracle_panel():
    rows=[]
    for i,seed in enumerate(range(36100,36112)):
        p=(2,3,5)[i%3];n=4;rng=np.random.default_rng(seed);rng2=random.Random(seed)
        mat=rng.integers(0,p,(2,n));xs=np.array(list(itertools.product(range(p),repeat=n)))
        ys=xs@mat.T%p;which=int(rng.integers(len(xs)));chosen=xs[which];h=xs[np.all(ys==0,axis=1)]
        # The measured output register determines a coset of ker(A).
        inds=xs[np.all(ys==ys[which],axis=1)]
        state=np.zeros((p,)*n,complex)
        for x in inds:state[tuple(x)]=1/sqrt_len(len(inds))
        prob=abs(np.fft.ifftn(state,norm="ortho"))**2
        # The chart consumes the kernel generators, computed here from an
        # exhaustive oracle census for independently verified small instances.
        basis=[]
        for x in h:
            if len(subgroup(p,n,basis+[x]))>len(subgroup(p,n,basis)):basis.append(x)
        chart=HiddenFourierChart(p,n,np.array(basis,dtype=int).reshape(-1,n),[(chosen,1)])
        support={tuple(k) for k in xs if chart.annihilates(k)}
        expected={k for k in np.ndindex(prob.shape) if prob[k]>1e-10};assert support==expected
        assert max(abs(prob[k]-1/len(support)) for k in support)<1e-10
        recovered=[]
        for j in range(32):
            k=chart.sample_character(rng2);recovered.append(k)
            if len(subgroup(p,n,recovered))==len(support):break
        assert len(subgroup(p,n,recovered))==len(support)
        got={tuple(x) for x in xs if not np.any(np.asarray(recovered)@x%p)}
        assert got=={tuple(x) for x in h}
        rows.append(dict(seed=seed,p=p,n=n,opaque_oracle_table_queries=len(xs),ideal_coherent_samples=j+1,visible_linear_oracle_standard_basis_queries=n,kernel_size=len(h),support_size=len(support),exact_kernel=True))
    return rows
def sqrt_len(x):return math.sqrt(x)

def wide_panel():
    rows=[];mods=[2,3,4,6,12,18,30,36]
    for i,seed in enumerate(range(36200,36208)):
        m=mods[i];n=64 if i%2==0 else 128;rng=np.random.default_rng(seed);r=n//2
        v=np.eye(n,dtype=np.int64)
        for _ in range(4*n):
            a,b=rng.choice(n,2,replace=False);v[a]=(v[a]+int(rng.integers(m))*v[b])%m
        # Known diagonal nonunit invariants; random invertible coordinate transport.
        divisors=[d for d in range(1,m) if m%d==0]
        diag=[divisors[j%len(divisors)] for j in range(r)]
        g=np.array(diag)[:,None]*v[:r]%m;g=np.concatenate((g,g[:4],np.zeros((2,n),int)))
        t=time.perf_counter();a=HiddenFourierChart(m,n,g,[(rng.integers(0,m,n),1)]);compile_time=time.perf_counter()-t
        expected=math.prod(m//x for x in diag)
        assert expected==a.subgroup_size
        assert all(verify_smith(g,n,w) for w in a.factors)
        rr=random.Random(seed);t=time.perf_counter();samples=[a.sample_character(rr) for _ in range(128)]
        sec=time.perf_counter()-t
        assert all(not np.any(g@k%m) for k in samples)
        # Bind explicit integer array storage, excludes Python objects and resident RSS.
        size=sum(sum(getattr(w,k).nbytes for k in ("diagonal","left","left_inverse","right","right_inverse")) for w in a.factors)+g.nbytes
        rows.append(dict(seed=seed,n=n,m=m,dense_state_size=m**n,subgroup_size=a.subgroup_size,annihilator_size=a.support_size,
                         explicit_certificate_integer_bytes=size,compile_seconds=compile_time,sample_seconds=sec,samples=len(samples),exact_orthogonality=True))
        print("wide",seed,n,m,size,compile_time,sec,flush=True)
    return rows

def sampling():
    rows=[]
    for m in (2,3,4,6):
        n=3;g=np.array([[1,0,0]]);cs=[((0,0,0),1),((0,1,0),-1),((0,0,1),2)]
        a=HiddenFourierChart(m,n,g,cs);ref=abs(dense_fourier(m,n,subgroup(m,n,g),cs))**2;counts=np.zeros(ref.shape)
        rng=random.Random(36300+m);attempts=0
        for _ in range(10000):
            k,t=a.sample_fourier_exact(rng);counts[tuple(k)]+=1;attempts+=t
        tv=float(np.sum(abs(counts/10000-ref))/2);assert tv<.05
        rows.append(dict(m=m,n=n,samples=10000,mean_attempts=attempts/10000,total_variation=tv))
    return rows

def controls():
    a=HiddenFourierChart(6,3,[[2,0,0]],[((0,0,0),1)])
    w=a.factors[0];bad=w.right.copy();bad[0,0]=(bad[0,0]+1)%w.modulus
    assert not verify_smith(a.generators,3,replace(w,right=bad))
    b=HiddenFourierChart(5,2,[],[((0,0),1),((0,1),-1)])
    assert b.phase_polynomial((0,0))==(0,)*4
    invalid=0
    for f in (lambda:HiddenFourierChart(65,3,[],[((0,0,0),1)]),
              lambda:HiddenFourierChart(2,129,[],[]),
              lambda:HiddenFourierChart(2,2,[[.5,1]],[]),
              lambda:b.sample_fourier_exact(random.Random(1)),
              lambda:HiddenFourierChart(2,2,[],[((0,0),1),((0,0),-1)])):
        try:f();raise AssertionError("invalid accepted")
        except ValueError:invalid+=1
    return dict(invalid_rejected=invalid,tampered_smith_rejected=True,exact_cancellation=True)
def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    small=small_panel();oracle=oracle_panel();wide=wide_panel();sample=sampling();control=controls()
    a.out.write_text(json.dumps(dict(small=small,oracle=oracle,wide=wide,sampling=sample,controls=control),indent=2)+"\n")
    print("small max",max(r['max_error'] for r in small),"sample",sample,"oracle samples",[r['ideal_coherent_samples'] for r in oracle])
if __name__=="__main__":main()
