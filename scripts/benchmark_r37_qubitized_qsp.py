import argparse,json,math,time
from pathlib import Path
import numpy as np
from axiom_gtc.qubitized_hamiltonian_r36 import QubitizedHamiltonian,_word
from axiom_gtc.r36_qsvt import chebyshev_action
from axiom_gtc.r37_qubitized_qsp import sector_engine,coherent_qsp,filtered_sector

def mk(seed,n,rank):
    rng=np.random.default_rng(seed);bas=[]
    for i in range(rank):
        bas.append((1<<i)|sum(int(v)<<(j+rank) for j,v in enumerate(rng.integers(0,2,n-rank))))
    initial=sum(int(v)<<j for j,v in enumerate(rng.integers(0,2,n)))
    terms=[]
    for x in bas:terms.append((1.,x,int(rng.integers(1<<min(n,20)))))
    for _ in range(13):
        x=_word(int(rng.integers(1<<rank)),tuple(bas));z=sum(int(v)<<j for j,v in enumerate(rng.integers(0,2,n)))
        terms.append((float(rng.choice([-2,-1,.5,1,2])),x,z))
    if seed%4==0:
        s=1<<rank
        for i,b in enumerate(bas):
            if (s&b).bit_count()%2:s^=1<<i
        z=1<<min(n-1,rank+1)
        sign=(-1)**((s&initial).bit_count()%2)
        terms.extend([(128.,0,z),(-128.*sign,0,z^s)])
    return terms,initial

def dense(n,terms):
    dim=1<<n;h=np.zeros((dim,dim),complex)
    for w,x,z in terms:
        for i in range(dim):
            h[i^x,i]+=w*(1j**((x&z).bit_count()%4))*(-1)**((i&z).bit_count()%2)
    return h

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    root=Path(__file__).resolve().parents[1];r=json.loads((root/'benchmarks/r36_qsvt/receipt.json').read_text());phase=next(x for x in r['results'] if x['degree']==19)
    phases=np.array(phase['phases']);coeff=np.array(phase['coefficients']);rows=[]
    for i,seed in enumerate(range(37300,37316)):
        n=5+i%4 if i<8 else (64,96,128)[i%3];rank=min(n-1,4+i%3);terms,initial=mk(seed,n,rank)
        start=time.perf_counter();cert,e,mapping,meta=sector_engine(n,terms,initial,rank_cap=6);setup=time.perf_counter()-start
        rng=np.random.default_rng(seed+1000);v=rng.normal(size=len(mapping))+1j*rng.normal(size=len(mapping));v/=np.linalg.norm(v)
        t=time.perf_counter();y,stats=coherent_qsp(e,v[mapping],phases,coeff);run=time.perf_counter()-t
        out=np.empty_like(y);out[mapping]=y
        old=QubitizedHamiltonian(n,terms,initial,rank_cap=6);h=old.sparse().toarray()/meta['alpha']
        t=time.perf_counter();ref=chebyshev_action(h,coeff,v);classical=time.perf_counter()-t
        t=time.perf_counter();eig,U=np.linalg.eigh(h);spec=U@(np.polynomial.chebyshev.chebval(eig,coeff)*(U.conj().T@v));spectral=time.perf_counter()-t
        err=float(np.max(abs(out-ref)));assert err<1e-8 and np.max(abs(out-spec))<1e-8
        dense_err=None
        if n<=8:
            mat=dense(n,terms)/meta['alpha'];idx=[_word(j,cert.basis,initial) for j in range(len(mapping))]
            inp=np.zeros(1<<n,complex);inp[idx]=v;full=chebyshev_action(mat,coeff,inp)
            check=np.zeros_like(inp);check[idx]=out;dense_err=float(np.max(abs(full-check)));assert dense_err<1e-8
        rows.append(dict(seed=seed,n=n,rank=rank,setup_seconds=setup,coherent_seconds=run,classical_seconds=classical,
                         spectral_seconds=spectral,max_error=err,ambient_dense_error=dense_err,**meta,**stats))
        print(seed,n,rank,meta['original_alpha'],meta['alpha'],meta['original_label_count'],meta['selected_label_count'],err,run,classical,flush=True)
    a.out.write_text(json.dumps(dict(rows=rows,scope="direct LCU walk and signal phase QSP; normalization explicit; no hardware claim"),indent=2)+"\n")
if __name__=="__main__":main()
