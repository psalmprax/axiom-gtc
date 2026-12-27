import json,time,sys,os
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.linalg import expm
from axiom_gtc.hybrid_hamiltonian import HybridHamiltonian,Pauli
from axiom_gtc.exact_pauli_exponential import jw_block,compile_operator
from axiom_gtc.parity_hamiltonian import ParitySectorHamiltonian,CommutingCSSExponential
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64

def cnot_mask(w,c,t):return w^((1<<t) if w>>c&1 else 0)
def transform(terms,gates):
    out=[]
    for a,x,z in terms:
        old=(x&z).bit_count()
        for c,t in gates:x=cnot_mask(x,c,t);z=cnot_mask(z,t,c)
        phase=(old-(x&z).bit_count())%4
        assert phase%2==0;out.append((a*(-1 if phase==2 else 1),x,z))
    return out

def forward(w,gates):
    for c,t in gates:w=cnot_mask(w,c,t)
    return w

def blocks(n,rng):
    # 4-qubit heterogeneous components: scalar-square, interacting noncommuting
    # XY/Z sector, commuting dependent X masks, independent rotations, diagonal.
    result=[]
    for k in range(n//4):
        a=4*k;f=lambda x:x<<a
        if k%4==0:
            terms=[(w,p.x,p.z) for p,w in jw_block(0,4,rng.choice([-3,-2,-1,1,2,3],9).tolist())]
        elif k%4==1:
            terms=[(2,3,0),(1,3,3),(-1,6,0),(2,6,6),(1,0,1),(3,0,2),(2,0,8)]
        elif k%4==2:
            terms=[(1,3,0),(2,6,0),(3,5,0),(-2,8,0),(1,0,7)] # 7 diagonal anticommutes? pair masks even, commutes
        else:terms=[(2,1,1),(3,2,0),(-1,4,0),(1,8,1)] # latter X4? X mask8 and Z1 anti with Y1, intentionally connected
        result.append(terms)
    return result

def matrix(n,terms):
    rows=[];cols=[];vals=[]
    for w,x,z in terms:
        p=Pauli(x,z)
        for i in range(1<<n):
            j,a=p.action(i);rows.append(j);cols.append(i);vals.append(w*a)
    return coo_matrix((vals,(rows,cols)),shape=(1<<n,1<<n)).tocsr()
def tm(f,k=3):
    a=[];r=None
    for i in range(k):
        t=time.perf_counter();r=f();a.append(time.perf_counter()-t)
    return float(np.median(a)),r

def run():
    rng=np.random.default_rng(11037);rows=[]
    for n in (8,12,16,64):
        blocks0=blocks(n,rng);terms0=[(w,x<<(4*k),z<<(4*k)) for k,terms in enumerate(blocks0) for w,x,z in terms]
        gates=[tuple(map(int,rng.choice(n,2,replace=False))) for _ in range(4*n)];terms=transform(terms0,gates);b0=int(rng.integers(1<<min(n,62)));b=forward(b0,gates)
        t=.19;setup,h=tm(lambda:HybridHamiltonian(n,terms,b));cert=h.certificate()
        # Independent product reference using known original blocks and actual CNOT map, not used for admission.
        factors=[];heats=[]
        for k,tt in enumerate(blocks0):
            v=np.zeros(16,complex);v[(b0>>(4*k))&15]=1;H=matrix(4,tt);factors.append(expm_multiply(-1j*t*H,v));heats.append(expm_multiply(-.05*H,v))
        # Mix arbitrary and genuinely reachable indices from local factors.
        known=[[i for i,v in enumerate(f) if abs(v)>1e-12] for f in factors];orig=[]
        for j in range(256):
            w=sum((int(rng.choice(k)) if j%2==0 else int(rng.integers(16)))<<(4*m) for m,k in enumerate(known));orig.append(w)
        idx=[forward(w,gates) for w in orig];ref=np.array([np.prod([f[(w>>(4*k))&15] for k,f in enumerate(factors)]) for w in orig]);heat=np.array([np.prod([f[(w>>(4*k))&15] for k,f in enumerate(heats)]) for w in orig]);
        def cold():
            z=HybridHamiltonian(n,terms,b);return np.array([z.amplitude(i,t) for i in idx])
        cold_time,cold_g=tm(cold);tc,g=tm(lambda:np.array([h.amplitude(i,t) for i in idx]));assert np.max(abs(g-cold_g))<1e-12;z=np.array([h.amplitude(i,.05,True) for i in idx]);err=float(np.max(abs(g-ref)));eh=float(np.max(abs(z-heat)));assert err<1e-10 and eh<1e-10
        row={'n':n,'terms':len(terms),'global_rank':cert['global_x_rank'],'groups':len(cert['groups']),'routes':{r:sum(g['route']==r for g in cert['groups']) for r in ('scalar-square','parity-sector')},'local_coefficients':cert['local_coefficients'],'support_upper_bound':cert['support_upper_bound'],'setup_s':setup,'query256_s':tc,'cold_setup_query_s':cold_time,'sector_matrix_entries':cert['sector_matrix_entries'],'max_unitary_error':err,'max_imaginary_error':eh,'nonzero_reference_queries':int(np.count_nonzero(abs(ref)>1e-12)),'max_cross_support':max((p.x|p.z).bit_count() for p in h.d)}
        # Stronger global sparse reference for feasible widths on exact same query batch.
        if n<=12:
            ta,H=tm(lambda:matrix(n,terms));v=np.zeros(1<<n,complex);v[b]=1;te,out=tm(lambda:expm_multiply(-1j*t*H,v));row['scipy_sparse_build_s']=ta;row['scipy_sparse_evolution_s']=te;row['scipy_cold_speedup']=(ta+te)/cold_time;row['scipy_warm_speedup']=te/tc;row['scipy_max_error']=float(np.max(abs(out[idx]-g)));assert row['scipy_max_error']<1e-10
            def old():
                r=ParitySectorHamiltonian(n,terms,b);v=r.exponential(t);return np.array([r.amplitude(v,i) for i in idx])
            oldt,oldg=tm(old);row['r10_global_parity_cold_s']=oldt;row['r10_global_parity_speedup']=oldt/cold_time;row['r10_global_parity_error']=float(np.max(abs(oldg-g)))
        try: compile_operator([(Pauli(x,z),w) for w,x,z in terms]);row['r10_global_scalar_admitted']=True
        except ValueError:row['r10_global_scalar_admitted']=False
        row['r10_global_parity_cap_admitted']=cert['support_upper_bound']<=4096
        rows.append(row)
    # actual selected CSS overlap (independent X generators)
    c=rank_exchange_css64();terms=[(-1,x,0) for x in c.sx]+[(-1,0,z) for z in c.sz];h=HybridHamiltonian(64,terms);ref=CommutingCSSExponential(64,terms);ids=[0]+[int(rng.integers(1<<64,dtype=np.uint64)) for _ in range(64)]
    for i in range(128):
        b=int(rng.integers(1<<len(c.sx)));ids.append(int(np.bitwise_xor.reduce([x for k,x in enumerate(c.sx) if b>>k&1],initial=0,dtype=np.uint64)))
    ha,a=tm(lambda:np.array([h.amplitude(i,.2) for i in ids]));rb,b=tm(lambda:np.array([ref.exponential_amplitude(i,.2) for i in ids]));err=float(max(abs(a-b)));assert err<1e-10
    pow_checks=[]
    for i in ids[:16]:
        p=h.power_amplitude(i,32);q=ref.power_amplitude(i,32);assert p==(q,0);pow_checks.append([i,str(p[0]),str(p[1])])
    return {'mixed_hidden_cnot':rows,'actual_css64':{'certificate':h.certificate(),'queries':len(ids),'max_error':err,'hybrid_query_s':ha,'css_query_s':rb,'hybrid_speedup':rb/ha,'power32_checks':pow_checks}}
if __name__=='__main__':print(json.dumps(run(),indent=2))
