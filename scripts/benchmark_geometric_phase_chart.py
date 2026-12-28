"""Reproducible first-principles panel; no external data, no paper imports."""
import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
import numpy as np
from axiom_gtc.geometric_phase_chart import PhaseChart, ChartLimit
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.multi_css_observables import MultiCSSBatch


def par(a,b): return (a&b).bit_count()%2

def xor(words, mask):
    result=0
    for i,w in enumerate(words):
        if mask>>i&1: result ^= w
    return result

def xmap(v, gates):
    for a,b in gates:
        if v>>a&1: v ^= 1<<b
    return v

def zmap(v,gates):
    for a,b in gates:
        if v>>b&1: v ^= 1<<a
    return v

def scalar_coefficient(width,terms,x,z):
    # Independent literal difference of phases, summing local basis states.
    return sum((-1)**par(z,w)*np.exp(1j*sum(t*((-1)**par(m,w)-(-1)**par(m,w^x))
                     for m,t in terms)) for w in range(1<<width))/(1<<width)

def time_batch(fn,reps):
    vals=[];last=None
    for _ in range(reps):
        t=time.perf_counter();last=fn();vals.append(time.perf_counter()-t)
    return last, statistics.median(vals)

def hidden_panel(n,seed):
    rng=random.Random(seed)
    blocks=[];all_terms=[];off=0
    while off<n:
        w=min(4 if len(blocks)%2==0 else 6,n-off)
        # One low-nullity circuit, then a high-nullity dense parity component.
        ms=([1]+[1|(1<<j) for j in range(1,w)]+([7] if w>=3 else [])
            if len(blocks)%2==0 else list(range(1,1<<w,2)))
        ms=sorted(set(ms))
        terms=[(m,rng.uniform(-.05,.05)) for m in ms]
        blocks.append((off,w,terms));all_terms.extend((m<<off,t) for m,t in terms)
        off+=w
    gates=[tuple(rng.sample(range(n),2)) for _ in range(8*n)]
    # Hide the block geometry by an invertible, entangling CNOT relabeling.
    terms=tuple((zmap(m,gates),t) for m,t in all_terms)
    terms=tuple(rng.sample(terms,len(terms)))
    queries=[];ref=[]
    for q in range(12):
        local_x=local_z=0;value=1+0j
        for bi,(off,w,ts) in enumerate(blocks):
            x=1 if q==0 or rng.random()<.8 else rng.randrange(1<<w)
            z=rng.choice(ts)[0] if q>0 and bi==q%len(blocks) else 0
            local_x |= x<<off;local_z |= z<<off
            value *= scalar_coefficient(w,ts,x,z)
        x,z=xmap(local_x,gates),zmap(local_z,gates)
        queries.append((x,z));ref.append((1j)**((x&z).bit_count()%4)*value)
    def chart_run():
        c=PhaseChart(n,tuple(1<<j for j in range(n)),terms=terms)
        return [c.pauli(x,z) for x,z in queries]
    out,t=time_batch(chart_run,5)
    err=max(abs(y-v[0]) for y,v in zip(ref,out))
    assert err<1e-12
    # A stronger oracle with original block labels, not supplied to compiler.
    def local_reference():
        ans=[]
        for x,z in queries:
            # invert the coordinate transformations
            lx=xmap(x,list(reversed(gates)));lz=zmap(z,list(reversed(gates)))
            value=1+0j
            for off,w,ts in blocks:
                mask=(1<<w)-1
                value*=scalar_coefficient(w,ts,(lx>>off)&mask,(lz>>off)&mask)
            ans.append((1j)**((x&z).bit_count()%4)*value)
        return ans
    oracle,oracle_time=time_batch(local_reference,3)
    assert max(abs(a-b) for a,b in zip(ref,oracle))<1e-12
    row={"n":n,"seed":seed,"terms":len(terms),"hidden_blocks":len(blocks),
         "queries":len(queries),"max_abs_error":err,
         "max_abs_expected":max(map(abs,ref)),
         "support":str(1<<n),"dense_complex128_bytes":str(16*(1<<n)),
         "packed_chart_bytes":(n+len(terms)+1)*((n+7)//8)+8*len(terms),
         "cold_chart_batch_s":t,"hidden_block_oracle_s":oracle_time,
         "first_query_ledger":out[0][1]}
    if n<=20:
        def dense_run():
            ind=np.arange(1<<n,dtype=np.uint64)
            phases=np.zeros(len(ind))
            for m,angle in terms:
                phases+=angle*(1-2*(np.bitwise_count(ind & np.uint64(m))%2).astype(np.int8))
            v=np.exp(1j*phases)/math.sqrt(len(ind))
            return [(1j)**((x&z).bit_count()%4)*np.vdot(v[ind^np.uint64(x)],
                    v*(1-2*(np.bitwise_count(ind & np.uint64(z))%2).astype(np.int8))) for x,z in queries]
        dense,dt=time_batch(dense_run,3)
        row.update(dense_batch_s=dt,dense_speedup=dt/t,
                   dense_max_abs_error=max(abs(y-v[0]) for y,v in zip(dense,out)))
        assert row["dense_max_abs_error"]<1e-12
    return row


def css_panel(seed):
    rng=random.Random(seed);code=rank_exchange_css64()
    basis=code.sx+code.lx
    # Physically represented 12-logical parity-phase state, with no logical
    # amplitude enumeration in the chart. The independent control uses the
    # repository's actual 4096-amplitude CSS observable engine.
    logical_terms=[(1<<j,rng.uniform(-.15,.15)) for j in range(12)]
    logical_terms += [((1<<j)|(1<<((j+1)%12)),rng.uniform(-.15,.15)) for j in range(12)]
    physical=[(xor(code.lz,m),a) for m,a in logical_terms]
    logical_state=np.array([np.exp(1j*sum(t*(-1)**par(m,w) for m,t in logical_terms))/64
                            for w in range(4096)])
    sector=MultiCSSSector(code,logical_state)
    engine=MultiCSSBatch(code)
    # Fresh coherent physical-Z rotation pattern; not a stochastic QEC
    # recovery or noisy gate extraction claim.
    noise=[(1<<j,rng.uniform(-.04,.04)) for j in rng.sample(range(64),8)]
    def reference(x,z):
        active=[(m,a) for m,a in noise if par(m,x)]
        total=0j
        for i in range(1<<len(active)):
            mask=z;factor=1+0j
            for j,(m,a) in enumerate(active):
                if i>>j&1:
                    mask^=m;factor*=1j*math.sin(2*a)
                else: factor*=math.cos(2*a)
            # Convert XZ to the engine's Hermitian convention.
            total+=factor*(1j)**(((x&z).bit_count()-(x&mask).bit_count())%4)*engine.pauli_expectation(sector,x,mask)
        return total
    queries=[(xor(code.lx,rng.randrange(1,4096)),xor(code.lz,rng.randrange(4096))) for _ in range(24)]
    queries += [(xor(code.lx,rng.randrange(1,4096)),0) for _ in range(24)]
    queries += [(g,0) for g in code.sx[:8]]
    queries += [(1<<i,0) for i in range(8)] # syndrome-changing negatives
    ref,rt=time_batch(lambda:[reference(x,z) for x,z in queries],3)
    def chart_run():
        c=PhaseChart(64,basis,terms=tuple(physical+noise))
        return [c.pauli(x,z) for x,z in queries]
    out,t=time_batch(chart_run,5)
    err=max(abs(a-b[0]) for a,b in zip(ref,out));assert err<1e-12
    return {"seed":seed,"data_qubits":64,"logical_qubits":12,
            "support_dimension":len(basis),"supported_basis_words":str(1<<len(basis)),
            "queries":len(queries),"physical_noise_generators":len(noise),
            "error":err,"max_work":max(v[1]["work"] for v in out),
            "max_nonzero_observable":max(map(abs,ref)),
            "nonzero_observables":sum(abs(a)>1e-12 for a in ref),
            "chart_batch_s":t,"css_heisenberg_reference_s":rt,"speedup":rt/t}


def css_full_coherent_panel(seed):
    rng=random.Random(seed)
    code=rank_exchange_css64()
    basis=code.sx+code.lx
    logical_terms=[(1<<j,rng.uniform(-.25,.25)) for j in range(12)]
    logical_terms.extend(((1<<j)|(1<<((j+1)%12)),rng.uniform(-.25,.25)) for j in range(12))
    physical=[(xor(code.lz,m),a) for m,a in logical_terms]
    angles=[rng.uniform(-.10,.10) for _ in range(64)]
    noise=[(1<<j,a) for j,a in enumerate(angles)]
    logical_state=np.array([np.exp(1j*sum(t*(-1)**par(m,w) for m,t in logical_terms))/64
                            for w in range(4096)])
    # Independent reference, working in the original CSS representation:
    # expand HALF of the active rotations at a time; hash by measured
    # stabilizer syndrome, join only compatible pairs, use a Walsh sum of
    # the explicit 4096-amplitude logical state for every logical Z mask.
    signatures=[(code.syndrome(0,1<<j)[1],code.logical_masks(0,1<<j)[1]) for j in range(64)]
    def half(active):
        a=[(0,0,1+0j)]
        for j in active:
            syn,logical=signatures[j];c=math.cos(2*angles[j]);s=1j*math.sin(2*angles[j])
            a=[(u,v,w*c) for u,v,w in a]+[(u^syn,v^logical,w*s) for u,v,w in a]
        grouped={}
        for u,v,w in a:
            grouped.setdefault(u,[]).append((v,w))
        return grouped,len(a)
    def reference(x,z):
        a,b=code.logical_masks(x,z)
        active=[j for j in range(64) if x>>j&1]
        l,lc=half(active[:len(active)//2]);r,rc=half(active[len(active)//2:])
        ind=np.arange(4096)
        walsh=np.conjugate(logical_state[ind^a])*logical_state
        for bit in range(12):
            ar=walsh.reshape(-1,2,1<<bit)
            h=ar[:,0,:].copy();k=ar[:,1,:].copy()
            ar[:,0,:]=h+k;ar[:,1,:]=h-k
        target=code.syndrome(x,z)[1]
        total=0j;matched=0
        for u,ls in l.items():
            rs=r.get(u^target,())
            for i,f in ls:
                for j,g in rs:
                    total+=f*g*walsh[b^i^j];matched+=1
        return total*(1j)**((x&z).bit_count()%4),lc+rc,matched
    # Preselected range of weights prevents reference memory explosion.
    queries=[]
    while len(queries)<8:
        x=xor(basis,rng.getrandbits(len(basis)))
        if 28<=x.bit_count()<=34:
            z=0 if len(queries)%2==0 else xor(code.lz,rng.randrange(4096))
            queries.append((x,z))
    ref,rt=time_batch(lambda:[reference(x,z) for x,z in queries],3)
    def chart_run():
        c=PhaseChart(64,basis,terms=tuple(physical+noise))
        return [c.pauli_partitioned(x,z,((1<<12)-1)<<len(code.sx),max_work=5_000_000) for x,z in queries]
    out,t=time_batch(chart_run,5)
    err=max(abs(a[0]-b[0]) for a,b in zip(ref,out));assert err<2e-12
    return {"seed":seed,"data_qubits":64,"logical_qubits":12,"physical_noise_generators":64,
            "queries":len(queries),"active_noise_range":[min(x.bit_count() for x,z in queries),
            max(x.bit_count() for x,z in queries)],"error":err,
            "max_nonzero_observable":max(abs(a[0]) for a in ref),
            "chart_batch_s":t,"independent_half_syndrome_join_s":rt,"speedup":rt/t,
            "max_half_subsets":max(a[1] for a in ref),"max_compatible_pairs":max(a[2] for a in ref),
            "max_chart_work":max(v[1]["work"] for v in out)}


def hard_control():
    rng=random.Random(831759)
    n=64
    masks=set()
    while len(masks)<128: masks.add(rng.getrandbits(n)|1)
    c=PhaseChart(n,tuple(1<<j for j in range(n)),terms=tuple((m,.017) for m in sorted(masks)))
    try:
        c.pauli(1,max_work=1_000_000)
    except ChartLimit:
        return "refused connected residual beyond work cap"
    raise AssertionError("hard control unexpectedly admitted")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    data={"format":"R5-phase-chart-v1","numpy":np.__version__,
          "hidden":[hidden_panel(n,573821+n) for n in (8,12,16,20,64,128,256)],
          "actual_css":[css_panel(s) for s in (617832,617833)],
          "actual_css_full_coherent":[css_full_coherent_panel(s) for s in (710081,710082)],
          "hard_control":hard_control()}
    Path(args.out).write_text(json.dumps(data,indent=2)+"\n")
    for row in data["hidden"]:
        print(row["n"],row["terms"],row["max_abs_error"],row["cold_chart_batch_s"],row.get("dense_speedup"),row["first_query_ledger"]["rank"],row["first_query_ledger"]["nullity"],row["first_query_ledger"]["work"])
    print(data["actual_css"], data["actual_css_full_coherent"], data["hard_control"])

if __name__=="__main__":main()
