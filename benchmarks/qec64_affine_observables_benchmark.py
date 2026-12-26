"""Measure compact physical-basis sample output, without instantiating the 16M support."""
import argparse,json,math,platform,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.css_code_sector import CSSCode,CSSCodeSector
from axiom_gtc.css_affine_observables import sample_z,pauli_expectation
D=Path(__file__).parent

def code():
    a=json.loads((D/'qec64-root-affine-geometry.json').read_text())
    return CSSCode(64,tuple(map(int,a['x_stabilizers'])),tuple(map(int,a['z_stabilizers'])),int(a['logical_x_witness']),int(a['logical_z_witness']))
def loop_reference(sector,count,seed):
    """Independent coefficient-by-coefficient affine output; same RNG draws."""
    rng=np.random.default_rng(seed);flags=rng.random(count)>=abs(sector.state[0])**2
    raw=rng.integers(0,1<<len(sector.code.sx),size=count,dtype=np.uint64)
    out=np.empty(count,np.uint64)
    for i,mask in enumerate(raw):
        b=sector.code.lx if flags[i] else 0
        for j,g in enumerate(sector.code.sx):
            if (int(mask)>>j)&1:b^=g
        out[i]=b^sector.x
    return out

def reference_expectation(s,x,z):
    # Explicit row parity and 2x2 logical operation, independent of packed syndrome.
    c=s.code
    if any((x&r).bit_count()%2 for r in c.sz) or any((z&r).bit_count()%2 for r in c.sx):return 0j
    a=(x&c.lz).bit_count()%2;b=(z&c.lx).bit_count()%2
    v=complex(0)
    for j in (0,1):v+=s.state[j^a].conjugate()*s.state[j]*((-1)**(j*b))
    return v*(1j**((x&z).bit_count()%4))*(-1)**(((x&s.z).bit_count()+(z&s.x).bit_count())%2)

def run(count=100000):
    c=code();s=CSSCodeSector(c,np.array([.6,.8j]));s.pauli(1<<2,1<<19)
    rows=[]
    for seed in (261226,261227,261228):
        t=time.perf_counter();a=loop_reference(s,count,seed);ref=time.perf_counter()-t
        t=time.perf_counter();b=sample_z(s,count,seed=seed);fast=time.perf_counter()-t
        assert np.array_equal(a,b)
        assert all(c.branch(int(word)^s.x) is not None for word in b[::max(1,count//1000)])
        logical_ones=sum(((int(word)^s.x)&c.lz).bit_count()%2 for word in b)
        rows.append({'seed':seed,'samples':count,'matching_samples':count,'logical_ones':logical_ones,'reference_seconds':ref,'vectorized_seconds':fast,'speedup':ref/fast})
    rng=np.random.default_rng(601);err=0.;pairs=[]
    for i in range(512):
        if i%2:
            x=z=0
            for g in c.sx:
                if rng.integers(2):x^=g
            for g in c.sz:
                if rng.integers(2):z^=g
            if rng.integers(2):x^=c.lx
            if rng.integers(2):z^=c.lz
        else:x=int(rng.bit_generator.random_raw());z=int(rng.bit_generator.random_raw())
        e=abs(reference_expectation(s,x,z)-pauli_expectation(s,x,z));err=max(err,e)
    assert err<1e-12
    ref=statistics.median(r['reference_seconds'] for r in rows);fast=statistics.median(r['vectorized_seconds'] for r in rows)
    return {'source':json.loads((D/'qec64-root-affine-geometry.json').read_text()),'python':platform.python_version(),'numpy':np.__version__,'allocated_data':64,'logical_qubits':1,
       'basis_support':c.basis_support,'combined_support':s.support,'sparse_cap':1000000,'no_full_materialization':True,
       'matched_sample_trials':rows,'median_reference_seconds':ref,'median_vectorized_seconds':fast,'speedup_ratio_of_medians':ref/fast,
       'matched_Pauli_expectations':512,'max_expectation_error':err,'sample_output_bytes':count*8,
       'scope':'Actual new root-family CSS sector, matched physical-basis indices with identical seeded RNG and independent affine bit-loop reference. Includes preparation of lookup tables and output; no full support allocation, hardware or general 64-qubit speed claim.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--samples',type=int,default=100000);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.samples),indent=2)+'\n')
