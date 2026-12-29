"""Independent finite-field fixtures and exact one-bank transcript receipts."""
import json,time,random,itertools,hashlib
from pathlib import Path
import numpy as np
from axiom_gtc.r41_series_transcript import *
from axiom_gtc.r41_series_gates import *
from axiom_gtc.omega_tower_field import tensor,mul as bitmul
ROOT=Path(__file__).resolve().parents[1]
def syndrome(f,n,errors):
    out=[0]*n
    for j,e in errors.items():
        a=f.power(f.primitive,j);p=a
        for k in range(n):out[k]^=f.mul(e,p);p=f.mul(p,a)
    return out
def recovered(f,t):
    xs=np.array(f.anti[:f.order]);p,q,w=quotient_evaluate_many(t,xs,f);roots=np.flatnonzero(q==0)
    if np.any(w[roots]==0):raise ArithmeticError('singular root')
    return {int(j):f.mul(f.mul(f.square(int(p[j])),f.inv(int(w[j]))),f.inv(int(xs[j]))) for j in roots}
def fixture(f,w,rng,leading_zero=False):
    js=rng.sample(range(f.order),w);es=[rng.randrange(1,f.size) for _ in js]
    if leading_zero and w>=2:
        t=0
        for j,e in zip(js[:-1],es[:-1]):t^=f.mul(e,f.power(f.primitive,j))
        if not t:return fixture(f,w,rng,True)
        es[-1]=f.mul(t,f.inv(f.power(f.primitive,js[-1])))
    return dict(zip(js,es))
def verify_one(f,n,errors,phase_seed):
    a=syndrome(f,n,errors);stats={};t=a.copy();quotient_encode_inplace(t,f,stats)
    blocks=quotient_blocks(t);p,q=quotient_rational(t,f)
    assert len(q)-1==len(errors) and (len(p)<len(q) or p==[0])
    got=recovered(f,t);assert got==errors and syndrome(f,n,got)==a
    back=t.copy();quotient_decode_inplace(back,f);assert back==a
    rng=random.Random(phase_seed);masks=[rng.randrange(f.size) for _ in range(f.order)]
    phase=lambda d:sum((v&masks[k]).bit_count() for k,v in d.items())%2
    assert phase(got)==phase(errors)
    fixed=a.copy();fixed_generic_encode_inplace(fixed,f);fixed_matches=fixed==t
    fixed_generic_decode_inplace(fixed,f);assert fixed==a
    return dict(weight=len(errors),leading_zero=(bool(errors) and not a[0]),syndrome=a,errors=errors,transcript=t,
      blocks=[dict(start=j,d=d,complete=complete) for j,d,c,complete in blocks],degree_denominator=len(q)-1,phase=phase(got),fixed_generic_matches=fixed_matches,stats=stats,
      transcript_sha256=hashlib.sha256(repr(t).encode()).hexdigest())
def main():
    start=time.perf_counter();f=Field(3);count=0;generic=0;non_generic=0
    for k in range(3):
        for js in itertools.combinations(range(f.order),k):
            for es in itertools.product(range(1,f.size),repeat=k):
                errors=dict(zip(js,es));a=syndrome(f,4,errors);t=a.copy();quotient_encode_inplace(t,f)
                assert {j:e for j in range(f.order) if (e:=quotient_error_value_at(t,f.power(f.primitive,j),f))}==errors
                z=t.copy();quotient_decode_inplace(z,f);assert z==a
                fixed=a.copy();fixed_generic_encode_inplace(fixed,f);generic+=fixed==t;non_generic+=fixed!=t;count+=1
    print('GF8 exhaustive',count,generic,non_generic,flush=True)
    f=Field(12);rng=random.Random(4101);rows=[]
    for rep in range(2):
        for w in (0,1,2,5,10,20,30,35):
            errors=fixture(f,w,rng);r=verify_one(f,70,errors,4102+len(rows));rows.append(r);print('full',len(rows),w,r['fixed_generic_matches'],r['stats'],flush=True)
    for rep in range(2):
        for w in (2,5,10,35):
            errors=fixture(f,w,rng,True);r=verify_one(f,70,errors,4102+len(rows));assert r['leading_zero'];rows.append(r);print('leading zero',len(rows),w,r['fixed_generic_matches'],flush=True)
    stress=[]
    for rep in range(256):
        w=rng.randrange(36);errors=fixture(f,w,rng);a=syndrome(f,70,errors);t=a.copy();quotient_encode_inplace(t,f);fixed=a.copy();fixed_generic_encode_inplace(fixed,f);ok=fixed==t
        fixed_generic_decode_inplace(fixed,f);assert fixed==a
        stress.append(dict(weight=w,generic_match=ok,blocks=len(quotient_blocks(t)),leading_zero=bool(errors) and not a[0]))
    # Basis-tensor verification for all field multiplication inputs using
    # bilinearity: 144 independent pairs suffice for all 16M GF12 pairs.
    checks=0
    for d in (3,6,12):
        T=tensor(d)
        for i in range(d):
            for j in range(d):
                z=0
                for a,b,o in T:
                    if a>>i&1 and b>>j&1:z^=o
                assert z==bitmul(1<<i,1<<j,d);checks+=1
    out=dict(scope='exact research one-bank transcript, planted synthetic GF4096 syndromes; no actual competition decoder',gf8=dict(exhaustive=count,fixed_generic=generic,non_generic=non_generic),full=rows,fixed_stress=stress,tensor_basis_checks=checks,unit_series_70=unit_counts(70,12),nonunit_series_70=scaled_counts(70,12),fixed_generic_70=fixed_generic_counts(70,12),elapsed_seconds=time.perf_counter()-start)
    (ROOT/'benchmarks/r41/series_receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print('FULL',len(rows),'fixed stress generic',sum(r['generic_match'] for r in stress),'non-generic',sum(not r['generic_match'] for r in stress),'unit',out['unit_series_70'],'nonunit',out['nonunit_series_70'],'fixed',out['fixed_generic_70'],'seconds',out['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
