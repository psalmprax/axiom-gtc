"""R46 rank-84 projection through the actual R45 extraction entry point."""
import argparse,json,time
from random import Random
from pathlib import Path
from collections import Counter
from axiom_gtc import r45_projective as R
from axiom_gtc.r46_projected_tensor import projected_product84,certify_projection
from scripts.benchmark_r45_projective import synd

def run(cases,expected,seed,projector=None):
    m=35; b=R.Emitter(); t=time.monotonic()
    y,p,f=R.simulate_lanes(cases,889,R.extract_gates(m,b,fast=True,projector=projector),seed=seed)
    assert y==expected and p==0
    z,p,r=R.simulate_lanes(y,889,R.extract_gates(m,b,True,fast=True,projector=projector),seed=seed+1)
    assert z==cases and p==0
    co=Counter(f);co.update(r)
    return dict(forward=f,reverse=r,total=dict(co),elapsed_seconds=time.monotonic()-t,width=889,phase_errors=0,restoration_errors=0)

def main():
    arg=argparse.ArgumentParser();arg.add_argument('--cases',type=int,default=64);args=arg.parse_args(); n=args.cases
    basis=certify_projection(); rng=Random(464601); cases=[]; expected=[];refused=0
    while len(cases)<n:
      err={R.F.anti[i]:rng.randrange(1,4096) for i in rng.sample(range(4095),35)}; S=synd(err,35)
      try:out,heads,c,*_=R.direct_error_values(S,False)
      except (ValueError,AssertionError):refused+=1;continue
      assert out==err
      cases.append(sum(v<<(12*i) for i,v in enumerate(S)));expected.append(sum(v<<(24*i) for i,v in enumerate(heads))|(c<<840))
    a=tuple(range(24)); b=tuple(range(24,48)); target=tuple(range(48,60));mask=tuple(range(24));helper=60
    rng=Random(464602); xs=[rng.randrange(1<<60) for _ in range(256)];ms=[rng.randrange(1<<24) for _ in xs];ms[0]=0; ms[1]=1;ms[2]=(1<<24)-1
    cb={j:sum(((m>>j)&1)<<i for i,m in enumerate(ms)) for j in mask};orig=R.projected_product
    # Old HMR IDs must not overlap runtime mask IDs.
    builder=R.Emitter();builder.cbit=24
    s,p,old=R.simulate_lanes(xs,61,orig(builder,a,b,target,mask,helper),seed=464603,initial_classical=cb)
    t,phase,new=R.simulate_lanes(xs,61,projected_product84(R.Emitter(),a,b,target,mask,helper),seed=464603,initial_classical=cb)
    assert t==s and p==phase==0
    print('projection',old,new,'basis',basis, flush=True)
    baseline=run(cases,expected,464604); print('baseline',baseline,flush=True)
    candidate=run(cases,expected,464604,projector=projected_product84)
    print('candidate',candidate,flush=True)
    receipt=dict(scope='isolated trilinear rank projection, full R45 generic extraction and restoration, not complete KMB',basis_coefficients=basis,random_mask_arbitrary_target_cases=len(xs),projection_baseline=old,projection_candidate=new,full_weight_cases=n,refused=refused,baseline=baseline,candidate=candidate)
    Path('benchmarks/r45/r46_projected_tensor_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
