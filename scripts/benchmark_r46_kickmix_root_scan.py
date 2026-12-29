"""Actual full normalized root scan; input assumes locator and error evaluator."""
from pathlib import Path
import argparse,json,hashlib,importlib.util
from random import Random
from axiom_gtc import r45_projective as R
from axiom_gtc.r45_measured_root import scan
from scripts.benchmark_r46_kickmix_bridge import run,sha
import kickmix as km

def panel(m,n,seed):
    rng=Random(seed);xs=[];phases=0;rows=[]
    cb={j:0 for j in range(4095*12)}
    for lane in range(n):
        positions=rng.sample(range(4095),m);roots=[R.F.anti[i] for i in positions];vals=[rng.randrange(1,4096) for _ in roots]
        masks=[rng.randrange(4096) for _ in range(4095)]
        locator=[1]
        for x in roots:locator=R.pmul(locator,[x,1])
        assert locator[-1]==1 and len(locator)==m+1
        eval_poly=[0]*m
        for x,v in zip(roots,vals):
            quotient,remainder=R.pdiv(locator,[x,1]);assert not remainder
            den=R.peval(quotient,x);assert den
            factor=R.F.mul(v,R.F.inv(den))
            for i,c in enumerate(quotient):eval_poly[i]^=R.F.mul(c,factor)
        assert all(R.peval(eval_poly,x)==v for x,v in zip(roots,vals))
        assert all(R.peval(locator,x)==0 for x in roots)
        q=tuple(eval_poly)+tuple(locator[:-1]);xs.append(sum(v<<(i*12) for i,v in enumerate(q)))
        phases|=(sum((v&masks[j]).bit_count() for j,v in zip(positions,vals))%2)<<lane
        for j,v in enumerate(masks):
            for i in range(12):
                if v>>i&1:cb[j*12+i]|=1<<lane
        rows.append(dict(positions=positions,values=vals,locator=locator,evaluator=eval_poly))
    return xs,cb,phases,rows

def main():
    a=argparse.ArgumentParser();a.add_argument("out",type=Path);a.add_argument("--m",type=int,default=35);a.add_argument("--shots",type=int,default=64);a.add_argument("--subspace-source",type=Path);a.add_argument("--optimize-linear",action="store_true");args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    xs,cb,phases,rows=panel(args.m,args.shots,464815)
    b=R.Emitter();b.cbit=4095*12
    (args.out/"root-scan-input.json").write_text(json.dumps(dict(seed=464815,m=args.m,shots=args.shots,phase_mask=hex(phases),rows=rows),
      separators=(",",":"))+"\n")
    if args.subspace_source:
        spec=importlib.util.spec_from_file_location("axiom_gtc.r47_additive_root",args.subspace_source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        basis=(2786,1256,658,2138,195,6,648,3593,1232,2713,2122,3561) if args.optimize_linear else (191,2496,2205,3853,1346,2252,705,1043,2204,2422,2238,2320)
        if args.optimize_linear:gates=module.scan(args.m,12,b,basis=basis,optimize_linear=True);label="subspace-linear"
        else:gates=module.scan(args.m,12,b,basis=basis);label="subspace"
    else:gates=scan(args.m,12,b);label="baseline"
    receipt=run(args.out,f"full-normalized-root-m{args.m}-{label}",gates,24*args.m+11,"direct",xs,xs,phases,cb,seed=464816)
    if args.subspace_source:receipt.update(subspace_source_sha256=sha(args.subspace_source),basis=basis)
    receipt.update(scope="complete normalized locator/evaluator root scan; not syndrome-to-locator normalization",kickmix_sha256=sha(km.__file__))
    (args.out/"root-scan-summary.json").write_text(json.dumps(receipt,indent=2)+"\n")
if __name__=="__main__":main()
