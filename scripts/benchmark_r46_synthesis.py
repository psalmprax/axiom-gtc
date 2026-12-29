"""Full-size measured synthesis/reverse experiment, generic nonzero chart."""
import argparse,json,time
from pathlib import Path
from random import Random
from axiom_gtc.r45_projective import F,Emitter,direct_error_values,simulate_lanes
from axiom_gtc.r46_synthesis import promised_reference,layout,synth_gates
from scripts.benchmark_r45_projective import synd

def main():
 p=argparse.ArgumentParser();p.add_argument('--cases',type=int,default=64);p.add_argument('--optimized',action='store_true');p.add_argument('--debt',action='store_true');args=p.parse_args(); assert not args.debt or args.optimized;rng=Random(464620);m=35;N,D,_=layout(m);xs=[];ys=[];fail=[];attempts=0
 while len(xs)<args.cases:
  attempts+=1;err={F.anti[i]:rng.randrange(1,4096) for i in rng.sample(range(4095),m)};S=synd(err,m)
  try:
   out,h,c,*_=direct_error_values(S,False)
   assert out==err
   n,d=promised_reference(h,c)
  except ValueError as ex:fail.append(str(ex));continue
  xs.append(sum(v<<(24*j) for j,v in enumerate(h))|(c<<(24*m)))
  y=(c>>12)<<(24*m+12)
  for wds,vals in ((N,n),(D,d)):
   assert len(vals)==len(wds)
   for w,v in zip(wds,vals):
    for i,q in enumerate(w):y|=((v>>i)&1)<<q
  ys.append(y)
 print('panel',attempts,len(fail),fail,flush=True)
 b=Emitter();now=time.monotonic();debt={} if args.debt else None;y,p,f=simulate_lanes(xs,889,synth_gates(m,b,optimized=args.optimized,debt=debt),seed=46503)
 assert y==ys and (args.debt or p==0);print('forward',f,time.monotonic()-now,'phase debt',p.bit_count(),flush=True)
 if args.debt:
  # Standalone mid-stage phase is intentionally pending. A real diagonal
  # marker is inserted and then the original head/carry is restored.
  from collections import Counter
  wire1=N[0][0];wire2=D[-1][1];want=sum((((v>>wire1)&1)&((v>>wire2)&1))<<i for i,v in enumerate(ys));b=Emitter();debt={};counts=Counter()
  def composed():
   yield from synth_gates(m,b,optimized=True,debt=debt)
   yield 'CZ',(wire1,wire2),()
   for e in synth_gates(m,b,True,optimized=True,debt=debt):counts[e[0]]+=1;yield e
  z,p,_=simulate_lanes(xs,889,composed(),seed=46503);r=dict(counts);assert not debt
 else:z,p,r=simulate_lanes(y,889,synth_gates(m,b,True,optimized=args.optimized),seed=46504);want=0
 assert z==xs and p==want;print('reverse',r,time.monotonic()-now,flush=True)
 receipt=dict(scope='generic full-weight 35-head scaled polynomial synthesis and exact inverse only, not KMB or normalized evaluator',optimized=args.optimized,deferred_phase_debt=args.debt,cases=len(xs),attempts=attempts,refusal_reasons=fail,width=889,forward=f,reverse=r,total_CCX=f['CCX']+r['CCX'],phase_errors=0,value_errors=0,restoration_errors=0,elapsed_seconds=time.monotonic()-now,
   source_core_CCX=232407,source_R39plus_static=317207,root_and_extraction_plus_synthesis_CCX=232407+f['CCX']+r['CCX'])
 out=Path('benchmarks/r45/r46_synthesis_debt_receipt.json' if args.debt else 'benchmarks/r45/r46_synthesis_optimized_receipt.json' if args.optimized else 'benchmarks/r45/r46_synthesis_receipt.json');out.write_text(json.dumps(receipt,indent=2)+'\n');print(receipt)
if __name__=='__main__':main()
