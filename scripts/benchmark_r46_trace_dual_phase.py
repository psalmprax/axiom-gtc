"""Actual R46 full-size 35-root trace-dual phase; no generic-mask admission."""
import argparse,json,random,time
from pathlib import Path
from axiom_gtc.r45_projective import F,chart,extract,synthesize,peval,simulate_lanes,node_chart
from axiom_gtc.r42_syndrome_character import dual_tables,trace
from axiom_gtc.r46_trace_dual_phase import (residue_value,root_sum_reference,residue_phase_gates, residue_phase_dual_gates, phase_cost,input_masks,admit_masks,highest_mask_degree_coefficient)

def sample(seed,n):
 rng=random.Random(seed);fw,_=dual_tables(12);m=35;U=node_chart(m)[0];out=[];refused=0
 while len(out)<n:
  xs=rng.sample(list(F.anti[:F.order]),m);err=[rng.randrange(1,4096) for _ in xs];S=[]
  for k in range(1,71):
   z=0
   for x,e in zip(xs,err):z^=F.mul(e,F.power(x,k))
   S.append(z)
  try:h,carry,flags=extract(chart(S));N,D=synthesize(h,flags)
  except ValueError:refused+=1;continue
  if len(D)!=m+1:raise ArithmeticError('degree')
  z=F.inv(D[-1]);N=[F.mul(z,x) for x in N]+[0]*(m-len(N));D=[F.mul(z,x) for x in D]
  der=[D[j] if j&1 else 0 for j in range(1,len(D))]
  assert all(peval(D,x)==0 and F.mul(e,F.mul(F.mul(x,peval(U,x)),peval(der,x)))==peval(N,x) for x,e in zip(xs,err))
  out.append((xs,err,N,D));
 return out,refused

def main():
 p=argparse.ArgumentParser();p.add_argument('--cases',type=int,default=32);p.add_argument('--output',type=Path);a=p.parse_args();rng=random.Random(463491);cases,refused=sample(463490,a.cases);m=35;fw,_=dual_tables(12);U=node_chart(m)[0];rows=[]
 for L in (0,1,2,8,16,24,32,35):
  now=time.monotonic();inputs=[];cb={b:0 for b in range(12*(L+1))};want=0
  for lane,(xs,err,N,D) in enumerate(cases):
   W=[rng.randrange(4096) for _ in range(L+1)];W[-1]=W[-1] or 1
   val=residue_value(N,D,W);assert val==root_sum_reference(N,D,W)
   masks=[fw[F.mul(F.mul(x,peval(U,x)),peval(W,x))] for x in xs]
   bit=sum((e&mask).bit_count() for e,mask in zip(err,masks))&1;assert bit==trace(val,F)
   want|=bit<<lane;inputs.append(sum(v<<(12*i) for i,v in enumerate(N+D[:-1])))
   for k,w in enumerate(W):
    for i in range(12):cb[12*k+i]|=((fw[w]>>i)&1)<<lane
  y,phase,counts=simulate_lanes(inputs,24*m,residue_phase_gates(m,L),initial_classical=cb)
  assert y==inputs and phase==want and counts.get('CCX',0)==phase_cost(m,L)['ccx']
  y2,phase2,counts2=simulate_lanes(inputs,24*m,residue_phase_dual_gates(m,L),initial_classical=cb)
  assert y2==inputs and phase2==want
  r=dict(L=L,**phase_cost(m,L),counts=counts,dual_power_counts=counts2,dual_power_phase_errors=0,dual_power_restoration_errors=0,dual_power_ccx=counts2.get('CCX',0),verified_cases=len(cases),phase_errors=0,restoration_errors=0,elapsed_s=time.monotonic()-now);rows.append(r);print(r,flush=True)
 # Positive anchors and explicit dense mask controls over all nonzero positions.
 positive=0;negative=0;highest=0
 for L in (0,2,8,35):
  W=[rng.randrange(4096) for _ in range(L+1)];W[-1]=W[-1] or 1
  masks=input_masks(m,W);assert admit_masks(m,L,masks)==tuple(W);positive+=1
  if L:assert admit_masks(m,L-1,masks) is None;negative+=1
 for _ in range(64):
  masks=[rng.randrange(4096) for _ in range(4095)]
  # A nonzero leading coefficient proves every low-degree route impossible.
  highest+=bool(highest_mask_degree_coefficient(m,masks))
  assert admit_masks(m,35,masks) is None;negative+=1
 r=dict(scope='exact research phase conditional on pre-normalized monic locator and numerator from actual 35-root extraction; low-degree W only; no official/full decoder claim',generic_extraction_refusals=refused,positive_mask_admission_tests=positive,negative_mask_refusals=negative,random_masks=64,random_exact_degree_4094_witness=highest,rows=rows)
 if a.output:a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps(r,indent=2)+'\n')
 print(json.dumps({k:v for k,v in r.items() if k!='rows'}),flush=True)
if __name__=='__main__':main()
