"""64 full-weight independent syndrome cases through the integrated paired chart."""
from pathlib import Path
import json,time,random
from axiom_gtc.r45_projective import F,Emitter,direct_error_values,simulate_lanes,pdiv,pmul,padd,trim
from axiom_gtc.r46_synthesis import promised_reference
from axiom_gtc.r46_half_bezout import split_locator,bezout_reference
from axiom_gtc.r48_integrated_chart import paired_chart

def main():
 m=35;r=random.Random(484681);inputs=[];want=0;attempts=0;refused={};rows=[]
 while len(inputs)<64:
  attempts+=1;err={F.anti[j]:r.randrange(1,4096) for j in r.sample(range(4095),m)};S=[0]*(2*m)
  for x,e in err.items():
   for i in range(2*m):S[i]^=F.mul(e,F.power(x,i+1))
  try:
   out,heads,c,*_=direct_error_values(S,False);assert out==err
   N,D=promised_reference(heads,c);seed=c>>12
   if not seed:raise ValueError('zero borrowed base')
   p,q,_=bezout_reference(D,True);a,b=split_locator(D,True)
   A,B=a,b
   while len(B)>1:_,R=pdiv(A,B);A,B=B,R
   g=B[0]
  except ValueError as ex:refused[str(ex)]=refused.get(str(ex),0)+1;continue
  p=[F.mul(v,seed) for v in p];q=[F.mul(v,seed) for v in q]
  assert trim(padd(pmul(a,p),pmul(b,q)))==[seed]
  # Check that actual error recovery agrees when projective seed is accounted
  # for, independently of the emitted chart marker.
  from axiom_gtc.r45_projective import peval,node_chart
  U,_=node_chart(m)
  for x,e in err.items():
   h=F.mul(x,F.square(peval(p,x)))^F.square(peval(q,x))
   den=F.mul(F.mul(x,peval(U,x)),F.square(seed))
   assert F.mul(F.mul(peval(N,x),h),F.inv(den))==e
  lane=len(inputs);want|=(((p[0]&1)&((q[-1]>>1)&1))^(((N[0]>>3)&1)&((g>>2)&1)))<<lane
  inputs.append(sum(v<<(i*12) for i,v in enumerate(S)))
  rows.append(dict(syndrome=[hex(v) for v in S],seed=seed,scale=D[-1],gcd=g))
 b=Emitter();now=time.monotonic();z,p,c=simulate_lanes(inputs,889,paired_chart(m,b),seed=484682)
 assert z==inputs and p==want,(sum(v!=w for v,w in zip(z,inputs)),(p^want).bit_count())
 receipt=dict(scope='integrated generic extraction+synthesis+seeded projective Bezout+two diagonal CZ markers+restoration; not normalized evaluator or complete decoder',cases=64,attempts=attempts,refused=refused,width=889,counts=c,phase_errors=0,restoration_errors=0,expected_phase_mask=hex(want),root_values_reference_only=2240,seed=484681,classical_bit_count=b.cbit,elapsed_s=time.monotonic()-now,rows=rows)
 Path('benchmarks/r48/integrated-chart.json').write_text(json.dumps(receipt,indent=2)+'\n');print({k:v for k,v in receipt.items() if k!='rows'})
if __name__=='__main__':main()
