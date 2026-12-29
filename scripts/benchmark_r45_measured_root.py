"""Full GF4096 measured root scan on independently constructed locator
and normalized evaluator; this is not a full syndrome decoder."""
import json,time
from pathlib import Path
from random import Random
from axiom_gtc.r45_projective import F,Emitter,pmul,padd,pdiv,peval,simulate_lanes
from axiom_gtc.r45_measured_root import scan,count
def main():
 m=35;d=12;r=Random(4546);inputs=[];cb={i:0 for i in range(4095*d)};want=0
 for lane in range(64):
  js=r.sample(range(4095),m);xs=[F.anti[j] for j in js];es=[r.randrange(1,4096) for _ in js];masks=[r.randrange(4096) for _ in range(4095)]
  D=[1]
  for x in xs:D=pmul(D,[x,1])
  R=[]
  for x,e in zip(xs,es):
   q,rem=pdiv(D,[x,1]);assert not rem
   c=F.mul(e,F.inv(peval(q,x)));R=padd(R,[F.mul(c,v) for v in q])
  R+= [0]*(m-len(R));assert all(peval(R,x)==e for x,e in zip(xs,es))
  inputs.append(sum(v<<(12*i) for i,v in enumerate(R+D[:-1])))
  for j,mask in enumerate(masks):
   for k in range(d):cb[d*j+k]|=((mask>>k)&1)<<lane
  want|=(sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2)<<lane
 b=Emitter();b.cbit=4095*d;now=time.monotonic();y,phase,c=simulate_lanes(inputs,2*m*d+d-1,scan(m,d,b),seed=4547,initial_classical=cb)
 assert y==inputs and phase==want and c['CCX']==count(d)
 r=dict(scope='full emitted measured root stage with precomputed normalized error evaluator; actual runtime mask bits; not complete decoder',width=2*m*d+d-1,valid_cases=len(inputs),counts=c,phase_errors=0,restoration_errors=0,elapsed=time.monotonic()-now)
 print(r,flush=True);Path('benchmarks/r45/measured_root_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
