"""Matched full GF4096 R46 root stage comparison, precomputed evaluator."""
import json,time
from pathlib import Path
from random import Random
from axiom_gtc.r45_projective import F,Emitter,pmul,padd,pdiv,peval,simulate_lanes
from axiom_gtc.r45_measured_root import scan,count
from axiom_gtc.r47_gray_root import gray_scan,optimized_basis,translation_cost

def main():
 m=35;d=12;r=Random(4714546);inputs=[];cb={i:0 for i in range(4095*d)};want=0
 for lane in range(64):
  js=r.sample(range(4095),m);xs=[F.anti[j] for j in js];es=[r.randrange(1,4096) for _ in js];masks=[r.randrange(4096) for _ in range(4095)]
  D=[1]
  for x in xs:D=pmul(D,[x,1])
  R=[]
  for x,e in zip(xs,es):
   q,rem=pdiv(D,[x,1]);assert not rem
   c=F.mul(e,F.inv(peval(q,x)));R=padd(R,[F.mul(c,v) for v in q])
  R+=[0]*(m-len(R));assert all(peval(R,x)==e for x,e in zip(xs,es))
  inputs.append(sum(v<<(12*i) for i,v in enumerate(R+D[:-1])))
  for j,mask in enumerate(masks):
   for k in range(d):cb[d*j+k]|=((mask>>k)&1)<<lane
  want|=(sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2)<<lane
 arms={};width=2*m*d+d-1
 for name,route in [('R45_multiplicative',scan),('R47_additive_gray',gray_scan)]:
  b=Emitter();b.cbit=4095*d;now=time.monotonic();y,p,c=simulate_lanes(inputs,width,route(m,d,b),seed=4714547,initial_classical=cb)
  assert y==inputs and p==want and c['CCX']==count(d)
  arms[name]={'width':width,'counts':dict(c),'phase_errors':0,'restoration_errors':0,'elapsed_seconds':time.monotonic()-now};print(name,arms[name],flush=True)
 basis=optimized_basis(m,d);result={'scope':'normalized evaluator root phase only; 64 matched full-weight synthetic inputs, runtime masks, signed primitive replay; not complete decoder or official KMB','seed':4714546,'cases':64,'degree':m,'field_degree':d,'basis':list(basis),'translation_costs':[translation_cost(m,d,a) for a in basis],'arms':arms}
 path=Path('benchmarks/r47/gray-root.json');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
