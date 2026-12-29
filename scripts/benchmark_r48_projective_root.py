"""Actual signed scan on variable-leading locator at all 4095 sites."""
from pathlib import Path
import json,time,random
from axiom_gtc.r45_projective import F,Emitter,pmul,padd,pdiv,peval,simulate_lanes
from axiom_gtc.r48_projective_root import scan

def main():
 m=35;d=12;r=random.Random(484921);inputs=[];cb={i:0 for i in range(4095*d)};want=0;rows=[]
 for lane in range(64):
  # Every weight 0..35 plus a second spread of safe weights. In lower-weight
  # padded inputs locator may have degree <m or have zero roots as padding.
  w=lane if lane<=35 else lane-36
  js=r.sample(range(4095),w);xs=[F.anti[j] for j in js];es=[r.randrange(1,4096) for _ in js];masks=[r.randrange(4096) for _ in range(4095)]
  D=[1]
  for x in xs:D=pmul(D,[x,1])
  R=[]
  for x,e in zip(xs,es):
   q,rem=pdiv(D,[x,1]);assert not rem
   c=F.mul(e,F.inv(peval(q,x)));R=padd(R,[F.mul(c,v) for v in q])
  R+=[0]*(m-len(R));assert all(peval(R,x)==e for x,e in zip(xs,es))
  scale=r.randrange(1,4096);D=[F.mul(scale,v) for v in D]
  if lane%2==0:D=[0]*(m-w)+D
  else:D+= [0]*(m+1-len(D))
  inputs.append(sum(v<<(12*i) for i,v in enumerate(R+D)))
  for j,mask in enumerate(masks):
   for k in range(d):cb[d*j+k]|=((mask>>k)&1)<<lane
  want|=(sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2)<<lane
  rows.append(dict(weight=w,scale=scale,padded=lane%2==0))
 b=Emitter();b.cbit=4095*d;now=time.monotonic();basis=(2786,1256,658,2138,195,6,648,3593,1232,2713,2122,3561)
 y,p,c=simulate_lanes(inputs,863,scan(m,d,b,basis=basis,optimize_linear=True),seed=484922,initial_classical=cb)
 assert y==inputs and p==want and c['CCX']==45045
 receipt=dict(scope='variable leading locator and already normalized evaluator root phase; not normalization or full decoder',cases=64,width=863,basis=basis,counts=c,phase_errors=0,restoration_errors=0,seed=484921,rows=rows,elapsed_s=time.monotonic()-now)
 Path('benchmarks/r48/projective-root.json').write_text(json.dumps(receipt,indent=2)+'\n');print({k:v for k,v in receipt.items() if k!='rows'})
if __name__=='__main__':main()
