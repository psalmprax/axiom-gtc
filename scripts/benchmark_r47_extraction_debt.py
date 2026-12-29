"""Full generic R46 extraction + diagonal mark + reverse (64 matched cases)."""
import json,time
from pathlib import Path
from random import Random
from axiom_gtc.r45_projective import F,Emitter,direct_error_values,simulate_lanes,extract_gates
from axiom_gtc.r46_projected_tensor import projected_product84
from axiom_gtc.r47_extraction_debt import paired_extraction

def main():
 m=35;r=Random(471864);xs=[];ys=[];attempts=0
 while len(xs)<64:
  attempts+=1;err={F.anti[j]:r.randrange(1,4096) for j in r.sample(range(4095),m)};S=[0]*(2*m)
  for x,e in err.items():
   for i in range(2*m):S[i]^=F.mul(e,F.power(x,i+1))
  try:out,heads,c,*_=direct_error_values(S,False)
  except (ValueError,AssertionError):continue
  assert out==err;xs.append(sum(v<<(i*12) for i,v in enumerate(S)));ys.append(sum(v<<(i*24) for i,v in enumerate(heads))|(c<<(24*m)))
 mark=(('PZ',(0,),(1,)),('CZ',(12,24),()),('PZ',(27,),(0,)),('CZ',(311,839),()))
 cb={0:0xaaaaaaaaaaaaaaaa,1:(1<<64)-1};want=sum((((y&1)^(((y>>12)&1)&((y>>24)&1))^(((y>>27)&1)&((cb[0]>>i)&1))^(((y>>311)&1)&((y>>839)&1)))<<i) for i,y in enumerate(ys))
 arms={}
 for name in ('R46_exact_per_scale','R47_paired_debt','R47_paired_division_credit'):
  b=Emitter();b.cbit=2
  def ref():
   yield from extract_gates(m,b,fast=True,projector=projected_product84);yield from mark;yield from extract_gates(m,b,True,fast=True,projector=projected_product84)
  start=time.monotonic();z,p,c=simulate_lanes(xs,889,ref() if name=='R46_exact_per_scale' else paired_extraction(m,b,mark,division_credit=name=='R47_paired_division_credit'),seed=472164,initial_classical=cb)
  assert z==xs and p==want;arms[name]={'width':889,'counts':dict(c),'phase_errors':0,'restoration_errors':0,'classical_bit_count':b.cbit,'elapsed_seconds':time.monotonic()-start};print(name,arms[name],flush=True)
 result={'scope':'64 matched generic full-weight extraction + nontrivial diagonal marker + restore; deferred phase only admitted on full paired composition; no KMB export or complete decoder','cases':64,'attempts':attempts,'refused':attempts-64,'seed':471864,'mark':mark,'arms':arms}
 path=Path('benchmarks/r47/paired-extraction-debt.json');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
