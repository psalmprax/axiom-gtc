"""Compare shared half-degree normalization against full derivative Euclid."""
import json,random,time,statistics
from pathlib import Path
from axiom_gtc.r45_projective import F,direct_error_values,peval,node_chart,pmul,pmod
from axiom_gtc.r46_synthesis import promised_reference
from axiom_gtc.r48_joint_normalization import baseline,joint,transformed_mask
from scripts.benchmark_r45_projective import synd

def main():
 r=random.Random(484823);rows=[];attempts=0;m=35;U,_=node_chart(m)
 while len(rows)<128:
  attempts+=1;err={F.anti[j]:r.randrange(1,4096) for j in r.sample(range(4095),m)}
  try:
   out,h,c,*_=direct_error_values(synd(err,m),False);assert out==err
   N,D=promised_reference(h,c)
  except ValueError:continue
  t=time.monotonic();R0,counts0=baseline(N,D);time0=time.monotonic()-t
  t=time.monotonic();R1,counts1=joint(N,D);time1=time.monotonic()-t
  der=[D[j] if j&1 else 0 for j in range(1,len(D))]
  assert R0==R1 and pmod(pmul(R1,der),D)==pmod(N,D)
  for x,e in err.items():
   v=peval(R1,x);u=peval(U,x);assert F.mul(v,F.inv(F.mul(x,u)))==e
   mask=r.randrange(4096);assert (v&transformed_mask(x,mask,u)).bit_count()%2==(e&mask).bit_count()%2
  rows.append(dict(baseline=counts0,joint=counts1,baseline_seconds=time0,joint_seconds=time1))
 fields=('nontrivial_products','nontrivial_inverses')
 total={a:{k:sum(row[a].get(k,0) for row in rows) for k in fields} for a in ('baseline','joint')}
 out=dict(scope='host word-level exact normalization and arbitrary mask transform only; no native gate or integration claim',cases=len(rows),attempts=attempts,root_values_checked=m*len(rows),totals=total,median_seconds={a:statistics.median(row[a+'_seconds'] for row in rows) for a in ('baseline','joint')},rows=rows)
 Path('benchmarks/r48/joint-normalization.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'})
if __name__=='__main__':main()
