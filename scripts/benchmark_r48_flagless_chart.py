"""Word-level full panel and actual local encoding tests."""
import json,time
from pathlib import Path
from axiom_gtc.r45_projective import chart,extract,Emitter,simulate_lanes
from axiom_gtc.r48_flagless_chart import encode,decode,inverse_extract,local_encode
from scripts.benchmark_r46_zerochart import panel,synd

def run_kernel(d,cases):
 h=tuple(range(d));z=tuple(range(d,2*d));f=2*d;finite=f+1;helpers=tuple(range(finite+1,finite+d));width=finite+d
 xs=[a|(e<<d)|(flag<<f)|(fin<<finite) for a,e,flag,fin in cases]
 want=[(e if flag else a)|(e<<d)|(fin<<finite) for a,e,flag,fin in cases]
 b=Emitter();y,p,c=simulate_lanes(xs,width,local_encode(b,h,z,f,finite,helpers))
 assert y==want and p==0
 b=Emitter();v,p,rev=simulate_lanes(y,width,local_encode(b,h,z,f,finite,helpers,True))
 assert v==xs and p==0
 return dict(cases=len(xs),width=width,forward=c,reverse=rev,phase_errors=0,restoration_errors=0)

def main():
 now=time.monotonic();rows=panel();codes=[];kernel=[];flips=0
 for err,k in rows:
  chart_values=chart(synd(err));h,c,f=extract(chart_values,True);e,missing=encode(h,f)
  dh,df,dm=decode(e);assert (dh,df,dm)==(h,f,missing);assert inverse_extract(dh,c,df)==chart_values
  flips+=sum(f)
  for a,z,flag in zip(h,missing,f):kernel.append((a,z or 0,int(flag),int(z is not None)))
  codes.append(dict(weight=len(err),forced=k,flips=sum(f),encoded_bits=sum(v<<(24*i) for i,v in enumerate(e)).bit_length()))
 small=[]
 for d in (2,3,4):
  n=1<<d;cs=[(a,z,0,1) for a in range(n) for z in range(n) if a!=z]+[(0,z,1,1) for z in range(n)]+[(a,z,0,0) for a in range(n) for z in range(n)]
  small.append(dict(field_bits=d,**run_kernel(d,cs)))
 native=run_kernel(24,kernel)
 out=dict(scope='exact contextual code and local supplied-excluded-symbol gate kernel only; no coherent prefix computation, no dynamic synthesis or integrated width claim',cases=len(rows),actual_head_symbols=len(kernel),actual_infinity_symbols=flips,head_bits=840,prior_generic_radix_bits=841,rows=codes,small_exhaustive=small,local_actual=native,elapsed_s=time.monotonic()-now)
 Path('benchmarks/r48/flagless-chart.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'})
if __name__=='__main__':main()
