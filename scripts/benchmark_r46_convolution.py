"""Native exact convolution replays on GF4096 and GF(2^24) actual bases."""
import argparse,json,random,time
from pathlib import Path
from axiom_gtc.r46_convolution import convolution_gates,convolution_cleanup,convolution_cost,convolution_tensor,reference,tensor_apply
from axiom_gtc.r45_projective import simulate_lanes,Emitter

def pack(v,d):return sum(x<<(d*i) for i,x in enumerate(v))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args();rng=random.Random(464091);rows=[]
 for d,k,l in ((12,2,35),(12,18,18),(12,35,35),(24,2,6),(24,6,6),(24,12,12)):
  t=time.monotonic();n=k+l-1;A=tuple(range(d*k));B=tuple(range(d*k,d*(k+l)));C=tuple(range(d*(k+l),d*(k+l+n)));width=len(A)+len(B)+len(C)
  cases=[];expect=[];clean=[]
  for _ in range(24):
   x=[rng.randrange(1<<d) for _ in range(k)];y=[rng.randrange(1<<d) for _ in range(l)];z=[rng.randrange(1<<d) for _ in range(n)];v=reference(d,x,y)
   full=pack(x+y+z,d);cases.append(full);expect.append(full^(pack(v,d)<<(d*(k+l))));clean.append(pack(x+y,d))
   assert tensor_apply(convolution_tensor(d,k,l),pack(x,d),pack(y,d))==pack(v,d)
  out,phase,cnt=simulate_lanes(cases,width,convolution_gates(d,k,l,A,B,C),seed=464092);assert out==expect and phase==0
  builder=Emitter()
  from itertools import chain
  out,phase,cl=simulate_lanes(clean,width,chain(convolution_gates(d,k,l,A,B,C),convolution_cleanup(d,k,l,A,B,C,builder)),seed=464093);assert out==clean and phase==0
  actual=convolution_cost(d,k,l);direct=convolution_cost(d,k,l,'direct');assert cnt['CCX']==actual['compute_ccx'] and cnt['CX']==actual['compute_cx'];assert cl['CCX']==actual['compute_ccx'] and cl['CX']==actual['compute_cx']+actual['clean_measured_uncompute_cx']
  r=dict(d=d,left=k,right=l,actual=actual,direct=direct,actual_emitted_count=cnt,actual_compute_measured_cleanup=cl,arbitrary_target_cases=24,clean_measured_roundtrip_cases=24,phase_errors=0,restoration_errors=0,elapsed_s=time.monotonic()-t);rows.append(r);print(json.dumps(r),flush=True)
 if a.output:a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps({'scope':'actual disjoint-bank convolution; widths exclude other live registers; no complete decoder admission','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
