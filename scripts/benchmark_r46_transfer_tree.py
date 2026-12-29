"""Full 35-head transfer tree vs direct recurrence, actual gate roundtrip.
All intermediate banks are explicitly included; not admitted to 889q target.
"""
import argparse,json,random,time,itertools
from pathlib import Path
from axiom_gtc.r46_transfer_tree import Tree
from axiom_gtc.r45_projective import synthesize, trim, simulate_lanes, Emitter

def main():
 p=argparse.ArgumentParser();p.add_argument('--cases',type=int,default=8);p.add_argument('--output',type=Path);a=p.parse_args();rng=random.Random(464273);m=35;heads=[tuple(rng.randrange(1<<24) for _ in range(m)) for _ in range(a.cases)];rows=[];census=[]
 for mode in ('direct','strassen'):
  for cutoff in (1,2,4,8,16,35):
   t=Tree(m);o=t.synth(heads[0],mode,cutoff);assert [trim(x.coeff) for x in o]==list(synthesize(heads[0],[False]*m));census.append(dict(mode=mode,cutoff=cutoff,**t.cost()))
 # Replay three representative full-size schedules through actual gate entry.
 for mode,cutoff in (('direct',35),('direct',1),('strassen',1)):
  now=time.monotonic();t=Tree(m);out=t.synth(heads[0],mode,cutoff);cost=t.cost();assert all(not x.known for x in out)
  wires=tuple(q for poly in out for q in poly.wires);mask_width=len(wires);cb={i:0 for i in range(mask_width)};want=0;inputs=[]
  for lane,h in enumerate(heads):
   tt=Tree(m);v=tt.synth(h,mode,cutoff);assert tt.cost()==cost and [trim(x.coeff) for x in v]==list(synthesize(h,[False]*m))
   val=sum(x<<(12*i) for i,x in enumerate(v[0].coeff+v[1].coeff));mask=rng.getrandbits(mask_width)
   want|=((val&mask).bit_count()&1)<<lane;inputs.append(sum(x<<(24*i) for i,x in enumerate(h)))
   for j in range(mask_width):cb[j]|=((mask>>j)&1)<<lane
  b=Emitter();b.cbit=mask_width;phase=(('PZ',(q,),(i,)) for i,q in enumerate(wires))
  y,z,counts=simulate_lanes(inputs,t.width,itertools.chain(t.compute(),phase,t.cleanup(b)),seed=464274,initial_classical=cb)
  assert y==inputs and want==z and counts['CCX']==cost['compute_ccx'] and counts['HMR']==cost['hmr']
  r=dict(mode=mode,cutoff=cutoff,**cost,actual_emitted_count=counts,verified_cases=a.cases,phase_errors=0,restoration_errors=0,elapsed_s=time.monotonic()-now);rows.append(r);print(json.dumps(r),flush=True)
 if a.output:a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps({'scope':'full 35-head synthesis compute + arbitrary-output linear phase + measured cleanup, all clean banks accounted, no root evaluator normalization; measured research IR not official KMB','census':census,'actual_replays':rows},indent=2)+'\n')
if __name__=='__main__':main()
