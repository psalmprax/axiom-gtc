"""Actual updated extraction runtime, observed-only adaptive held-out replay."""
from pathlib import Path
import argparse,json,time
from benchmark_correlated_detector_r18 import setup_arm
from axiom_gtc.external_bicycle_qec import adaptive_translation_model
from benchmark_selective_cat_r15 import Run,RECOVERY
from benchmark_heralded_cat_r14 import radius_sets
from benchmark_information_css_schedule_r10 import HOLD

class AdaptiveRun(Run):
    def __init__(self,arm,schedseed):
        s,r=setup_arm(arm,schedseed);self.m,self.filter,guard=adaptive_translation_model(s,r)
        self.code=s.code;self.base_response=r;self.r1,self.r2=radius_sets(s.code);self.samplers={}
        self.evidence={'base_width':s.max_wire,'base_ticks':len(s.ticks),'base_counts':s.counts,'guard':guard}

def main(arm,seed,out):
    r=AdaptiveRun(arm,seed);rows=[]
    result={'schema':'axiom.r18.adaptive/v1','arm':arm,'schedule_seed':seed,'evidence':r.evidence,'profiles':HOLD,'recovery':RECOVERY,'rows':rows}
    for offset in (0,181800):
        for j in range(len(HOLD)):
            for cycles,n in ((3,2000),(8,1500)):
                t=time.monotonic();v=r.stochastic(j,cycles,n,seed_offset=offset);v['seconds']=time.monotonic()-t;rows.append(v)
                out.write_text(json.dumps(result,indent=2)+'\n');print(arm,offset,j,cycles,v['metrics']['final_failures'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('arm');a.add_argument('out',type=Path);a.add_argument('--schedule-seed',type=int,default=1);p=a.parse_args();main(p.arm,p.schedule_seed,p.out)
