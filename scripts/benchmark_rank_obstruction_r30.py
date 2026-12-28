"""Independent concrete validation of stronger bounded rank+2 obstruction."""
import argparse,json,time,random
from pathlib import Path
from axiom_gtc.intrinsic_phase_rank import intrinsic_phase_synthesis
from benchmark_intrinsic_rank_r30 import generate,native_rows,batched_action,measured_score
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[]
    d,p,terminal,b=generate(12,8,'refusal',123871+139*16);c=p+terminal;t=time.perf_counter();r=intrinsic_phase_synthesis(12,c,peel_cap=255,pair_cap=32640);sec=time.perf_counter()-t
    inputs=list(range(1<<12));target=batched_action(12,native_rows(c),inputs);assert r['admitted'] and r['optimal_t']==11 and r['rank_lower_bound']==8
    routes={}
    for k,v in r['options'].items():assert batched_action(12,native_rows(v),inputs)==target;routes[k]=measured_score(12,v)
    rows.append({'physical_wires':12,'proof':{k:v for k,v in r.items() if k not in ('options','basis','physical_support')},'synthesis_seconds':sec,'exhaustive_concrete_inputs_per_route':len(inputs),'routes':routes});a.out.write_text(json.dumps({'scope':'rank+3 proof after exhaustive intrinsic rank+1 and rank+2 obstructions','rows':rows},indent=2)+'\n');print(rows,flush=True)
