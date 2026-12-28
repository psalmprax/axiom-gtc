"""Small matched CPU cost replay, not hardware feedback-latency measurement."""
import json,sys,time,resource
from pathlib import Path
from benchmark_spacetime_qec_r13 import SpacetimeRun

def main(root,arm):
    t=time.perf_counter();run=SpacetimeRun(arm);setup=time.perf_counter()-t
    rows=[]
    for repeat in range(2):
        t=time.perf_counter();r=run.forced_late_cycles(428118,64,None);elapsed=time.perf_counter()-t
        rows.append({'repeat':repeat,'seconds':elapsed,'peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'results':r})
    out={'schema':'axiom.r13.cpu-cost-replay/v1','arm':arm,'setup_seconds':setup,'panels':rows,
         'semantics':'isolated process; same 64 forced cases and two clean actual cycles, direct checks included; cached repeat not hardware latency'}
    Path(root,arm+'-cost.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
