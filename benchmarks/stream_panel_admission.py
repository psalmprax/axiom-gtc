"""Conservative proof of per-prompt quality from equal-length pooled counts.
For e total errors and p output positions per prompt, every prompt has
agreement >= max(0, 1-e/p). This cannot admit a bad individual prompt.
No extra inference required; use full per-prompt replay for less conservative
admission. Reuse stage paired latency gate, fixed calibration route.
"""
import argparse,json
from pathlib import Path
from axiom_gtc.competitive_admission import select_competitive,compare_confirmed_latency

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('output',type=Path);a=p.parse_args();r=json.loads(a.results.read_text());out=[];prompts=len(r['metadata']['prompt_offsets'])//2
 for row in r['rows']:
  q=[];l=[]
  for part in ('calibration','holdout'):
   q0={}
   for k,v in row['quality'][part].items():
    n=v['positions'];e=round(n*(1-v['agreement']));per=n//prompts
    if n%prompts or not per or abs((n-e)/n-v['agreement'])>1e-12:raise ValueError('quality count mismatch')
    q0[k]={'top1_agreement':v['agreement'],'minimum_prompt_agreement':max(0.,1-e/per),'nll_delta':v['nll_delta'],'positions':n}
   q.append(q0);l.append({k:v['median_ns'] for k,v in row['latency'][part].items()})
  cal=select_competitive(l[0],q[0],min_top1=.98,max_nll_delta=.005);hold=select_competitive(l[1],q[1],min_top1=.98,max_nll_delta=.005)
  fixed={'calibration_selected':'stream16','confirmed_route':'stream16' if 'stream16' in cal['admitted'] and 'stream16' in hold['admitted'] else None,'holdout_admitted':hold['admitted']};p0=compare_confirmed_latency(fixed,row['holdout_samples_ns'],baseline='native16');external={k:compare_confirmed_latency(fixed,row['holdout_samples_ns'],baseline=k) for k in row['holdout_samples_ns'] if k.startswith(('onnx','torch'))};admitted=[v for v in external.values() if v['baseline_quality_admitted']]
  out.append({'length':row['length'],'last_only':row['last_only'],'conservative_calibration_quality':q[0],'conservative_holdout_quality':q[1],'calibration_choice':cal['selected'],'calibration_choice_quality_confirmed':cal['selected'] in hold['admitted'],'stream_vs_stage':p0,'stream_native_admitted':row['length']>=r['metadata']['candidate_min_rows'] and 'stream16' in cal['admitted'] and l[0]['stream16']<l[0]['native16'] and p0['paired_prompt_gate_passed'],'stream_vs_external':external,'stream_beats_all_admitted_external':bool(admitted) and all(v['paired_prompt_gate_passed'] for v in admitted)})
 a.output.write_text(json.dumps({'scope':'Conservative exact worst-case minimum prompt agreement from total errors; no optimistic per-prompt assumption','rows':out},indent=2)+'\n')
if __name__=='__main__':main()
