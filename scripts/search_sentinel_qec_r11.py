"""Development-only search for terminal sentinel stabilizer measurements."""
from pathlib import Path
import json,sys
from collections import Counter
from axiom_gtc.streamed_information_qec import *
from benchmark_streamed_qec_r11 import TRAIN,HOLD,RECOVERY
def main(root):
    root=Path(root);r=json.loads((root/'search.json').read_text());c=rank_exchange_css64()
    target=r['design'][r['selected']]['train']
    rows=[]
    for width in (13,17,20):
        seeds=next(x['selected'] for x in r['seed_search'] if x['width']==width)
        probes=candidate_probes(c,width,*seeds)
        for axes,budget in [('ZX',0),('XZ',0),('ZX',4),('ZX',8),('XZ',4),('XZ',8)]:
            b,pos,sentinel,cert=sentinel_base(c,width,seeds,axes,budget);es=event_signatures(b);act,table=select_probes(b,es,probes,TRAIN)
            t=exact_one_bounds(b,es,probes,act,table,TRAIN,[1e-4]*4)
            score=max(v['upper']/ref['upper'] for v,ref in zip(t,target))
            rows.append({'width':width,'seeds':seeds,'axes':axes,'budget':budget,'positions':pos,'sentinel':sentinel,
                         'ticks':len(b.ticks),'base_counts':b.counts,'train':t,'score':score,'certificate':cert,
                         'actions':dict(Counter(act.values()))})
            print(width,axes,budget,len(b.ticks),b.counts['cnot'],score,flush=True)
    # Choose narrower and 20-ancilla candidates before comparison.
    best=min((i for i,row in enumerate(rows) if row['width']<=17),key=lambda i:rows[i]['score'])
    best20=min((i for i,row in enumerate(rows) if row['width']==20),key=lambda i:rows[i]['score'])
    for i in {best,best20}:
        z=rows[i];b,pos,_,_=sentinel_base(c,z['width'],z['seeds'],z['axes'],z['budget']);es=event_signatures(b)
        pr=candidate_probes(c,z['width'],*z['seeds']);ac,ta=select_probes(b,es,pr,TRAIN);z['holdout']=exact_one_bounds(b,es,pr,ac,ta,HOLD,RECOVERY)
    (root/'sentinel-search.json').write_text(json.dumps({'schema':'axiom.r11.sentinel-search/v1','development':rows,'selected_narrow':best,'selected20':best20},indent=2)+'\n')
    print('selected',best,best20,flush=True)
if __name__=='__main__':main(sys.argv[1])
