"""Finite exact detector/logical collision audit through four fault signatures.

An absence of any collision in this enlarged signature set certifies that
no <=4 projected physical faults can produce undetectable logical error.
When a collision is found, assign distinct physical locations; an actual
compatible witness proves an upper bound. Incompatible collision without
a witness is reported inconclusive, never as an exact code distance.
"""
import json,time
from pathlib import Path
from collections import defaultdict
from itertools import product
from benchmark_correlated_detector_r18 import setup_arm
from axiom_gtc.correlated_detector_qec import detector_view,categorical_columns
from axiom_gtc.information_css_schedule import event_signatures
from benchmark_external_qec_bposd_r17 import profile

def audit(s,r,axis,rounds,joint=False):
    es=event_signatures(s);view=detector_view(s,r,axis,rounds,joint);locations,cols=categorical_columns(s,view,profile(.002),es)
    keys=sorted(k for k in cols if k!=(0,0));where=defaultdict(list)
    for i,alts in enumerate(locations):
        for k in alts:where[k].append(i)
    seen={0:(0,())};collisions=0;bad=None
    def add(d,v,path):
        nonlocal collisions,bad
        old=seen.get(d)
        if old is None:seen[d]=(v,path);return
        if old[0]==v:return
        collisions+=1
        delta=set(old[1])^set(path);ids=sorted(delta)
        if not ids:return
        for places in product(*(where[keys[i]] for i in ids)):
            if len(set(places))==len(places):
                w=0;lg=0
                for i in ids:w^=keys[i][0];lg^=keys[i][1]
                assert w==0 and lg
                candidate={'weight':len(ids),'signatures':[keys[i] for i in ids],'locations':places,'logical':lg}
                if bad is None or candidate['weight']<bad['weight']:bad=candidate
                break
    for i,(d,v) in enumerate(keys):add(d,v,(i,))
    if bad and bad['weight']<=2:return {'lower':bad['weight'] if bad['weight']==1 else None,'upper':bad['weight'],'witness':bad,'columns':len(keys),'conflicts':collisions,'pair_count':0}
    count=0
    for i,(d,v) in enumerate(keys):
        for j in range(i+1,len(keys)):
            d2,v2=keys[j];add(d^d2,v^v2,(i,j));count+=1
    return {'lower':5 if not collisions else None,'upper':None if bad is None else bad['weight'],'witness':bad,'columns':len(keys),'conflicts':collisions,'pair_count':count}
def main():
    out={}
    for arm,seed in [('bb72-native',0),('parallel-shear8-64-full',0),('parallel-shear8-64-full',1),('parallel-shear8-64-full-cross2',0)]:
        s,r=setup_arm(arm,seed)
        result={}
        for joint in (False,):
            for axis in ('X','Z'):
                result[str(joint)+'-'+axis]=audit(s,r,axis,3,joint)
        out[arm+'-'+str(seed)]=result
        print(arm,seed,{a:(v['lower'],v['upper'],v['conflicts']) for a,v in result.items()},flush=True)
        (Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry/fault-distance-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    (Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry/fault-distance-audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
