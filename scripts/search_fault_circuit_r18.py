"""Finite two-mechanism risk proxy for certifying/ordering physical circuits."""
import argparse,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.correlated_detector_qec import detector_view,categorical_columns
from axiom_gtc.information_css_schedule import event_signatures
from benchmark_external_qec_bposd_r17 import profile
from benchmark_correlated_detector_r18 import setup_arm
from axiom_gtc.external_bicycle_qec import R18_SHEAR_ALTERNATIVES

def order2_risk(cols):
    # Bernoulli-column approximation, not a physical error probability.
    # Includes clean/one/two distinct signature columns. Groups distinct
    # logical classes for a given observed detector history.
    keys=sorted(k for k,v in cols.items() if v>0)
    d=np.array([k[0] for k in keys],np.uint64);l=np.array([k[1] for k in keys],np.uint16)
    p=np.array([cols[k] for k in keys]);od=p/(1-p)
    i,j=np.triu_indices(len(d),1)
    ds=np.r_[np.uint64(0),d,d[i]^d[j]]
    ls=np.r_[np.uint16(0),l,l[i]^l[j]]
    w=np.r_[1.,od,od[i]*od[j]]
    order=np.lexsort((ls,ds));ds=ds[order];ls=ls[order];w=w[order]
    cuts=np.r_[0,np.flatnonzero((ds[1:]!=ds[:-1])|(ls[1:]!=ls[:-1]))+1]
    mass=np.add.reduceat(w,cuts);s=ds[cuts]
    cuts2=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]
    err=(mass.sum()-np.maximum.reduceat(mass,cuts2).sum())/mass.sum()
    return {'risk':float(max(err,0)),'columns':len(keys),'pair_terms':len(i),'syndrome_classes':len(cuts2),'logical_classes':len(cuts)}

def score(arm,seed):
    s,r=setup_arm(arm,seed);events=event_signatures(s)
    result={'arm':arm,'seed':seed,'ticks':len(s.ticks),'cnot':s.counts['cnot'],'wires':s.max_wire,'metrics':{}}
    for rate in (.002,.005):
        z=[]
        for axis in ('X','Z'):
            v=detector_view(s,r,axis,1,joint=False);_,cols=categorical_columns(s,v,profile(rate),events)
            z.append(order2_risk(cols))
        result['metrics'][str(rate)]=z
    result['score']=sum(x['risk'] for v in result['metrics'].values() for x in v)/4
    return result

def main(out,seeds,width):
    results=[];t=time.monotonic()
    recipes=['shear8',*R18_SHEAR_ALTERNATIVES]
    for r in recipes:
        for i in range(seeds):
            arm=f'parallel-{r}-{width}-'+('full' if width==64 else 'basis')
            x=score(arm,i);results.append(x)
            print(arm,i,x['score'],flush=True)
    results.sort(key=lambda x:(x['score'],x['arm'],x['seed']))
    out.write_text(json.dumps({'schema':'axiom.r18.circuit-order2-proxy/v1','search_seconds':time.monotonic()-t,'width':width,'seeds':seeds,'results':results},separators=(',',':'))+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--seeds',type=int,default=12);a.add_argument('--width',type=int,default=52);p=a.parse_args();main(p.out,p.seeds,p.width)
