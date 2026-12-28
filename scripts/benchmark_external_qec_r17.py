"""Blind held-out same-decoder comparison against published bicycle geometry."""
import argparse,json,time,resource
from pathlib import Path
from collections import Counter
from axiom_gtc.external_bicycle_qec import bb_reference,bb_native_extraction,translation_parallel_extraction
from axiom_gtc.sparse_geometry_qec import *
from axiom_gtc.selective_cat_spacetime_qec import *
from axiom_gtc.streamed_information_qec import select_probes,candidate_probes,quotient
from axiom_gtc.information_css_schedule import event_signatures,R10_TRAIN_PROFILES
from axiom_gtc.confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
from axiom_gtc.spacetime_information_qec import SpacetimeDecoder
from benchmark_sparse_geometry_r16 import GeometryRun
from benchmark_selective_cat_r15 import Run,RECOVERY
from benchmark_heralded_cat_r14 import radius_sets
from benchmark_information_css_schedule_r10 import HOLD

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'docs/evidence/axiom-r16-sparse-code'

class ReferenceRun(Run):
    def __init__(self,arm):
        n=144 if arm=='bb144-native' else 72
        c,_,_=bb_reference(n);response=None
        if arm.endswith('native') or arm.startswith('parallel-'):
            if arm.startswith('parallel-'):
                _,recipe,width,mode=arm.split('-');base,response,cert=translation_parallel_extraction(recipe,ancillas=int(width),redundant=mode=='full');c=base.code
            else:base,response,cert=bb_native_extraction(n)
            ev=event_signatures(base);probes=candidate_probes(c,20,3,9)
            actions,table=select_probes(base,ev,probes,R10_TRAIN_PROFILES)
            conf={a:probes[a] for a in ('Z','X','ZX')}
            m=ConfirmedInformationCircuit(base,probes,conf,actions,ConfirmationMAP(base,ev,probes,actions,table,conf))
        else:
            m,ev=build_sparse_model(c,seeds=(3,9),axes='ZX');cert=m.base.ideal_certificate(canonical_primary(c))
        m,ef,guard=guard_sparse_model(m,ev)
        self.m=m;self.code=c;self.samplers={};self.r1,self.r2=radius_sets(c)
        self.filter=SpacetimeDecoder(m,beam=128,incoming_response=response);self.filter.pg.update(ef)
        if response is not None:self.base_response=response
        self.evidence={'base_counts':m.base.counts,'base_ticks':len(m.base.ticks),'base_width':m.base.max_wire,
                       'certificate':cert,'guarded_probes':guard,'data':c.n,'k':c.k}

def main(arm,output,n3,n8,seed_offset=0):
    start=time.monotonic();run=ReferenceRun(arm) if arm.startswith(('bb','parallel-')) else GeometryRun(FROZEN,arm)
    ns=run.code.n
    evidence=run.evidence; evidence['base_width']=run.m.base.max_wire
    evidence['peak_configured_wire_count']=max(run.m.base.max_wire,*(p.schedule.max_wire for p in run.m.probes.values()),*(p.schedule.max_wire for p in run.m.confirmations.values()))
    evidence['data']=ns;evidence['k']=run.code.k
    out={'schema':'axiom.r17.adaptive-comparison/v1','arm':arm,'profiles':HOLD,'recovery_rates':RECOVERY,
         'evidence':evidence,'stochastic':[],'setup_seconds':time.monotonic()-start,'seed_offset':seed_offset}
    def save():output.write_text(json.dumps(out,indent=2)+'\n')
    save()
    for j in range(len(HOLD)):
        for cycles,n in ((3,n3),(8,n8)):
            t=time.monotonic();r=run.stochastic(j,cycles,n,seed_offset=seed_offset);r['wall_seconds']=time.monotonic()-t
            out['stochastic'].append(r);save()
            print(arm,j,cycles,r['metrics'],r['wall_seconds'],flush=True)
    out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['filter_stats']=dict(run.filter.stats);save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm');p.add_argument('output',type=Path);p.add_argument('--three',type=int,default=2000);p.add_argument('--eight',type=int,default=1500);p.add_argument('--seed-offset',type=int,default=0);a=p.parse_args();main(a.arm,a.output,a.three,a.eight,a.seed_offset)
