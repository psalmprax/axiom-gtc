"""Actual circuit-noise and ideal code-capacity comparison for sparse CSS codes."""
from pathlib import Path
from collections import Counter
from random import Random
import json,argparse,time
import numpy as np
from axiom_gtc.sparse_geometry_qec import *
from axiom_gtc.selective_cat_spacetime_qec import *
from axiom_gtc.streamed_information_qec import aggregate_mechanisms,exact_one_bounds,quotient
from axiom_gtc.confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
from axiom_gtc.information_css_schedule import event_signatures
from benchmark_information_css_schedule_r10 import TRAIN,HOLD
from benchmark_heralded_cat_r14 import radius_sets
from benchmark_selective_cat_r15 import Run,RECOVERY
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.noisy_css_trajectory import logical_probe_state,_physical_pauli


def make_guarded(model,events):
    return guard_sparse_model(model,events)

def original_rows(r):
    l,m=r['group'];n=l*m
    A=translates(r['a'],l,m);B=translates(r['b'],l,m);AT=translates(r['a'],l,m,True);BT=translates(r['b'],l,m,True)
    return tuple(a|(b<<n) for a,b in zip(A,B)),tuple(b|(a<<n) for b,a in zip(BT,AT))

def code_for(root,arm):
    if arm=='r15':return rank_exchange_css64(),None
    r=json.loads((root/'search.json').read_text());name=arm.split('_')[0];i=r['selected'][name];v=r['finalists'][i]
    c=MultiCSSCode(64,tuple(v['sx']),tuple(v['sz']),tuple(v['lx']),tuple(v['lz']))
    return c,v

class GeometryRun(Run):
    def __init__(self,root,arm):
        self.arm=arm;self.root=root;c,r=code_for(root,arm);response=None
        if arm=='r15':
            m,ef,evidence=guarded_probe_model(64);ev=event_signatures(m.base);self.evidence=evidence
        else:
            v=r['circuit_variants'][r['selected_variant']]
            if arm.endswith('_redundant'):
                rr=json.loads((root/'redundant-search.json').read_text());choice=rr['results'][rr['selected']]
                m,ev,response=build_redundant_model(c,choice['extras'],seeds=tuple(v['seeds']),axes=v['axes'],tail=choice['tail'])
                rich=choice
            elif arm.endswith('_rich'):
                m,ev,rich=build_rich_sparse_model(c,tuple(v['seeds']),v['axes'],24,original_rows(r))
            else:m,ev=build_sparse_model(c,seeds=tuple(v['seeds']),axes=v['axes']);rich=[]
            m,ef,guard=make_guarded(m,ev)
            self.evidence={'candidate_id':r['id'],'distance_lower':r['distance_lower'],'dx':r['dx'],'dz':r['dz'],'active':r['active'],
                           'geometry':r['group'],'rich_probes':rich,'guarded_basis_probes':guard,'circuit_variant':v}
        self.m=m;self.code=m.code
        if response is None:self.filter=build_selective_filter(m,ef)
        else:
            from axiom_gtc.spacetime_information_qec import SpacetimeDecoder
            self.base_response=response;self.filter=SpacetimeDecoder(m,beam=128,incoming_response=response);self.filter.pg.update(ef)
        self.r1,self.r2=radius_sets(m.code);self.samplers={}
        self.base_events=ev;self.evidence['base_counts']=m.base.counts;self.evidence['base_ticks']=len(m.base.ticks)
        cnt=Counter()
        for e in ev:
            ordinary=e.kind!='correlated_idle';cnt['mechanisms']+=1;cnt['ordinary']+=ordinary
            cnt['ordinary_outside_r1']+=ordinary and e.joint not in self.r1;cnt['ordinary_outside_r2']+=ordinary and e.joint not in self.r2
            cnt['correlated_outside_r2']+=not ordinary and e.joint not in self.r2
        self.evidence['raw_base_faults']=dict(cnt)
        self.evidence['training_bound']=exact_one_bounds(m.base,ev,m.probes,m.actions,m.decoder.one_table,TRAIN,[1e-4]*4)
    def compact(self):
        c=self.code;s=logical_probe_state(c.k);cnt=Counter()
        for e in Random(1234).sample(list(self.base_events),32):
            self.filter.reset();m=self.m;actual=MultiCSSSector(c,s);b=m.base.execute(faults={e.location:e.pauli});a=m.actions.get(b.history,'none')
            x,z=b.x,b.z;q=r=0
            if a!='none':
                pr=m.probes[a];out=pr.schedule.execute(x,z);q,x,z=out.history,out.x,out.z
            b2=m.decoder.confirmation(b.history,q)
            if b2!='none':
                out=m.confirmations[b2].schedule.execute(x,z);r,x,z=out.history,out.x,out.z
            k=self.filter.correction(b.history,q,r,a,b2);actual.pauli(x,z);_physical_pauli(actual,k.correction_x,k.correction_z,Random(9),0.)
            if quotient(c,actual.x,actual.z)==0:
                actual.canonicalize();assert abs(abs(np.vdot(s,actual.state))**2-1)<1e-11;cnt['strict_success']+=1
            cnt['trials']+=1
        return dict(cnt)

def mw_decoder(code,axis,max_weight=3):
    checks=code.sz if axis=='X' else code.sx;stabs=code.sx if axis=='X' else code.sz
    cols=syndrome_columns(checks,code.n);table={0:(0,0)};basis=span_basis(stabs)
    for w in range(1,max_weight+1):
        for sites in combinations(range(code.n),w):
            syn=v=0
            for q in sites:syn^=cols[q];v|=1<<q
            old=table.get(syn)
            if old is None:table[syn]=(v,w)
            # If multiple minimum-weight logical classes, deterministic
            # smallest mask, not a secretly ideal answer.
            elif old[1]==w and v<old[0]:table[syn]=(v,w)
    return table,cols

def capacity(code):
    tx,cx=mw_decoder(code,'X');tz,cz=mw_decoder(code,'Z')
    def assess(x,z):
        a,b=code.syndrome(x,z);v=tx.get(a);w=tz.get(b)
        if v is None or w is None:return True,False
        j=quotient(code,x^v[0],z^w[0]);return j!=0,code.syndrome(x^v[0],z^w[0])==(0,0) and code.logical_masks(x^v[0],z^w[0])!=(0,0)
    rows=[]
    for weight in (2,3,4):
        rng=Random(601001+weight);cnt=Counter()
        for i in range(8192):
            x=z=0
            for q in rng.sample(range(64),weight):
                a,b=rng.choice(((1,0),(0,1),(1,1)));x^=a<<q;z^=b<<q
            fail,logical=assess(x,z);cnt['failure']+=fail;cnt['logical']+=logical
        rows.append({'weight':weight,'trials':8192,'counts':dict(cnt)})
    for p in (.005,.01,.02):
        rng=Random(601300+int(p*10000));cnt=Counter()
        for i in range(12000):
            x=z=0
            for q in range(64):
                if rng.random()<p:
                    a,b=rng.choice(((1,0),(0,1),(1,1)));x^=a<<q;z^=b<<q
            fail,logical=assess(x,z);cnt['failure']+=fail;cnt['logical']+=logical
        rows.append({'p':p,'trials':12000,'counts':dict(cnt)})
    return rows

def main(root,arm,n3,n8):
    run=GeometryRun(root,arm);out={'schema':'axiom.r16.sparse-geometry-physical/v1','arm':arm,'profiles':HOLD,
        'evidence':run.evidence,'capacity':capacity(run.code),'compact':run.compact(),'stochastic':[]}
    def save():root.joinpath(arm+'.json').write_text(json.dumps(out,indent=2)+'\n')
    save();print(arm,'resource',run.evidence['base_ticks'],run.evidence['base_counts'],flush=True)
    for i in range(len(HOLD)):
        for cycles,n in ((3,n3),(8,n8)):
            r=run.stochastic(i,cycles,n);out['stochastic'].append(r);print(arm,r,flush=True);save()
    out['filter_stats']=dict(run.filter.stats);save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('arm');p.add_argument('--three',type=int,default=2000);p.add_argument('--eight',type=int,default=1500);a=p.parse_args();main(a.out,a.arm,a.three,a.eight)
