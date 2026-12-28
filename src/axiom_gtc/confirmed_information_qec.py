"""Flagged conditional probes and an actual second observation stage.

The decoder uses only observed base/probe/confirmation history. Its modeled
posterior includes all distinct base/base, base/probe, base/confirmation
mechanism pairs for a clean input and at most two physical extraction faults.
No terminal data syndrome is supplied to the controller.
"""
from collections import Counter,defaultdict,OrderedDict
from dataclasses import dataclass
from math import prod
from random import Random
from .streamed_information_qec import (group_ticks,project,quotient,Probe,
    rank_exchange_streamed_circuit,aggregate_mechanisms,pair_multiplicity,
    pair_representative,R11_RECIPES,R10_TRAIN_PROFILES)
from .noisy_flagged_css import PhysicalFlagSchedule
from .information_css_schedule import event_signatures,domain_size


@dataclass(frozen=True)
class FlagProbe:
    schedule:object
    positions:tuple
    def observe(self,joint):
        # The ideal flag outputs are zero by the physical pullback certificate.
        return project(joint,self.positions)


def flagged_probe(code,positions,width,seeds):
    """Measure checks with separately prepared and measured hook flags.

    One flag per active syndrome ancilla; two flag CNOTs surround all data
    interactions. Both ancillas are released before either is reused.
    """
    positions=tuple(positions)
    if not positions or len(set(positions))!=len(positions) or width<2:raise ValueError("flagged probe domain")
    lanes=min(width//2,len(positions));n=code.n;raw=[];primary=[];offset=0;m=len(positions)
    # Positions are in check measurement order with at most one group per axis.
    groups=[]
    for p in positions:
        a='Z' if p<len(code.sz) else 'X';i=p if a=='Z' else p-len(code.sz)
        if not groups or groups[-1][0]!=a:groups.append((a,[]))
        groups[-1][1].append(i)
    for a,ids in groups:
        ticks,p=group_ticks(code,a,tuple(ids),lanes,seeds[0 if a=='Z' else 1],offset)
        primary.extend(p);offset+=len(p);opposite='X' if a=='Z' else 'Z'
        for t in ticks:
            pre=[];mid=[];post=[]
            for e in t:
                mid.append(e)
                if e['kind'].startswith('PREP') or e['kind'].startswith('MEAS'):
                    q=e['wires'][0];f=q+lanes
                    gate={'kind':'CX','wires':[f,q] if a=='Z' else [q,f]}
                    if e['kind'].startswith('PREP'):
                        mid.append({'kind':'PREP_'+opposite,'wires':[f]});post.append(gate)
                    else:
                        pre.append(gate)
                        mid.append({'kind':'MEAS_'+opposite,'wires':[f],'outcome':m+e['outcome']})
            if pre:raw.append(pre)
            raw.append(mid)
            if post:raw.append(post)
    s=PhysicalFlagSchedule(code,raw,max_wire=n+2*lanes,obs_limit=2*m,correlated=True)
    s.ideal_certificate(tuple(primary)+((0,0),)*m)
    return FlagProbe(s,positions)


class ConfirmationMAP:
    """Physical branch-aware Bayesian policy with a second syndrome probe.

    Exact mechanism multiplicities within the declared 0/1/2 subchannel,
    numerically evaluated mixture weights. Cap counts bucket products.
    """
    def __init__(self,base,events,probes,actions,one_table,confirmations,*,policy='adaptive',
                 profiles=R10_TRAIN_PROFILES,max_products=250000,cache_size=8192,cross_weight=.85):
        if policy not in ('none','always','adaptive') or not 0<=cross_weight<=1:raise ValueError("confirmation policy")
        self.base=base;self.groups=aggregate_mechanisms(events);self.probes=probes;self.actions=actions;self.one_table=one_table
        self.confirmations=confirmations;self.policy=policy;self.profiles=profiles;self.max_products=max_products
        self.cache_size=cache_size;self.cross_weight=cross_weight;self.post_cache=OrderedDict();self.dec_cache=OrderedDict()
        self.pg={};self.cg={};self.stats=Counter()
        self.ks=tuple(base.counts)
        self.odds=[{k:p[k]/(1-p[k])/domain_size(k) for k in self.ks} for p in profiles]
        self.p0=tuple(prod((1-p[k])**base.counts[k] for k in self.ks) for p in profiles)
        self.ps={a:tuple(prod((1-p[k])**pr.schedule.counts[k] for k in self.ks) for p in profiles)
                 for a,pr in probes.items()}
        self.ps['none']=(1.,)*len(profiles)
        self.cs={a:tuple(prod((1-p[k])**pr.schedule.counts[k] for k in self.ks) for p in profiles)
                 for a,pr in confirmations.items()}
        self.cs['none']=(1.,)*len(profiles)
        self.one={}
        self.two={}
        for a,sv in self.ps.items():
            self.one[a]={k:tuple(b*s*w[k] for b,s,w in zip(self.p0,sv,self.odds)) for k in self.ks}
            self.two[a]={(k,l):tuple(b*s*w[k]*w[l] for b,s,w in zip(self.p0,sv,self.odds))
                         for k in self.ks for l in self.ks}

    def action(self,h):return self.actions.get(h,'none')

    def _store(self,cache,key,value):
        cache[key]=value
        if len(cache)>self.cache_size:cache.popitem(last=False)
        return value

    @staticmethod
    def _rep(reps,j,x,z):
        old=reps.get(j)
        if old is None or ((x|z).bit_count(),x,z)<((old[0]|old[1]).bit_count(),*old):reps[j]=(x,z)

    def posterior(self,h,q):
        """Posterior AFTER first actual probe, before confirmation.

        The cross distribution isolates exactly one base and one first-probe
        mechanism; the full distribution also includes one-base and base/base.
        """
        key=h,q
        if key in self.post_cache:self.post_cache.move_to_end(key);return self.post_cache[key]
        a=self.action(h);pr=self.probes.get(a);obs=lambda j:0 if pr is None else pr.observe(j)
        reps={};counts=Counter();cross_counts=Counter();work=0
        singles=self.groups.get(h,())
        for e in singles:
            if obs(e.joint)==q:
                rep=e.representatives[0];self._rep(reps,e.joint,rep.x,rep.z);counts[e.joint,e.kind,'single']+=e.count
        if h:
            for i,left in self.groups.items():
                j=i^h
                if i>=j:continue
                right=self.groups.get(j)
                if not right:continue
                work+=len(left)*len(right)
                if work>self.max_products:break
                for e in left:
                    for f in right:
                        v=e.joint^f.joint
                        if obs(v)!=q:continue
                        mult=pair_multiplicity(e,f)
                        if mult:
                            x,z=pair_representative(e,f);self._rep(reps,v,x,z);counts[v,e.kind,f.kind]+=mult
        if work<=self.max_products and pr is not None and singles:
            if a not in self.pg:self.pg[a]=aggregate_mechanisms(event_signatures(pr.schedule))
            fg=self.pg[a]
            for e in singles:
                fs=fg.get(q^obs(e.joint),())
                work+=len(fs)
                if work>self.max_products:break
                for f in fs:
                    v=e.joint^f.joint;x,z=pair_representative(e,f,False);self._rep(reps,v,x,z)
                    count=e.count*f.count
                    counts[v,e.kind,f.kind]+=count;cross_counts[v,e.kind,f.kind]+=count
        if work>self.max_products:
            self.stats['posterior_budget']+=1
            return self._store(self.post_cache,key,None)
        def mass(source):
            out=defaultdict(lambda:[0.]*len(self.profiles))
            for (j,k,l),n in source.items():
                w=self.one[a][k] if l=='single' else self.two[a][k,l]
                for i,v in enumerate(w):out[j][i]+=n*v
            return dict(out)
        return self._store(self.post_cache,key,(mass(counts),mass(cross_counts),reps))

    def confirmation(self,h,q):
        a=self.action(h)
        if a=='none' or self.policy=='none':return 'none'
        if self.policy=='always':return 'ZX'
        post=self.posterior(h,q)
        if post is None:return 'ZX'
        full,cross,_=post
        if not full:return 'ZX'
        # Select a real measurement, weighting the conditional cross-fault
        # confusion separately while charging a conservative new-fault risk.
        # This is an offline-model decision, not terminal syndrome access.
        best=None
        for b in ('none','Z','X','ZX'):
            pr=self.confirmations.get(b);sv=self.cs[b]
            score=0.
            for dist,weight in ((full,1-self.cross_weight),(cross,self.cross_weight)):
                for i,s in enumerate(sv):
                    total=sum(v[i] for v in dist.values())
                    if not total:continue
                    cells=defaultdict(list)
                    for j,v in dist.items():cells[0 if pr is None else pr.observe(j)].append(v[i])
                    confusion=sum(sum(v)-max(v) for v in cells.values())/total
                    score+=weight*(confusion*s+(1-s))
            ticks=0 if pr is None else len(pr.schedule.ticks)
            rank=(score,ticks,b)
            if best is None or rank<best:best=rank
        return best[-1]

    def correction(self,h,q,r,confirmation=None):
        a=self.action(h);b=self.confirmation(h,q) if confirmation is None else confirmation
        key=h,q,r,b
        if key in self.dec_cache:self.dec_cache.move_to_end(key);return self.dec_cache[key]
        if h==0 and a=='none':
            if sum(self.p0)>len(self.profiles)/2:return 0,0,True
            self.stats['zero_history_abstain']+=1
            return 0,0,False
        post=self.posterior(h,q)
        if post is None:
            v=self.one_table.get((h,q));ans=(0,0,False) if v is None else (*v,True)
            return self._store(self.dec_cache,key,ans)
        full,cross,reps=post;pr=self.confirmations.get(b);sv=self.cs[b];masses=defaultdict(float);new_reps={}
        for j,w in full.items():
            if (0 if pr is None else pr.observe(j))==r:
                masses[j]+=sum(v*s for v,s in zip(w,sv));new_reps[j]=reps[j]
        if pr is not None:
            # One base fault + one actual confirmation fault, first probe
            # clean. All other two-event paths are already included above.
            if b not in self.cg:self.cg[b]=aggregate_mechanisms(event_signatures(pr.schedule))
            cg=self.cg[b];first=self.probes[a];work=0
            for e in self.groups.get(h,()):
                if first.observe(e.joint)!=q:continue
                fs=cg.get(r^pr.observe(e.joint),());work+=len(fs)
                if work>self.max_products:break
                for f in fs:
                    j=e.joint^f.joint;x,z=pair_representative(e,f,False);self._rep(new_reps,j,x,z)
                    masses[j]+=e.count*f.count*sum(v*s for v,s in zip(self.two[a][e.kind,f.kind],sv))
            if work>self.max_products:
                self.stats['confirmation_budget']+=1
                masses.clear()
        if masses:
            j=max(masses,key=lambda j:(masses[j],-j));ans=(*new_reps[j],True);self.stats['map']+=1
        else:
            v=self.one_table.get((h,q));ans=(0,0,False) if v is None else (*v,True);self.stats['unseen']+=1
        return self._store(self.dec_cache,key,ans)


@dataclass(frozen=True)
class ConfirmedCycle:
    history:int;action:str;probe_history:int;confirmation:str;confirmation_history:int
    x:int;z:int;correction_x:int;correction_z:int;known:bool
    extraction_ticks:int;extraction_cnots:int


class ConfirmedInformationCircuit:
    def __init__(self,base,probes,confirmations,actions,decoder):
        self.base=base;self.probes=probes;self.confirmations=confirmations;self.actions=actions;self.decoder=decoder;self.code=base.code
    def execute(self,x=0,z=0,*,base_faults=None,potential_probe_faults=None,potential_confirmation_faults=None):
        b=self.base.execute(x,z,base_faults);a=self.actions.get(b.history,'none')
        x,z=b.x,b.z;q=r=0;ticks=len(self.base.ticks);cnots=self.base.counts['cnot']
        if a!='none':
            s=self.probes[a].schedule;o=s.execute(x,z,(potential_probe_faults or {}).get(a))
            x,z,q=o.x,o.z,o.history;ticks+=len(s.ticks);cnots+=s.counts['cnot']
        c=self.decoder.confirmation(b.history,q)
        if c!='none':
            s=self.confirmations[c].schedule;o=s.execute(x,z,(potential_confirmation_faults or {}).get(c))
            x,z,r=o.x,o.z,o.history;ticks+=len(s.ticks);cnots+=s.counts['cnot']
        rx,rz,known=self.decoder.correction(b.history,q,r,c)
        return ConfirmedCycle(b.history,a,q,c,r,x,z,rx,rz,known,ticks,cnots)
    def apply_to_sector(self,sector,*,base_faults=None,potential_probe_faults=None,potential_confirmation_faults=None,rng=None,recovery_probability=0.,recovery_faults=None):
        from .noisy_css_trajectory import _physical_pauli
        if sector.code!=self.code or not 0<=recovery_probability<=1:raise ValueError("recovery domain")
        o=self.execute(sector.x,sector.z,base_faults=base_faults,potential_probe_faults=potential_probe_faults,
                       potential_confirmation_faults=potential_confirmation_faults)
        sector.pauli(sector.x^o.x,sector.z^o.z)
        gates,faults=_physical_pauli(sector,o.correction_x,o.correction_z,Random(0) if rng is None else rng,
                                   recovery_probability,recovery_faults)
        return o,gates,faults


def rank_exchange_confirmed_circuit(width=20,*,flag_first=False,flag_confirmation=False,policy='adaptive'):
    r11=rank_exchange_streamed_circuit(width,order2=False);seeds,_=R11_RECIPES[width]
    probes=r11.probes
    if flag_first:
        probes={a:flagged_probe(r11.code,pr.positions,width,seeds) for a,pr in probes.items()}
    confirmations={a:r11.probes[a] for a in ('Z','X','ZX')}
    if flag_confirmation:
        confirmations={a:flagged_probe(r11.code,pr.positions,width,seeds) for a,pr in confirmations.items()}
    decoder=ConfirmationMAP(r11.base,event_signatures(r11.base),probes,r11.actions,r11.table,confirmations,policy=policy)
    return ConfirmedInformationCircuit(r11.base,probes,confirmations,r11.actions,decoder)
