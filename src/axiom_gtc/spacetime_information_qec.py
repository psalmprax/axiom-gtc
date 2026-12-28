"""Bounded observed-only spacetime posterior on R12 physical circuits.

A posterior over residual CSS Pauli cosets persists between cycles. Incoming
hypotheses translate actual measured bits, never a hidden terminal syndrome.
Clean incoming paths retain the R12 order-two subchannel; nonzero incoming
paths model no/one new extraction fault and no/one physical recovery fault.
Beam pruning and model truncation are explicit, not fault-tolerance proofs.
"""
from collections import defaultdict, OrderedDict, Counter
from dataclasses import dataclass
from math import prod
from random import Random

from .confirmed_information_qec import rank_exchange_confirmed_circuit
from .streamed_information_qec import (aggregate_mechanisms, pair_representative,
    quotient, R10_TRAIN_PROFILES)
from .information_css_schedule import event_signatures,domain_size


@dataclass(frozen=True)
class Hypothesis:
    joint:int
    probability:float
    x:int
    z:int


@dataclass(frozen=True)
class Belief:
    token:int
    hypotheses:tuple
    discarded_model_mass:float=0.


@dataclass(frozen=True)
class FilterResult:
    correction_x:int
    correction_z:int
    known:bool
    map_probability:float
    belief:Belief


class SpacetimeDecoder:
    """Model-based finite-beam Bayesian filter for one research circuit.

    Every lookup is conditioned on observed h,q,r and the actual branches.
    The code's joint coset labels are internal hypotheses only. Each
    normalized beam is conditional on the truncated channel, not a rigorous
    probability bound for unmodeled events.
    """
    def __init__(self,model,*,beam=128,recovery_rate=1e-4,cache_size=8192,mode='stateful',incoming_response=None):
        if not isinstance(beam,int) or not 1<=beam<=2048 or not 0<=recovery_rate<1:
            raise ValueError("beam/recovery domain")
        if mode not in ('stateful','static'):raise ValueError("filter mode")
        self.model=model;self.code=model.code;self.decoder=model.decoder;self.beam=beam;self.recovery_rate=recovery_rate
        self.mode=mode;self.cache_size=cache_size;self.stats=Counter();self.seq=0
        self.initial=Belief(0,(Hypothesis(0,1.,0,0),));self.belief=self.initial
        self.one_cache=OrderedDict();self.clean_cache=OrderedDict();self.filter_cache=OrderedDict()
        self.pg={};self.cg={};self.weight_cache={};self.static_prior=None
        self.ns=len(self.code.sx)+len(self.code.sz);self.mask=(1<<self.ns)-1
        self.incoming_response=(lambda j:j&self.mask) if incoming_response is None else incoming_response
        # The frozen R12 base has one complete Z then X measurement group,
        # so a clean incoming Pauli frame contributes its measured syndrome.
        for q in range(self.code.n):
            for x,z in [(1<<q,0),(0,1<<q)]:
                r=model.base.execute(x,z)
                if (r.history,r.x,r.z)!=(self.incoming_response(quotient(self.code,x,z)),x,z):
                    raise ValueError("unsupported base response geometry")
        self.single_paulis=tuple((quotient(self.code,x,z),x,z) for q in range(self.code.n)
                 for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)])

    def reset(self):
        self.belief=self.initial

    def _store(self,cache,key,value,limit=None):
        cache[key]=value
        if len(cache)>(self.cache_size if limit is None else limit):cache.popitem(last=False)
        return value

    @staticmethod
    def _add(masses,reps,j,x,z,w):
        if not w:return
        masses[j]+=w;old=reps.get(j)
        if old is None or ((x|z).bit_count(),x,z)<((old[0]|old[1]).bit_count(),*old):reps[j]=(x,z)

    def weights(self,a,b):
        key=a,b
        if key in self.weight_cache:return self.weight_cache[key]
        d=self.decoder;ps=d.ps[a];cs=d.cs[b]
        p0=tuple(x*y*z for x,y,z in zip(d.p0,ps,cs))
        w={k:sum(p*v[k] for p,v in zip(p0,d.odds))/len(d.profiles) for k in d.ks}
        ret=(sum(p0)/len(p0),w);self.weight_cache[key]=ret;return ret

    def one_transition(self,a,b,h,q,r):
        """Conditional no/one NEW physical extraction fault likelihood.

        The branch is fixed by the actual observations; translated histories
        never re-trigger a different probe for a hypothetical input frame.
        """
        key=a,b,h,q,r
        if key in self.one_cache:self.one_cache.move_to_end(key);return self.one_cache[key]
        m=self.model;d=self.decoder;first=m.probes.get(a);confirm=m.confirmations.get(b)
        obs1=lambda j:0 if first is None else first.observe(j)
        obs2=lambda j:0 if confirm is None else confirm.observe(j)
        p0,w=self.weights(a,b);masses=defaultdict(float);reps={}
        if not(h or q or r):self._add(masses,reps,0,0,0,p0)
        for e in d.groups.get(h,()):
            if obs1(e.joint)==q and obs2(e.joint)==r:
                rep=e.representatives[0];self._add(masses,reps,e.joint,rep.x,rep.z,e.count*w[e.kind])
        if h==0 and first is not None:
            if a not in self.pg:self.pg[a]=aggregate_mechanisms(event_signatures(first.schedule))
            for e in self.pg[a].get(q,()):
                if obs2(e.joint)==r:
                    rep=e.representatives[0];self._add(masses,reps,e.joint,rep.x,rep.z,e.count*w[e.kind])
        if h==0 and q==0 and confirm is not None:
            if b not in self.cg:self.cg[b]=aggregate_mechanisms(event_signatures(confirm.schedule))
            for e in self.cg[b].get(r,()):
                rep=e.representatives[0];self._add(masses,reps,e.joint,rep.x,rep.z,e.count*w[e.kind])
        ans=tuple((j,v,*reps[j]) for j,v in masses.items())
        return self._store(self.one_cache,key,ans,limit=32768)

    def clean_transition(self,h,q,r,a,b):
        """Retain the complete R12 clean-incoming 0/1/2 modeled branch."""
        key=h,q,r,a,b
        if key in self.clean_cache:self.clean_cache.move_to_end(key);return self.clean_cache[key]
        d=self.decoder;m=self.model;post=d.posterior(h,q)
        if post is None:
            self.stats['clean_budget_fallback']+=1
            return self.one_transition(a,b,h,q,r)
        full,cross,reps=post;pr=m.confirmations.get(b);sv=d.cs[b]
        masses=defaultdict(float);new_reps={};profiles=len(d.profiles)
        if not(h or q or r):self._add(masses,new_reps,0,0,0,self.weights(a,b)[0])
        for j,w in full.items():
            if (0 if pr is None else pr.observe(j))==r:
                self._add(masses,new_reps,j,*reps[j],sum(v*s for v,s in zip(w,sv))/profiles)
        if pr is not None:
            if b not in self.cg:self.cg[b]=aggregate_mechanisms(event_signatures(pr.schedule))
            cg=self.cg[b];first=m.probes[a];work=0
            for e in d.groups.get(h,()):
                if first.observe(e.joint)!=q:continue
                fs=cg.get(r^pr.observe(e.joint),());work+=len(fs)
                if work>d.max_products:
                    self.stats['clean_confirmation_budget']+=1;return self.one_transition(a,b,h,q,r)
                for f in fs:
                    j=e.joint^f.joint;x,z=pair_representative(e,f,False)
                    mass=e.count*f.count*sum(v*s for v,s in zip(d.two[a][e.kind,f.kind],sv))/profiles
                    self._add(masses,new_reps,j,x,z,mass)
        ans=tuple((j,v,*new_reps[j]) for j,v in masses.items())
        return self._store(self.clean_cache,key,ans)

    def _prune(self,masses,reps):
        total=sum(masses.values())
        if not total:return (),0.
        selected=sorted(masses,key=lambda j:(-masses[j],j))[:self.beam]
        retained=sum(masses[j] for j in selected)
        return tuple(Hypothesis(j,masses[j]/retained,*reps[j]) for j in selected),(total-retained)/total

    def _posterior(self,prior,h,q,r,a,b):
        first=self.model.probes.get(a);confirm=self.model.confirmations.get(b)
        masses=defaultdict(float);reps={}
        for hypothesis in prior.hypotheses:
            j=hypothesis.joint
            if j==0:
                paths=self.clean_transition(h,q,r,a,b)
            else:
                h0=h^self.incoming_response(j);q0=q^(0 if first is None else first.observe(j));r0=r^(0 if confirm is None else confirm.observe(j))
                paths=self.one_transition(a,b,h0,q0,r0)
            for delta,mass,x,z in paths:
                self._add(masses,reps,j^delta,hypothesis.x^x,hypothesis.z^z,hypothesis.probability*mass)
        return masses,reps

    def _after_recovery(self,masses,reps,rx,rz):
        c=quotient(self.code,rx,rz);rows,discarded=self._prune(masses,reps)
        if not rows:return self.initial
        out=defaultdict(float);rr={}
        weight=(rx|rz).bit_count();p=self.recovery_rate;p0=(1-p)**weight
        candidates=[(0,0,0,p0)]
        if weight and p:
            for j,x,z in self.single_paulis:
                if (x|z)&(rx|rz):candidates.append((j,x,z,p0*p/(1-p)/3))
        for hyp in rows:
            for j,x,z,v in candidates:
                self._add(out,rr,hyp.joint^c^j,hyp.x^rx^x,hyp.z^rz^z,hyp.probability*v)
        beam,d2=self._prune(out,rr);self.seq+=1
        if discarded or d2:self.stats['pruned_updates']+=1
        return Belief(self.seq,beam,1-(1-discarded)*(1-d2))

    def _update(self,prior,h,q,r,a,b):
        key=prior.token,h,q,r,a,b
        if key in self.filter_cache:self.filter_cache.move_to_end(key);self.stats['cache_hits']+=1;return self.filter_cache[key]
        masses,reps=self._posterior(prior,h,q,r,a,b)
        if not masses:
            # Explicit model miss: use the frozen observed-only controller,
            # reset the truncated belief because its support is exhausted.
            self.stats['model_miss']+=1
            rx,rz,known=self.decoder.correction(h,q,r,b)
            ans=FilterResult(rx,rz,known,0.,self.initial)
        else:
            j=max(masses,key=lambda j:(masses[j],-j));rx,rz=reps[j];confidence=masses[j]/sum(masses.values())
            post=self._after_recovery(masses,reps,rx,rz)
            ans=FilterResult(rx,rz,True,confidence,post);self.stats['updated']+=1
        return self._store(self.filter_cache,key,ans)

    def probe_action(self,h):
        return self.model.actions.get(h,'none')

    def confirmation_action(self,h,q,a):
        return self.decoder.confirmation(h,q)

    def correction(self,h,q,r,a,b):
        if a!=self.probe_action(h) or b!=self.confirmation_action(h,q,a):
            raise ValueError("actual branch mismatch")
        if h<0 or q<0 or r<0:raise ValueError("observations")
        prior=self.belief
        if self.mode=='static' and prior.token:
            if self.static_prior is None:self.static_prior=self._update(self.initial,0,0,0,'none','none').belief
            prior=self.static_prior
        ans=self._update(prior,h,q,r,a,b)
        self.belief=ans.belief
        return ans


@dataclass(frozen=True)
class SpacetimeCycle:
    history:int;action:str;probe_history:int;confirmation:str;confirmation_history:int
    x:int;z:int;correction_x:int;correction_z:int;known:bool
    extraction_ticks:int;extraction_cnots:int;map_probability:float


class SpacetimeInformationCircuit:
    def __init__(self,model,decoder):
        self.model=model;self.decoder=decoder;self.code=model.code
    def reset(self):self.decoder.reset()
    def execute(self,x=0,z=0,*,base_faults=None,potential_probe_faults=None,potential_confirmation_faults=None):
        m=self.model;b=m.base.execute(x,z,base_faults);a=self.decoder.probe_action(b.history)
        x,z=b.x,b.z;q=r=0;ticks=len(m.base.ticks);cnots=m.base.counts['cnot']
        if a!='none':
            s=m.probes[a].schedule;o=s.execute(x,z,(potential_probe_faults or {}).get(a))
            x,z,q=o.x,o.z,o.history;ticks+=len(s.ticks);cnots+=s.counts['cnot']
        c=self.decoder.confirmation_action(b.history,q,a)
        if c!='none':
            s=m.confirmations[c].schedule;o=s.execute(x,z,(potential_confirmation_faults or {}).get(c))
            x,z,r=o.x,o.z,o.history;ticks+=len(s.ticks);cnots+=s.counts['cnot']
        k=self.decoder.correction(b.history,q,r,a,c)
        return SpacetimeCycle(b.history,a,q,c,r,x,z,k.correction_x,k.correction_z,k.known,ticks,cnots,k.map_probability)
    def apply_to_sector(self,sector,*,base_faults=None,potential_probe_faults=None,potential_confirmation_faults=None,rng=None,recovery_probability=0.,recovery_faults=None):
        from .noisy_css_trajectory import _physical_pauli
        if sector.code!=self.code or not 0<=recovery_probability<=1:raise ValueError("recovery domain")
        r=self.execute(sector.x,sector.z,base_faults=base_faults,potential_probe_faults=potential_probe_faults,potential_confirmation_faults=potential_confirmation_faults)
        sector.pauli(sector.x^r.x,sector.z^r.z)
        gates,faults=_physical_pauli(sector,r.correction_x,r.correction_z,Random(0) if rng is None else rng,recovery_probability,recovery_faults)
        return r,gates,faults


def rank_exchange_spacetime_circuit(*,beam=128,mode='stateful',recovery_rate=1e-4,belief_probe=False,syndrome_reservoir=False):
    model=rank_exchange_confirmed_circuit(20,policy='adaptive')
    if belief_probe and syndrome_reservoir:raise ValueError('choose one experimental policy')
    cls=BeliefDirectedDecoder if belief_probe else SyndromeReservoirDecoder if syndrome_reservoir else SpacetimeDecoder
    return SpacetimeInformationCircuit(model,cls(model,beam=beam,mode=mode,recovery_rate=recovery_rate))


class BeliefDirectedDecoder(SpacetimeDecoder):
    """Optional extra observed-only probe when a formerly silent branch is
    ambiguous in the carried residual posterior. Actual extra faults enter
    the one-new-fault branch model, not an ideal terminal observation.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.action_cache=OrderedDict()

    def probe_action(self,h):
        a=super().probe_action(h)
        # Keep the no-fault path and frozen nontrivial decisions.
        if a!='none' or h==0 or not self.belief.token:return a
        key=self.belief.token,h
        if key in self.action_cache:self.action_cache.move_to_end(key);return self.action_cache[key]
        masses,_=self._posterior(self.belief,h,0,0,'none','none')
        total=sum(masses.values())
        if not total:return self._store(self.action_cache,key,'none')
        risk=1-max(masses.values())/total
        if risk<.05:return self._store(self.action_cache,key,'none')
        best=(risk,0,'none')
        ref=next(iter(masses));diff=0
        for j in masses:diff|=j^ref
        for a,p in self.model.probes.items():
            if not p.observe(diff):continue
            groups=defaultdict(list)
            for j,w in masses.items():groups[p.observe(j)].append(w)
            confusion=sum(sum(v)-max(v) for v in groups.values())/total
            survive=sum(self.decoder.ps[a])/len(self.decoder.ps[a])
            # Pessimistic charge for any additional extraction fault.
            score=(confusion*survive+1-survive,len(p.schedule.ticks),a)
            if score<best:best=score
        if best[-1]!='none':self.stats['belief_probe_selected']+=1
        return self._store(self.action_cache,key,best[-1])

    def confirmation_action(self,h,q,a):
        if a!=self.model.actions.get(h,'none'):return 'none'
        return super().confirmation_action(h,q,a)

    def clean_transition(self,h,q,r,a,b):
        if a!=self.model.actions.get(h,'none'):
            # No clean-incoming two-event path table for the novel branch:
            # use its actual no/one-event likelihood, not a wrong trigger.
            return self.one_transition(a,b,h,q,r)
        return super().clean_transition(h,q,r,a,b)


class SyndromeReservoirDecoder(SpacetimeDecoder):
    """Widen the beam only after actual confirmation; prioritize distinct
    measurable residual syndromes before redundant logical hypotheses."""
    def __init__(self,*args,reservoir=2048,**kwargs):
        super().__init__(*args,**kwargs)
        if not self.beam<=reservoir<=2048:raise ValueError("reservoir capacity")
        self.reservoir=reservoir
    def _prune(self,masses,reps):
        total=sum(masses.values())
        if not total:return (),0.
        ranked=sorted(masses,key=lambda j:(-masses[j],j))
        if len(ranked)<=self.beam:selected=ranked
        else:
            by=defaultdict(list)
            for j in ranked:by[j&self.mask].append(j)
            syn=sorted(by,key=lambda s:(-sum(masses[j] for j in by[s]),s))
            selected=[ranked[0]];seen={ranked[0]}
            for s in syn:
                j=by[s][0]
                if j not in seen and len(selected)<self.beam:selected.append(j);seen.add(j)
            for j in ranked:
                if len(selected)>=self.beam:break
                if j not in seen:selected.append(j);seen.add(j)
        retained=sum(masses[j] for j in selected)
        return tuple(Hypothesis(j,masses[j]/retained,*reps[j]) for j in selected),(total-retained)/total
    def _update(self,prior,h,q,r,a,b):
        old=self.beam
        if b!='none':self.beam=self.reservoir
        try:return super()._update(prior,h,q,r,a,b)
        finally:self.beam=old
