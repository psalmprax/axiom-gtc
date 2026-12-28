"""Resource-bounded streamed stabilizer measurement and observed-only MAP.

All circuits are opt-in. A streamed check retains its ancilla until readout,
then the wire can be prepared for another check. Opposite axes are separated
so ancilla reuse cannot change the measured stabilizers.
"""
from collections import Counter, defaultdict, OrderedDict
from dataclasses import dataclass,field
from math import prod
from random import Random

from .information_css_schedule import event_signatures,domain_size,R10_TRAIN_PROFILES
from .noisy_flagged_css import PhysicalFlagSchedule
from .rank_exchange_css64 import rank_exchange_css64


def group_ticks(code,axis,indices,width,seed,offset=0):
    if axis not in ('X','Z') or not 1<=width<=code.n or not indices:
        raise ValueError("streamed check domain")
    rows=code.sz if axis=='Z' else code.sx
    if len(set(indices))!=len(indices) or any(not 0<=i<len(rows) for i in indices):
        raise ValueError("check indices")
    rng=Random(seed);indices=tuple(indices)
    # Longest first avoids stranding high-weight checks after short ones.
    order=sorted(range(len(indices)),key=lambda i:(-rows[indices[i]].bit_count(),rng.random()))
    waiting=list(order);active={};free=list(range(code.n,code.n+width));ticks=[]
    support={i:[q for q in range(code.n) if rows[indices[i]]>>q&1] for i in range(len(indices))}
    for v in support.values():rng.shuffle(v)
    while waiting or active:
        raw=[];released=[]
        # Readout only after the last interaction; reuse on a later tick.
        for i,(anc,left) in list(active.items()):
            if not left:
                raw.append({'kind':'MEAS_'+axis,'wires':[anc],'outcome':offset+i})
                released.append(anc);del active[i]
        # Preparation and readout/interaction on distinct wires.
        newborn=[]
        while waiting and free:
            i=waiting.pop(0);anc=free.pop(0);active[i]=(anc,list(support[i]));newborn.append(i)
            raw.append({'kind':'PREP_'+axis,'wires':[anc]})
        owner={}
        def visit(i,seen):
            for q in active[i][1]:
                if q in seen:continue
                seen.add(q)
                if q not in owner or visit(owner[q],seen):
                    owner[q]=i;return True
            return False
        for i in sorted((i for i in active if i not in newborn),key=lambda i:(-len(active[i][1]),i)):
            visit(i,set())
        for q,i in sorted(owner.items()):
            anc,left=active[i];left.remove(q)
            raw.append({'kind':'CX','wires':[anc,q] if axis=='X' else [q,anc]})
        free.extend(released);free.sort()
        if not raw:raise AssertionError("streamed schedule deadlock")
        ticks.append(raw)
    primary=tuple((rows[i],0) if axis=='X' else (0,rows[i]) for i in indices)
    return ticks,primary


def streamed_schedule(code,groups,width,*,correlated=True):
    raw=[];primary=[]
    for axis,indices,seed in groups:
        t,p=group_ticks(code,axis,indices,width,seed,len(primary));raw.extend(t);primary.extend(p)
    s=PhysicalFlagSchedule(code,raw,max_wire=code.n+width,obs_limit=len(primary),correlated=correlated)
    return s,tuple(primary)


def check_positions(code,axis,indices):
    return tuple(i+(len(code.sz) if axis=='X' else 0) for i in indices)


def project(value,positions):
    return sum(((value>>i)&1)<<j for j,i in enumerate(positions))


@dataclass(frozen=True)
class Probe:
    schedule: object
    positions: tuple
    _shift:int=field(init=False,repr=False)

    def __post_init__(self):
        p=tuple(self.positions)
        if not p or len(p)!=self.schedule.obs_limit or len(set(p))!=len(p) or any(type(i) is not int or not 0<=i<len(self.schedule.code.sx)+len(self.schedule.code.sz) for i in p):
            raise ValueError("probe observation positions")
        object.__setattr__(self,"positions",p)
        object.__setattr__(self,"_shift",p[0] if p==tuple(range(p[0],p[0]+len(p))) else -1)

    def observe(self,joint):
        if self._shift>=0:return (joint>>self._shift)&((1<<len(self.positions))-1)
        return project(joint,self.positions)


def quotient(code,x,z):
    if not (x or z):return 0
    a,b=code.syndrome(x,z);u,v=code.logical_masks(x,z)
    return a|(b<<len(code.sz))|(u<<(len(code.sx)+len(code.sz)))|(v<<(len(code.sx)+len(code.sz)+code.k))


def candidate_probes(code,width,zseed,xseed,*,singles=True):
    result={}
    zs=tuple(range(len(code.sz)));xs=tuple(range(len(code.sx)))
    for name,g,pos in [('Z',[('Z',zs,zseed)],check_positions(code,'Z',zs)),
                       ('X',[('X',xs,xseed)],check_positions(code,'X',xs)),
                       ('ZX',[('Z',zs,zseed),('X',xs,xseed)],check_positions(code,'Z',zs)+check_positions(code,'X',xs))]:
        s,p=streamed_schedule(code,g,width);s.ideal_certificate(p);result[name]=Probe(s,pos)
    if singles:
        for axis,js in [('Z',zs),('X',xs)]:
            for j in js:
                s,p=streamed_schedule(code,[(axis,(j,),0)],1);s.ideal_certificate(p)
                result[axis+str(j)]=Probe(s,check_positions(code,axis,(j,)))
    return result


def group_events(events):
    by=defaultdict(list)
    for e in events:by[e.history].append(e)
    return by


def select_probes(base,events,probes,profiles,*,penalty=1.0):
    """Same robust first-order objective as R10, with single-check probes."""
    counts=base.counts;ks=tuple(counts)
    ws=[{k:p[k]/(1-p[k])/domain_size(k) for k in ks} for p in profiles]
    denominators=[sum(counts[k]*w[k]*domain_size(k) for k in ks) for w in ws]
    by=defaultdict(lambda:defaultdict(lambda:[0]*len(ks)));reps={}
    for e in events:
        by[e.history][e.joint][ks.index(e.kind)]+=1
        key=e.history,e.joint;old=reps.get(key)
        if old is None or ((e.x|e.z).bit_count(),e.x,e.z)<((old[0]|old[1]).bit_count(),*old):reps[key]=(e.x,e.z)
    survival={a:[prod((1-p[k])**pr.schedule.counts[k] for k in ks) for p in profiles] for a,pr in probes.items()}
    survival['none']=[1.]*len(profiles)
    actions={0:'none'};table={(0,0):(0,0)}
    for h,classes in by.items():
        if not h:continue
        masses={j:[sum(v*w[k] for k,v in zip(ks,vals))/d for w,d in zip(ws,denominators)] for j,vals in classes.items()}
        # If every candidate has the same syndrome, no stabilizer probe
        # can distinguish them. This prunes only information-null actions.
        ref=next(iter(classes));diff=0
        for j in classes:diff|=j^ref
        best=None
        for a in ('none',*probes):
            if a!='none' and not probes[a].observe(diff):continue
            groups=defaultdict(list)
            for j in masses:groups[0 if a=='none' else probes[a].observe(j)].append(j)
            representatives={q:max(js,key=lambda j:(sum(masses[j]),-j)) for q,js in groups.items()}
            risk=sum(sum(sum(masses[j][i] for j in js if j!=representatives[q])*survival[a][i]
                         +penalty*sum(masses[j][i] for j in js)*(1-survival[a][i])
                         for i in range(len(profiles))) for q,js in groups.items())
            ticks=0 if a=='none' else len(probes[a].schedule.ticks)
            gates=0 if a=='none' else probes[a].schedule.counts['cnot']
            score=(risk,ticks,gates,a)
            if best is None or score<best[0]:best=(score,representatives)
        a=best[0][-1];actions[h]=a
        for q,j in best[1].items():table[h,q]=reps[h,j]
    return actions,table


@dataclass(frozen=True)
class MechanismBucket:
    joint:int
    kind:str
    count:int
    locations:dict
    representatives:tuple


def aggregate_mechanisms(events):
    """Preserve exact counts by history, quotient, channel and location."""
    grouped=defaultdict(lambda:defaultdict(list))
    for e in events:grouped[e.history][e.joint,e.kind].append(e)
    result={}
    for h,classes in grouped.items():
        buckets=[]
        for (j,k),es in classes.items():
            es.sort(key=lambda e:((e.x|e.z).bit_count(),e.x,e.z,e.location))
            r=[es[0]]
            for e in es[1:]:
                if e.location!=r[0].location:r.append(e);break
            buckets.append(MechanismBucket(j,k,len(es),dict(Counter(e.location for e in es)),tuple(r)))
        result[h]=tuple(buckets)
    return result


def pair_multiplicity(a,b,distinct=True):
    if not distinct:return a.count*b.count
    x,y=a.locations,b.locations
    if len(x)>len(y):x,y=y,x
    return a.count*b.count-sum(n*y.get(loc,0) for loc,n in x.items())


def pair_representative(a,b,distinct=True):
    masks=[(e.x^f.x,e.z^f.z) for e in a.representatives for f in b.representatives
           if not distinct or e.location!=f.location]
    if not masks:raise AssertionError("positive multiplicity lacks representative")
    return min(masks,key=lambda v:((v[0]|v[1]).bit_count(),*v))


class BranchMAP:
    """Bounded 0/1/2-mechanism observed-only posterior.

    Includes base+base and base+actual-probe event pairs. For each profile,
    branch survival common to mechanisms is exact under independent
    categorical location probabilities. Profiles are mixed with equal prior.
    The cap counts products of equivalence buckets, not raw events. Bucket
    counts subtract same-location products exactly; the physical representative
    is deterministic, not guaranteed minimum weight over the entire bucket.
    """
    def __init__(self,base,events,probes,actions,one_table,profiles=R10_TRAIN_PROFILES,max_products=250000,cache_size=16384):
        self.base=base;self.groups=aggregate_mechanisms(events);self.probes=probes;self.actions=actions;self.one_table=one_table
        self.profiles=profiles;self.max_products=max_products;self.cache_size=cache_size;self.cache=OrderedDict();self.stats=Counter()
        self.probe_events={}
        self.weights=[{k:p[k]/(1-p[k])/domain_size(k) for k in base.counts} for p in profiles]
        self.base_survival=[prod((1-p[k])**base.counts[k] for k in base.counts) for p in profiles]
        self.survival={a:[b*prod((1-p[k])**pr.schedule.counts[k] for k in base.counts)
                         for b,p in zip(self.base_survival,profiles)] for a,pr in probes.items()}
        self.survival['none']=self.base_survival
        self.single={a:{k:sum(s*w[k] for s,w in zip(sv,self.weights)) for k in base.counts}
                     for a,sv in self.survival.items()}
        self.pair={a:{(i,j):sum(s*w[i]*w[j] for s,w in zip(sv,self.weights)) for i in base.counts for j in base.counts}
                   for a,sv in self.survival.items()}

    def action(self,h):return self.actions.get(h,'none')

    def correction(self,h,q):
        key=h,q
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        a=self.action(h)
        # No-fault posterior dominates for all admitted profiles in this
        # experiment. This avoids unbounded zero-history pair expansion.
        if h==0 and a=='none' and sum(self.base_survival)>len(self.profiles)/2:
            return 0,0,True
        if h==0 and a=='none':
            self.stats['zero_history_abstain']+=1;return 0,0,False
        obs=lambda j:0 if a=='none' else self.probes[a].observe(j)
        masses=defaultdict(float);reps={};work=0
        def add(j,x,z,w):
            masses[j]+=w;old=reps.get(j)
            if old is None or ((x|z).bit_count(),x,z)<((old[0]|old[1]).bit_count(),*old):reps[j]=(x,z)
        singles=self.groups.get(h,[])
        for e in singles:
            if obs(e.joint)==q:
                rep=e.representatives[0];add(e.joint,rep.x,rep.z,e.count*self.single[a][e.kind])
        # Each pair of complementary distinct histories is handled once.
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
                            x,z=pair_representative(e,f)
                            add(v,x,z,mult*self.pair[a][e.kind,f.kind])
        if work<=self.max_products and a!='none' and singles:
            if a not in self.probe_events:self.probe_events[a]=aggregate_mechanisms(event_signatures(self.probes[a].schedule))
            fg=self.probe_events[a]
            for e in singles:
                fs=fg.get(q^obs(e.joint),())
                work+=len(fs)
                if work>self.max_products:break
                for f in fs:
                    x,z=pair_representative(e,f,False)
                    add(e.joint^f.joint,x,z,e.count*f.count*self.pair[a][e.kind,f.kind])
        if work>self.max_products:
            self.stats['budget_fallback']+=1;v=self.one_table.get(key)
            ans=(0,0,False) if v is None else (*v,True)
        elif masses:
            j=max(masses,key=lambda j:(masses[j],-j));ans=(*reps[j],True);self.stats['map']+=1
        else:
            v=self.one_table.get(key);ans=(0,0,False) if v is None else (*v,True);self.stats['unseen']+=1
        self.cache[key]=ans
        if len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return ans


def exact_one_bounds(base,events,probes,actions,table,profiles,recovery_rates):
    results=[]
    classes={key:quotient(base.code,*v) for key,v in table.items()}
    for p,r in zip(profiles,recovery_rates):
        p0=prod((1-p[k])**base.counts[k] for k in base.counts)
        survival={a:prod((1-p[k])**pr.schedule.counts[k] for k in base.counts) for a,pr in probes.items()}
        survival['none']=1.
        weights={k:p0*p[k]/(1-p[k])/domain_size(k) for k in base.counts}
        known=p0;failure=0.;ticks=float(len(base.ticks));gates=float(base.counts['cnot'])
        for e in events:
            a=actions.get(e.history,'none');pr=probes.get(a);q=0 if pr is None else pr.observe(e.joint)
            rx,rz=table.get((e.history,q),(0,0));w=weights[e.kind];clean=w*survival[a]*(1-r)**((rx|rz).bit_count())
            known+=clean
            if classes.get((e.history,q),0)!=e.joint:failure+=clean
            if pr is not None:ticks+=w*len(pr.schedule.ticks);gates+=w*pr.schedule.counts['cnot']
        results.append({'lower':failure,'upper':failure+max(0.,1-known),'known_mass':known,
                        'first_order_ticks':ticks,'first_order_cnots':gates})
    return results


def sentinel_positions(base,events,profiles,budget):
    """Greedy information-coverage of zero-observation residual classes.

    Selection uses only offline modeled signatures and development profiles.
    A chosen stabilizer reveals a previously hidden syndrome bit; it never
    measures logical Pauli information. The actual extra circuit is rebuilt
    and assessed with its own full new fault locations before admission.
    """
    c=base.code;n=len(c.sx)+len(c.sz)
    if not 1<=budget<=n:raise ValueError("sentinel budget")
    weights=[{k:p[k]/(1-p[k])/domain_size(k) for k in base.counts} for p in profiles]
    norm=[sum(base.counts[k]*w[k]*domain_size(k) for k in base.counts) for w in weights]
    weighted=defaultdict(float)
    for e in events:
        syn=e.joint&((1<<n)-1)
        if e.history==0 and syn:
            weighted[syn]+=sum(w[e.kind]/d for w,d in zip(weights,norm))
    chosen=[];left=dict(weighted)
    for _ in range(budget):
        scores=[(sum(v for s,v in left.items() if s>>j&1),-j,j) for j in range(n) if j not in chosen]
        _,_,j=max(scores);chosen.append(j)
        left={s:v for s,v in left.items() if not s>>j&1}
    return tuple(chosen)


def sentinel_base(code,width,seeds,axes,budget):
    zs=tuple(range(len(code.sz)));xs=tuple(range(len(code.sx)))
    groups=[('Z',zs,seeds[0]) if a=='Z' else ('X',xs,seeds[1]) for a in axes]
    old,p=streamed_schedule(code,groups,width);old.ideal_certificate(p)
    positions=tuple(j for a,ids,_ in groups for j in check_positions(code,a,ids))
    sentinel=sentinel_positions(old,event_signatures(old),R10_TRAIN_PROFILES,budget) if budget else ()
    # One physical group per axis, all selected rows measured exactly.
    zz=tuple(j for j in sentinel if j<len(zs));xx=tuple(j-len(zs) for j in sentinel if j>=len(zs))
    for a,ids,seed in [('Z',zz,seeds[0]),('X',xx,seeds[1])]:
        if ids:
            groups.append((a,ids,seed));positions+=check_positions(code,a,ids)
    base,p=streamed_schedule(code,groups,width);cert=base.ideal_certificate(p)
    return base,positions,sentinel,cert


@dataclass(frozen=True)
class StreamedCycle:
    history:int
    action:str
    probe_history:int
    x:int
    z:int
    correction_x:int
    correction_z:int
    known:bool
    extraction_ticks:int
    extraction_cnots:int


class StreamedInformationCircuit:
    """Actual physical execution with a bounded observed-only decoder."""
    def __init__(self,base,probes,actions,table,decoder):
        self.base=base;self.probes=probes;self.actions=actions;self.table=table;self.decoder=decoder;self.code=base.code
        if actions.get(0,'none')!='none' or table.get((0,0),(0,0))!=(0,0):
            raise ValueError("no-fault branch must be identity")
        if any(pr.schedule.code!=base.code for pr in probes.values()):raise ValueError("incompatible probe code")
        if any(a!='none' and a not in probes for a in actions.values()):raise ValueError("unknown probe")

    def execute(self,x=0,z=0,*,base_faults=None,potential_probe_faults=None):
        b=self.base.execute(x,z,base_faults);a=self.actions.get(b.history,'none')
        x,z=b.x,b.z;q=0;ticks=len(self.base.ticks);cnots=self.base.counts['cnot']
        if a!='none':
            s=self.probes[a].schedule;r=s.execute(x,z,(potential_probe_faults or {}).get(a))
            x,z,q=r.x,r.z,r.history;ticks+=len(s.ticks);cnots+=s.counts['cnot']
        if self.decoder is None:
            v=self.table.get((b.history,q));rx,rz,known=(0,0,False) if v is None else (*v,True)
        else:rx,rz,known=self.decoder.correction(b.history,q)
        return StreamedCycle(b.history,a,q,x,z,rx,rz,known,ticks,cnots)

    def apply_to_sector(self,sector,*,base_faults=None,potential_probe_faults=None,rng=None,recovery_probability=0.,recovery_faults=None):
        from .noisy_css_trajectory import _physical_pauli
        if sector.code!=self.code or not 0<=recovery_probability<=1:raise ValueError("recovery domain")
        out=self.execute(sector.x,sector.z,base_faults=base_faults,potential_probe_faults=potential_probe_faults)
        sector.pauli(sector.x^out.x,sector.z^out.z)
        gates,faults=_physical_pauli(sector,out.correction_x,out.correction_z,
                                   Random(0) if rng is None else rng,recovery_probability,recovery_faults)
        return out,gates,faults


# Frozen development-selected recipes. The broader 20-ancilla choice is a
# resource/reliability Pareto alternative, not a replacement for R10.
R11_RECIPES={13:((20,9),'ZX'),17:((0,17),'XZ'),20:((7,16),'ZX')}


def rank_exchange_streamed_circuit(width=17,*,order2=True):
    """Build the frozen R11 opt-in circuit for the chosen ancilla budget."""
    if width not in R11_RECIPES:raise ValueError("supported R11 widths are 13, 17, 20")
    code=rank_exchange_css64();seeds,axes=R11_RECIPES[width]
    base,_,_,_=sentinel_base(code,width,seeds,axes,0)
    probes=candidate_probes(code,width,*seeds);es=event_signatures(base)
    actions,table=select_probes(base,es,probes,R10_TRAIN_PROFILES)
    dec=BranchMAP(base,es,probes,actions,table) if order2 else None
    return StreamedInformationCircuit(base,probes,actions,table,dec)
