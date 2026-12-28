"""Selective cat/temporal extraction on the fast R13 CSS measurement path.

Primary readout slots remain canonical CSS syndrome bits across temporal
orders; additional cat verification/auxiliary bits are separate. At most
one verified cat batch is overlapped with plain checks, and an observed
rejection physically removes its data interactions and retries the check.
"""
from dataclasses import dataclass
from collections import Counter
from random import Random

from .streamed_information_qec import group_ticks, candidate_probes, select_probes, quotient, R11_RECIPES
from .heralded_cat_qec import build_batch, verification_masks, prefix_execute, location_keys, execute_batch
from .noisy_flagged_css import PhysicalFlagSchedule
from .noisy_css_trajectory import ExtractionResult
from .information_css_schedule import event_signatures,Event,R10_TRAIN_PROFILES
from .confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
from .rank_exchange_css64 import rank_exchange_css64
from .spacetime_information_qec import SpacetimeDecoder,SpacetimeInformationCircuit


def check_index(code,axis,index):
    return index+(len(code.sz) if axis=='X' else 0)


def canonical_primary(code):
    return tuple((0,z) for z in code.sz)+tuple((x,0) for x in code.sx)


def raw_canonical_group(code,axis,indices,width,seed):
    ticks,_=group_ticks(code,axis,tuple(indices),min(width,code.n,len(indices)),seed)
    return [[{**e,**({'outcome':check_index(code,axis,indices[e['outcome']])} if 'outcome' in e else {})} for e in t] for t in ticks]


def temporal_base(code,groups,width=20,seeds=(7,16)):
    """Compile any complete measurement partition, retaining canonical bits."""
    keys=[check_index(code,a,j) for a,ids in groups for j in ids]
    if sorted(keys)!=list(range(len(code.sx)+len(code.sz))):raise ValueError("complete check partition")
    raw=[t for a,ids in groups if ids for t in raw_canonical_group(code,a,tuple(ids),width,seeds[0 if a=='Z' else 1])]
    s=PhysicalFlagSchedule(code,raw,max_wire=code.n+width,obs_limit=len(keys),correlated=True)
    s.ideal_certificate(canonical_primary(code));return s


@dataclass(frozen=True)
class HybridResult:
    history:int;x:int;z:int;ticks:int;cnots:int;retries:int;aborted:bool


def _merge_group(plain,cat,cat_prefix,cat_wires):
    """Overlap independent same-axis module ticks when wires do not conflict."""
    i=j=0;raw=[];cat_data_ticks=[];decision_tick=None
    while i<len(plain) or j<len(cat):
        p=plain[i] if i<len(plain) else [];c=cat[j] if j<len(cat) else []
        pw={q for e in p for q in e['wires']};cw={q for e in c for q in e['wires']}
        do_p=bool(p);do_c=bool(c)
        if pw&cw:
            # Give precedence to the larger remaining critical path.
            if len(plain)-i>len(cat)-j:do_c=False
            else:do_p=False
        if not (do_p or do_c):raise AssertionError("merge deadlock")
        tick=(p if do_p else [])+(c if do_c else [])
        if do_c:
            if j==cat_prefix-1:decision_tick=len(raw)+1
            if j>=cat_prefix and any(e['kind']=='CX' and min(e['wires'])<min(cat_wires) and max(e['wires']) in cat_wires for e in c):
                # Cat data gates are tagged by one data wire, one cat wire.
                cat_data_ticks.append(len(raw))
            j+=1
        if do_p:i+=1
        raw.append(tick)
    return raw,decision_tick,tuple(cat_data_ticks)


class SelectiveCatBase:
    """One actually heralded cat check overlapped with plain base extraction.

    The rejected schedule omits only that cat's data CNOTs, keeps all other
    check operations, and executes a fresh cat check before returning. The
    retry marker and actual first verification bits remain observable.
    """
    def __init__(self,code,groups,*,selected,segments=9,width=20,seeds=(7,16)):
        axis,index=selected;self.code=code;self.selected=selected;self.segments=segments;self.width=width
        n=code.n;rows=code.sz if axis=='Z' else code.sx;k=min(segments,rows[index].bit_count())
        need=k+int(bool(verification_masks(k)[0]))
        if need>=width:raise ValueError("cannot overlap selected cat")
        batch=build_batch(code,axis,(index,),segments,need);self.retry=batch
        canonical=check_index(code,axis,index);ns=len(code.sx)+len(code.sz)
        # Shift all cat ancillas into the upper part of the footprint.
        shift=width-need
        def remap(e):
            r={**e,'wires':[q+shift if q>=n else q for q in e['wires']]}
            if 'outcome' in e:r['outcome']=canonical if e['outcome']==0 else ns+e['outcome']-1
            return r
        cr=[[remap(e) for e in t] for t in batch.accept_raw]
        cat_wires=set(range(n+shift,n+width));raw=[];self.decision=None;self.cat_data=[]
        for a,ids in groups:
            if not ids:continue
            if a==axis and index in ids:
                rest=tuple(j for j in ids if j!=index)
                plain=raw_canonical_group(code,a,rest,width-need,seeds[0 if a=='Z' else 1]) if rest else []
                merged,decision,data=_merge_group(plain,cr,batch.prefix_ticks,cat_wires)
                self.decision=len(raw)+decision;self.cat_data=[len(raw)+i for i in data];raw.extend(merged)
            else:raw.extend(raw_canonical_group(code,a,ids,width,seeds[0 if a=='Z' else 1]))
        if self.decision is None:raise AssertionError("selected check not found")
        obs=ns+batch.accepted.obs_limit-1;primary=canonical_primary(code)+((0,0),)*(obs-ns)
        self.nominal=PhysicalFlagSchedule(code,raw,max_wire=n+width,obs_limit=obs,correlated=True)
        self.nominal.ideal_certificate(primary)
        self.flags=sum(1<<(ns+j-1) for j in range(1,batch.accepted.obs_limit) if batch.verification_mask>>j&1)
        self.auxmask=((1<<obs)-1)^((1<<ns)-1)
        self.marker=1<<obs
        self.primary_bit=1<<canonical
        rejected=[]
        for i,t in enumerate(raw):
            if i>=self.decision:
                t=[e for e in t if not(e['kind']=='CX' and min(e['wires'])<n and max(e['wires']) in cat_wires)]
            if t:rejected.append(t)
        expected=list(primary);expected[canonical]=(0,0)
        self.rejected=PhysicalFlagSchedule(code,rejected,max_wire=n+width,obs_limit=obs,correlated=True)
        self.rejected.ideal_certificate(tuple(expected))
        self.prefix_map={}
        ak=location_keys(self.nominal);rk=location_keys(self.rejected)
        for key,loc in ak.items():
            if key[0]<self.decision:self.prefix_map[loc]=rk[key]
        self.reject_prefix=frozenset(self.prefix_map.values())
        self.ticks=self.nominal.ticks;self.counts=self.nominal.counts;self.max_wire=self.nominal.max_wire
        self.obs_limit=obs+1

    def execute_detailed(self,x=0,z=0,*,faults=None,reject_suffix=None,retry_faults=None,retry_reject_suffix=None):
        faults={} if faults is None else dict(faults)
        h,_,_=prefix_execute(self.nominal,self.decision,x,z,faults)
        if not(h&self.flags):
            r=self.nominal.execute(x,z,faults)
            return HybridResult(r.history,r.x,r.z,len(self.nominal.ticks),self.nominal.counts['cnot'],0,False)
        mapped={self.prefix_map[k]:v for k,v in faults.items() if k in self.prefix_map}
        if reject_suffix:
            if self.reject_prefix.intersection(reject_suffix):raise ValueError("rejected suffix overlaps prefix")
            mapped.update(reject_suffix)
        r=self.rejected.execute(x,z,mapped)
        if r.history&self.flags!=h&self.flags:raise AssertionError("actual verification prefix")
        # Discard cat root/auxiliary observations except the observed verifier.
        history=(r.history&~(self.auxmask|self.primary_bit))|(h&self.flags)|self.marker
        rr=execute_batch(self.retry,r.x,r.z,faults=retry_faults,reject_suffix=retry_reject_suffix)
        if not rr.rejected:
            history|=(rr.history&1)*self.primary_bit
            ns=len(self.code.sx)+len(self.code.sz)
            history|=(rr.history>>1)<<ns
        return HybridResult(history,rr.x,rr.z,len(self.rejected.ticks)+rr.ticks,
                            self.rejected.counts['cnot']+rr.cnots,1,rr.rejected)

    def execute(self,x=0,z=0,faults=None):
        r=self.execute_detailed(x,z,faults=faults)
        if r.aborted:raise RuntimeError("cat retry rejected")
        return ExtractionResult(r.history,r.x,r.z)

    def effective_events(self):
        # Actual singleton map; every triggered single fault directly
        # follows the rejected path and clean retry. Two-event XOR of these
        # effective signatures is only a bounded approximation on rejection
        # branches (actual noisy retry can introduce new mechanisms).
        out=[];rejected=0
        for e in event_signatures(self.nominal):
            if e.history&self.flags:
                r=self.execute_detailed(faults={e.location:e.pauli})
                if r.aborted or r.x or r.z:raise AssertionError("singleton rejected cat damaged data")
                out.append(Event(e.location,e.kind,e.pauli,r.history,r.x,r.z,0));rejected+=1
            else:out.append(e)
        return tuple(out),rejected


def fast_groups(code,axes='ZX'):
    return tuple((a,tuple(range(len(code.sz) if a=='Z' else len(code.sx)))) for a in axes)


def build_selective_model(groups,*,selected=None,segments=9,seeds=(7,16),width=20):
    code=rank_exchange_css64()
    if selected is None:base=temporal_base(code,groups,width,seeds);events=event_signatures(base);rejects=0
    else:base=SelectiveCatBase(code,groups,selected=selected,segments=segments,width=width,seeds=seeds);events,rejects=base.effective_events()
    probes=candidate_probes(code,width,*R11_RECIPES[20][0]);actions,table=select_probes(base,events,probes,R10_TRAIN_PROFILES)
    confirmations={a:probes[a] for a in ('Z','X','ZX')}
    decoder=ConfirmationMAP(base,events,probes,actions,table,confirmations,policy='adaptive')
    model=ConfirmedInformationCircuit(base,probes,confirmations,actions,decoder)
    return model,events,rejects


class HeraldedProbeSchedule:
    """Actual single-check verified cat probe, with retry observations."""
    def __init__(self,code,axis,index,segments=17,width=20):
        self.batch=build_batch(code,axis,(index,),segments,width)
        self.nominal=self.batch.accepted;self.code=code;self.counts=self.nominal.counts
        self.ticks=self.nominal.ticks;self.max_wire=self.nominal.max_wire
        self.marker=1<<self.nominal.obs_limit;self.obs_limit=self.nominal.obs_limit+1
        self.flags=self.batch.verification_mask
    def execute_detailed(self,x=0,z=0,*,faults=None,reject_suffix=None,retry_faults=None,retry_reject_suffix=None):
        r=execute_batch(self.batch,x,z,faults=faults,reject_suffix=reject_suffix)
        if not r.rejected:return HybridResult(r.history,r.x,r.z,r.ticks,r.cnots,0,False)
        rr=execute_batch(self.batch,r.x,r.z,faults=retry_faults,reject_suffix=retry_reject_suffix)
        h=r.history|self.marker|rr.history
        return HybridResult(h,rr.x,rr.z,r.ticks+rr.ticks,r.cnots+rr.cnots,1,rr.rejected)
    def execute(self,x=0,z=0,faults=None):
        r=self.execute_detailed(x,z,faults=faults)
        if r.aborted:raise RuntimeError("single-check retry rejected")
        return ExtractionResult(r.history,r.x,r.z)
    def effective_events(self):
        out=[];rejected=0
        for e in event_signatures(self.nominal):
            if e.history&self.flags:
                r=self.execute_detailed(faults={e.location:e.pauli})
                if r.aborted or r.x or r.z:raise AssertionError("singleton rejected probe damaged data")
                out.append(Event(e.location,e.kind,e.pauli,r.history,0,0,0));rejected+=1
            else:out.append(e)
        return tuple(out),rejected


@dataclass(frozen=True)
class HeraldedProbe:
    schedule:object
    positions:tuple
    def observe(self,joint):
        return (joint>>self.positions[0])&1


def select_guarded_probe_names(model,events,limit=4):
    """Rank actual rare single-check probe branches by modeled hook burden."""
    from .information_css_schedule import domain_size
    weights={k:sum(p[k]/(1-p[k])/domain_size(k) for p in R10_TRAIN_PROFILES) for k in model.base.counts}
    usage=Counter()
    for e in events:
        a=model.actions.get(e.history,'none')
        if a in model.probes and len(model.probes[a].positions)==1:usage[a]+=weights[e.kind]
    code=model.code;r1={0}
    for q in range(code.n):
        for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:r1.add(quotient(code,x,z))
    risk=[]
    for a,mass in usage.items():
        hook=sum(weights[e.kind] for e in event_signatures(model.probes[a].schedule) if e.kind!='correlated_idle' and e.joint not in r1)
        risk.append((a,mass*hook,mass,hook))
    risk.sort(key=lambda t:(-t[1],t[0]))
    return tuple(a for a,*_ in risk[:limit]),tuple(risk)


def guarded_probe_model(limit=4,*,segments=17):
    from .confirmed_information_qec import rank_exchange_confirmed_circuit
    from .streamed_information_qec import aggregate_mechanisms
    baseline=rank_exchange_confirmed_circuit(20,policy='adaptive');events=event_signatures(baseline.base)
    selected,risk=select_guarded_probe_names(baseline,events,limit)
    probes=dict(baseline.probes);effective={};evidence={}
    for a in selected:
        pos=probes[a].positions[0];axis='Z' if pos<len(baseline.code.sz) else 'X';index=pos if axis=='Z' else pos-len(baseline.code.sz)
        s=HeraldedProbeSchedule(baseline.code,axis,index,segments)
        ev,n=s.effective_events();effective[a]=aggregate_mechanisms(ev)
        probes[a]=HeraldedProbe(s,(pos,))
        evidence[a]={'positions':[pos],'counts':s.counts,'ticks':len(s.ticks),'single_rejections':n,'mechanisms':len(ev)}
    decoder=ConfirmationMAP(baseline.base,events,probes,baseline.actions,baseline.decoder.one_table,baseline.confirmations,policy='adaptive')
    decoder.pg.update(effective)
    model=ConfirmedInformationCircuit(baseline.base,probes,baseline.confirmations,baseline.actions,decoder)
    return model,effective,{'selected':selected,'development_risk':risk,'probe_resources':evidence}


def build_selective_filter(model,effective=None,beam=128):
    d=SpacetimeDecoder(model,beam=beam)
    d.pg.update(effective or {})
    return d


def joint_order_schedule(code,order,width=20,seed=0):
    """Spacetime partial-order schedule with mixed CSS axes and shared ancillas.

    Every pair of checks has the same relative interaction order at EVERY
    shared data wire. The cross-axis commutator parity is therefore zero
    (their CSS overlap is even). Physical pullbacks independently verify
    that scheduling any enabled edges never changes the ideal measurement.
    """
    ns=len(code.sz)+len(code.sx)
    if sorted(order)!=list(range(ns)):raise ValueError("check order")
    rows=code.sz+code.sx;n=code.n;rn=Random(seed);rank={j:i for i,j in enumerate(order)}
    queues={q:[j for j in order if rows[j]>>q&1] for q in range(n)}
    support={j:{q for q in range(n) if rows[j]>>q&1} for j in order}
    waiting=list(order);active={};free=list(range(n,n+width));raw=[]
    while waiting or active:
        tick=[];released=[]
        for j,anc in list(active.items()):
            if not support[j]:
                a='Z' if j<len(code.sz) else 'X'
                tick.append({'kind':'MEAS_'+a,'wires':[anc],'outcome':j});released.append(anc);del active[j]
        newborn=set()
        while waiting and free:
            j=waiting.pop(0);anc=free.pop(0);active[j]=anc;newborn.add(j)
            a='Z' if j<len(code.sz) else 'X'
            tick.append({'kind':'PREP_'+a,'wires':[anc]})
        used_data=set()
        for j,anc in sorted(active.items(),key=lambda x:rank[x[0]]):
            if j in newborn:continue
            ready=[q for q in support[j] if q not in used_data and queues[q] and queues[q][0]==j]
            if not ready:continue
            # Unlock the largest queues first; stable seeded tie break.
            q=max(sorted(ready),key=lambda q:(len(queues[q]),rn.random()))
            support[j].remove(q);queues[q].pop(0);used_data.add(q)
            tick.append({'kind':'CX','wires':[q,anc] if j<len(code.sz) else [anc,q]})
        free.extend(released);free.sort()
        if not tick:raise AssertionError("joint order deadlock")
        raw.append(tick)
    s=PhysicalFlagSchedule(code,raw,max_wire=n+width,obs_limit=ns,correlated=True)
    s.ideal_certificate(canonical_primary(code))
    return s


class SelectiveSpacetimeCircuit:
    """Opt-in actual selective heralded base/probe and observed-only filter."""
    def __init__(self,model,decoder):
        self.model=model;self.decoder=decoder;self.code=model.code
    def reset(self):self.decoder.reset()
    @staticmethod
    def _stage(s,x,z,kwargs):
        if hasattr(s,'execute_detailed'):return s.execute_detailed(x,z,**kwargs)
        r=s.execute(x,z,kwargs.get('faults'))
        return HybridResult(r.history,r.x,r.z,len(s.ticks),s.counts['cnot'],0,False)
    def execute(self,x=0,z=0,*,base_faults=None,base_reject_suffix=None,base_retry_faults=None,
                potential_probe_faults=None,potential_probe_reject_suffix=None,potential_probe_retry_faults=None,
                potential_confirmation_faults=None):
        m=self.model
        br=self._stage(m.base,x,z,{'faults':base_faults,'reject_suffix':base_reject_suffix,'retry_faults':base_retry_faults})
        h=br.history;a=m.actions.get(h,'none');x,z=br.x,br.z;q=r=0
        ticks=br.ticks;cnots=br.cnots;retries=br.retries;aborted=br.aborted;b='none'
        if a!='none' and not aborted:
            pr=m.probes[a];out=self._stage(pr.schedule,x,z,{'faults':(potential_probe_faults or {}).get(a),
                          'reject_suffix':(potential_probe_reject_suffix or {}).get(a),'retry_faults':(potential_probe_retry_faults or {}).get(a)})
            q,x,z=out.history,out.x,out.z;ticks+=out.ticks;cnots+=out.cnots;retries+=out.retries;aborted=out.aborted
        if not aborted:
            b=m.decoder.confirmation(h,q)
            if b!='none':
                out=self._stage(m.confirmations[b].schedule,x,z,{'faults':(potential_confirmation_faults or {}).get(b)})
                r,x,z=out.history,out.x,out.z;ticks+=out.ticks;cnots+=out.cnots;retries+=out.retries;aborted=out.aborted
        if aborted:
            self.decoder.reset();rx=rz=0;known=False;confidence=0.
        else:
            k=self.decoder.correction(h,q,r,a,b);rx,rz,known,confidence=k.correction_x,k.correction_z,k.known,k.map_probability
        return {'history':h,'action':a,'probe_history':q,'confirmation':b,'confirmation_history':r,'x':x,'z':z,
                'correction_x':rx,'correction_z':rz,'known':known,'map_probability':confidence,'ticks':ticks,'cnots':cnots,'retries':retries,'aborted':aborted}
    def apply_to_sector(self,sector,*,rng=None,recovery_probability=0.,recovery_faults=None,**faults):
        from .noisy_css_trajectory import _physical_pauli
        if sector.code!=self.code or not 0<=recovery_probability<=1:raise ValueError("recovery domain")
        r=self.execute(sector.x,sector.z,**faults);sector.pauli(sector.x^r['x'],sector.z^r['z'])
        gates,events=_physical_pauli(sector,r['correction_x'],r['correction_z'],Random(0) if rng is None else rng,recovery_probability,recovery_faults)
        return r,gates,events


def rank_exchange_guarded_spacetime(*,limit=4,beam=128):
    """Opt-in R15 selected single-check probe variant; R13 defaults unchanged."""
    if not 1<=limit<=64:raise ValueError("guarded probe count")
    m,ef,_=guarded_probe_model(limit)
    return SelectiveSpacetimeCircuit(m,build_selective_filter(m,ef,beam))
