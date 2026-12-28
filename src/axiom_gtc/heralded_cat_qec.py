"""Heralded segmented-cat stabilizer extraction on explicit Clifford circuits.

Verification detects dangerous cat-preparation bit patterns BEFORE any
cat/data interaction. A rejected batch is physically disconnected from
data and uncomputed; a fresh batch is prepared. This is a bounded research
protocol, not a threshold proof or arbitrary hardware simulation.
"""
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
from random import Random

from .noisy_flagged_css import PhysicalFlagSchedule
from .noisy_css_trajectory import _LOCAL, _CNOT_EVENTS
from .streamed_information_qec import quotient
from .information_css_schedule import event_signatures


def tree_layers(k):
    if not 1<=k<=64:raise ValueError("cat width")
    out=[];n=1
    while n<k:
        out.append(tuple((i,i+n) for i in range(min(n,k-n))));n*=2
    return tuple(out)


def preparation_patterns(k):
    """All dangerous-axis Pauli patterns after binary-tree cat encoding.

    Include single local faults before encoding, after a tick, and both
    sites of any encoding CNOT. Full-cat patterns are stabilizer-equivalent.
    """
    layers=tree_layers(k);patterns=set()
    def evolve(x,tail):
        for layer in tail:
            for c,t in layer:
                if x>>c&1:x^=1<<t
        return x
    for i in range(len(layers)+1):
        for q in range(k):patterns.add(evolve(1<<q,layers[i:]))
        if i:
            for a,b in layers[i-1]:
                patterns.add(evolve((1<<a)|(1<<b),layers[i:]))
    return frozenset(patterns)


@lru_cache(maxsize=32)
def verification_masks(k):
    """Greedy low-cost separating parity masks, with exact coverage replay.

    Every considered dangerous pattern has at least two cat sites modulo
    the uniform all-cat Pauli. All candidate parities have even weight and
    hence preserve the ideal cat. Search weight-2 and weight-4 masks.
    """
    from itertools import combinations
    dangers=sorted(x for x in preparation_patterns(k) if min(x.bit_count(),k-x.bit_count())>1)
    if not dangers:return (),tuple(dangers)
    candidates=[]
    for size in (2,4):
        if size>k:continue
        for js in combinations(range(k),size):
            mask=sum(1<<j for j in js)
            coverage=sum(1<<i for i,x in enumerate(dangers) if (x&mask).bit_count()&1)
            if coverage:candidates.append((mask,coverage,size+2))
    remaining=(1<<len(dangers))-1;selected=[]
    while remaining:
        mask,cost,cover=max(((m,w,c&remaining) for m,c,w in candidates),
                            key=lambda a:((a[2].bit_count())/a[1],a[2].bit_count(),-a[1],-a[0]))
        if not cover:raise AssertionError("uncovered dangerous cat pattern")
        selected.append(mask);remaining&=~cover
    if not all(any((m&x).bit_count()&1 for m in selected) for x in dangers):
        raise AssertionError("verification cover")
    return tuple(selected),tuple(dangers)


def prefix_execute(schedule,n_ticks,x=0,z=0,faults=None):
    """Actual physical prefix; stops BEFORE data coupling."""
    faults={} if faults is None else faults;h=0
    for tick in schedule.ticks[:n_ticks]:
        for op in tick:
            p=faults.get(op.location);k=op.kind
            if k=='cnot':
                c,t=op.wires
                if x>>c&1:x^=1<<t
                if z>>t&1:z^=1<<c
            elif k=='prep':
                bit=1<<op.wires[0];x&=~bit;z&=~bit
            elif k=='readout':
                q=op.wires[0]
                h|=((((z if op.basis=='X' else x)>>q)&1)^int(p is not None))<<op.obs
                x&=~(1<<q);z&=~(1<<q);continue
            if p is not None:
                for q,v in zip(op.wires,p):
                    a,b=_LOCAL[v];x^=a<<q;z^=b<<q
    return h,x,z


@dataclass(frozen=True)
class CatBatch:
    accepted:object
    rejected:object
    accept_raw:tuple
    reject_raw:tuple
    prefix_ticks:int
    verification_mask:int
    primary:tuple
    check_slots:tuple
    segment_limit:int


def build_batch(code,axis,indices,max_segments,width,*,correlated=True,verified=True):
    """Parallel checks within one axis, each with a separate cat register.

    Each cat wire touches at most ceil(check weight / cat width) data sites.
    One reused verification ancilla per cat when a parity cover is needed.
    """
    if axis not in ('X','Z') or not indices or not 1<=max_segments<=64:raise ValueError("batch domain")
    rows=code.sx if axis=='X' else code.sz;opposite='Z' if axis=='X' else 'X'
    def cx(c,t):return {'kind':'CX','wires':[c,t] if axis=='X' else [t,c]}
    raw=[];cats=[];n=code.n;verify_count=0;limit=0
    for i in indices:
        sites=[q for q in range(code.n) if rows[i]>>q&1];k=min(max_segments,len(sites))
        masks,danger=verification_masks(k)
        if not verified:masks=()
        wires=tuple(range(n,n+k));n+=k
        verifier=n if masks else None;n+=int(verifier is not None)
        split=tuple(tuple(sites[j::k]) for j in range(k));limit=max(limit,max(map(len,split)))
        cats.append((wires,verifier,masks,split));verify_count+=len(masks)
    if n>code.n+width:raise ValueError("cat batch exceeds width")
    raw.append([{'kind':'PREP_'+(axis if j==0 else opposite),'wires':[q]} for wires,_,_,_ in cats for j,q in enumerate(wires)])
    # Cat encoding (or its H-dual).
    trees=[tree_layers(len(w)) for w,_,_,_ in cats]
    for depth in range(max(map(len,trees),default=0)):
        raw.append([cx(w[a],w[b]) for (w,_,_,_),tree in zip(cats,trees) if depth<len(tree) for a,b in tree[depth]])
    # Verify even ZZ (or dual XX) masks with one reused ancilla per cat.
    # A verifier error cannot spread the dangerous cat-axis Pauli to other cat sites.
    vslot=len(indices);vs=[]
    for round_index in range(max((len(m) for _,_,m,_ in cats),default=0)):
        active=[(w,v,[w[j] for j in range(len(w)) if masks[round_index]>>j&1])
                for w,v,masks,_ in cats if round_index<len(masks)]
        raw.append([{'kind':'PREP_'+opposite,'wires':[v]} for w,v,sites in active])
        for depth in range(max(len(s) for _,_,s in active)):
            raw.append([cx(s[depth],v) for w,v,s in active if depth<len(s)])
        tick=[]
        for w,v,sites in active:
            tick.append({'kind':'MEAS_'+opposite,'wires':[v],'outcome':vslot});vs.append(vslot);vslot+=1
        raw.append(tick)
    prefix=len(raw)
    # Disjoint actual data interactions; each cat's segment remains local.
    todo={q:list(s) for w,_,_,split in cats for q,s in zip(w,split)}
    data=[]
    while any(todo.values()):
        used=set();tick=[]
        for q,sites in sorted(todo.items(),key=lambda x:(-len(x[1]),x[0])):
            u=next((x for x in sites if x not in used),None)
            if u is not None:
                used.add(u);sites.remove(u);tick.append(cx(q,u))
        if not tick:raise AssertionError("data scheduling deadlock")
        data.append(tick)
    tail=[]
    for depth in reversed(range(max(map(len,trees),default=0))):
        tail.append([cx(w[a],w[b]) for (w,_,_,_),tree in zip(cats,trees) if depth<len(tree) for a,b in tree[depth]])
    end=[];slot=vslot
    for i,(w,_,_,_) in enumerate(cats):
        end.append({'kind':'MEAS_'+axis,'wires':[w[0]],'outcome':i})
        for q in w[1:]:
            end.append({'kind':'MEAS_'+opposite,'wires':[q],'outcome':slot});slot+=1
    tail.append(end)
    primary=tuple((rows[i],0) if axis=='X' else (0,rows[i]) for i in indices)+((0,0),)*(slot-len(indices))
    accept=raw+data+tail;reject=raw+tail
    s=PhysicalFlagSchedule(code,accept,max_wire=code.n+width,obs_limit=slot,correlated=correlated)
    t=PhysicalFlagSchedule(code,reject,max_wire=code.n+width,obs_limit=slot,correlated=correlated)
    s.ideal_certificate(primary);t.ideal_certificate(((0,0),)*slot)
    return CatBatch(s,t,tuple(accept),tuple(reject),prefix,sum(1<<j for j in vs),primary,tuple(indices),limit)


def location_keys(schedule):
    return {(i,o.kind,o.wires,o.basis,o.obs):o.location for i,t in enumerate(schedule.ticks) for o in t}


@dataclass(frozen=True)
class BatchResult:
    history:int
    x:int
    z:int
    rejected:bool
    ticks:int
    cnots:int


def execute_batch(batch,x=0,z=0,*,faults=None,reject_suffix=None):
    """Read verifiers first; no cat/data gate is executed after rejection.

    Potential faults on the accepted suffix are not executed if rejected.
    Reject-suffix faults have their own physical locations and are supplied
    independently.
    """
    faults={} if faults is None else dict(faults)
    h,_,_=prefix_execute(batch.accepted,batch.prefix_ticks,x,z,faults)
    if h&batch.verification_mask:
        reverse={v:k for k,v in location_keys(batch.accepted).items()}
        target=location_keys(batch.rejected)
        mapped={target[reverse[loc]]:e for loc,e in faults.items() if reverse[loc][0]<batch.prefix_ticks}
        if reject_suffix:
            prefix_locations={v for key,v in target.items() if key[0]<batch.prefix_ticks}
            if prefix_locations.intersection(reject_suffix):raise ValueError("reject suffix overlaps prefix")
            mapped.update(reject_suffix)
        r=batch.rejected.execute(x,z,mapped)
        if r.history&batch.verification_mask!=h&batch.verification_mask:raise AssertionError("branch prefix changed")
        # Only verifier bits are admissible on the discarded cat.
        return BatchResult(h&batch.verification_mask,r.x,r.z,True,len(batch.rejected.ticks),batch.rejected.counts['cnot'])
    r=batch.accepted.execute(x,z,faults)
    return BatchResult(r.history,r.x,r.z,False,len(batch.accepted.ticks),batch.accepted.counts['cnot'])


def make_batches(code,max_segments,width=20,*,verified=True,axes='ZX'):
    batches=[]
    for axis in axes:
        rows=code.sx if axis=='X' else code.sz
        group=[];used=0
        for i,row in enumerate(rows):
            k=min(max_segments,row.bit_count());need=k+int(bool(verification_masks(k)[0]) and verified)
            if need>width:raise ValueError("single cat exceeds allocated ancillas")
            if used+need>width:
                batches.append(build_batch(code,axis,tuple(group),max_segments,width,verified=verified));group=[];used=0
            group.append(i);used+=need
        if group:batches.append(build_batch(code,axis,tuple(group),max_segments,width,verified=verified))
    return tuple(batches)


def nominal_schedule(code,batches,width=20):
    raw=[];primary=[];offsets=[];flags=0
    for b in batches:
        off=len(primary);offsets.append(off);primary.extend(b.primary);flags|=b.verification_mask<<off
        raw.extend([[{**e,**({'outcome':e['outcome']+off} if 'outcome' in e else {})} for e in t] for t in b.accept_raw])
    s=PhysicalFlagSchedule(code,raw,max_wire=code.n+width,obs_limit=len(primary),correlated=True)
    s.ideal_certificate(tuple(primary))
    return s,tuple(offsets),flags


class HeraldedCatExtraction:
    """Full physical round with observed verification rejection and retry."""
    def __init__(self,code,batches,width=20):
        self.code=code;self.batches=batches;self.nominal,self.offsets,self.flags=nominal_schedule(code,batches,width)
        self.width=width;self.obs_count=self.nominal.obs_limit+len(batches)
    def execute(self,x=0,z=0,*,potential_faults=None,potential_retry_faults=None,potential_reject_suffix=None):
        h=0;ticks=cnots=retries=0
        for i,b in enumerate(self.batches):
            r=execute_batch(b,x,z,faults=(potential_faults or {}).get(i),reject_suffix=(potential_reject_suffix or {}).get(i))
            x,z=r.x,r.z;ticks+=r.ticks;cnots+=r.cnots
            if r.rejected:
                retries+=1;h|=1<<(self.nominal.obs_limit+i)
                # Record first-attempt flagged bits, separate from the
                # subsequent primary and tail measurements.
                first_flags=r.history
                r=execute_batch(b,x,z,faults=(potential_retry_faults or {}).get(i))
                x,z=r.x,r.z;ticks+=r.ticks;cnots+=r.cnots
                if r.rejected:return {'history':h|(first_flags<<self.offsets[i]),'x':x,'z':z,'ticks':ticks,'cnots':cnots,'retries':retries,'aborted':True}
                h|=first_flags<<self.offsets[i]
            h|=r.history<<self.offsets[i]
        return {'history':h,'x':x,'z':z,'ticks':ticks,'cnots':cnots,'retries':retries,'aborted':False}


def compile_heralded_recovery(code,batches):
    """Compile the observed-only containment-prioritized singleton table.

    A verified preparation rejection is replayed, never interpreted as an
    ideal terminal measurement. This compiler refuses a radius-one
    ordinary-singleton / radius-two correlated-pair certificate if any
    observed-history group cannot be contained.
    """
    from .information_css_schedule import R10_TRAIN_PROFILES,domain_size
    from collections import defaultdict
    r1={0};one=[]
    for q in range(code.n):
        for x,z in ((1<<q,0),(0,1<<q),(1<<q,1<<q)):
            j=quotient(code,x,z);r1.add(j);one.append((q,j))
    r2=r1|{j^k for i,(q,j) in enumerate(one) for t,k in one[i+1:] if q!=t}
    offsets=[];v=0
    for b in batches:offsets.append(v);v+=b.accepted.obs_limit
    cells=defaultdict(lambda:defaultdict(Counter));reps={(0,0):(0,0)};ordinary=defaultdict(set);correlated=defaultdict(set)
    cells[0][0]
    def response(b,x,z):
        return sum((((x&zr).bit_count()+(z&xr).bit_count())&1)<<i for i,(xr,zr) in enumerate(b.primary))
    for i,b in enumerate(batches):
        cache={}
        for e in event_signatures(b.accepted):
            if e.history&b.verification_mask:
                r=execute_batch(b,faults={e.location:e.pauli})
                if not r.rejected or r.x or r.z:raise ValueError("uncontained rejection")
                h=(r.history<<offsets[i])|(1<<(v+i));j=x=z=0
            else:
                x,z=e.x,e.z;j=e.joint;key=x,z
                if key not in cache:cache[key]=sum(response(t,x,z)<<offsets[q] for q,t in enumerate(batches) if q>i)
                h=(e.history<<offsets[i])|cache[key]
            cells[h][j][e.kind]+=1
            (correlated if e.kind=='correlated_idle' else ordinary)[h].add(j)
            old=reps.get((h,j))
            if old is None or ((x|z).bit_count(),x,z)<((old[0]|old[1]).bit_count(),*old):reps[h,j]=(x,z)
    ws={k:sum(p[k]/(1-p[k])/domain_size(k) for p in R10_TRAIN_PROFILES) for k in ('cnot','prep','readout','idle','correlated_idle')}
    table={}
    for h,classes in cells.items():
        def admissible(j):return all(j^v in r1 for v in ordinary[h]) and all(j^v in r2 for v in correlated[h])
        options=[j for j in set(classes)|{0} if admissible(j) and (h or not j)]
        if not options:raise ValueError("singleton containment constraint infeasible")
        best=max(options,key=lambda j:(sum(v*ws[k] for k,v in classes.get(j,{}).items()),-j))
        table[h]=(0,0) if not best else reps[h,best]
    return table


class HeraldedCatRecovery:
    """Actual observed-only physical correction on the heralded architecture."""
    def __init__(self,extraction,table):
        self.extraction=extraction;self.code=extraction.code;self.table=table
        if table.get(0)!=(0,0):raise ValueError("invalid no-fault correction")
    def execute(self,x=0,z=0,**faults):
        r=self.extraction.execute(x,z,**faults)
        v=None if r['aborted'] else self.table.get(r['history'])
        return {**r,'known_history':v is not None,'correction_x':0 if v is None else v[0],
                'correction_z':0 if v is None else v[1]}
    def apply_to_sector(self,sector,*,rng=None,recovery_probability=0.,recovery_faults=None,**faults):
        from .noisy_css_trajectory import _physical_pauli
        if sector.code!=self.code or not 0<=recovery_probability<=1:raise ValueError("recovery domain")
        r=self.execute(sector.x,sector.z,**faults)
        sector.pauli(sector.x^r['x'],sector.z^r['z'])
        gates,events=_physical_pauli(sector,r['correction_x'],r['correction_z'],
                                    Random(0) if rng is None else rng,recovery_probability,recovery_faults)
        return r,gates,events


def rank_exchange_heralded_recovery(*,segments=9,width=20):
    """Opt-in certified singleton containment research circuit.

    The full 17-segment variant has raw radius-one containment; the
    nine-segment version relies on the observed-only constrained decoder.
    Both significantly increase extraction ticks; neither replaces R13.
    """
    from .rank_exchange_css64 import rank_exchange_css64
    if (segments,width) not in ((9,20),(9,40),(9,80),(17,20)):raise ValueError("unvalidated recipe")
    code=rank_exchange_css64();batches=make_batches(code,segments,width)
    model=HeraldedCatExtraction(code,batches,width)
    return HeraldedCatRecovery(model,compile_heralded_recovery(code,batches))
