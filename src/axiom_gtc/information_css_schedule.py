"""Information-driven reordering of actual CSS extraction circuits.

A finite classical design search on explicit ideal Clifford circuits with
stochastic Pauli noise. The observation equivalence classes are determined
by backwards propagation, not a learned predictor or terminal syndrome.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import log, prod
from random import Random

from .noisy_flagged_css import PhysicalFlagSchedule
from .noisy_css_trajectory import _CNOT_EVENTS, _LOCAL


def edge_layers(rows, n):
    """Minimum edge coloring by regular completion and perfect matchings."""
    m=max(len(rows),n)
    counts=[[0]*m for _ in range(m)]
    real=set()
    for i,r in enumerate(rows):
        for j in range(n):
            if r>>j&1:
                counts[i][j]=1
                real.add((i,j))
    degree=max(max(map(sum,counts)),max(sum(row[j] for row in counts) for j in range(m)))
    left=[degree-sum(r) for r in counts]
    right=[degree-sum(row[j] for row in counts) for j in range(m)]
    j=0
    for i in range(m):
        while left[i]:
            while right[j]==0:j+=1
            q=min(left[i],right[j])
            counts[i][j]+=q;left[i]-=q;right[j]-=q
    layers=[]
    for _ in range(degree):
        owner=[-1]*m
        def visit(i,seen):
            for j in range(m):
                if counts[i][j] and j not in seen:
                    seen.add(j)
                    if owner[j]<0 or visit(owner[j],seen):
                        owner[j]=i
                        return True
            return False
        for i in range(m):
            if not visit(i,set()):raise AssertionError("regular bipartite graph has no perfect matching")
        layer=[]
        for j,i in enumerate(owner):
            counts[i][j]-=1
            if (i,j) in real:
                real.remove((i,j));layer.append((i,j))
        if not layer:raise AssertionError("minimum edge coloring contains empty layer")
        layers.append(tuple(sorted(layer)))
    if real:raise AssertionError("uncovered edge")
    return tuple(layers)


def base_layers(code):
    return edge_layers(code.sz,code.n),edge_layers(code.sx,code.n)


def make_schedule(code,layers,orders,*,correlated=True):
    """Each round measures all Z then X checks, with arbitrary layer order.

    All orders preserve the check basis, interaction count, ancilla footprint,
    number of ticks, and total per-type modeled locations.
    """
    if not orders or len(orders)%2:raise ValueError("complete rounds required")
    return make_groups(code,layers,[(i%2,o) for i,o in enumerate(orders)],correlated=correlated)


def make_groups(code,layers,groups,*,correlated=True):
    """Build selected complete commuting stabilizer measurement groups."""
    raw=[];primary=[];n=code.n;obs=0
    if not groups:raise ValueError("empty measurement sequence")
    for b,order in groups:
        if b not in (0,1):raise ValueError("measurement axis")
        axis='ZX'[b];rows=(code.sz,code.sx)[b]
        if sorted(order)!=list(range(len(layers[b]))):raise ValueError("layer permutation")
        raw.append([{'kind':'PREP_'+axis,'wires':[n+i]} for i in range(len(rows))])
        for layer in order:
            raw.append([{'kind':'CX','wires':[n+i,j] if b else [j,n+i]}
                        for i,j in layers[b][layer]])
        raw.append([{'kind':'MEAS_'+axis,'wires':[n+i],'outcome':obs+i}
                    for i in range(len(rows))])
        primary.extend((r,0) if b else (0,r) for r in rows);obs+=len(rows)
    schedule=PhysicalFlagSchedule(code,raw,max_wire=n+max(len(code.sx),len(code.sz)),
                                  obs_limit=obs,correlated=correlated)
    return schedule,tuple(primary)


@dataclass(frozen=True)
class Event:
    location:int
    kind:str
    pauli:str
    history:int
    x:int
    z:int
    joint:int


def event_signatures(schedule):
    """Exact reverse linear propagation for each allowed single fault.

    Packed coordinates are (observations, final data X, final data Z).
    This is the Heisenberg pullback of the observation plus terminal frame.
    """
    h=schedule.obs_limit;n=schedule.n;hm=(1<<h)-1;dm=(1<<n)-1
    xx=[(1<<(h+i)) if i<n else 0 for i in range(schedule.max_wire)]
    zz=[(1<<(h+n+i)) if i<n else 0 for i in range(schedule.max_wire)]
    cache_x={};cache_z={};code=schedule.code
    def joint(x,z):
        if x not in cache_x:
            a,_=code.syndrome(x,0);u,_=code.logical_masks(x,0)
            cache_x[x]=a|(u<<(len(code.sx)+len(code.sz)))
        if z not in cache_z:
            _,b=code.syndrome(0,z);_,v=code.logical_masks(0,z)
            cache_z[z]=(b<<len(code.sz))|(v<<(len(code.sx)+len(code.sz)+code.k))
        return cache_x[x]|cache_z[z]
    out=[]
    for op in reversed(schedule._ops):
        kind=op.kind;w=op.wires
        if kind=='readout':
            p=1<<op.obs
            out.append(Event(op.location,kind,'FLIP',p,0,0,0))
            q=w[0]
            xx[q]=p if op.basis=='Z' else 0
            zz[q]=p if op.basis=='X' else 0
            continue
        if kind=='cnot':domain=_CNOT_EVENTS
        elif kind=='prep':domain=('Z' if op.basis=='X' else 'X',)
        elif kind=='correlated_idle':domain=('XX','YY','ZZ')
        else:domain=('X','Y','Z')
        for pauli in domain:
            p=0
            for q,v in zip(w,pauli):
                a,b=_LOCAL[v]
                if a:p^=xx[q]
                if b:p^=zz[q]
            x=(p>>h)&dm;z=(p>>(h+n))&dm
            out.append(Event(op.location,kind,pauli,p&hm,x,z,joint(x,z)))
        if kind=='cnot':
            c,t=w;xx[c]^=xx[t];zz[t]^=zz[c]
        elif kind=='prep':
            q=w[0];xx[q]=zz[q]=0
    return tuple(out)


def domain_size(kind):
    return 15 if kind=='cnot' else 3 if kind in ('idle','correlated_idle') else 1


def observation_game(events, profiles, counts):
    """Evaluate exact probabilities on the no/one-event subchannel.

    A shared decoder minimizes average normalized single-event loss across
    profiles. Per-profile optimal decoder scores are also reported. Unknown
    histories abstain. Terminal class is used only OFFLINE to label training
    mechanisms; runtime correction sees history alone.
    """
    ks=tuple(counts)
    weights=[{k:p[k]/(1-p[k])/domain_size(k) for k in ks} for p in profiles]
    denominators=[sum(counts[k]*w[k]*domain_size(k) for k in ks) for w in weights]
    cells=defaultdict(lambda:defaultdict(lambda:[0]*len(ks)))
    reps={(0,0):(0,0)}
    idx={k:i for i,k in enumerate(ks)}
    for e in events:
        cells[e.history][e.joint][idx[e.kind]]+=1
        key=e.history,e.joint
        old=reps.get(key)
        if old is None or ((e.x|e.z).bit_count(),e.x,e.z)<((old[0]|old[1]).bit_count(),*old):
            reps[key]=(e.x,e.z)
    cells[0][0]
    shared=[0.0]*len(profiles);optimal=shared.copy();ent=shared.copy();table={}
    for h,classes in cells.items():
        masses={j:[sum(v*w[k] for k,v in zip(ks,vals))+(1.0 if h==0 and j==0 else 0.)
                   for w in weights] for j,vals in classes.items()}
        def score(j):
            return sum(m/d for m,d in zip(masses[j],denominators))
        chosen=max(masses,key=lambda j:(score(j),-j))
        table[h]=reps[h,chosen]
        for i in range(len(profiles)):
            total=sum(m[i] for m in masses.values())
            shared[i]+=total-masses[chosen][i]
            optimal[i]+=total-max(m[i] for m in masses.values())
            if total:ent[i]+=sum(-m[i]*log(m[i]/total,2) for m in masses.values() if m[i])
    p0=[prod((1-p[k])**counts[k] for k in ks) for p in profiles]
    return {'loss': [s/d for s,d in zip(shared,denominators)],
            'optimal_loss':[s/d for s,d in zip(optimal,denominators)],
            'one_event_unconditional_failure':[s*v for s,v in zip(shared,p0)],
            'omitted_ge2_probability':[max(0.,1-v*(1+d)) for v,d in zip(p0,denominators)],
            'entropy_bits_weighted':[s/d for s,d in zip(ent,denominators)],
            'observed_histories':len(cells),'ambiguous_histories':sum(len(v)>1 for v in cells.values()),
            'table':table}


class HistoryCorrection:
    def __init__(self,code,table):
        self.code=code;self.table=table
    def correction(self,h):
        x,z=self.table.get(h,(0,0))
        return x,z,h in self.table


def probe_observation(joint,code,action):
    """Ideal follow-up readout; only stabilizers, never logical information."""
    z=joint&((1<<len(code.sz))-1)
    x=(joint>>len(code.sz))&((1<<len(code.sx))-1)
    if action=='none':return 0
    if action=='Z':return z
    if action=='X':return x
    if action=='ZX':return z|(x<<len(code.sz))
    raise ValueError("probe action")


def adaptive_probe_policy(base,events,probes,profiles,*,penalty=1.0):
    """Choose actual follow-up measurements using robust information risk.

    Per nonzero base observation, compare posterior class confusion of no
    measurement, either stabilizer axis, and both axes. Penalize the worst
    case that ANY follow-up fault causes failure. A clean branch never fires.
    Training is a clean-input, no/one-base-fault model. No terminal information
    is queried by the runtime policy.
    """
    if set(probes)!={'Z','X','ZX'}:raise ValueError("probe portfolio")
    code=base.code;ks=tuple(base.counts)
    weights=[{k:p[k]/(1-p[k])/domain_size(k) for k in ks} for p in profiles]
    denominators=[sum(base.counts[k]*w[k]*domain_size(k) for k in ks) for w in weights]
    cells=defaultdict(lambda:defaultdict(lambda:[0]*len(ks)))
    reps={(0,0):(0,0)}
    idx={k:i for i,k in enumerate(ks)}
    for e in events:
        cells[e.history][e.joint][idx[e.kind]]+=1
        key=e.history,e.joint;old=reps.get(key)
        if old is None or ((e.x|e.z).bit_count(),e.x,e.z)<((old[0]|old[1]).bit_count(),*old):
            reps[key]=(e.x,e.z)
    cells[0][0]
    actions={0:'none'};corrections={(0,0):(0,0)}
    survival={a:[prod((1-p[k])**s.counts[k] for k in ks) for p in profiles] for a,s in probes.items()}
    survival['none']=[1.]*len(profiles)
    for h,classes in cells.items():
        if h==0:continue
        masses={j:[sum(v*w[k] for k,v in zip(ks,vals))/d for w,d in zip(weights,denominators)] for j,vals in classes.items()}
        variants=[]
        for a in ('none','Z','X','ZX'):
            partitions=defaultdict(list)
            for j in masses:partitions[probe_observation(j,code,a)].append(j)
            representatives={q:max(js,key=lambda j:(sum(masses[j]),-j)) for q,js in partitions.items()}
            loss=sum(sum(sum(masses[j][i] for j in js if j!=representatives[q])*survival[a][i]
                         +penalty*sum(masses[j][i] for j in js)*(1-survival[a][i])
                         for i in range(len(profiles))) for q,js in partitions.items())
            variants.append((loss,0 if a=='none' else len(probes[a].ticks),a,representatives))
        _,_,a,representatives=min(variants,key=lambda v:v[:3])
        actions[h]=a
        for q,j in representatives.items():corrections[h,q]=reps[h,j]
    return actions,corrections


def policy_bounds(base,events,probes,actions,table,profiles,*,recovery_rates=None):
    """Exact no/one-base-fault lower and rigorous remaining-mass upper.

    Follow-up clean survival is conditional on the observed branch. All
    >=2 base faults or noisy follow-up paths may fail (upper bound).
    """
    code=base.code
    def classify(x,z):
        a,b=code.syndrome(x,z);u,v=code.logical_masks(x,z)
        return a|(b<<len(code.sz))|(u<<(len(code.sx)+len(code.sz)))|(v<<(len(code.sx)+len(code.sz)+code.k))
    correct={key:classify(*v) for key,v in table.items()}
    results=[]
    if recovery_rates is None:recovery_rates=[0.]*len(profiles)
    if len(recovery_rates)!=len(profiles) or any(not 0<=r<1 for r in recovery_rates):raise ValueError("recovery rates")
    if table.get((0,0),(0,0))!=(0,0) or actions.get(0,'none')!='none':raise ValueError("no-fault branch")
    for p,rate in zip(profiles,recovery_rates):
        p0=prod((1-p[k])**base.counts[k] for k in base.counts)
        survival={a:prod((1-p[k])**s.counts[k] for k in s.counts) for a,s in probes.items()}
        survival['none']=1.
        weights={k:p[k]/(1-p[k])/domain_size(k)*p0 for k in base.counts}
        known=p0;failure=0.;probe_mass=defaultdict(float)
        for e in events:
            a=actions.get(e.history,'none')
            q=probe_observation(e.joint,code,a)
            w=weights[e.kind];rx,rz=table.get((e.history,q),(0,0))
            clean=w*survival[a]*(1-rate)**((rx|rz).bit_count())
            known+=clean
            if correct.get((e.history,q),0)!=e.joint:failure+=clean
            probe_mass[a]+=w
        residual=max(0.,1-known)
        results.append({'lower':failure,'upper':failure+residual,
                        'unaccounted_probability':residual,
                        'first_order_probe_probability':sum(v for a,v in probe_mass.items() if a!='none'),
                        'first_order_expected_ticks':len(base.ticks)+sum(v*len(probes[a].ticks) for a,v in probe_mass.items() if a!='none')})
    return results


@dataclass(frozen=True)
class ProbeCycle:
    base_history:int
    action:str
    probe_history:int
    x:int
    z:int
    correction_x:int
    correction_z:int
    known:bool
    extraction_ticks:int
    extraction_cnots:int


class AdaptiveInformationCircuit:
    """Reusable observed-only adaptive extraction and physical recovery.

    The caller may supply potential probe faults in advance, but the
    controller executes only the circuit selected by measured base history.
    No logical or terminal data labels participate in that choice.
    """
    def __init__(self,base,probes,actions,table,*,pair_fallback=None):
        if set(probes)!={'X','Z','ZX'} or any(s.code!=base.code for s in probes.values()):
            raise ValueError("incompatible probe portfolio")
        if actions.get(0,'none')!='none' or table.get((0,0),(0,0))!=(0,0):
            raise ValueError("no-fault policy")
        if any(not isinstance(h,int) or not 0<=h<1<<base.obs_limit or a not in ('none','X','Z','ZX')
               for h,a in actions.items()):raise ValueError("probe history/action")
        self.base=base;self.probes=dict(probes);self.actions=dict(actions);self.table=dict(table);self.code=base.code;self.pair_fallback=pair_fallback
        for (h,q),(x,z) in self.table.items():
            a=self.actions.get(h,'none');bits=0 if a=='none' else self.probes[a].obs_limit
            if not 0<=h<1<<base.obs_limit or not 0<=q<1<<bits:raise ValueError("correction observation")
            self.code.mask(x);self.code.mask(z)

    def execute(self,x=0,z=0,*,base_faults=None,potential_probe_faults=None):
        b=self.base.execute(x,z,base_faults);a=self.actions.get(b.history,'none')
        x,z=b.x,b.z;q=0;ticks=len(self.base.ticks);cnots=self.base.counts['cnot']
        if a!='none':
            s=self.probes[a];r=s.execute(x,z,(potential_probe_faults or {}).get(a))
            x,z,q=r.x,r.z,r.history;ticks+=len(s.ticks);cnots+=s.counts['cnot']
        rx,rz=self.table.get((b.history,q),(0,0));known=(b.history,q) in self.table
        if not known and a=='none' and b.history and self.pair_fallback is not None:
            rx,rz,known=self.pair_fallback.query(b.history)
        return ProbeCycle(b.history,a,q,x,z,rx,rz,known,ticks,cnots)

    def apply_to_sector(self,sector,*,base_faults=None,potential_probe_faults=None,
                        rng=None,recovery_probability=0.,recovery_faults=None):
        from .noisy_css_trajectory import _physical_pauli
        if sector.code!=self.code or not 0<=recovery_probability<=1:raise ValueError("recovery domain")
        out=self.execute(sector.x,sector.z,base_faults=base_faults,
                         potential_probe_faults=potential_probe_faults)
        sector.pauli(sector.x^out.x,sector.z^out.z)
        gates,faults=_physical_pauli(sector,out.correction_x,out.correction_z,
                                   Random(0) if rng is None else rng,recovery_probability,recovery_faults)
        return out,gates,faults


class TwoEventHistoryFallback:
    """Bounded exact order-two MAP for histories absent from one-event table.

    The query takes ONLY the observed history. Each unordered pair is counted
    once and must occupy distinct error locations. Probabilities are exact
    conditional no-other-event weights up to a shared normalization factor
    (numerical binary64 evaluation). A pair-cap overflow abstains.
    """
    def __init__(self,events,profiles,counts,*,max_pairs=100000):
        if not isinstance(max_pairs,int) or max_pairs<1:raise ValueError("pair budget")
        self.groups=defaultdict(list)
        for e in events:self.groups[e.history].append(e)
        self.max_pairs=max_pairs
        w=[{k:p[k]/(1-p[k])/domain_size(k) for k in counts} for p in profiles]
        odds=[{k:p[k]/(1-p[k]) for k in counts} for p in profiles]
        den=[(sum(counts[k]*q[k] for k in counts)**2-sum(counts[k]*q[k]**2 for k in counts))/2 for q in odds]
        if any(d<=0 for d in den):raise ValueError("positive pair mass required")
        self.weights={(a,b):sum(m[a]*m[b]/d for m,d in zip(w,den)) for a in counts for b in counts}

    def query(self,h):
        if not isinstance(h,int) or h<=0:raise ValueError("nonzero history required")
        masses=defaultdict(float);reps={};pairs=0
        for a,left in self.groups.items():
            b=a^h
            if a>=b:continue
            right=self.groups.get(b)
            if not right:continue
            # Bound actual attempted products even when locations overlap.
            pairs+=len(left)*len(right)
            if pairs>self.max_pairs:return (0,0,False)
            for x in left:
                for y in right:
                    if x.location==y.location:continue
                    j=x.joint^y.joint;rx=x.x^y.x;rz=x.z^y.z
                    masses[j]+=self.weights[x.kind,y.kind]
                    old=reps.get(j)
                    if old is None or ((rx|rz).bit_count(),rx,rz)<((old[0]|old[1]).bit_count(),*old):reps[j]=(rx,rz)
        if not masses:return (0,0,False)
        j=max(masses,key=lambda j:(masses[j],-j))
        return (*reps[j],True)


# Frozen experimentally selected R10 candidate; no simulator defaults change.
R10_ORDERS=((11, 14, 5, 2, 12, 9, 13, 8, 1, 10, 6, 4, 7, 0, 3), (16, 7, 11, 8, 9, 15, 2, 12, 4, 1, 6, 13, 0, 10, 5, 3, 14), (6, 10, 9, 2, 5, 4, 12, 0, 13, 8, 14, 3, 11, 1, 7), (16, 15, 7, 1, 6, 10, 11, 0, 3, 8, 4, 12, 9, 2, 13, 14, 5), (5, 13, 10, 7, 4, 0, 14, 9, 1, 11, 6, 8, 12, 3, 2), (8, 1, 0, 2, 15, 9, 10, 13, 3, 7, 6, 5, 4, 16, 12, 14, 11))
R10_TRAIN_PROFILES=({'cnot': 1e-06, 'prep': 1e-06, 'readout': 1e-06, 'idle': 1e-06, 'correlated_idle': 1e-06}, {'cnot': 2e-05, 'prep': 5e-06, 'readout': 5e-06, 'idle': 2e-06, 'correlated_idle': 1e-06}, {'cnot': 3e-06, 'prep': 1e-06, 'readout': 1e-06, 'idle': 1e-06, 'correlated_idle': 8e-06}, {'cnot': 1e-06, 'prep': 1e-05, 'readout': 2e-05, 'idle': 3e-06, 'correlated_idle': 1e-07})

def rank_exchange_information_circuit(*,pair_fallback=True):
    """Build the frozen opt-in R10 64-data/12-logical research circuit."""
    from .rank_exchange_css64 import rank_exchange_css64
    code=rank_exchange_css64();layers=base_layers(code);order=R10_ORDERS
    base,primary=make_schedule(code,layers,order[:4]);base.ideal_certificate(primary)
    probes={}
    for a,g in [('Z',[(0,order[4])]),('X',[(1,order[5])]),('ZX',[(0,order[4]),(1,order[5])])]:
        probes[a],p=make_groups(code,layers,g);probes[a].ideal_certificate(p)
    events=event_signatures(base)
    actions,table=adaptive_probe_policy(base,events,probes,R10_TRAIN_PROFILES)
    fallback=TwoEventHistoryFallback(events,R10_TRAIN_PROFILES,base.counts) if pair_fallback else None
    return AdaptiveInformationCircuit(base,probes,actions,table,pair_fallback=fallback)
