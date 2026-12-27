"""Actual adaptive flagged CSS extraction on compact encoded states.

The raw selected SCIENTIA-X schedule is normalized into explicit physical
idles, including ancilla lifetimes. Ideal Heisenberg pullbacks independently
certify deterministic check/flag observations and identity logical channel.
Fault propagation is exact for stochastic Pauli faults; no perfect terminal
syndrome is consulted by the branch decision or correction.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from random import Random
import numpy as np
from .multi_css_sector import MultiCSSCode,MultiCSSSector
from .noisy_css_trajectory import (
    Operation,ExtractionResult,_LOCAL,_CNOT_EVENTS,_physical_pauli,
    noise_profile,logical_probe_state,_control,
)


def _digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _conjugate(x,z,c,t):
    if x>>c&1:x^=1<<t
    if z>>t&1:z^=1<<c
    return x,z


@dataclass(frozen=True)
class AdaptiveResult:
    history:int
    base_history:int
    triggered:bool
    x:int
    z:int
    base_faults:int
    follow_faults:int


class PhysicalFlagSchedule:
    def __init__(self,code,raw,*,max_wire,obs_limit,correlated=True,pair_geometry='grid',prep_mode='flip'):
        self.code=code;self.n=code.n;self.max_wire=max_wire;self.obs_limit=obs_limit
        if pair_geometry not in ('grid','linear') or prep_mode not in ('flip','pauli'):raise ValueError('flag noise model')
        self.prep_mode=prep_mode
        active=set(range(self.n));ticks=[];loc=0;obs=set()
        for tick in raw:
            if not isinstance(tick,list) or not tick:raise ValueError('flag tick')
            ops=[];touched=set()
            for e in tick:
                k=e['kind'];ws=tuple(e['wires']);o=e.get('outcome',-1)
                if (len(ws)!=(2 if k=='CX' else 1) or len(set(ws))!=len(ws) or
                    any(type(q) is not int or not 0<=q<max_wire for q in ws) or touched.intersection(ws)):
                    raise ValueError('flag wire conflict/range')
                touched.update(ws);basis='';kind=''
                if k=='CX':
                    if not set(ws)<=active:raise ValueError('CNOT inactive wire')
                    kind='cnot'
                elif k in ('PREP_X','PREP_Z'):
                    q=ws[0]
                    if q<self.n or q in active:raise ValueError('flag prep lifetime')
                    active.add(q);kind='prep';basis=k[-1]
                elif k in ('MEAS_X','MEAS_Z'):
                    q=ws[0]
                    if q<self.n or q not in active or type(o) is not int or not 0<=o<obs_limit or o in obs:
                        raise ValueError('flag readout lifetime/outcome')
                    active.remove(q);kind='readout';basis=k[-1];obs.add(o)
                else:raise ValueError('flag gate kind')
                ops.append(Operation(loc,kind,ws,basis,o));loc+=1
            for q in sorted(active-touched):
                ops.append(Operation(loc,'idle',(q,)));loc+=1
            ticks.append(ops)
        if active!=set(range(self.n)):raise ValueError('unmeasured active ancilla')
        # Preserve the frozen normalized physical location numbering exactly.
        # Extra paired channels are appended at fresh IDs, after normal ops
        # of each tick; they do not move any frozen single-fault location.
        self.normal_location_count=loc
        if correlated:
            for tick in ticks:
                idle={op.wires[0] for op in tick if op.kind=='idle' and op.wires[0]<self.n}
                for q in sorted(idle):
                    for t in ((q+1,q+8) if pair_geometry=='grid' else (q+1,)):
                        if t in idle and (pair_geometry=='linear' or t==q+8 or q//8==t//8):
                            tick.append(Operation(loc,'correlated_idle',(q,t)));loc+=1
        self.ticks=tuple(tuple(t) for t in ticks)
        self._ops=tuple(op for t in ticks for op in t);self.locations={o.location:o for o in self._ops}
        self.observed_slots=frozenset(obs)
        self.counts={k:sum(o.kind==k for o in self._ops) for k in ('cnot','prep','readout','idle','correlated_idle')}

    def _pullback(self,x,z,stop):
        """Backward pure Pauli observable through actual ideal operations."""
        for o in reversed(self._ops[:stop]):
            if o.kind=='cnot':x,z=_conjugate(x,z,*o.wires)
            elif o.kind=='prep':
                bit=1<<o.wires[0]
                if (z if o.basis=='X' else x)&bit:raise ValueError('non-deterministic prepared ancilla operator')
                x&=~bit;z&=~bit
            elif o.kind=='readout':
                if (x|z)>>o.wires[0]&1:raise ValueError('logical/measurement observable crosses discarded ancilla')
        if (x|z)>>self.n:raise ValueError('unbound ancilla observable')
        return x,z

    def ideal_certificate(self,primary):
        """Exact readout pullbacks and complete CSS/logical channel operators."""
        rows=[]
        for i,o in enumerate(self._ops):
            if o.kind!='readout':continue
            bit=1<<o.wires[0];x,z=(bit,0) if o.basis=='X' else (0,bit)
            out=self._pullback(x,z,i)
            want=primary[o.obs] if o.obs<len(primary) else (0,0)
            if out!=want:raise ValueError('readout observable mismatch')
            rows.append([o.obs,*out])
        channel=[]
        for axis,masks in [('X',self.code.sx+self.code.lx),('Z',self.code.sz+self.code.lz)]:
            for m in masks:
                x,z=(m,0) if axis=='X' else (0,m)
                a,b=self._pullback(x,z,len(self._ops))
                dx,dz=a^x,b^z
                if self.code.syndrome(dx,dz)!=(0,0) or self.code.logical_masks(dx,dz)!=(0,0):
                    raise ValueError('ideal data channel changes stabilizer/logical observable')
                channel.append([axis,m,a,b])
        return {'observed_operators':len(rows),'output_channel_operators':len(channel),
                'measurement_sha256':_digest(rows),'channel_sha256':_digest(channel),
                'all_check_and_flag_pullbacks_exact':True,'identity_codespace_logical_channel':True}

    def execute(self,x=0,z=0,faults=None):
        self.code.mask(x);self.code.mask(z);faults={} if faults is None else dict(faults)
        for loc,p in faults.items():
            o=self.locations.get(loc)
            if o is None:raise ValueError('unknown fault location')
            if o.kind=='readout':
                if p not in ('FLIP','flip'):raise ValueError('readout fault')
            elif o.kind=='correlated_idle':
                if p not in ('XX','YY','ZZ'):raise ValueError('paired idle fault')
            elif len(p)!=len(o.wires) or any(v not in _LOCAL for v in p) or all(v=='I' for v in p):
                raise ValueError('physical Pauli fault')
        history=0
        for o in self._ops:
            p=faults.get(o.location)
            if o.kind=='cnot':x,z=_conjugate(x,z,*o.wires)
            elif o.kind=='prep':
                bit=1<<o.wires[0];x&=~bit;z&=~bit
            elif o.kind=='readout':
                q=o.wires[0];history|=((((z if o.basis=='X' else x)>>q)&1)^int(p is not None))<<o.obs
                x&=~(1<<q);z&=~(1<<q);continue
            if p is not None:
                for q,pauli in zip(o.wires,p):
                    a,b=_LOCAL[pauli];x^=a<<q;z^=b<<q
        if (x|z)>>self.n:raise AssertionError('ancilla cleanup')
        return ExtractionResult(history,x,z)

    def draw_faults(self,rng,p):
        out={}
        for o in self._ops:
            if p[o.kind] and rng.random()<p[o.kind]:
                if o.kind=='cnot':event=rng.choice(_CNOT_EVENTS)
                elif o.kind=='readout':event='FLIP'
                elif o.kind=='prep':event=rng.choice(('X','Y','Z')) if self.prep_mode=='pauli' else ('Z' if o.basis=='X' else 'X')
                elif o.kind=='correlated_idle':event=rng.choice(('XX','YY','ZZ'))
                else:event=rng.choice(('X','Y','Z'))
                out[o.location]=event
        return out


class AdaptiveFlagCircuit:
    def __init__(self,document,*,correlated=True,pair_geometry='grid',prep_mode='flip'):
        self.code=MultiCSSCode(int(document['n']),*(tuple(map(int,document[k])) for k in ('sx','sz','lx','lz')))
        self.n=self.code.n;self.base_bits=int(document['base_measurement_slots'])
        self.ns=len(self.code.sx)+len(self.code.sz);self.obs_count=self.base_bits+self.ns
        if self.base_bits!=2*self.ns or document['followup_outcome_offset']!=self.base_bits or document['trigger']!='base_history_in_trigger_histories':
            raise ValueError('adaptive protocol dimensions')
        max_wire=self.n+int(document['physical_ancillas'])
        self.base=PhysicalFlagSchedule(self.code,document['base_ticks'],max_wire=max_wire,obs_limit=self.base_bits,correlated=correlated,pair_geometry=pair_geometry,prep_mode=prep_mode)
        self.follow=PhysicalFlagSchedule(self.code,document['followup_ticks'],max_wire=max_wire,obs_limit=self.ns,correlated=correlated,pair_geometry=pair_geometry,prep_mode=prep_mode)
        primary=tuple((0,z) for z in self.code.sz)+tuple((x,0) for x in self.code.sx)
        if set(range(self.ns))-self.base.observed_slots or self.follow.observed_slots!=set(range(self.ns)):
            raise ValueError('missing primary observations')
        self.certificate={'base':self.base.ideal_certificate(primary),'follow':self.follow.ideal_certificate(primary)}
        self.trigger=frozenset(map(int,document['trigger_histories']))
        if any(not 0<=h<1<<self.base_bits for h in self.trigger) or 0 in self.trigger:raise ValueError('trigger history')
        self._corrections={}
        for h,v in document['recovery_masks'].items():
            h=int(h);x,z=map(int,v);self.code.mask(x);self.code.mask(z)
            if not 0<=h<1<<self.obs_count:raise ValueError('recovery history')
            self._corrections[h]=(x,z)
        if self._corrections.get(0)!=(0,0):raise ValueError('no-fault correction')
        self.schedule_sha256=_digest(document)

    def correction(self,history):
        if type(history) is not int or not 0<=history<1<<self.obs_count:raise ValueError('history')
        v=self._corrections.get(history)
        return (0,0,False) if v is None else (*v,True)

    def execute(self,x=0,z=0,base_faults=None,follow_faults=None,*,post=(0,0),rng=None,profile=None,potential_follow_faults=None):
        base_faults={} if base_faults is None else dict(base_faults)
        follow_faults={} if follow_faults is None else dict(follow_faults)
        if rng is not None:
            p=noise_profile(profile or {});f=self.base.draw_faults(rng,p);f.update(base_faults);base_faults=f
        b=self.base.execute(x,z,base_faults);h=b.history;fire=h in self.trigger
        if fire:
            if potential_follow_faults is not None:
                potential=dict(potential_follow_faults);potential.update(follow_faults);follow_faults=potential
            if rng is not None:
                f=self.follow.draw_faults(rng,p);f.update(follow_faults);follow_faults=f
            f=self.follow.execute(b.x,b.z,follow_faults)
            h|=f.history<<self.base_bits;x,z=f.x,f.z
        else:
            if follow_faults:raise ValueError('fault supplied on unexecuted followup')
            x,z=b.x,b.z
        px,pz=post;self.code.mask(px);self.code.mask(pz)
        return AdaptiveResult(h,b.history,fire,x^px,z^pz,len(base_faults),len(follow_faults))


def flagged_trajectory(circuit,decoder=None,*,profile=None,cycles=1,seed=0,initial_state=None,
                       controls=(),explicit_faults=None,recovery_faults=None,probe_words=()):
    """Actual compact state replay; decoder sees (adaptive) raw history only."""
    if not isinstance(circuit,AdaptiveFlagCircuit) or not 1<=cycles<=31:raise ValueError('adaptive trajectory')
    decoder=circuit if decoder is None else decoder
    if decoder.code!=circuit.code:raise ValueError('decoder code mismatch')
    code=circuit.code;p=noise_profile(profile or {});rng=Random(seed)
    state=logical_probe_state(code.k) if initial_state is None else initial_state
    actual=MultiCSSSector(code,state);reference=MultiCSSSector(code,state)
    ideal_x=ideal_z=0;records=[];total_faults=0;recovery_count=0;control_count=0
    controls=dict(controls);explicit_faults=explicit_faults or {};recovery_faults=recovery_faults or {}
    for cycle in range(cycles):
        if cycle in controls:
            axis,i=controls[cycle]
            if type(i) is not int or not 0<=i<code.k:raise ValueError('control site')
            x,z,u=_control(code,axis,i);count,events=_physical_pauli(actual,x,z,rng,p['logical'])
            reference.logical(u,(i,));ideal_x^=x;ideal_z^=z;control_count+=count;total_faults+=len(events)
        faults=explicit_faults.get(cycle,{})
        incoming=faults.get('incoming',(0,0));actual.pauli(*incoming);total_faults+=int(any(incoming))
        out=circuit.execute(actual.x,actual.z,faults.get('base'),faults.get('follow'),post=faults.get('post',(0,0)),rng=rng,profile=p,potential_follow_faults=faults.get('potential_follow'))
        total_faults+=out.base_faults+out.follow_faults+int(any(faults.get('post',(0,0))))
        actual.pauli(actual.x^out.x,actual.z^out.z)
        rx,rz,known=decoder.correction(out.history)
        count,events=_physical_pauli(actual,rx,rz,rng,p['recovery'],recovery_faults.get(cycle))
        recovery_count+=count;total_faults+=len(events)
        dx,dz=actual.x^ideal_x,actual.z^ideal_z;terminal=code.syndrome(dx,dz)
        logical=code.logical_masks(dx,dz) if terminal==(0,0) else None
        records.append({'cycle':cycle,'history':out.history,'base_history':out.base_history,'triggered':out.triggered,
            'known_history':known,'correction_x':rx,'correction_z':rz,'base_faults':out.base_faults,
            'follow_faults':out.follow_faults,'recovery_gates':count,'recovery_faults':events,
            'hidden_terminal_syndrome':list(terminal),'hidden_logical_residual':None if logical is None else list(logical)})
    dx,dz=actual.x^ideal_x,actual.z^ideal_z;terminal=code.syndrome(dx,dz)
    logical=code.logical_masks(dx,dz) if terminal==(0,0) else None
    physical=[actual.amplitude(w) for w in probe_words];ideal=[reference.amplitude(w) for w in probe_words]
    if terminal==(0,0):
        actual.canonicalize();overlap=np.vdot(reference.state,actual.state);fidelity=float(abs(overlap)**2)
        phase=overlap/abs(overlap) if abs(overlap)>0 else 1
        error=max((abs(a-phase*b) for a,b in zip(physical,ideal)),default=0.)
    else:fidelity=0.;error=max((abs(a-b) for a,b in zip(physical,ideal)),default=0.)
    return {'cycles':records,'total_faults':total_faults,'recovery_gates':recovery_count,'logical_control_gates':control_count,
        'hidden_terminal_syndrome':list(terminal),'hidden_logical_residual':None if logical is None else list(logical),
        'strict_success':terminal==(0,0) and logical==(0,0),'state_fidelity':fidelity,
        'physical_probe_max_projective_error':float(error),'probe_count':len(probe_words)}
