"""Actual scheduled CSS extraction and compact encoded-state recovery replay.

This is an exact projective Pauli-channel trajectory model on ideal Clifford
extraction circuits, not a simulator of analog hardware noise. Ancillas are
explicitly prepared, propagated, read out and discarded. The observed-only
decoder sees only raw history bits. Terminal syndrome and logical frame are
hidden evaluation data and never supplied to correction selection.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from random import Random
from math import isfinite
import numpy as np
from .multi_css_sector import MultiCSSCode,MultiCSSSector


_LOCAL={'I':(0,0),'X':(1,0),'Z':(0,1),'Y':(1,1)}
_CNOT_EVENTS=tuple(a+b for a in 'IXZY' for b in 'IXZY' if a+b!='II')
_EVENTS={'cnot':_CNOT_EVENTS,'prep':('flip',),'readout':('flip',),'idle':('X','Z','Y'),
         'correlated_idle':('XX','ZZ','YY')}


def _code(d):
    return MultiCSSCode(int(d.get('n',64)),*(tuple(map(int,d[k])) for k in ('sx','sz','lx','lz')))


@dataclass(frozen=True)
class Operation:
    location: int
    kind: str
    wires: tuple
    basis: str=''
    obs: int=-1


@dataclass(frozen=True)
class ExtractionResult:
    history: int
    x: int
    z: int


class ExtractionCircuit:
    """Validated physical schedule with explicit idle locations."""
    def __init__(self,document):
        if not isinstance(document,dict):raise ValueError('circuit document')
        self.circuit_sha256=sha256(json.dumps({k:v for k,v in document.items() if k!='circuit_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if 'circuit_sha256' in document and document['circuit_sha256']!=self.circuit_sha256:raise ValueError('circuit digest')
        self.n=int(document['n']);self.nx=int(document['nX']);self.nz=int(document['nZ'])
        self.rounds=int(document['rounds']);self.code=_code({**document['code'],'n':self.n})
        if self.n!=self.code.n or self.nx!=len(self.code.sx) or self.nz!=len(self.code.sz) or not 1<=self.rounds<=31:
            raise ValueError('extraction dimensions')
        self.width=self.n+self.nx+self.nz;self.obs_count=self.rounds*(self.nx+self.nz)
        ticks=[];locations={};active={};seen=set()
        for tick in document['ticks']:
            if not isinstance(tick,list) or not tick:raise ValueError('tick document')
            normal=[];pairs=[];used=set();idle_data=set();start=set(active)
            for raw in tick:
                kind=raw['kind'];location=int(raw['location'])
                if kind not in _EVENTS or location<0 or location in locations:raise ValueError('fault location')
                if kind=='cnot':w=(int(raw['control']),int(raw['target']))
                elif kind=='correlated_idle':w=tuple(map(int,raw['wires']))
                else:w=(int(raw['wire']),)
                if len(w)!=(2 if kind in ('cnot','correlated_idle') else 1) or len(set(w))!=len(w) or any(not 0<=q<self.width for q in w):
                    raise ValueError('operation wires')
                basis=raw.get('basis','');obs=int(raw.get('obs',-1))
                op=Operation(location,kind,w,basis,obs);locations[location]=op
                if kind=='correlated_idle':
                    if any(q>=self.n for q in w):raise ValueError('correlated idle data only')
                    pairs.append(op);continue
                if used.intersection(w):raise ValueError('tick wire conflict')
                used.update(w);normal.append(op)
                if kind=='prep':
                    q=w[0]
                    if q<self.n or q in active or basis not in ('X','Z'):raise ValueError('ancilla preparation')
                    active[q]=[basis,0,0]
                elif kind=='cnot':
                    c,t=w
                    if c>=self.n and t<self.n and c in active and active[c][0]=='X':anc,data=c,t
                    elif t>=self.n and c<self.n and t in active and active[t][0]=='Z':anc,data=t,c
                    else:raise ValueError('CSS CNOT direction')
                    active[anc][1]^=1<<data;active[anc][2]+=1
                elif kind=='readout':
                    q=w[0]
                    if q not in active or basis!=active[q][0] or not 0<=obs<self.obs_count or obs in seen:
                        raise ValueError('ancilla readout')
                    _,support,count=active.pop(q);_,i=divmod(obs,self.nx+self.nz)
                    expected=self.code.sx[i] if i<self.nx else self.code.sz[i-self.nx]
                    if (i<self.nx)!=(basis=='X') or support!=expected or count!=expected.bit_count():
                        raise ValueError('schedule check witness mismatch')
                    seen.add(obs)
                else:
                    q=w[0]
                    if q>=self.n and q not in start:raise ValueError('inactive ancilla idle')
                    if q<self.n:idle_data.add(q)
            if set(range(self.n))-used:raise ValueError('unmodeled data idle')
            if start-used:raise ValueError('unmodeled active ancilla idle')
            if any(not set(op.wires)<=idle_data for op in pairs):raise ValueError('pair location on nonidle data')
            ticks.append(tuple(normal+pairs))
        if active or len(seen)!=self.obs_count:raise ValueError('incomplete syndrome schedule')
        self.ticks=tuple(ticks);self.locations=locations
        self._ops=tuple(op for tick in ticks for op in tick)
        self._data_mask=(1<<self.n)-1
        self.counts={k:sum(op.kind==k for op in self._ops) for k in _EVENTS}
        if 'location_counts' in document and any(document['location_counts'].get(k,0)!=v for k,v in self.counts.items()):
            raise ValueError('location count witness')

    def event_domain(self,location,event):
        if location not in self.locations or event not in _EVENTS[self.locations[location].kind]:raise ValueError('fault event')

    @staticmethod
    def _pauli_event(x,z,wires,event):
        for q,p in zip(wires,event):
            a,b=_LOCAL[p];x^=a<<q;z^=b<<q
        return x,z

    def execute(self,x=0,z=0,faults=None):
        self.code.mask(x);self.code.mask(z)
        faults={} if faults is None else dict(faults)
        for loc,event in faults.items():self.event_domain(loc,event)
        history=0
        for op in self._ops:
            kind=op.kind;event=faults.get(op.location)
            if kind=='cnot':
                c,t=op.wires
                if x>>c&1:x^=1<<t
                if z>>t&1:z^=1<<c
                if event is not None:x,z=self._pauli_event(x,z,op.wires,event)
            elif kind=='prep':
                q=op.wires[0];bit=1<<q;x&=~bit;z&=~bit
                if event is not None:
                    if op.basis=='X':z^=bit
                    else:x^=bit
            elif kind=='readout':
                q=op.wires[0];bit=1<<q
                flipped=((z if op.basis=='X' else x)>>q&1)^int(event is not None)
                history|=flipped<<op.obs;x&=~bit;z&=~bit
            elif event is not None:x,z=self._pauli_event(x,z,op.wires,event)
        if (x|z)&~self._data_mask:raise AssertionError('ancilla frame survived readout')
        return ExtractionResult(history,x,z)

    def signature(self,location,event):
        out=self.execute(faults={location:event});a,b=self.code.syndrome(out.x,out.z)
        u,v=self.code.logical_masks(out.x,out.z)
        return {'location':location,'event':event,'history':out.history,'terminal':a|(b<<self.nz),
                'logical':u|(v<<self.code.k),'x':out.x,'z':out.z}

    def draw_faults(self,rng,profile):
        out={}
        for op in self._ops:
            p=profile[op.kind]
            if p and rng.random()<p:out[op.location]=rng.choice(_EVENTS[op.kind])
        return out


class ObservedDecoder:
    """Only history→physical correction; hidden labels stripped on load."""
    def __init__(self,circuit,document):
        self.code=circuit.code;self.obs_count=circuit.obs_count
        if isinstance(document,dict):
            if 'circuit_sha256' in document and document['circuit_sha256']!=circuit.circuit_sha256:raise ValueError('decoder circuit binding')
            unknown=document.get('unknown_history_correction',{'x':0,'z':0})
            if int(unknown.get('x',0)) or int(unknown.get('z',0)):raise ValueError('unknown history policy')
        rows=document.get('corrections',[]) if isinstance(document,dict) else document
        self._corrections={}
        for row in rows:
            h=int(row['history']);x=int(row['x']);z=int(row['z'])
            if not 0<=h<1<<self.obs_count or h in self._corrections:raise ValueError('decoder history')
            self.code.mask(x);self.code.mask(z)
            self._corrections[h]=(x,z)

    def correction(self,history):
        if type(history) is not int or not 0<=history<1<<self.obs_count:raise ValueError('history')
        rep=self._corrections.get(history)
        return (0,0,False) if rep is None else (*rep,True)


def noise_profile(values):
    keys=set(_EVENTS)|{'recovery','logical'}
    if not isinstance(values,dict) or set(values)-keys:raise ValueError('noise profile')
    out={k:float(values.get(k,0)) for k in keys}
    if any(not isfinite(p) or not 0<=p<=1 for p in out.values()):raise ValueError('noise probability')
    return out


def _physical_pauli(sector,x,z,rng,p,forced=None):
    """Apply each physical representative gate and its post-gate noise."""
    sector.code.mask(x);sector.code.mask(z)
    forced={} if forced is None else dict(forced)
    if any(type(q) is not int or not (x|z)>>q&1 or e not in ('X','Y','Z') for q,e in forced.items()):
        raise ValueError('forced recovery/control fault')
    gates=0;faults=[];mask=x|z
    while mask:
        bit=mask&-mask;mask^=bit;q=bit.bit_length()-1;gates+=1
        sector.pauli(x&bit,z&bit)
        event=forced.get(q)
        if event is None and p and rng.random()<p:event=rng.choice(('X','Y','Z'))
        if event is not None:
            a,b=_LOCAL[event];sector.pauli(a<<q,b<<q);faults.append((q,event))
    return gates,faults


def logical_probe_state(k,seed=42381):
    """Ideal, phase-rich normalized logical preparation for process checks."""
    rng=np.random.default_rng(seed)
    v=rng.normal(size=1<<k)+1j*rng.normal(size=1<<k)
    return v/np.linalg.norm(v)


def _control(c,axis,i):
    if axis=='X':return c.lx[i],0,np.array([[0,1],[1,0]],complex)
    if axis=='Z':return 0,c.lz[i],np.array([[1,0],[0,-1]],complex)
    raise ValueError('logical control')


def trajectory(circuit,decoder,*,profile=None,cycles=1,seed=0,initial_state=None,
               controls=(),explicit_faults=None,recovery_faults=None,probe_words=()):
    """Observed-only repeated recovery, actual compact encoded-state fidelity.

    Ideal logical preparation is explicitly assumed. Controls are implemented
    as physical logical-Pauli representatives (not a universal FT gate set).
    The only decoder argument is raw syndrome history. The final state is
    never rescued by an ideal terminal correction.
    """
    if not isinstance(circuit,ExtractionCircuit) or decoder.code!=circuit.code or not 1<=cycles<=31:raise ValueError('trajectory domain')
    p=noise_profile(profile or {});rng=Random(seed);code=circuit.code
    state=logical_probe_state(code.k) if initial_state is None else initial_state
    actual=MultiCSSSector(code,state);reference=MultiCSSSector(code,state)
    ideal_x=ideal_z=0;records=[];total_faults=0;recovery_count=0;control_count=0
    explicit_faults={} if explicit_faults is None else explicit_faults
    recovery_faults={} if recovery_faults is None else recovery_faults
    controls=dict(controls)
    for cycle in range(cycles):
        if cycle in controls:
            axis,i=controls[cycle]
            if type(i) is not int or not 0<=i<code.k:raise ValueError('logical control site')
            x,z,u=_control(code,axis,i)
            count,events=_physical_pauli(actual,x,z,rng,p['logical'])
            control_count+=count;total_faults+=len(events)
            reference.logical(u,(i,));ideal_x^=x;ideal_z^=z
        f=circuit.draw_faults(rng,p)
        # Explicit deterministic faults override the corresponding location.
        f.update(explicit_faults.get(cycle,{}));total_faults+=len(f)
        out=circuit.execute(actual.x,actual.z,f)
        actual.pauli(actual.x^out.x,actual.z^out.z)
        # Important boundary: no terminal syndrome or logical information
        # flows into decoder lookup. Recovery physically applies its masks.
        rx,rz,known=decoder.correction(out.history)
        count,events=_physical_pauli(actual,rx,rz,rng,p['recovery'],recovery_faults.get(cycle))
        recovery_count+=count;total_faults+=len(events)
        dx,dz=actual.x^ideal_x,actual.z^ideal_z
        terminal=code.syndrome(dx,dz);logical=code.logical_masks(dx,dz) if terminal==(0,0) else None
        records.append({'cycle':cycle,'history':out.history,'known_history':known,'correction_x':rx,'correction_z':rz,
                        'extraction_faults':len(f),'recovery_gates':count,'recovery_faults':events,
                        'hidden_terminal_syndrome':list(terminal),'hidden_logical_residual':None if logical is None else list(logical)})
    dx,dz=actual.x^ideal_x,actual.z^ideal_z
    terminal=code.syndrome(dx,dz);logical=code.logical_masks(dx,dz) if terminal==(0,0) else None
    # Physical amplitude probes before canonicalization are projective.
    physical=[actual.amplitude(w) for w in probe_words];ideal=[reference.amplitude(w) for w in probe_words]
    if terminal==(0,0):
        actual.canonicalize()
        overlap=np.vdot(reference.state,actual.state);fidelity=float(abs(overlap)**2)
        phase=overlap/abs(overlap) if abs(overlap)>0 else 1
        error=max((abs(a-phase*b) for a,b in zip(physical,ideal)),default=0.0)
    else:fidelity=0.0;error=max((abs(a-b) for a,b in zip(physical,ideal)),default=0.0)
    return {'cycles':records,'total_faults':total_faults,'recovery_gates':recovery_count,'logical_control_gates':control_count,
            'hidden_terminal_syndrome':list(terminal),'hidden_logical_residual':None if logical is None else list(logical),
            'strict_success':terminal==(0,0) and logical==(0,0),'state_fidelity':fidelity,
            'physical_probe_max_projective_error':float(error),'probe_count':len(probe_words)}
