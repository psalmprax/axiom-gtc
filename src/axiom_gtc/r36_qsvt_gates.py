"""Primitive gate realization of R36 QSP in a signed singular eigenchart."""
from __future__ import annotations
from collections import Counter
import math
import numpy as np


def gray_multiplex_rz(angles, controls, target):
    """Uniformly controlled Rz. Cyclic Gray code with Walsh inverse angles."""
    a=np.asarray(angles,dtype=float);m=1<<len(controls)
    if a.shape!=(m,) or not np.isfinite(a).all() or target in controls or len(set(controls))!=len(controls):
        raise ValueError("invalid multiplex")
    if len(controls)==0:return [('Rz',target,float(a[0]))]
    gray=[i^(i>>1) for i in range(m)]
    out=[]
    for i,g in enumerate(gray):
        beta=float(sum((1 if ((b&g).bit_count()%2==0) else -1)*a[b] for b in range(m))/m)
        if abs(beta)>1e-14:out.append(('Rz',target,beta))
        flipped=g^gray[(i+1)%m]
        out.append(('CNOT',controls[flipped.bit_length()-1],target))
    return out


def optimize_cnot_runs(gates):
    """Cancel parity in maximal consecutive same-target CNOT runs.

    Those CNOT matrices commute; no noncommuting operation is crossed.
    """
    out=[];ctrl=set();target=None
    def flush():
        nonlocal ctrl,target
        if target is not None:
            out.extend(('CNOT',c,target) for c in sorted(ctrl))
        ctrl=set();target=None
    for gate in gates:
        if gate[0]=='CNOT':
            _,c,t=gate
            if target is not None and t!=target:flush()
            target=t
            if c in ctrl:ctrl.remove(c)
            else:ctrl.add(c)
        else:
            flush();out.append(gate)
    flush();return out


def signed_chart_values(singular):
    s=np.asarray(singular,dtype=float)
    if s.ndim!=1 or not 1<=len(s)<=32 or not np.isfinite(s).all() or np.min(s)<0 or np.max(s)>1+1e-12:
        raise ValueError("finite singular values in [0,1] with 1..32 entries")
    s=np.clip(s,0,1)
    n=1<<(len(s)-1).bit_length();s=np.pad(s,(0,n-len(s)))
    return np.r_[s,-s]


def synthesize_signed_chart(singular, phases, *, factored=False):
    """Compile branch+signal QSP into actual H,Rz,Z,CNOT gates.

    Qubits are little-endian: mode bits, sign bit, signal bit, branch bit.
    The entire chart is diagonal; mapping between the original matrix's
    bases and the chart is explicitly not synthesized in this routine.
    """
    values=signed_chart_values(singular)
    p=np.asarray(phases,dtype=float)
    if p.ndim!=1 or len(p)<2 or len(p)>64 or not np.isfinite(p).all():
        raise ValueError("invalid phases")
    q=int(math.log2(len(values)));sign=q-1;signal=q;branch=q+1
    gates=[('H',branch)]
    def phase(phi):
        gates.extend([('CNOT',branch,signal),('Rz',signal,float(-2*phi)),('CNOT',branch,signal)])
    def oracle():
        gates.append(('H',signal))
        gates.append(('CNOT',branch,signal))
        if factored:
            # exp(i arccos(-s) X)=-exp(-i arccos(s) X).
            # Sign and branch choose conjugation by XOR, and Z(sign)
            # is essential to preserve the resulting relative phase.
            gates.append(('CNOT',sign,signal))
            gates.extend(gray_multiplex_rz(-2*np.arccos(values[:len(values)//2]),list(range(sign)),signal))
            gates.append(('CNOT',sign,signal))
        else:
            gates.extend(gray_multiplex_rz(-2*np.arccos(values),list(range(q)),signal))
        gates.append(('CNOT',branch,signal))
        gates.append(('H',signal))
        if factored:gates.append(('Z',sign))
    # Chronological order acts on state right-to-left in QSP matrix convention.
    phase(p[-1])
    for phi in p[-2::-1]:
        oracle();phase(phi)
    gates.append(('H',branch))
    return q+2,optimize_cnot_runs(gates)


def gate_counts(gates):
    c=Counter(g[0] for g in gates)
    return dict(total=sum(c.values()),**dict(sorted(c.items())))


def gate_matrix(wires,gates):
    """Independent explicit row-update matrix simulator of one/two-qubit gates."""
    if type(wires) is not int or not 1<=wires<=8:
        raise ValueError("bounded gate matrix simulator supports 1..8 wires")
    n=1<<wires;U=np.eye(n,dtype=complex);indices=np.arange(n)
    for g in gates:
        op=g[0]
        if op=='CNOT':
            _,c,t=g
            if c==t or not 0<=c<wires or not 0<=t<wires:raise ValueError("invalid CNOT")
            src=indices[((indices>>c)&1)==1];dst=src^(1<<t)
            # CNOT permutation is self-inverse, swaps only controlled target pairs.
            U[src]=U[dst].copy()
            continue
        _,target,*params=g
        if not 0<=target<wires:raise ValueError("invalid target")
        low=indices[((indices>>target)&1)==0];high=low|(1<<target)
        a,b=U[low].copy(),U[high].copy()
        if op=='H':U[low]=(a+b)/math.sqrt(2);U[high]=(a-b)/math.sqrt(2)
        elif op=='Rz':
            phi=params[0];U[low]=np.exp(-.5j*phi)*a;U[high]=np.exp(.5j*phi)*b
        elif op=='Z':U[high]=-b
        elif op=='X':U[low]=b;U[high]=a
        else:raise ValueError(f"unknown gate {op}")
    return U


def synthesize_directional_chart(singular, phases):
    """Compile the selected odd left-to-right block on positive modes only.

    The output is not the complete signed-dilation unitary. Its isometry
    transfer V p(S) U^T equals the directional odd block of that dilation.
    """
    vals=signed_chart_values(singular);values=vals[:len(vals)//2]
    p=np.asarray(phases,dtype=float)
    if p.ndim!=1 or not 2<=len(p)<=64 or not np.isfinite(p).all() or (len(p)-1)%2!=1:
        raise ValueError("directional route requires finite odd-degree phase sequence")
    q=int(math.log2(len(values)));signal=q;branch=q+1
    gates=[('H',branch)]
    def phase(phi):
        gates.extend([('CNOT',branch,signal),('Rz',signal,float(-2*phi)),('CNOT',branch,signal)])
    def oracle():
        gates.extend([('H',signal),('CNOT',branch,signal)])
        gates.extend(gray_multiplex_rz(-2*np.arccos(values),list(range(q)),signal))
        gates.extend([('CNOT',branch,signal),('H',signal)])
    phase(p[-1])
    for phi in p[-2::-1]:
        oracle();phase(phi)
    gates.append(('H',branch))
    return q+2,optimize_cnot_runs(gates)
