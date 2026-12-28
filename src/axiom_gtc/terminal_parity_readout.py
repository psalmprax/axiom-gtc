"""Exact terminal classical-parity absorption in a native measurement circuit.

The native gate list is a standalone preparation/readout program; requested
observables are signed computational-basis parities. Any gate supported
outside the backwards set of retained gates commutes through that retained
suffix. CX and X become a parity-mask update and sign; RZ is invisible to
Z-parity measurements. This is *not* full-unitary equivalence. All joint
products are preserved because the signed parity map is conjugation.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class TerminalReadout:
    program:tuple
    parities:tuple
    removed:tuple


def trim_terminal_readouts(n,program,parities):
    if type(n) is not int or not 1<=n<=4096:raise ValueError('width')
    program=tuple(tuple(r) for r in program);parities=tuple(tuple(r) for r in parities)
    if not parities or any(len(r)!=2 or type(r[0]) is not int or not 0<=r[0]<1<<n or r[1] not in (-1,1) for r in parities):raise ValueError('parity')
    if len(program)>100000:raise ValueError('program cap')
    masks=[m for m,s in parities];signs=[s for m,s in parities];blocked=0;kept=[];removed=[]
    for i in range(len(program)-1,-1,-1):
        row=program[i]
        if not row:raise ValueError('gate row')
        op,*w=row
        if op=='RZ':
            if len(w)!=2:raise ValueError('RZ')
            wires=w[:1]
        elif op in ('SX','X'):wires=w
        elif op=='CX':wires=w
        else:raise ValueError('native readout basis')
        if len(wires)!=(2 if op=='CX' else 1) or len(set(wires))!=len(wires) or any(type(q) is not int or not 0<=q<n for q in wires):raise ValueError('wires')
        support=sum(1<<q for q in wires)
        if support&blocked:
            kept.append(row);blocked|=support;continue
        if op=='RZ':removed.append((i,'diagonal'));continue
        if op=='CX':
            c,t=w;bit=1<<t
            masks=[m^(1<<c) if m&bit else m for m in masks];removed.append((i,'linear_parity'));continue
        if op=='X':
            bit=1<<w[0];signs=[-s if m&bit else s for m,s in zip(masks,signs)];removed.append((i,'affine_sign'));continue
        if op=='SX' and all(not m&support for m in masks):removed.append((i,'outside_readout'));continue
        kept.append(row);blocked|=support
    return TerminalReadout(tuple(reversed(kept)),tuple(zip(masks,signs)),tuple(reversed(removed)))
