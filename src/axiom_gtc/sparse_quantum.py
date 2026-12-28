"""Bounded exact sparse Clifford-subset simulator.

Amplitudes are Gaussian integers divided by sqrt(2)**h. H/X/Z/S/CNOT
and bounded signed-permutation monomial circuits are exact.
This is not a general arbitrary-state simulator or quantum speedup claim.
"""
from fractions import Fraction

class SparseQuantum:
    def __init__(self,qubits,*,max_support=65536,max_steps=1024):
        if any(type(v) is not int for v in (qubits,max_support,max_steps)) or not 1<=qubits<=64 or not 1<=max_support<=1000000 or not 1<=max_steps<=4096:raise ValueError('quantum budget')
        self.qubits=qubits;self.max_support=max_support;self.max_steps=max_steps;self.steps=0;self.h=0;self._state={0:(1,0)}
    @property
    def support(self):return len(self._state)
    def gate(self,op,q,target=None):
        if self.steps>=self.max_steps or type(q) is not int or not 0<=q<self.qubits or op not in ('H','X','Z','S','CNOT') or (op=='CNOT' and (type(target) is not int or not 0<=target<self.qubits or target==q)) or (op!='CNOT' and target is not None):raise ValueError('gate domain')
        mask=1<<q;state={}
        def add(i,a,b):
            c,d=state.get(i,(0,0));v=c+a,d+b
            if v==(0,0):state.pop(i,None)
            else:state[i]=v
        for i,(a,b) in self._state.items():
            if op=='H':
                add(i&~mask,a,b);s=-1 if i&mask else 1;add(i|mask,s*a,s*b)
            elif op=='X':add(i^mask,a,b)
            elif op=='Z':
                s=-1 if i&mask else 1;add(i,s*a,s*b)
            elif op=='S':add(i,-b,a) if i&mask else add(i,a,b)
            else:add(i^(1<<target) if i&mask else i,a,b)
        h=self.h+int(op=='H')
        if len(state)>self.max_support:raise ValueError('quantum support budget')
        if sum(a*a+b*b for a,b in state.values())!=1<<h:raise RuntimeError('exact norm replay failed')
        self._state=state;self.h=h;self.steps+=1;return self
    def monomial_circuit(self, circuit):
        """Apply X/CX/CCX/Z/CZ/CCZ on exact sparse amplitudes atomically.

        Every valid primitive is a signed permutation: no increase in support
        or denominator. Charge each supplied instruction against max_steps.
        Validation precedes mutation, including on rejected budget requests.
        """
        arities={'X':1,'CX':2,'CCX':3,'Z':1,'CZ':2,'CCZ':3}
        masks=[]
        for op,wires in circuit:
            if self.steps+len(masks)>=self.max_steps:
                raise ValueError('quantum step budget')
            wires=tuple(wires)
            if (op not in arities or len(wires)!=arities[op] or
                len(set(wires))!=len(wires) or any(type(w) is not int or
                not 0<=w<self.qubits for w in wires)):
                raise ValueError('monomial gate domain')
            phase=op.endswith('Z')
            condition=sum(1<<w for w in (wires if phase else wires[:-1]))
            masks.append((condition,0 if phase else 1<<wires[-1]))
        state={}
        for x,(a,b) in self._state.items():
            sign=1
            for condition,toggle in masks:
                if x&condition==condition:
                    if toggle:x^=toggle
                    else:sign=-sign
            if x in state:raise RuntimeError('monomial permutation collision')
            state[x]=(sign*a,sign*b)
        if sum(a*a+b*b for a,b in state.values())!=1<<self.h:
            raise RuntimeError('exact norm replay failed')
        self._state=state;self.steps+=len(masks)
        return self
    def probabilities(self):return {i:Fraction(a*a+b*b,1<<self.h) for i,(a,b) in self._state.items()}
    def amplitudes(self):
        """Return exact numerator and common sqrt(2) exponent."""
        return dict(self._state),self.h
