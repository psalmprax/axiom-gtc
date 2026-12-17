"""Bounded exact sparse Clifford-subset simulator.

Amplitudes are Gaussian integers divided by sqrt(2)**h. H/X/Z/S/CNOT
are exact. This is not a universal simulator or quantum speedup claim.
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
    def probabilities(self):return {i:Fraction(a*a+b*b,1<<self.h) for i,(a,b) in self._state.items()}
    def amplitudes(self):
        """Return exact numerator and common sqrt(2) exponent."""
        return dict(self._state),self.h
