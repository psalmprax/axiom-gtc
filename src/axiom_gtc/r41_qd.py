"""Generic one-bank quotient-difference transcript with one reversible carry.

Moment ratios in place, then shift columns from right to left. At each
rhombus, with fixed new q, (prev, old q, old e) maps to
  new e=prev+old q+new q, next new q=old q*old e/new e, prev'=old e.
A backward pass through complete new pairs clears the carry using
  prev_before = new e+new q+(next new q*new e)/prev_after.
This is a Möbius permutation when the multiplicative coefficients are
nonzero. Every required field-scale control is checked; zero-pivot
instances refuse, not silently use a false fraction. The result is a
generic S-fraction transcript, not the general Laurent-quotient fallback.
"""
from functools import lru_cache
from collections import Counter
from .r41_inplace_field import inverse_gates,scale_gates,inverse_scratch

@lru_cache(None)
def plan(n):
    if type(n) is not int or not 2<=n<=256:raise ValueError('word count')
    prev=n;out=[]
    for i in range(n-1,0,-1):out.append(('DIV',i,i-1))
    for start in range(n-3,-1,-1):
        i=start+2;used=[]
        while i<n:
            qn=i-1
            if i+1==n:
                out.extend([('XOR',i,prev),('XOR',i,qn)]);break
            qo,eo=i,i+1
            out.extend([('XOR',prev,qo),('XOR',prev,qn),('MUL',qo,eo),('DIV',qo,prev),
                        ('SWAP',prev,qo),('SWAP',prev,eo)])
            used.append((qn,qo,eo));i+=2
        # Here prev holds last old e (or zero for a row without full pairs).
        for qn,en,nq in reversed(used):
            out.extend([('INV',prev),('MUL',prev,nq),('MUL',prev,en),('XOR',prev,en),('XOR',prev,qn)])
    return tuple(out)

def execute(a,f,reverse=False):
    a=list(a)+[0];ops=plan(len(a)-1)
    if reverse:ops=tuple(reversed(ops))
    for op,i,*j in ops:
        if reverse:op={'MUL':'DIV','DIV':'MUL'}.get(op,op)
        if op=='INV':a[i]=f.inv(a[i])
        elif op=='XOR':a[i]^=a[j[0]]
        elif op=='SWAP':a[i],a[j[0]]=a[j[0]],a[i]
        else:
            c=a[j[0]]
            if not c:raise ValueError('zero qd pivot')
            a[i]=f.mul(a[i],c if op=='MUL' else f.inv(c))
    if a[-1]!=0:raise ArithmeticError('carry not restored')
    return a[:-1]

def QD_counts(n,d):
    p=plan(n);co=Counter(o[0] for o in p);out=Counter()
    for gate,ng in co.items():
        if gate in ('INV','MUL','DIV'):
            c=Counter(o for o,q in (inverse_gates(d) if gate=='INV' else scale_gates(d,gate=='DIV')))
            for k,v in c.items():out[k]+=ng*v
        else:out['CX' if gate=='XOR' else 'SWAP']+=ng*d
    return dict(width=n*d+d+d+inverse_scratch(d),word_ops=dict(co),gates=dict(out),compute_uncompute={k:2*v for k,v in out.items()},scope='generic nonzero-controlled qd transcript only')

def evaluate_many_transcript(t,xs,f):
    """S-fraction evaluation of f(x)=x^-1 S(x^-1) and Wronskian."""
    import numpy as np
    x=np.asarray(xs,dtype=np.int64);anti=np.asarray(f.anti,dtype=np.int64);log=np.asarray(f.logs,dtype=np.int64)
    def m(a,b):
        aa=np.asarray(a,dtype=np.int64);bb=np.asarray(b,dtype=np.int64)
        return np.where((aa!=0)&(bb!=0),anti[np.maximum(log[aa],0)+np.maximum(log[bb],0)],0)
    p=np.zeros_like(x);q=np.ones_like(x);w=np.zeros_like(x)
    for c in reversed(t):
        # M=[[0,c],[x,x]]; W_new=c*(x W+Q(P+Q)).
        w=m(c,m(x,w)^m(q,p^q));p,q=m(c,q),m(x,p^q)
    return p,q,w
