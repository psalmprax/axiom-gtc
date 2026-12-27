"""Independent exact verifier for modulo-eight Boolean phase transformations.

Constructs idempotent polynomial normal forms using repeated XOR identity
A xor B = A + B - 2AB, not the executor's subset expansion. Output parity
literals are treated as independent formal Boolean variables (a stronger
identity than checking particular output assignments). Complements are
represented as 1-L. No statevector or sampled numerical values.
"""
from collections import defaultdict


def verify_mod8_phase_expansion(original,expanded,work_cap=5_000_000):
    work=0
    class Budget(Exception):pass
    def add(a,b,m,scale=1):
        c=dict(a)
        for k,v in b.items():
            c[k]=(c.get(k,0)+scale*v)%m
            if not c[k]:del c[k]
        return c
    def mul(a,b,m):
        nonlocal work
        work+=len(a)*len(b)
        if work>work_cap:raise Budget()
        c={}
        for x,u in a.items():
            for y,v in b.items():
                k=x|y;c[k]=(c.get(k,0)+u*v)%m
                if not c[k]:del c[k]
        return c
    def parity(f,o,b,m):
        p={}
        while f:
            bit=f&-f;f^=bit;q={frozenset(((bit,0),)):1};p=add(add(p,q,m),mul(p,q,m),m,-2)
        if o:
            q={frozenset(((0,o),)):1};p=add(add(p,q,m),mul(p,q,m),m,-2)
        if b:p=add({frozenset():1},p,m,-1)
        return p
    def polynomial(terms):
        p={}
        for k,ops in terms:
            k%=8
            if not k:continue
            m=8//(k&-k);q={frozenset():1}
            for f,o,b in ops:q=mul(q,parity(f,o,b,m),m)
            p=add(p,q,8,k)
        return p
    try:return polynomial(original)==polynomial(expanded),work
    except Budget:return False,work
