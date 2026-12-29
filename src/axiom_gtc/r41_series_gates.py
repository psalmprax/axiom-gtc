"""Actual reversible lowering of a fixed suffix scaled reciprocal F.

Only CX, CCX, SWAP, no measurements. Use the existing exact field inverse
compute followed by its gate inverse, and a single reusable temp word.
No full root scan or dynamic quotient control is lowered here.
"""
from functools import lru_cache
from .omega_tower_field import tensor,term_xor,inverse_recipe,linear_xor,mul
from .r41_series_transcript import unit_reciprocal_plan

@lru_cache(None)
def product_template(d):
    return tuple(g for a,b,c in tensor(d) for g in term_xor(a,b,c,range(d),range(d,2*d),range(2*d,3*d)))

@lru_cache(None)
def inverse_compute(d):
    r=inverse_recipe(d)
    if any(g[0] not in ('CX','CCX','SWAP') for g in r['compute']):raise ValueError('not coherent')
    return r['width'],tuple(r['compute'])

def _map(ops,wires):
    for o,q,b,h in ops:
        if b is not None or h is not None:raise ValueError('nonunitary gate')
        yield o,tuple(wires[x] for x in q)

def _word(d,i):return tuple(range(d*i,d*(i+1)))

def scaled_gate_width(data_words,d):
    inv_width,_=inverse_compute(d)
    return data_words*d+(inv_width-d)+d

def scaled_reciprocal_gates(data_words,d,start=0):
    if not 0<=start<data_words:raise ValueError('suffix')
    n=data_words-start;width,invops=inverse_compute(d)
    x=_word(d,start);base=data_words*d;invmap=x+tuple(range(base,base+width-d));y=invmap[d:2*d];temp=tuple(range(base+width-d,base+width))
    product=product_template(d)
    def mulxor(a,b,c,reverse=False):return _map(product[::-1] if reverse else product,tuple(a)+tuple(b)+tuple(c))
    yield from _map(invops,invmap)
    for k in range(1,n):
        b=_word(d,start+k)
        yield from mulxor(b,y,temp)
        for j in range(2*k+1,n):yield from mulxor(temp,_word(d,start+j-k),_word(d,start+j))
        yield from mulxor(b,y,temp,True)
    for k in range(n-1,0,-1):
        b=_word(d,start+k)
        yield from mulxor(b,y,temp)
        for j in range(2*k,n):yield from mulxor(temp,_word(d,start+j-k),_word(d,start+j))
        yield from mulxor(b,y,temp,True)
    yield from _map(invops[::-1],invmap)

def scaled_counts(data_words,d,start=0):
    n=data_words-start;_,invops=inverse_compute(d)
    # Product count includes temp materialization/restoration each k.
    p=4*(n-1)+sum(max(0,n-2*k-1)+max(0,n-2*k) for k in range(1,n))
    template=product_template(d)
    from collections import Counter
    counts=Counter(o for o,q,b,h in invops);mult=Counter(o for o,q,b,h in template)
    return dict(width=scaled_gate_width(data_words,d),field_products=p,
      gates={o:2*counts.get(o,0)+p*mult.get(o,0) for o in sorted(set(counts)|set(mult))})

def fixed_generic_counts(n,d):
    from collections import Counter
    gates=Counter();products=0
    for start in range(0,n,2):
        r=scaled_counts(n,d,start);gates.update(r['gates']);products+=r['field_products']
    # Uncompute by reversing the exact full transcript gate stream.
    return dict(width=scaled_gate_width(n,d),field_products=products,gates=dict(gates),compute_uncompute_gates={k:2*v for k,v in gates.items()},scope='fixed even-index syndrome transcript only, no root phase oracle')

def unit_counts(n,d):
    from collections import Counter
    plan=unit_reciprocal_plan(n);ops=Counter(q[0] for q in plan);P=Counter(o for o,*_ in product_template(d))
    sq=[mul(1<<i,1<<i,d) for i in range(d)];s=sum(c.bit_count() for c in sq)
    return dict(width=n*d,abstract_ops=dict(ops),gates=dict(CX=ops['MUL_XOR']*P['CX']+ops['SQR_XOR']*s,CCX=ops['MUL_XOR']*P['CCX']))

def simulate_basis(x,gates):
    for op,q in gates:
        if op=='CX':c,t=q;x^=((x>>c)&1)<<t
        elif op=='CCX':a,b,t=q;x^=(((x>>a)&(x>>b))&1)<<t
        elif op=='SWAP':a,b=q;x^=(((x>>a)^(x>>b))&1)*((1<<a)|(1<<b))
        else:raise ValueError(op)
    return x
