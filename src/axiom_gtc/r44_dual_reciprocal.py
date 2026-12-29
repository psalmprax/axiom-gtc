"""Finite-ring dual channel: reciprocal as a composition of odd power maps.

For unit U in GF(2^d)[z]/(z^n), U^(2^k)=1 for 2^k>=n.
Product (1+2^(2^j)) = 2^(2^m)-1. Composition of U->U*U^(2^r)
for r=1,2,4,...<k yields U^-1. During each map, a target coefficient j
depends solely on old indices <j. Cross-interval rectangles can be
evaluated/interpolated as polynomial products, after higher internal
dependencies and before lower source words are changed.
"""
from functools import lru_cache
from collections import Counter
from .r41_series_transcript import Field
from .r41_series_gates import _word
from .omega_tower_field import tensor,term_xor,linear_xor,mul
from .r41_inplace_field import _linear
from .r42_clean_inverse import clean_inverse,clean_inverse_scratch
from .r42_packed_bank import _mul,_swap

@lru_cache(None)
def field(d):return Field(d)

def exponents(n):
    k=(n-1).bit_length();r=1;out=[]
    while r<k:out.append(r);r*=2
    return tuple(out)

def _pairs(q,ia,ib,la,lb,lo,hi):
    return sum(max(0,min(lb,hi-q*i)-max(la,lo-q*i)) for i in range(ia,ib))

@lru_cache(None)
def rect(q,ia,ib,la,lb,lo,hi,size,dual=True):
    # Trim edges with no contributing pairs.
    ia=max(ia,(lo-(lb-1)+q-1)//q);ib=min(ib,(hi-1-la)//q+1)
    if ia>=ib or la>=lb:return 0,()
    la=max(la,lo-q*(ib-1));lb=min(lb,hi-q*ia)
    if la>=lb:return 0,()
    pairs=_pairs(q,ia,ib,la,lb,lo,hi)
    if not pairs:return 0,()
    best=(pairs,(('D',q,ia,ib,la,lb,lo,hi),))
    points=q*(ib-ia-1)+lb-la
    if dual and points<=size and points<pairs:best=(points,(('E',q,ia,ib,la,lb,lo,hi),))
    # Disjoint rectangle partition, no pair double counted.
    if dual and ib-ia>1:
        m=(ia+ib)//2;a=rect(q,ia,m,la,lb,lo,hi,size,dual);b=rect(q,m,ib,la,lb,lo,hi,size,dual)
        if a[0]+b[0]<best[0]:best=(a[0]+b[0],a[1]+b[1])
    if dual and lb-la>1:
        m=(la+lb)//2;a=rect(q,ia,ib,la,m,lo,hi,size,dual);b=rect(q,ia,ib,m,lb,lo,hi,size,dual)
        if a[0]+b[0]<best[0]:best=(a[0]+b[0],a[1]+b[1])
    return best

@lru_cache(None)
def power_plan(n,q,size,dual=True):
    out=[]
    def visit(lo,hi):
        if hi-lo<2:return
        m=(lo+hi)//2
        visit(m,hi)
        out.extend(rect(q,max(1,lo),m,1,m,m,hi,size,dual)[1])
        out.extend(rect(q,1,lo,max(1,lo),m,m,hi,size,dual)[1])
        for i in range(max(1,lo),m):
            if m<=q*i<hi:out.append(('L',q,i,q*i))
        visit(lo,m)
    visit(0,n)
    return tuple(out)

@lru_cache(None)
def basis(d,points):
    """Lagrange coefficient vectors. O(points^2) exact field arithmetic."""
    f=field(d);poly=[1]
    for x in range(points):
        nxt=[0]*(len(poly)+1)
        for i,v in enumerate(poly):nxt[i]^=f.mul(v,x);nxt[i+1]^=v
        poly=nxt
    rows=[]
    for x in range(points):
        p=[0]*points;p[-1]=poly[-1]
        for j in range(points-2,-1,-1):p[j]=poly[j+1]^f.mul(p[j+1],x)
        assert f.mul(p[0],x)==poly[0]
        v=0
        for c in reversed(p):v=f.mul(v,x)^c
        assert v
        rows.append(tuple(f.mul(c,f.inv(v)) for c in p))
    return tuple(rows)

def apply_power(values,q,f,dual=True):
    a=list(values);assert a[0]==1
    for op,*v in power_plan(len(a),q,f.size,dual):
        if op=='L':q,i,j=v;a[j]^=f.power(a[i],q);continue
        q,ia,ib,la,lb,lo,hi=v
        if op=='D':
            for i in range(ia,ib):
                for l in range(la,lb):
                    j=q*i+l
                    if lo<=j<hi:a[j]^=f.mul(f.power(a[i],q),a[l])
        else:
            points=q*(ib-ia-1)+lb-la;offset=q*ia+la
            for x,row in enumerate(basis(f.d,points)):
                A=B=0
                for i in range(ia,ib):A^=f.mul(a[i],f.power(x,i-ia))
                for l in range(la,lb):B^=f.mul(a[l],f.power(x,l-la))
                v=f.mul(f.power(A,q),B)
                for j in range(max(lo,offset),min(hi,offset+points)):a[j]^=f.mul(v,row[j-offset])
    return a

def reciprocal(values,f,dual=True):
    c=values[0]
    if not c:raise ValueError('zero leading coefficient')
    a=[f.mul(x,f.inv(c)) for x in values]
    for r in exponents(len(a)):a=apply_power(a,1<<r,f,dual)
    return [f.mul(c,x) for x in a]

def plan_counts(n,d,dual=True):
    rects=Counter();evals=linear=0;direct=0
    for r in exponents(n):
        for op,*v in power_plan(n,1<<r,1<<d,dual):
            rects[op]+=1
            if op=='L':linear+=1;continue
            q,ia,ib,la,lb,lo,hi=v
            if op=='D':direct+=_pairs(q,ia,ib,la,lb,lo,hi)
            else:
                points=q*(ib-ia-1)+lb-la
                offset=q*ia+la;rows=basis(d,points)
                evals+=sum(any(row[j-offset] for j in range(max(lo,offset),min(hi,offset+points))) for row in rows)
    inv=sum(o=='CCX' for o,q in __import__('axiom_gtc.r42_clean_inverse',fromlist=['clean_inverse_gates']).clean_inverse_gates(d));rank=len(tensor(d))
    # Normalization and denormalization each scale n-1 words; each has
    # effective scalar copy, clean inverse compute+uncompute.
    norm=4*(n-1)*rank+4*d+4*inv
    return dict(direct_pairs=direct,evaluation_points=evals,linear_updates=linear,rectangles=dict(rects),normalization_CCX=norm,total_CCX=norm+(direct+evals)*(rank+2*d)+linear*d)

@lru_cache(None)
def _linear_cols(d,scale,q):
    f=field(d)
    return tuple(f.mul(scale,f.power(1<<j,q)) for j in range(d))

def _eval(d,words,start,x,q,target):
    f=field(d)
    for i,w in enumerate(words):
        cols=_linear_cols(d,f.power(x,q*i),q)
        yield from _linear(linear_xor(cols,_word(d,start+w),target))

def _projected_product(d,A,B,targets,coeffs):
    """One rank decomposition projected directly into dirty target words."""
    if len(targets)==d and tuple(coeffs)==(1,):
        yield from _mul(A,B,targets,d);return
    f=field(d)
    for u,v,c in tensor(d):
        output=sum(f.mul(c,z)<<(d*j) for j,z in enumerate(coeffs))
        if output:yield from _linear(term_xor(u,v,output,A,B,targets))

def _eval_update(n,d,start,q,ia,ib,la,lb,x,targets,coeffs,flag):
    base=n*d;A=tuple(range(base,base+d));B=tuple(range(base+d,base+2*d));M=tuple(range(base+2*d,base+3*d))
    laa=tuple(_eval(d,range(ia,ib),start,x,q,A))
    lbb=tuple(_eval(d,range(la,lb),start,x,1,B))
    yield from laa;yield from lbb
    copy=tuple(('CCX',(flag,i,j)) for i,j in zip(A,M));yield from copy
    yield from _projected_product(d,M,B,targets,coeffs)
    yield from copy[::-1];yield from lbb[::-1];yield from laa[::-1]

def _linear_update(n,d,start,q,i,j,flag):
    A=tuple(range(n*d,n*d+d));p=tuple(_eval(d,(i,),start,0,q,A))
    yield from p
    for x,y in zip(A,_word(d,start+j)):yield 'CCX',(flag,x,y)
    yield from p[::-1]

def power_gates(n,d,start,q,flag,dual=True):
    size=n-start;f=field(d)
    for op,*v in power_plan(size,q,f.size,dual):
        if op=='L':q,i,j=v;yield from _linear_update(n,d,start,q,i,j,flag);continue
        q,ia,ib,la,lb,lo,hi=v
        if op=='D':
            for i in range(ia,ib):
                for l in range(la,lb):
                    j=q*i+l
                    if lo<=j<hi:
                        yield from _eval_update(n,d,start,q,i,i+1,l,l+1,0,_word(d,start+j),(1,),flag)
        else:
            points=q*(ib-ia-1)+lb-la;offset=q*ia+la
            jl=max(lo,offset);jh=min(hi,offset+points)
            target=tuple(b for j in range(jl,jh) for b in _word(d,start+j))
            for x,row in enumerate(basis(d,points)):
                coeffs=tuple(row[j-offset] for j in range(jl,jh))
                if any(coeffs):yield from _eval_update(n,d,start,q,ia,ib,la,lb,x,target,coeffs,flag)

def _normalize(n,d,start,flag,reverse=False):
    base=n*d;eff=tuple(range(base,base+d));ci=tuple(range(base+d,base+2*d));tmp=tuple(range(base+2*d,base+3*d))
    c=_word(d,start)
    # e = c when selected, 1 otherwise. Selected c is promised nonzero.
    p=(('X',(eff[0],)),('CX',(flag,eff[0])))+tuple(('CCX',(flag,x,y)) for x,y in zip(c,eff))
    yield from p
    inv=tuple(clean_inverse(d,eff,ci,tmp[:clean_inverse_scratch(d)]));yield from inv
    a,b=(eff,ci) if reverse else (ci,eff)
    for j in range(start+1,n):
        x=_word(d,j);yield from _mul(x,a,tmp,d);yield from _swap(x,tmp);yield from _mul(x,b,tmp,d)
    yield from inv[::-1];yield from p[::-1]

def dual_reciprocal_gates(n,d,start,flag,dual=True):
    yield from _normalize(n,d,start,flag)
    for r in exponents(n-start):yield from power_gates(n,d,start,1<<r,flag,dual)
    yield from _normalize(n,d,start,flag,True)

@lru_cache(None)
def _eval_cx(d,length,x,q):
    f=field(d)
    return sum(c.bit_count() for i in range(length) for c in _linear_cols(d,f.power(x,q*i),q))

@lru_cache(None)
def _project_cx(d,coeffs):
    from .r41_series_gates import product_template
    if coeffs==(1,):return sum(o=='CX' for o,*_ in product_template(d))
    f=field(d);result=0
    for u,v,c in tensor(d):
        weight=sum(f.mul(c,z).bit_count() for z in coeffs)
        if weight:result+=2*(u.bit_count()+v.bit_count()+weight-3)
    return result

@lru_cache(None)
def gate_counts(n,d,dual=True):
    from .r41_series_gates import product_template
    from .r42_clean_inverse import clean_inverse_gates
    # normalization both directions: four product gates per coefficient,
    # two swaps, four clean inverse calls, effective scalar copy/reset.
    P=Counter(o for o,*_ in product_template(d));I=Counter(o for o,q in clean_inverse_gates(d));c=Counter()
    c.update({o:4*(n-1)*v for o,v in P.items()})
    c.update({o:4*v for o,v in I.items()})
    c['SWAP']+=2*d*(n-1);c['CCX']+=4*d;c['CX']+=4;c['X']+=4
    for r in exponents(n):
        for op,*v in power_plan(n,1<<r,1<<d,dual):
            if op=='L':q,i,j=v;c['CX']+=2*_eval_cx(d,1,0,q);c['CCX']+=d;continue
            q,ia,ib,la,lb,lo,hi=v
            if op=='D':
                pairs=_pairs(q,ia,ib,la,lb,lo,hi)
                c['CCX']+=pairs*(len(tensor(d))+2*d)
                c['CX']+=pairs*(2*(_eval_cx(d,1,0,q)+_eval_cx(d,1,0,1))+_project_cx(d,(1,)))
            else:
                points=q*(ib-ia-1)+lb-la;offset=q*ia+la
                for x,row in enumerate(basis(d,points)):
                    coeffs=tuple(row[j-offset] for j in range(max(lo,offset),min(hi,offset+points)))
                    if any(coeffs):
                        c['CCX']+=len(tensor(d))+2*d
                        c['CX']+=2*(_eval_cx(d,ib-ia,x,q)+_eval_cx(d,lb-la,x,1))+_project_cx(d,coeffs)
    return dict(+c)

@lru_cache(None)
def _word_linear(d,v):
    from .omega_tower_field import linear_ops
    return tuple(_linear(linear_ops([mul(1<<j,v,d) for j in range(d)],tuple(range(d)))))

def _chart_gates(d,targets,ops):
    for op,i,j,v in ops:
        a=targets[i];b=targets[j]
        if op=='SWAP':yield from _swap(a,b)
        elif op=='SCALE':
            for o,q in _word_linear(d,v):yield o,tuple(a[z] for z in q)
        else:yield from _linear(linear_xor(_linear_cols(d,v,1),b,a))

@lru_cache(None)
def target_chart(d,columns):
    """Choose an output basis spanning interpolation projections.
    Gaussian elimination records invertible field row operations.
    Keep the identity chart unless CNOT count improves.
    """
    if not columns:return (),columns
    f=field(d);W=len(columns[0]);L=len(columns)
    direct=sum(_project_cx(d,c) for c in columns if any(c))
    best=(direct,(),columns)
    if W<2:return best[1:]
    # A few deterministic pivot orders. Zero columns never chosen.
    orders=(tuple(range(L)),tuple(range(L-1,-1,-1)),tuple(sorted(range(L),key=lambda j:sum(bool(x) for x in columns[j]))))
    for order in orders:
        a=[list(c) for c in columns];ops=[];piv=[]
        for i in range(W):
            j=next((j for j in order if j not in piv and any(a[j][i:])),None)
            if j is None:break
            piv.append(j);r=next(r for r in range(i,W) if a[j][r])
            if r!=i:
                for c in a:c[i],c[r]=c[r],c[i]
                ops.append(('SWAP',i,r,0))
            c=f.inv(a[j][i])
            if c!=1:
                for v in a:v[i]=f.mul(v[i],c)
                ops.append(('SCALE',i,i,c))
            for r in range(W):
                if r==i or not a[j][r]:continue
                c=a[j][r]
                for v in a:v[r]^=f.mul(c,v[i])
                ops.append(('XOR',r,i,c))
        if len(piv)!=W:continue
        cols=tuple(tuple(v) for v in a)
        # CNOT equivalent cost, charge swap as 3 CX.
        overhead=0
        for op,i,j,v in ops:
            if op=='SWAP':overhead+=3*d
            elif op=='SCALE':overhead+=sum(3 if o=='SWAP' else 1 for o,q in _word_linear(d,v))
            else:overhead+=sum(c.bit_count() for c in _linear_cols(d,v,1))
        cost=2*overhead+sum(_project_cx(d,c) for c in cols if any(c))
        if cost<best[0]:best=(cost,tuple(ops),cols)
    return best[1:]

@lru_cache(None)
def rect_chart(d,points,start,end):
    return target_chart(d,tuple(tuple(row[j] for j in range(start,end)) for row in basis(d,points)))

def charted_power_gates(n,d,start,q,flag):
    f=field(d)
    for op,*v in power_plan(n-start,q,f.size,True):
        if op=='L':q,i,j=v;yield from _linear_update(n,d,start,q,i,j,flag);continue
        q,ia,ib,la,lb,lo,hi=v
        if op=='D':
            for i in range(ia,ib):
                for l in range(la,lb):
                    j=q*i+l
                    if lo<=j<hi:yield from _eval_update(n,d,start,q,i,i+1,l,l+1,0,_word(d,start+j),(1,),flag)
        else:
            points=q*(ib-ia-1)+lb-la;offset=q*ia+la;jl=max(lo,offset);jh=min(hi,offset+points)
            target_words=tuple(_word(d,start+j) for j in range(jl,jh));target=tuple(b for w in target_words for b in w)
            ops,cols=rect_chart(d,points,jl-offset,jh-offset)
            c=tuple(_chart_gates(d,target_words,ops));yield from c
            for x,coeffs in enumerate(cols):
                if any(coeffs):yield from _eval_update(n,d,start,q,ia,ib,la,lb,x,target,coeffs,flag)
            yield from c[::-1]

def charted_reciprocal_gates(n,d,start,flag):
    yield from _normalize(n,d,start,flag)
    for r in exponents(n-start):yield from charted_power_gates(n,d,start,1<<r,flag)
    yield from _normalize(n,d,start,flag,True)

@lru_cache(None)
def charted_counts(n,d):
    c=Counter(gate_counts(n,d))
    for r in exponents(n):
        for op,*v in power_plan(n,1<<r,1<<d,True):
            if op!='E':continue
            q,ia,ib,la,lb,lo,hi=v;points=q*(ib-ia-1)+lb-la;offset=q*ia+la
            jl=max(lo,offset);jh=min(hi,offset+points)
            ops,cols=rect_chart(d,points,jl-offset,jh-offset)
            old=[tuple(row[j-offset] for j in range(jl,jh)) for row in basis(d,points)]
            c['CX']+=sum(_project_cx(d,x) for x in cols if any(x))-sum(_project_cx(d,x) for x in old if any(x))
            for o,_ in _chart_gates(d,tuple(_word(d,j) for j in range(jl,jh)),ops):c[o]+=2
    return dict(+c)

@lru_cache(None)
def rolled_projection_cx(d,coeffs):
    from .r44_rolling_tensor import selected_template,base_order,rolling_plan
    if tuple(coeffs)==(1,):return sum(o=='CX' for o,*_ in selected_template(d))
    f=field(d);T=tuple((u,v,sum(f.mul(c,z)<<(d*j) for j,z in enumerate(coeffs))) for u,v,c in tensor(d))
    return rolling_plan(T,base_order(d))[2]

@lru_cache(None)
def rolled_rect_chart(d,points,start,end):
    raw=tuple(tuple(row[j] for j in range(start,end)) for row in basis(d,points))
    ops,cols=rect_chart(d,points,start,end)
    base=sum(rolled_projection_cx(d,c) for c in raw if any(c))
    alt=sum(rolled_projection_cx(d,c) for c in cols if any(c))
    for op,q in _chart_gates(d,tuple(_word(d,j) for j in range(end-start)),ops):alt+=6 if op=='SWAP' else 2
    return (ops,cols) if alt<base else ((),raw)

@lru_cache(None)
def rolled_counts(n,d):
    from .r44_rolling_tensor import selected_template
    from .r41_series_gates import product_template
    c=Counter(gate_counts(n,d))
    c['CX']+=4*(n-1)*(sum(o=='CX' for o,*_ in selected_template(d))-sum(o=='CX' for o,*_ in product_template(d)))
    for r in exponents(n):
        for op,*v in power_plan(n,1<<r,1<<d,True):
            if op=='L':continue
            q,ia,ib,la,lb,lo,hi=v
            if op=='D':
                c['CX']+=_pairs(q,ia,ib,la,lb,lo,hi)*(rolled_projection_cx(d,(1,))-_project_cx(d,(1,)))
            else:
                points=q*(ib-ia-1)+lb-la;offset=q*ia+la;jl=max(lo,offset);jh=min(hi,offset+points)
                ops,cols=rolled_rect_chart(d,points,jl-offset,jh-offset)
                old=[tuple(row[j-offset] for j in range(jl,jh)) for row in basis(d,points)]
                c['CX']+=sum(rolled_projection_cx(d,x) for x in cols if any(x))-sum(_project_cx(d,x) for x in old if any(x))
                for o,_ in _chart_gates(d,tuple(_word(d,j) for j in range(jl,jh)),ops):c[o]+=2
    return dict(+c)
