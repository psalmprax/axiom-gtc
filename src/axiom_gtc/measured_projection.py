"""Reversible measured row-space projection of commuting bilinear updates.

Input is a certified terminal schedule of affine basis transitions in formal
input/product coordinates. A discarded row is measured in X and its outcome
is folded into the original terminal measurement basis. Future product and
survivor phases are corrected; no measurement is treated as a zero-cost
discard of unknown data. The caller must certify the source factorization.
"""
from __future__ import annotations
from .fixed_affine_quotient import _linear, _phase, _transvection, _gate
from .affine_quotient import indices

def _span(rows):
    out={}
    for i,x in enumerate(rows):
        c=1<<i
        while x:
            k=x.bit_length()-1
            if k not in out:out[k]=(x,c);break
            y,z=out[k];x^=y;c^=z
    return out

def _rep(x,b):
    c=0
    while x:
        k=x.bit_length()-1
        if k not in b:raise ValueError('unavailable row')
        y,z=b[k];x^=y;c^=z
    return c

def _xor(xs):
    a=0
    for x in xs:a^=x
    return a

def compile_measured_projection(n, constant_index, product_offset, schedule, first_bit):
    """Compile on n input wires (all other physical wires initially zero).

    Measured output records contain original logical wire and destination
    bit; arbitrary distinct original bit IDs are supported. Temporary bit
    IDs must not alias any caller register or source outcome.
    """
    C=1<<constant_index;B=product_offset
    terms=[tuple(int(s,16) if isinstance(s,str) else s for s in t) for t in schedule['terms']]
    rows=[int(s,16) if isinstance(s,str) else s for s in schedule['linear_outputs']]
    sv=schedule['source_survivors'];ms=schedule['source_measurements']
    W=schedule['peak'];N=len(rows)
    if W<=n or len(sv)+len(ms)!=N or set(sv)|{q for q,b in ms}!=set(range(N)):
        raise ValueError('invalid measured output interface')
    if first_bit<=max(b for q,b in ms):raise ValueError('temporary bit collision')
    ops=[];trace=[];active=[1<<i for i in range(n)]
    y=rows.copy();norm=lambda x:x&~C
    phase_terms=[set() for _ in terms];final_phases={q:set() for q in sv}
    obits={q:set() for q,b in ms};next_bit=first_bit
    drops=[]
    def parity_mask(bits):
        if not bits:return None
        if len(bits)==1:return next(iter(bits))
        tmp=first_bit+len(ms)+2*len(terms)+2
        ops.append(_gate('BIT_STORE0',bit=tmp))
        ops.extend(_gate('BIT_INVERT',bit=tmp,guard=b) for b in sorted(bits))
        return tmp
    def phase_row(mask, const, cb):
        if mask:ops.extend(_gate('Z',i,guard=cb) for i in indices(mask))
        if const:ops.append(_gate('NEG',guard=cb))
    # Extra uniform outcomes make the recovered original measurement bit
    # vector uniformly distributed even when discard rows are redundant.
    for q,b in ms:
        z=next_bit;next_bit+=1
        ops.append(_gate('HMR',n,bit=z));obits[q].add(z)
        phase_row(rows[q]&~C,bool(rows[q]&C),z)
        for k,(_,_,v) in enumerate(terms):
            if v>>q&1:phase_terms[k].add(z)
    def change(to):
        nonlocal active
        b=_span(active)
        if len(to)!=len(active) or len(b)!=len(active):raise ValueError('non-basis frame')
        mat=[_rep(x,b) for x in to]
        ops.extend(_linear(mat,len(active)));active=to.copy()
    def measure(keep, expressions, start):
        nonlocal active,next_bit
        if len(expressions)!=len(active)-keep:raise ValueError('measurement schedule mismatch')
        for s,l in enumerate(expressions,keep):
            if _xor(norm(y[q]) for q in indices(l))!=active[s]:raise ValueError('incorrect discard row')
            z=next_bit;next_bit+=1
            ops.append(_gate('HMR',s,bit=z))
            if _xor(y[q]&C for q in indices(l)):ops.append(_gate('NEG',guard=z))
            for q in indices(l):
                if q in obits:obits[q].add(z)
                else:final_phases[q].add(z)
            for k in range(start,len(terms)):
                if (l&terms[k][2]).bit_count()%2:phase_terms[k].add(z)
            drops.append({'term':start,'wire':s,'bit':z,'full_output_row':hex(l)})
        active=active[:keep]
    for k,((a,b,v),r) in enumerate(zip(terms,schedule['records'])):
        if r['index']!=k:raise ValueError('misordered schedule')
        got=lambda key:[int(x,16) if isinstance(x,str) else x for x in r[key]]
        need,prep,want,post=map(got,('need','prep','want','post'))
        t=int(r['target'],16);tag=1<<(B+k)
        start=len(ops);change(prep);measure(len(need),got('premeasure_rows'),k)
        b0=_span(active);aa=_rep(norm(a),b0);bb=_rep(norm(b),b0)
        cb=parity_mask(phase_terms[k])
        if cb is not None:ops.extend(_phase([aa,bb],[bool(a&C),bool(b&C)],cb))
        if t:
            te=t^tag
            if not r['target_reused']:
                slot=len(active)
                if slot>=W:raise ValueError('target scratch exceeds width')
                ops.extend(_gate('CX',i,slot) for i in indices(_rep(te,b0)))
                active.append(te)
            else:
                slot=len(active)-1
                if active[slot]!=te:raise ValueError('wrong target basis')
            ops.extend(_transvection(aa,bb,bool(a&C),bool(b&C),1<<slot))
            active[slot]=t
        if len(active)>W:raise ValueError('declared width exceeded')
        for q in indices(v):y[q]^=tag
        change(post);measure(len(want),got('postmeasure_rows'),k+1)
        if active!=want:raise ValueError('incorrect output frame')
        trace.append({'index':k,'start':start,'end':len(ops),'active':len(active)})
    change([norm(y[q]) for q in sv])
    for i,q in enumerate(sv):
        if y[q]&C:ops.append(_gate('X',i))
        cb=parity_mask(final_phases[q])
        if cb is not None:ops.append(_gate('Z',i,guard=cb))
    for q,b in ms:
        ops.append(_gate('BIT_STORE0',bit=b))
        ops.extend(_gate('BIT_INVERT',bit=b,guard=z) for z in sorted(obits[q]))
    if next_bit>first_bit+len(ms)+2*len(terms)+2:raise ValueError('temporary bit allocation overflow')
    return {'operations':ops,'width':W,'input_width':n,'output_width':len(sv),
            'drops':drops,'trace':trace,'measurement_outcome_basis':{b:sorted(obits[q]) for q,b in ms},
            'phase_receipt':{'initial_uniform_outcomes':len(ms),'discard_measurements':len(drops)},
            'source_toffoli_terms':len(terms),'compiled_toffoli':sum(o[0] in ('CCX','CCZ','CSWAP') for o in ops)}
