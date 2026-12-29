"""Dynamic affine-residence phase network with explicit resource frontier.

Keep one reversible basis throughout a diagonal phase law rather than
closing each pivot tour. Row t ^= row c maps pending parity coordinate
coefficient c ^= coefficient t. Emit a requested phase whenever its
original parity is resident in a physical row, including intermediate
row updates. At the end restore original register order with exact linear
reconciliation. Every circuit is independently checked symbolically.
"""
from .affine_phase_network import _bits,_coord_solver,_terminal
from .intrinsic_phase_rank import stream_phase_signature
from .r38_phase_portfolio import _cost
from .r39_phase_chart import _continuous_cost,synthesize_continuous_chart

def _route(n,phases,seed,mode):
    rows=[1<<i for i in range(n)];pending=dict(phases);out=[];ready=[0]*n
    def cx(c,t):
        rows[t]^=rows[c];out.append(('CX',c,t));d=max(ready[c],ready[t])+1;ready[c]=ready[t]=d
    def emit(t):
        m=rows[t]
        if m in pending:out.append(('R',0,1<<t,pending.pop(m)));ready[t]+=1
    # A seed is a chart only; no phase may be emitted until it is complete.
    for op,c,t in seed:
        if op!='CX' or type(c) is not int or type(t) is not int or c==t or not 0<=c<n or not 0<=t<n:raise ValueError('seed chart')
        cx(c,t)
    for i in range(n):emit(i)
    solve=_coord_solver(rows);coords={m:solve(m) for m in pending}
    while pending:
        b=[0]*n
        for j,m in enumerate(coords.values()):
            for i in _bits(m):b[i]|=1<<j
        counts=[v.bit_count() for v in b]
        nearest=sorted(coords,key=lambda m:(coords[m].bit_count(),m))[:12]
        best=None
        for m in nearest:
            mask=coords[m];support=tuple(_bits(mask));steps=len(support)-1
            if steps<1:raise ArithmeticError('resident phase not emitted')
            for t in support:
                cs=tuple(c for c in support if c!=t)
                gain=sum(2*(b[c]&b[t]).bit_count()-counts[t] for c in cs)
                hits=sum((rows[t]^rows[c]) in pending for c in cs)
                delta=m.bit_count()-rows[t].bit_count()
                end=max(ready[t]+steps,max(ready[c]+1 for c in cs))
                if mode=='near':key=(steps,-gain,-hits,delta,end,m,t)
                elif mode=='amortized':key=(8*steps-gain,steps,delta,-hits,end,m,t)
                elif mode=='balanced':key=(8*steps-2*gain+2*delta,-hits,steps,end,m,t)
                elif mode=='terminal':key=(8*steps-gain+4*delta,-hits,steps,end,m,t)
                else:key=(end+steps,-hits,steps,-gain,delta,m,t)
                if best is None or key<best[0]:best=key,m,t,cs
        _,m,t,cs=best;remaining=set(cs);change=sum(1<<c for c in cs)
        while remaining:
            c=min(remaining,key=lambda c:(0 if (rows[t]^rows[c]) in pending else 1,ready[c],-(2*(b[c]&b[t]).bit_count()-counts[t]),c))
            remaining.remove(c);cx(c,t);emit(t)
        if rows[t]!=m or m in pending:raise ArithmeticError('target parity failed')
        coords={x:(v^change if v>>t&1 else v) for x,v in coords.items() if x in pending}
    # Several deterministic terminal coordinate orders, all exact.
    identity=tuple(1<<i for i in range(n));orders=(tuple(range(n)),tuple(range(n-1,-1,-1)),tuple(sorted(range(n),key=lambda i:(ready[i],i))),tuple(sorted(range(n),key=lambda i:(rows[i].bit_count(),i))))
    terminals={tuple(_terminal(rows,identity,order)) for order in orders}
    return tuple(tuple(out)+tuple(('CX',c,t) for c,t in suffix) for suffix in sorted(terminals))


def synthesize_dynamic_phase(n,program,*,baseline=None,seed_chart=(),continuous=False):
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    sig=stream_phase_signature(n,tuple(program))
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)) or len(sig.phases)>512:raise ValueError('diagonal law or bounded parity count')
    costfn=_continuous_cost if continuous else _cost
    if baseline is None:
        from .r39_phase_chart import synthesize_phase_chart
        r=(synthesize_continuous_chart if continuous else synthesize_phase_chart)(n,program)
        b=r['options']['r38_walk']['cost'];k=min((a for a,v in r['options'].items() if all(x<=y for x,y in zip(v['cost'],b))),key=lambda a:r['options'][a]['cost']);baseline=r['options'][k]['circuit']
    baseline=tuple(baseline)
    if stream_phase_signature(n,baseline)!=sig:raise ValueError('baseline symbolic signature')
    bc=costfn(n,baseline);options={'r39':dict(circuit=baseline,cost=bc)}
    seed_chart=tuple(seed_chart)
    if len(seed_chart)>128:raise ValueError('seed cap')
    for seed in [()]+([seed_chart] if seed_chart else []):
        for mode in ('near','amortized','balanced','terminal','depth'):
            for j,circuit in enumerate(_route(n,sig.phases,seed,mode)):
                cost=costfn(n,circuit);name=f'dynamic{len(seed)}-{mode}-{j}'
                if any(all(a<=b for a,b in zip(v['cost'],cost)) for v in options.values()):continue
                if stream_phase_signature(n,circuit)!=sig:raise ArithmeticError('independent dynamic phase law')
                options[name]=dict(circuit=circuit,cost=cost)
    eligible=[k for k,v in options.items() if all(a<=b for a,b in zip(v['cost'],bc))]
    selected=min(eligible,key=lambda k:options[k]['cost'])
    return dict(admitted=True,selected=selected,options=options,circuit=options[selected]['circuit'],cost=options[selected]['cost'])
