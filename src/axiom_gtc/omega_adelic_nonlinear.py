"""Experimental trace definition discovery; bounded nonlinear projection proposals."""
def discover(events,clean,checkpoints,live,initial_depth=0,cap=40):
    vals={};seq=0;opaque={};depth=initial_depth;out={}
    def atom():
        nonlocal seq
        seq+=1;return frozenset({1<<seq})
    def val(q):
        if q not in vals:vals[q]=atom()
        return vals[q]
    def add(a,b):
        r=a^b
        if len(r)<=cap:return r
        return hidden('xor',a,b)
    def hidden(op,a,b):
        k=op,frozenset((a,b))
        if k not in opaque:opaque[k]=atom()
        return opaque[k]
    def mul(a,b,hide=True):
        if not a or not b:return frozenset()
        if a==b:return a
        if len(a)*len(b)>cap*2:return hidden('mul',a,b) if hide else None
        r=set()
        for x in a:
            for y in b:
                z=x|y
                if z in r:r.remove(z)
                else:r.add(z)
        if len(r)>cap:return hidden('mul',a,b) if hide else None
        return frozenset(r)
    recent={}
    for i,(o,qs,b,c) in enumerate(events):
        for q in clean.get(i,()):vals[q]=frozenset()
        if i in checkpoints and depth==0:
            # Recently touched data + live scratch, exact pair products; a target
            # can be a pair product XOR another physical wire. No projected controls.
            controls=sorted(q for q in vals if q<840 and recent.get(q,-999999)>i-400)[-80:]+sorted(live[i])
            controls=list(dict.fromkeys(controls));lookup={}
            for q in controls:lookup.setdefault(val(q),[]).append(q)
            candidates={}
            for j,a in enumerate(controls):
                for b in controls[j+1:]:
                    x=mul(val(a),val(b),False)
                    if not x or x in (val(a),val(b)):continue
                    for q in live[i]:
                        if q in (a,b) or q in candidates or q<840:continue
                        d=val(q)^x
                        if not d:candidates[q]=[[a,b]];continue
                        c=next((v for v in lookup.get(d,()) if v not in (q,a,b)),None)
                        if c is not None:candidates[q]=[[a,b],[c]]
            # Select an acyclic independent set whose controls are never projected.
            selected={};used=set()
            for q,terms in sorted(candidates.items(),key=lambda x:(len(x[1]),x[0])):
                cs={x for t in terms for x in t}
                if q not in used and not cs&set(selected):selected[q]=terms;used|=cs
            # A second grammar fits XORs of up to 16 linear/quadratic terms.
            # Only data controls and already independent scratch pivots are
            # used, so projected variables cannot occur on right-hand sides.
            basis={};terms=[]
            def reduce(v,tag=0):
                r=set(v)
                while r:
                    h=max(r)
                    if h not in basis:break
                    x,y=basis[h];r^=x;tag^=y
                return r,tag
            def insert(v,term):
                r,tag=reduce(v,1<<len(terms))
                if r:
                    basis[max(r)]=(r,tag);terms.append(term)
            data=[q for q in sorted(vals) if q<840]
            for q in data:insert(val(q),[q])
            recent_data=sorted(data,key=lambda q:recent.get(q,-999999),reverse=True)[:32]
            for j,a in enumerate(recent_data):
                for b in recent_data[j+1:]:
                    x=mul(val(a),val(b),False)
                    if x:insert(x,[a,b])
            for q in sorted(live[i]):
                if q in selected:continue
                rem,tag=reduce(val(q))
                ts=[terms[j] for j in range(len(terms)) if tag>>j&1]
                cs={x for t in ts for x in t}
                if not rem and q not in used and 1<=len(ts)<=16 and any(len(t)==2 for t in ts) and not cs&set(selected):
                    selected[q]=ts;used|=cs
                else:
                    insert(val(q),[q])
            out[i]=selected
        for q in qs:recent[q]=i
        base=o&127
        if o==129:depth+=1;continue
        if o==1:depth-=1;continue
        guarded=bool(depth or o&128)
        if base==80:vals[qs[0]]=atom() if guarded else frozenset()
        elif base in (17,33,49):
            q=qs[-1];delta=atom() if guarded else frozenset({0}) if base==17 else val(qs[0]) if base==33 else mul(val(qs[0]),val(qs[1]));vals[q]=add(val(q),delta)
        elif base in (34,50):
            a,b=qs[-2:]
            if guarded or base==50:
                d=atom();vals[a]=add(val(a),d);vals[b]=add(val(b),d)
            else:vals[a],vals[b]=val(b),val(a)
    return out
