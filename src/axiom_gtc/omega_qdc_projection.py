"""Conservative affine-dependence discovery across nonlinear KMB traces.
Each distinct nonlinear toggle is represented by a fresh symbolic coordinate.
This can miss dependencies, never creates one. Data-first pivot selection.
"""
def dependencies(events,clean,checkpoints,live,initial_depth=0):
    vals={};seq=0;depth=initial_depth;result={}
    def atom():
        nonlocal seq
        seq+=1;return 1<<seq
    def val(q):
        if q not in vals:vals[q]=atom()
        return vals[q]
    touched=sorted({q for _,qs,_,_ in events for q in qs})
    for i,(o,qs,b,c) in enumerate(events):
        for q in clean.get(i,()):vals[q]=0
        if i in checkpoints and depth==0:
            basis={};rels={}
            # Prefer fixed data and independent scratch values over virtualizing
            # a physical data wire. Never use a dependent scratch pivot.
            for q in [q for q in touched if q<840]+sorted(live[i]):
                v=val(q);tag=0
                while v:
                    k=v.bit_length()-1
                    if k not in basis:basis[k]=(v,tag^(1<<q));break
                    x,y=basis[k];v^=x;tag^=y
                else:
                    if q>=840:rels[q]=[k for k in range(tag.bit_length()) if tag>>k&1]
            result[i]=rels
        base=o&127
        if o==129:depth+=1;continue
        if o==1:depth-=1;continue
        guarded=bool(depth or o&128)
        if base==80:
            vals[qs[0]]=atom() if guarded else 0
        elif base in (17,33,49):
            q=qs[-1];delta=atom() if guarded or base==49 else 1 if base==17 else val(qs[0]);vals[q]=val(q)^delta
        elif base in (34,50):
            a,b=qs[-2:]
            if guarded or base==50:
                d=atom();vals[a]=val(a)^d;vals[b]=val(b)^d
            else:vals[a],vals[b]=val(b),val(a)
    return result
