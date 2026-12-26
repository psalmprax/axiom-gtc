"""Bounded focused constructive proof engine with proof-producing forward saturation.

Every attempted goal-state and each derived fact costs one expansion unit.
No oracle, neural checkpoint, persistent memory, or expected label is used.
The returned explicit term is independently checked before acceptance.
"""
from functools import lru_cache
import stem_theorem_search as t
import stem_independent_panel as ind
I,A,O,F=t.I,t.A,t.O,t.FALSE

class Exhausted(Exception):pass

def focused_forward(goal,cap=128,*,max_context=28,max_depth=35,case_first=True,case_rank=None):
    if type(cap) is not int or cap<1:raise ValueError("invalid expansion budget")
    ind.formula(goal)
    cost=0;derived=0;hits=0;states=0;cache={};dead=set()
    def charge(kind):
        nonlocal cost,derived,states
        if cost>=cap:raise Exhausted
        cost+=1
        if kind=="fact":derived+=1
        else:states+=1

    def go(ctx,g,depth,path):
        nonlocal hits
        if depth<0 or len(ctx)>max_context:return None
        ck=(ctx,g)
        pk=(frozenset(ctx),g)
        if pk in path or (pk,depth) in dead:return None
        charge("state")
        if ck in cache:hits+=1;return cache[ck]
        path=path|{pk}
        def prove(p):
            if p is not None:cache[ck]=p
            return p
        def sub(cx,gx):return go(cx,gx,depth-1,path)
        pos={}
        for i,h in enumerate(ctx):pos.setdefault(h,i)
        if g in pos:return prove(("h",pos[g]))
        if F in pos:return prove(("absurd",g,("h",pos[F])))
        if isinstance(g,tuple) and g[0]=="I":
            p=sub(ctx+(g[1],),g[2]);return prove(("lam",g[1],p) if p is not None else None)
        if isinstance(g,tuple) and g[0]=="A":
            a=sub(ctx,g[1]);b=sub(ctx,g[2]) if a is not None else None
            return prove(("pair",a,b) if b is not None else None)

        # Saturate exact facts using stable index order. Each admitted new
        # premise generates a let-bound proof and consumes a budget unit.
        expanded=list(ctx);lets=[]
        def append(h,p):
            if h in pos or len(expanded)>=max_context:return False
            charge("fact");pos[h]=len(expanded);expanded.append(h);lets.append(p)
            return True
        def wrap(p):
            if p is None:return None
            for witness in reversed(lets):p=("let",witness,p)
            return p
        def immediate():
            if g in pos:return ("h",pos[g])
            if F in pos:return ("absurd",g,("h",pos[F]))
            if isinstance(g,tuple) and g[0]=="O":
                if g[1] in pos:return ("inl",("h",pos[g[1]]),g[2])
                if g[2] in pos:return ("inr",g[1],("h",pos[g[2]]))
            return None
        p=immediate()
        if p is not None:return prove(p)
        changed=True
        while changed:
            changed=False
            for i,h in enumerate(expanded):
                if not isinstance(h,tuple):continue
                if h[0]=="A":
                    for j,op in ((1,"fst"),(2,"snd")):
                        if append(h[j],(op,("h",i))):
                            changed=True;p=immediate()
                            if p is not None:return prove(wrap(p))
                elif h[0]=="I" and h[1] in pos:
                    if append(h[2],("app",("h",i),("h",pos[h[1]]))):
                        changed=True;p=immediate()
                        if p is not None:return prove(wrap(p))
            if len(expanded)>=max_context:break
        cx=tuple(expanded)
        # Exact positive memoization. Both branches of a case must type-check.
        def cases():
            actions=[("cases",i) for i,h in enumerate(cx) if isinstance(h,tuple) and h[0]=="O" and (h[1] not in pos or h[2] not in pos)]
            if case_rank is not None and len(actions)>1 and len(cx)<=t.MAX_CONTEXT:
                ordered=list(case_rank(cx,g,actions))
                if sorted(ordered)!=sorted(actions):raise ValueError("case ranker changed legal actions")
                actions=ordered
            for _,i in actions:
                h=cx[i];p=sub(cx+(h[1],),g)
                v=sub(cx+(h[2],),g) if p is not None else None
                if v is not None:return ("case",("h",i),p,v)
            return None
        # The two fixed ordering variants differ only in branch scheduling.
        if case_first:
            p=cases()
            if p is not None:return prove(wrap(p))
        for i,h in enumerate(cx):
            if isinstance(h,tuple) and h[0]=="I" and h[2]==g:
                p=sub(cx,h[1])
                if p is not None:return prove(wrap(("app",("h",i),p)))
        if isinstance(g,tuple) and g[0]=="O":
            p=sub(cx,g[1])
            if p is not None:return prove(wrap(("inl",p,g[2])))
            p=sub(cx,g[2])
            if p is not None:return prove(wrap(("inr",g[1],p)))
        for i,h in enumerate(cx):
            if isinstance(h,tuple) and h[0]=="I" and h[2] not in pos and h[2]!=g:
                p=sub(cx,h[1])
                if p is not None:
                    v=sub(cx+(h[2],),g)
                    if v is not None:return prove(wrap(("let",("app",("h",i),p),v)))
        if not case_first:
            p=cases()
            if p is not None:return prove(wrap(p))
        # Bounded negative search memo is only a pruning heuristic, not a
        # disproof: different call paths may have blocked distinct branches.
        dead.add((pk,depth))
        return None
    try:p=go((),goal,max_depth,set())
    except Exhausted:p=None
    if p is not None and not ind.check_proof(goal,p):raise ValueError("independent certificate mismatch")
    return p,{"nodes":cost,"states":states,"derived_facts":derived,"memo_hits":hits}
