"""Frozen hand-authored constructive STEM proof panel and independent evaluator."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from pathlib import Path

from stem_independent_author import I,A,O,N,F,P,Q,R,S,tuple_tree
D=Path(__file__).parent
PANEL=D/"data/stem_independent_panel.json"
PANEL_SHA256="da1a53b6e6103d8ae7cb42ad7396c6c144c4439ae62e86372796521029c6dcd3"
ATOMS=(P,Q,R,S)


def require(ok,message):
    if not ok:raise ValueError(message)


def load_panel():
    raw=PANEL.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PANEL_SHA256,"frozen independent panel hash mismatch")
    rows=json.loads(raw)["rows"]
    for row in rows:
        row["formula"]=tuple_tree(row["formula"])
        if row["expected"]:
            row["certificate"]=tuple_tree(row["certificate"])
    return tuple(rows)


def unseen_panel():
    audit=D/"stem_independent_overlap.json"
    raw=audit.read_bytes()
    require(hashlib.sha256(raw).hexdigest()=="c284d7e5a167ea72bae67affe1fe7dd2e72ec5cdc55f0440c88a568c2949e97f","frozen overlap audit hash mismatch")
    ids=set(json.loads(raw)["unseen_ids"])
    rows=tuple(row for row in load_panel() if row["id"] in ids)
    require(len(rows)==len(ids)==54,"independent unseen subset mismatch")
    return rows


def formula(f):
    if isinstance(f,str):
        require(f in (*ATOMS,F),"unknown atom")
    else:
        require(type(f) is tuple and len(f)==3 and f[0] in ("I","A","O"),"malformed formula")
        formula(f[1]);formula(f[2])
    return f


def infer_named(term,ctx=()):
    if isinstance(term,str):
        for name,ty in reversed(ctx):
            if name==term:return ty
        raise ValueError("unbound proof name")
    require(type(term) is tuple and term,"malformed certificate")
    op,*args=term
    if op=="lam":
        require(len(args)==3 and type(args[0]) is str,"bad lambda")
        name,ty,body=args
        return I(formula(ty),infer_named(body,ctx+((name,ty),)))
    if op=="app":
        require(len(args)==2,"bad apply arity")
        fn,arg=map(lambda x:infer_named(x,ctx),args)
        require(type(fn) is tuple and fn[0]=="I" and fn[1]==arg,"application type mismatch")
        return fn[2]
    if op=="pair":
        require(len(args)==2,"bad pair")
        return A(*(infer_named(a,ctx) for a in args))
    if op in ("fst","snd"):
        require(len(args)==1,"bad projection")
        f=infer_named(args[0],ctx)
        require(type(f) is tuple and f[0]=="A","projection of nonpair")
        return f[1 if op=="fst" else 2]
    if op=="inl":
        require(len(args)==2,"bad injection")
        return O(infer_named(args[0],ctx),formula(args[1]))
    if op=="inr":
        require(len(args)==2,"bad injection")
        return O(formula(args[0]),infer_named(args[1],ctx))
    if op=="case":
        require(len(args)==5 and type(args[1]) is str and type(args[3]) is str,"bad case")
        source=infer_named(args[0],ctx)
        require(type(source) is tuple and source[0]=="O","case on non-disjunction")
        a=infer_named(args[2],ctx+((args[1],source[1]),))
        b=infer_named(args[4],ctx+((args[3],source[2]),))
        require(a==b,"case branch mismatch")
        return a
    if op=="absurd":
        require(len(args)==2 and infer_named(args[1],ctx)==F,"false elimination mismatch")
        return formula(args[0])
    raise ValueError("unknown certificate operation")


def infer_index(term,ctx=()):
    """Independent strict de-Bruijn proof kernel for search-produced terms."""
    require(type(term) is tuple and term,"invalid proof term")
    op,*a=term
    if op=="h":
        require(len(a)==1 and type(a[0]) is int and 0<=a[0]<len(ctx),"unbound assumption")
        return ctx[a[0]]
    if op=="lam":
        require(len(a)==2,"lambda arity")
        return I(formula(a[0]),infer_index(a[1],ctx+(a[0],)))
    if op=="app":
        require(len(a)==2,"application arity")
        x,y=(infer_index(v,ctx) for v in a)
        require(type(x) is tuple and x[0]=="I" and x[1]==y,"application mismatch")
        return x[2]
    if op=="pair":
        require(len(a)==2,"pair arity")
        return A(*(infer_index(v,ctx) for v in a))
    if op in ("fst","snd"):
        require(len(a)==1,"projection arity")
        x=infer_index(a[0],ctx)
        require(type(x) is tuple and x[0]=="A","projection mismatch")
        return x[1 if op=="fst" else 2]
    if op=="inl":
        require(len(a)==2,"injection arity")
        return O(infer_index(a[0],ctx),formula(a[1]))
    if op=="inr":
        require(len(a)==2,"injection arity")
        return O(formula(a[0]),infer_index(a[1],ctx))
    if op=="let":
        require(len(a)==2,"let arity")
        return infer_index(a[1],ctx+(infer_index(a[0],ctx),))
    if op=="case":
        require(len(a)==3,"case arity")
        x=infer_index(a[0],ctx)
        require(type(x) is tuple and x[0]=="O","case mismatch")
        y=infer_index(a[1],ctx+(x[1],))
        z=infer_index(a[2],ctx+(x[2],))
        require(y==z,"case branch mismatch")
        return y
    if op=="absurd":
        require(len(a)==2 and infer_index(a[1],ctx)==F,"false elimination mismatch")
        return formula(a[0])
    raise ValueError("unknown proof operation")


def check_proof(f,t):
    try:return t is not None and infer_index(t)==f
    except (ValueError,TypeError,IndexError):return False


def verify_model(f,m):
    """Check arbitrary finite rooted reflexive-transitive monotone Kripke witness."""
    succ=tuple(tuple(s) for s in m["successors"])
    n=len(succ)
    require(1<=n<=8 and m["root"]==0 and set(succ[0])==set(range(n)),"model root")
    for w,s in enumerate(succ):
        require(w in s and set(s)<=set(range(n)) and len(s)==len(set(s)),"model relation")
        require(all(set(succ[v])<=set(s) for v in s),"model not transitive")
    env=m["valuation"]
    require(set(env)==set(ATOMS),"model variables")
    require(all(type(v) is int and 0<=v<1<<n for v in env.values()),"model values")
    for v in env.values():
        require(all(not(v>>w&1) or all(v>>x&1 for x in s) for w,s in enumerate(succ)),"nonmonotone model")
    def truth(f,w):
        if isinstance(f,str):return f!=F and bool(env[f]>>w&1)
        op,a,b=f
        if op=="I":return not any(truth(a,u) and not truth(b,u) for u in succ[w])
        return (truth(a,w) and truth(b,w)) if op=="A" else (truth(a,w) or truth(b,w))
    return not truth(f,0)


def classical_countermodel(f):
    """Exact 16-row classical truth table, necessary not sufficient for IPL."""
    def value(g,e):
        if isinstance(g,str):return g!=F and e[g]
        op,a,b=g;x,y=value(a,e),value(b,e)
        return (not x or y) if op=="I" else (x and y if op=="A" else x or y)
    for bits in itertools.product((False,True),repeat=4):
        e=dict(zip(ATOMS,bits))
        if not value(f,e):return e
    return None


def verify_panel(rows=None):
    rows=load_panel() if rows is None else rows
    positive=negative=classical_only=0
    require(len({r["id"] for r in rows})==len(rows),"duplicate id")
    for r in rows:
        f=formula(r["formula"])
        if r["expected"]:
            require(infer_named(r["certificate"])==f,r["id"]+": independent proof mismatch")
            require(classical_countermodel(f) is None,r["id"]+": positive counterexample")
            positive+=1
        else:
            require(verify_model(f,r["countermodel"]),r["id"]+": invalid countermodel")
            negative+=1
            classical_only+=classical_countermodel(f) is None
    return {"cases":len(rows),"constructive_proofs_checked":positive,"kripke_countermodels_checked":negative,
            "classically_valid_but_constructively_invalid":classical_only}


class BudgetExceeded(Exception):
    pass


def symbolic_search(formula_, node_cap=128, seconds_cap=None):
    """Independent focused natural-deduction baseline with saturation and memoization.

    Counts each attempted distinct context-goal expansion, including propagation;
    reconstructs checked proof terms. Not complete under finite node/depth caps.
    """
    require(type(node_cap) is int and node_cap>0,"node cap")
    nodes=0
    dead=set()
    deadline=None if seconds_cap is None else time.perf_counter()+seconds_cap
    def go(ctx,g,path,depth):
        nonlocal nodes
        key=(frozenset(ctx),g)
        if key in path or key in dead or len(ctx)>28 or depth>35:return None
        if nodes>=node_cap or (deadline is not None and time.perf_counter()>=deadline):raise BudgetExceeded
        nodes+=1
        if g in ctx:return ("h",ctx.index(g))
        if F in ctx:return ("absurd",g,("h",ctx.index(F)))
        path=path|{key}
        def sub(c,h):return go(c,h,path,depth+1)
        if isinstance(g,tuple) and g[0]=="I":
            p=sub(ctx+(g[1],),g[2])
            if p is not None:return ("lam",g[1],p)
        elif isinstance(g,tuple) and g[0]=="A":
            a=sub(ctx,g[1]);b=sub(ctx,g[2]) if a else None
            if a and b:return ("pair",a,b)
        else:
            # Eager deterministic invertible conjunction elimination, then
            # syntactic forward modus ponens. Each transition counts another state.
            for i,h in enumerate(ctx):
                if isinstance(h,tuple) and h[0]=="A" and (h[1] not in ctx or h[2] not in ctx):
                    p=sub(ctx+(h[1],h[2]),g)
                    if p:return ("let",("fst",("h",i)),("let",("snd",("h",i)),p))
                    dead.add(key);return None
            for i,h in enumerate(ctx):
                if isinstance(h,tuple) and h[0]=="I" and h[1] in ctx and h[2] not in ctx:
                    p=sub(ctx+(h[2],),g)
                    if p:return ("let",("app",("h",i),("h",ctx.index(h[1]))),p)
                    dead.add(key);return None
            # Direct application of implications to the current goal.
            for i,h in enumerate(ctx):
                if isinstance(h,tuple) and h[0]=="I" and h[2]==g:
                    p=sub(ctx,h[1])
                    if p:return ("app",("h",i),p)
            if isinstance(g,tuple) and g[0]=="O":
                p=sub(ctx,g[1])
                if p:return ("inl",p,g[2])
                p=sub(ctx,g[2])
                if p:return ("inr",g[1],p)
            # Backward chaining for an intermediate consequent, rather than
            # only implications ending at the current goal.
            for i,h in enumerate(ctx):
                if isinstance(h,tuple) and h[0]=="I" and h[2] not in ctx and h[2]!=g:
                    a=sub(ctx,h[1])
                    if a:
                        p=sub(ctx+(h[2],),g)
                        if p:return ("let",("app",("h",i),a),p)
            for i,h in enumerate(ctx):
                if isinstance(h,tuple) and h[0]=="O" and (h[1] not in ctx or h[2] not in ctx):
                    a=sub(ctx+(h[1],),g);b=sub(ctx+(h[2],),g) if a else None
                    if a and b:return ("case",("h",i),a,b)
        dead.add(key)
        return None
    try:term=go((),formula_,set(),0)
    except BudgetExceeded:term=None
    require(term is None or check_proof(formula_,term),"symbolic solver produced invalid proof")
    return term,nodes


def evaluate_ranker(rank, *, node_cap=128, seconds_cap=None, rows=None):
    """Existing rollout engine matched node/time protocol, with independent kernel."""
    import stem_cost_ranker as c
    rows=load_panel() if rows is None else rows
    report=[]
    for row in rows:
        start=time.perf_counter()
        deadline=None if seconds_cap is None else start+seconds_cap
        n=0
        def guard(ctx,g,acts):
            nonlocal n
            n+=1
            if deadline is not None and time.perf_counter()>=deadline:raise BudgetExceeded
            if rank is None:return acts
            ordered=rank(ctx,g,acts)
            # Lazy rank generators may run model inference only when yielded.
            def checked():
                for action in ordered:
                    if deadline is not None and time.perf_counter()>=deadline:raise BudgetExceeded
                    yield action
            return checked()
        try:
            term,n=c.rollout((),row["formula"],node_cap,guard)
        except BudgetExceeded:
            term=None
        overrun=deadline is not None and time.perf_counter()>deadline
        if overrun:term=None
        checked=check_proof(row["formula"],term)
        require(term is None or checked,"independent proof kernel rejected result")
        require(not checked or row["expected"],"false theorem proved")
        report.append({"id":row["id"],"expected":row["expected"],"proved":checked,"nodes":n,
                       "seconds":time.perf_counter()-start,"term":term,"deadline_overrun":overrun})
    return {"cases":len(report),"proved":sum(x["proved"] for x in report),
            "positive_cases":sum(x["expected"] for x in report),"negative_cases":sum(not x["expected"] for x in report),
            "false_proofs":sum(x["proved"] and not x["expected"] for x in report),
            "nodes":sum(x["nodes"] for x in report),"seconds":sum(x["seconds"] for x in report),
            "rows":report}


def evaluate_symbolic(*, node_cap=128, seconds_cap=None, rows=None):
    rows=load_panel() if rows is None else rows
    report=[]
    for row in rows:
        start=time.perf_counter();term,n=symbolic_search(row["formula"],node_cap,seconds_cap)
        overrun=seconds_cap is not None and time.perf_counter()-start>seconds_cap
        if overrun:term=None
        checked=check_proof(row["formula"],term)
        require(not checked or row["expected"],"false theorem proved")
        report.append({"id":row["id"],"expected":row["expected"],"proved":checked,"nodes":n,
                       "seconds":time.perf_counter()-start,"term":term,"deadline_overrun":overrun})
    return {"cases":len(report),"proved":sum(x["proved"] for x in report),
            "positive_cases":sum(x["expected"] for x in report),"negative_cases":sum(not x["expected"] for x in report),
            "false_proofs":sum(x["proved"] and not x["expected"] for x in report),
            "nodes":sum(x["nodes"] for x in report),"seconds":sum(x["seconds"] for x in report),"rows":report}
