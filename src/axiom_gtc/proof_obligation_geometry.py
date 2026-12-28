"""Finite constructive subformula geometry for proof-action ranking.

Facts are vertices; typed application/formation/projection are weighted
hyperedges. Shortest admitted derivation trees carry explicit witnesses.
Unknown means outside this restricted algebra, never false or impossible.
No case elimination or general implication introduction is assumed.
"""
from dataclasses import dataclass
from functools import lru_cache


def _is(f,op):
    return isinstance(f,tuple) and len(f)==3 and f[0]==op


def _nodes(f):
    if isinstance(f,str):return {f}
    return {f}|_nodes(f[1])|_nodes(f[2])


@dataclass(frozen=True)
class ObligationChart:
    goal: object
    context: tuple
    # entries are (formula, proof-constructor cost, immutable typed term)
    entries: tuple
    vertex_count: int
    rule_count: int
    cap: int

    def lookup(self,f):
        for g,n,p in self.entries:
            if f==g:return n,p
        return None

    def signature(self):
        cost=dict((f,n) for f,n,p in self.entries)
        g=self.goal;cap=self.cap
        incoming=[h[1] for h in _all_nodes(self.context,g) if _is(h,'I') and h[2]==g]
        active=[cost.get(a,cap+1) for a in incoming]
        closest=min(active,default=cap+1)
        # Exact finite structural quantities, not oracle labels.
        return (float(g in cost),min(cost.get(g,cap+1),cap+1)/(cap+1),
                min(cost.get('F',cap+1),cap+1)/(cap+1),
                len(cost)/max(1,self.vertex_count),
                closest/(cap+1),sum(a<=cap for a in active)/max(1,len(active)),
                min(len(incoming),12)/12,min(self.rule_count,128)/128)


def _all_nodes(ctx,g):
    s=_nodes(g)|{'F'}
    for h in ctx:s|=_nodes(h)
    return s


@lru_cache(maxsize=16384)
def obligation_chart(ctx,goal,cap=63):
    """Shortest positive-cost local derivations over the finite subformula set.

    Cost counts proof term constructors, not rollout nodes or lower bounds
    for arbitrary proofs. A chart can omit valid proofs. Fixed point is
    bounded by the positive integer cost cap; equal-cost ties are stable.
    """
    if type(ctx) is not tuple or type(cap) is not int or not 1<=cap<=1024:
        raise ValueError("chart domain")
    vertices=sorted(_all_nodes(ctx,goal),key=repr)
    if len(vertices)>512:raise ValueError("subformula domain")
    best={}
    def admit(f,n,p):
        if n>cap or (f in best and best[f][0]<=n):return False
        best[f]=(n,p);return True
    for j,f in enumerate(ctx):admit(f,1,("h",j))
    # Each hyperedge carries only a local constructor with its premises.
    rules=[]
    for f in vertices:
        if _is(f,'A'):
            a,b=f[1:];rules.extend(((a,(f,),('fst',)),(b,(f,),('snd',)),(f,(a,b),('pair',))))
        elif _is(f,'I'):
            a,b=f[1:];rules.append((b,(f,a),('app',)))
            if a==b:admit(f,2,("lam",a,("h",len(ctx))))
        elif _is(f,'O'):
            a,b=f[1:];rules.extend(((f,(a,),('inl',b)),(f,(b,),('inr',a))))
    rules.extend((f,('F',),('absurd',f)) for f in vertices if f!='F')
    # Positive costs and monotonically decreasing integer labels guarantee
    # termination even in cyclic implication geometry.
    changed=True
    while changed:
        changed=False
        for out,ins,op in rules:
            if any(f not in best for f in ins):continue
            children=[best[f] for f in ins];n=1+sum(v[0] for v in children)
            if n>cap or (out in best and best[out][0]<=n):continue
            p=[v[1] for v in children]
            if op[0] in ('fst','snd'):term=(op[0],p[0])
            elif op[0] in ('pair','app'):term=(op[0],p[0],p[1])
            elif op[0]=='inl':term=('inl',p[0],op[1])
            elif op[0]=='inr':term=('inr',op[1],p[0])
            else:term=('absurd',op[1],p[0])
            changed|=admit(out,n,term)
    return ObligationChart(goal,ctx,tuple((f,n,p) for f,(n,p) in best.items()),len(vertices),len(rules),cap)


def candidate_geometry(ctx,goal,children,base_prefix):
    """Replace redundant 26 mean/max child facts with a same-size chart."""
    if len(base_prefix)!=33 or len(children)>2:raise ValueError("candidate domain")
    parent=obligation_chart(ctx,goal).signature()
    child=[obligation_chart(c,g).signature() for c,g in children]
    if not child:mean=maximum=(0.,)*8
    elif len(child)==1:mean=maximum=child[0]
    else:
        mean=tuple((a+b)/2 for a,b in zip(*child))
        maximum=tuple(max(a,b) for a,b in zip(*child))
    reach=float(all(q[0] for q in child))
    total=sum(q[1] for q in child)/2
    return list(base_prefix)+list(parent)+list(mean)+list(maximum)+[reach,total]


@lru_cache(maxsize=16384)
def obligation_chart_dijkstra(ctx,goal,cap=63):
    """Same local proof algebra, compiled positive hypergraph settlement.

    A rule is eligible only when every premise is settled at its shortest
    possible derivation-tree cost. Each rule is evaluated once, even with
    implication cycles. Witnesses may differ on equal-cost ties; all costs
    and structural features must equal the fixed-point reference.
    """
    import heapq
    if type(ctx) is not tuple or type(cap) is not int or not 1<=cap<=1024:
        raise ValueError("chart domain")
    vertices=sorted(_all_nodes(ctx,goal),key=repr)
    if len(vertices)>512:raise ValueError("subformula domain")
    # Compile typed hyperedges into dependency incidence. Repeated premises
    # are represented as repeated incidence entries, not silently deduped.
    rules=[]
    initial=[(f,1,("h",j)) for j,f in enumerate(ctx)]
    for f in vertices:
        if _is(f,'A'):
            a,b=f[1:];rules.extend(((a,(f,),('fst',)),(b,(f,),('snd',)),(f,(a,b),('pair',))))
        elif _is(f,'I'):
            a,b=f[1:];rules.append((b,(f,a),('app',)))
            if a==b:initial.append((f,2,("lam",a,("h",len(ctx)))))
        elif _is(f,'O'):
            a,b=f[1:];rules.extend(((f,(a,),('inl',b)),(f,(b,),('inr',a))))
    rules.extend((f,('F',),('absurd',f)) for f in vertices if f!='F')
    incident={}
    for i,(_,ins,_) in enumerate(rules):
        for f in ins:incident.setdefault(f,[]).append(i)
    left=[len(ins) for _,ins,_ in rules]
    best={};settled={};queue=[];serial=0
    def offer(f,n,p):
        nonlocal serial
        if n>cap or f in settled or (f in best and best[f][0]<=n):return
        best[f]=(n,p);serial+=1;heapq.heappush(queue,(n,serial,f))
    for f,n,p in initial:offer(f,n,p)
    while queue:
        n,_,f=heapq.heappop(queue)
        if f in settled or best[f][0]!=n:continue
        settled[f]=best[f]
        for j in incident.get(f,()):
            left[j]-=1
            if left[j]:continue
            out,ins,op=rules[j]
            kids=[settled[a] for a in ins];cost=1+sum(v[0] for v in kids)
            if cost>cap or out in settled or (out in best and best[out][0]<=cost):continue
            p=[v[1] for v in kids]
            if op[0] in ('fst','snd'):term=(op[0],p[0])
            elif op[0] in ('pair','app'):term=(op[0],p[0],p[1])
            elif op[0]=='inl':term=('inl',p[0],op[1])
            elif op[0]=='inr':term=('inr',op[1],p[0])
            else:term=('absurd',op[1],p[0])
            offer(out,cost,term)
    return ObligationChart(goal,ctx,tuple((f,n,p) for f,(n,p) in settled.items()),len(vertices),len(rules),cap)


def candidate_geometry_dijkstra(ctx,goal,children,base_prefix):
    """Identical feature coordinates from the faster settled hypergraph."""
    if len(base_prefix)!=33 or len(children)>2:raise ValueError("candidate domain")
    parent=obligation_chart_dijkstra(ctx,goal).signature()
    child=[obligation_chart_dijkstra(c,g).signature() for c,g in children]
    if not child:mean=maximum=(0.,)*8
    elif len(child)==1:mean=maximum=child[0]
    else:
        mean=tuple((a+b)/2 for a,b in zip(*child))
        maximum=tuple(max(a,b) for a,b in zip(*child))
    return list(base_prefix)+list(parent)+list(mean)+list(maximum)+[float(all(q[0] for q in child)),sum(q[1] for q in child)/2]


def proof_size(term):
    """Count proof constructors; formula type annotations are not terms."""
    op=term[0]
    if op=='h':return 1
    if op=='lam':return 1+proof_size(term[2])
    if op in ('fst','snd','inl'):return 1+proof_size(term[1])
    if op in ('inr','absurd'):return 1+proof_size(term[2])
    if op in ('pair','app','let'):return 1+proof_size(term[1])+proof_size(term[2])
    if op=='case':return 1+sum(proof_size(x) for x in term[1:])
    raise ValueError("unrecognized proof constructor")


def share_proof(term,context_size,max_lets=16):
    """Hoist repeated root-scope subproofs into typed let bindings.

    Absolute hypothesis indices at/above the insertion depth are weakened
    by one. Do not lift subterms through binders, cases or let bodies:
    those may depend on local assumptions. Every accepted step strictly
    reduces constructor count. The caller must independently type-check.
    """
    from collections import Counter
    if type(context_size) is not int or context_size<0 or type(max_lets) is not int or max_lets<0:
        raise ValueError("sharing bounds")
    def collect(p,cnt):
        cnt[p]+=1;op=p[0]
        if op in ('app','pair'):collect(p[1],cnt);collect(p[2],cnt)
        elif op in ('fst','snd','inl'):collect(p[1],cnt)
        elif op in ('inr','absurd'):collect(p[2],cnt)
        elif op in ('let','case'):collect(p[1],cnt)
    def replace_weaken(p,chosen,base,root_scope=True):
        if root_scope and p==chosen:return ("h",base)
        op=p[0]
        if op=='h':return ("h",p[1]+int(p[1]>=base))
        def go(q,scope=root_scope):return replace_weaken(q,chosen,base,scope)
        if op=='lam':return (op,p[1],go(p[2],False))
        if op in ('fst','snd'):return (op,go(p[1]))
        if op=='inl':return (op,go(p[1]),p[2])
        if op in ('inr','absurd'):return (op,p[1],go(p[2]))
        if op in ('app','pair'):return (op,go(p[1]),go(p[2]))
        if op=='let':return (op,go(p[1]),go(p[2],False))
        if op=='case':return (op,go(p[1]),go(p[2],False),go(p[3],False))
        raise ValueError("unrecognized proof constructor")
    def compact(p,base,limit):
        if not limit:return p
        cnt=Counter();collect(p,cnt)
        candidates=[]
        for q,n in cnt.items():
            size=proof_size(q)
            gain=(n-1)*size-n-1
            if gain>0:candidates.append((gain,repr(q),q))
        if not candidates:return p
        _,_,chosen=max(candidates)
        body=replace_weaken(p,chosen,base)
        result=("let",chosen,compact(body,base+1,limit-1))
        if proof_size(result)>=proof_size(p):return p
        return result
    return compact(term,context_size,max_lets)


@lru_cache(maxsize=32768)
def _signature_cost_only(ctx,goal,cap=63):
    """Same signature, no proof trees; reuse unordered context multisets."""
    import heapq
    vertices=sorted(_all_nodes(ctx,goal),key=repr)
    if len(vertices)>512:raise ValueError("subformula domain")
    index={f:i for i,f in enumerate(vertices)}
    rules=[];initial=[(index[f],1) for f in ctx]
    for f in vertices:
        j=index[f]
        if _is(f,'A'):
            a,b=index[f[1]],index[f[2]]
            rules.extend(((a,(j,)),(b,(j,)),(j,(a,b))))
        elif _is(f,'I'):
            a,b=index[f[1]],index[f[2]]
            rules.append((b,(j,a)))
            if a==b:initial.append((j,2))
        elif _is(f,'O'):
            a,b=index[f[1]],index[f[2]]
            rules.extend(((j,(a,)),(j,(b,))))
    fi=index['F'];rules.extend((j,(fi,)) for j in range(len(vertices)) if j!=fi)
    incident=[[] for _ in vertices]
    for i,(_,ins) in enumerate(rules):
        for j in ins:incident[j].append(i)
    left=[len(ins) for _,ins in rules];sums=[1]*len(rules)
    unseen=cap+1;cost=[unseen]*len(vertices);settled=[False]*len(vertices);q=[]
    for j,n in initial:
        if n<cost[j]:cost[j]=n;heapq.heappush(q,(n,j))
    while q:
        n,j=heapq.heappop(q)
        if settled[j] or cost[j]!=n:continue
        settled[j]=True
        for ri in incident[j]:
            left[ri]-=1;sums[ri]+=n
            if left[ri]:continue
            k=rules[ri][0];v=sums[ri]
            if v<cost[k] and v<=cap:cost[k]=v;heapq.heappush(q,(v,k))
    incoming=[cost[index[h[1]]] for h in vertices if _is(h,'I') and h[2]==goal]
    return (float(cost[index[goal]]<=cap),cost[index[goal]]/(cap+1),cost[fi]/(cap+1),
        sum(settled)/max(1,len(vertices)),min(incoming,default=unseen)/(cap+1),
        sum(v<=cap for v in incoming)/max(1,len(incoming)),min(len(incoming),12)/12,min(len(rules),128)/128)


def cost_only_signature(ctx,goal,cap=63):
    if type(ctx) is not tuple or type(cap) is not int or not 1<=cap<=1024:
        raise ValueError("chart domain")
    return _signature_cost_only(tuple(sorted(ctx,key=repr)),goal,cap)


def candidate_geometry_cost_only(ctx,goal,children,base_prefix):
    if len(base_prefix)!=33 or len(children)>2:raise ValueError("candidate domain")
    parent=cost_only_signature(ctx,goal)
    child=[cost_only_signature(c,g) for c,g in children]
    if not child:mean=maximum=(0.,)*8
    elif len(child)==1:mean=maximum=child[0]
    else:
        mean=tuple((a+b)/2 for a,b in zip(*child))
        maximum=tuple(max(a,b) for a,b in zip(*child))
    return list(base_prefix)+list(parent)+list(mean)+list(maximum)+[float(all(q[0] for q in child)),sum(q[1] for q in child)/2]
