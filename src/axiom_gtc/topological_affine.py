"""Topology-native dirty-wire parity networks; exact projective semantics.

A parity over terminals on a connected graph is collected by a rooted
Steiner tree. Nonterminal child values are XORed into their parent both
before and after accumulation, cancelling the arbitrary dirty value. The
chart may be kept across diagonal phases and restored to the required
terminal affine map. No SWAP placement or clean ancilla assumption.
"""
from collections import deque
from heapq import heappop,heappush
from functools import lru_cache
from .affine_phase_network import phase_signature,AffinePhase,_bits,_coord_solver,_terminal_best,_eligible
from .rolling_pauli_frame import _undo,_depth
from .continuous_heisenberg import compile_continuous,PhaseAngle
from .clifford_reconciliation import signed_tableau

class Coupling:
    def __init__(self,n,edges,weights=None):
        if type(n) is not int or not 1<=n<=256:raise ValueError('width')
        self.n=n;self.adj=[[] for _ in range(n)];self.weights={}
        weights={} if weights is None else dict(weights)
        for a,b in edges:
            if any(type(x) is not int or not 0<=x<n for x in (a,b)) or a==b:raise ValueError('edge')
            k=tuple(sorted((a,b)))
            if k in self.weights:continue
            v=weights.get(k,1)
            if type(v) is not int or not 1<=v<=1000000:raise ValueError('integer edge cost')
            self.weights[k]=v;self.adj[a].append(b);self.adj[b].append(a)
        self.adj=tuple(tuple(sorted(x)) for x in self.adj)
        if set(weights)-set(self.weights):raise ValueError('weight outside coupling')
        if len(self.paths(0,False))!=n:raise ValueError('disconnected coupling')
    @lru_cache(maxsize=1024)
    def paths(self,root,weighted):
        data={root:(0,(root,))};q=[(0,(root,),root)]
        while q:
            cost,path,x=heappop(q)
            if data[x]!=(cost,path):continue
            for y in self.adj[x]:
                if y in path:continue
                nc=cost+(self.weights[tuple(sorted((x,y)))] if weighted else 1);np=path+(y,)
                if y not in data or (nc,np)<data[y]:data[y]=(nc,np);heappush(q,(nc,np,y))
        return data
    def path(self,a,b,weighted=False):return self.paths(a,weighted)[b][1]
    def check(self,rows):
        for op,*w in rows:
            if op in ('CX','CNOT','CZ','SWAP') and tuple(sorted(w)) not in self.weights:raise ArithmeticError('nonlocal emitted edge')
    def score(self,rows,mode):
        cx=sum(op in ('CX','CNOT','CZ') for op,*_ in rows);depth=_depth(rows)
        w=sum(self.weights[tuple(sorted(ws))] for op,*ws in rows if op in ('CX','CNOT','CZ'))
        if mode=='cx':return (cx,depth,len(rows),w)
        if mode=='depth':return (depth,cx,len(rows),w)
        if mode=='weighted':return (w,cx,depth,len(rows))
        raise ValueError('mode')


@lru_cache(maxsize=16384)
def remote_cx(graph,a,b,*,weighted=False):
    """Four reversible sweeps implement one remote CX on dirty path wires."""
    path=graph.path(a,b,weighted);e=tuple(('CX',c,t) for c,t in zip(path,path[1:]))
    result=e if len(e)==1 else e+tuple(reversed(e[:-1]))+e[1:]+tuple(reversed(e[1:-1]))
    rows={i:1<<i for i in path}
    for _,c,t in result:rows[t]^=rows[c]
    if any(v!=((1<<i)^(1<<a) if i==b else 1<<i) for i,v in rows.items()):raise ArithmeticError('remote CX affine certificate')
    return result


@lru_cache(maxsize=16384)
def parity_tree(graph,support,root,*,weighted=False):
    """Compute XOR of input support into its terminal root, onto a dirty chart."""
    if not support>>root&1 or not 0<support<1<<graph.n:raise ValueError('parity support/root')
    parent={};children={};paths=graph.paths(root,weighted)
    for t in _bits(support):
        p=paths[t][1]
        for a,b in zip(p,p[1:]):
            if b in parent and parent[b]!=a:raise ArithmeticError('inconsistent path tree')
            parent[b]=a;children.setdefault(a,set()).add(b)
    out=[]
    def rec(a):
        for b in sorted(children.get(a,())):
            if not support>>b&1:out.append(('CX',b,a))
            rec(b);out.append(('CX',b,a))
    rec(root)
    # Independent concrete linear replay validates root parity.
    rows=[1<<i for i in range(graph.n)]
    for _,a,b in out:rows[b]^=rows[a]
    if rows[root]!=support:raise ArithmeticError('Steiner root certificate')
    return tuple(out)


def _phase_rows(graph,x,z,angle,mode):
    support=x|z
    if not support:return ()
    basis=[]
    for q in _bits(x):
        if z>>q&1:basis.append(('SDG',q))
        basis.append(('H',q))
    roots=tuple(_bits(support))
    if len(roots)>12:roots=tuple(sorted({roots[0],roots[len(roots)//2],roots[-1]}))
    def candidate(root):
        steps=tuple(basis)+parity_tree(graph,support,root,weighted=mode=='weighted')
        return steps+(('R',0,1<<root,angle),)+_undo(steps)
    return min((candidate(r) for r in roots),key=lambda p:graph.score(p,mode))


def route_local(graph,program,*,mode='cx'):
    out=[]
    for op,*w in program:
        if op=='R':out.extend(_phase_rows(graph,*w,mode))
        elif op in ('CX','CNOT'):out.extend(remote_cx(graph,*w,weighted=mode=='weighted'))
        elif op=='CZ':
            a,b=w;out.append(('H',b));out.extend(remote_cx(graph,a,b,weighted=mode=='weighted'));out.append(('H',b))
        elif op=='SWAP':
            a,b=w
            # Either three remote CXs or forward/back tree swaps.
            q=remote_cx(graph,a,b,weighted=mode=='weighted')+remote_cx(graph,b,a,weighted=mode=='weighted')+remote_cx(graph,a,b,weighted=mode=='weighted')
            path=graph.path(a,b,mode=='weighted');e=tuple(zip(path,path[1:]));sw=tuple(g for c,t in e+tuple(reversed(e[:-1])) for g in (('CX',c,t),('CX',t,c),('CX',c,t)))
            out.extend(min((q,sw),key=lambda p:graph.score(p,mode)))
        else:out.append((op,*w))
    graph.check(out);return tuple(out)


def _tree_phase_path(graph,sig,mode):
    n=graph.n;rows=[1<<i for i in range(n)];pending=dict(sig.phases);out=[]
    def emit():
        for i,m in enumerate(rows):
            if m in pending:out.append(('R',0,1<<i,pending.pop(m)))
    def gate(g):
        _,c,t=g;rows[t]^=rows[c];out.append(g);emit()
    emit()
    while pending:
        solver=_coord_solver(rows);coord={m:solver(m) for m in pending}
        # Bounded deterministic beam: most compact coordinate representations.
        nearest=sorted(pending,key=lambda m:(coord[m].bit_count(),m))[:10];best=None
        for m in nearest:
            roots=tuple(_bits(coord[m]));roots=roots if len(roots)<=8 else tuple(sorted({roots[0],roots[len(roots)//2],roots[-1]}))
            for r in roots:
                steps=parity_tree(graph,coord[m],r,weighted=mode=='weighted');chart=list(rows);hit=set()
                for _,c,t in steps:
                    chart[t]^=chart[c]
                    if chart[t] in pending:hit.add(chart[t])
                if m not in hit:raise ArithmeticError('missing tree parity')
                solve_next=_coord_solver(chart);next_cost=min((solve_next(v).bit_count()-1 for v in pending.keys()-hit),default=0)
                # Cheap affinity to output basis reduces future restoration work.
                terminal_penalty=sum(max(0,solve_next(v).bit_count()-1) for v in sig.rows)
                k=graph.score(steps,mode);key=(4*k[0]+2*next_cost+terminal_penalty//2-2*len(hit),k[1],len(steps),r,m)
                if best is None or key<best[0]:best=(key,steps)
        for g in best[1]:gate(g)
    # Finish the required linear transformation, not an unnecessary identity.
    for c,t in _terminal_best(rows,sig.rows):
        for g in remote_cx(graph,c,t,weighted=mode=='weighted'):gate(g)
    if tuple(rows)!=sig.rows or pending:raise ArithmeticError('terminal map')
    out.extend(('X',i) for i in _bits(sig.shift))
    return tuple(out)


def _exact_local_path(graph,sig,cap):
    """Breadth-first search on (linear chart, covered required parities).
    Only native graph edges are transitions; shortest CX within this grammar
    if search reaches goal, otherwise fail closed to other candidates.
    """
    n=graph.n;identity=tuple(1<<i for i in range(n));weights={m:1<<j for j,(m,_) in enumerate(sig.phases)}
    start=(identity,sum(weights.get(m,0) for m in identity));goal=(sig.rows,(1<<len(weights))-1);parent={start:None};queue=deque([start]);expanded=0
    edges=tuple((a,b) for a in range(n) for b in graph.adj[a]);
    while queue:
        u=queue.popleft()
        if u==goal:
            path=[]
            while parent[u] is not None:u,g=parent[u];path.append(g)
            return tuple(reversed(path)),expanded
        expanded+=1
        for a,b in edges:
            rows=list(u[0]);rows[b]^=rows[a];v=(tuple(rows),u[1]|weights.get(rows[b],0))
            if v not in parent:
                if len(parent)>=cap:return None,expanded
                parent[v]=(u,('CX',a,b));queue.append(v)
    raise ArithmeticError('unreachable native affine phase')


def _emit_exact(sig,path):
    rows=[1<<i for i in range(len(sig.rows))];pending=dict(sig.phases);out=[]
    def emit():
        for i,m in enumerate(rows):
            if m in pending:out.append(('R',0,1<<i,pending.pop(m)))
    emit()
    for g in path:
        _,a,b=g;rows[b]^=rows[a];out.append(g);emit()
    if pending or tuple(rows)!=sig.rows:raise ArithmeticError('graph path completion')
    out.extend(('X',i) for i in _bits(sig.shift));return tuple(out)


def topology_phase_options(graph,program,*,exact_cap=30_000):
    if type(exact_cap) is not int or not 0<=exact_cap<=500_000:raise ValueError('cap')
    sig=phase_signature(graph.n,program);opts={};works=0;optimal=None
    for mode in ('cx','depth','weighted'):
        key='literal_'+mode;opts[key]=route_local(graph,program,mode=mode)
        # Connected dirty chart search may be expensive for very large sets.
        if graph.n<=64 and len(sig.phases)<=96:
            opts['chart_'+mode]=_tree_phase_path(graph,sig,mode)
    if exact_cap and graph.n<=4 and len(sig.phases)<=8:
        path,works=_exact_local_path(graph,sig,exact_cap)
        if path is not None:opts['exact']=_emit_exact(sig,path);optimal=len(path)
    for k,row in opts.items():
        graph.check(row)
        # CZ native decomposition may contain H, so use monomial direct CZ
        # lowering for literal option instead of an H sandwich in proof.
        # Literals are separately correct by the gate-wise exact identities;
        # all joint chart/optimal candidates are independently replayed here.
        if k.startswith('chart_') or k=='exact':
            if phase_signature(graph.n,row)!=sig:raise ArithmeticError('native phase signature')
    return {'options':opts,'optimal_cx':optimal,'expanded':works}


def topological_candidates(n,program,edges,*,weights=None,block_cap=96,exact_cap=10_000):
    graph=Coupling(n,edges,weights);program=tuple(tuple(r) for r in program);compile_continuous(n,program,fold=False)
    if type(block_cap) is not int or not 1<=block_cap<=4096 or len(program)>4096:raise ValueError('block/program cap')
    out={m:[] for m in ('cx','depth','weighted')};records=[];i=0
    while i<len(program):
        if not _eligible(program[i]):
            for m,rows in out.items():rows.extend(route_local(graph,(program[i],),mode=m))
            i+=1;continue
        j=i+1
        while j<len(program) and j-i<block_cap and _eligible(program[j]):j+=1
        result=topology_phase_options(graph,program[i:j],exact_cap=exact_cap)
        receipt={'start':i,'stop':j,'optimal_cx':result['optimal_cx'],'expanded':result['expanded']}
        for m,rows in out.items():
            key,p=min(result['options'].items(),key=lambda kv:graph.score(kv[1],m));rows.extend(p);receipt[m]=key
        records.append(receipt);i=j
    return {f'topology_{m}':{'program':tuple(rows),'cost':graph.score(rows,m),'blocks':tuple(records)} for m,rows in out.items()}
