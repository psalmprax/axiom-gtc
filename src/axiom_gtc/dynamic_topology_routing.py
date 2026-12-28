"""Bounded placement/dirty-parity co-search on arbitrary connected topology.

Each state carries logical->physical wire permutation and exact schedule
frontier. For a nonlocal interaction, choose remote dirty-wire synthesis or
move either/both terminals by native SWAPs and retain the new chart. Sparse
weighted lookahead ranks permutations without using evaluation/noise outcomes.
Output is a physical circuit and explicit logical final permutation.
"""
from dataclasses import dataclass
from .topological_affine import Coupling,route_local
from .continuous_heisenberg import compile_continuous
from .reconciled_full_unitary import _proxy

@dataclass(frozen=True)
class _State:
    mapping:tuple
    ready:tuple
    cx:int
    weight:int
    gates:int
    touches:int
    program:tuple


def _swap(mapping,a,b):return tuple(b if x==a else a if x==b else x for x in mapping)
def _mapped(row,mapping):
    op,*w=row
    if op=='R':
        x,z,a=w
        def move(mask):return sum(1<<p for i,p in enumerate(mapping) if mask>>i&1)
        return op,move(x),move(z),a
    return op,*(mapping[i] for i in w)

def _support(row):
    if row[0]=='R':return tuple(i for i in range((row[1]|row[2]).bit_length()) if (row[1]|row[2])>>i&1)
    return row[1:]

def _swap_gates(a,b):return (('CX',a,b),('CX',b,a),('CX',a,b))

def _options(graph,row,mapping,mode):
    if row[0]=='SWAP':
        a,b=(mapping[i] for i in row[1:]);return [((),_swap(mapping,a,b))] # virtual logical SWAP
    mapped=_mapped(row,mapping);support=_support(mapped);base=route_local(graph,(mapped,),mode='weighted' if mode=='risk' else 'depth' if mode=='depth' else 'cx');out=[(base,mapping)]
    if len(support)!=2 or support[1] in graph.adj[support[0]]:return out
    a,b=support;paths={graph.path(a,b,False),graph.path(a,b,True)}
    for path in sorted(paths):
        # Move k gates from left and right; include partial remote routes.
        d=len(path)-1
        pairs={(d-1,0),(0,d-1),((d-1)//2,d-1-(d-1)//2),(1,0),(0,1)}
        if d>4:pairs.update({((d-1)//2,0),(0,(d-1)//2)})
        for left,right in sorted(pairs):
            if left+right>d-1:continue
            swap=[];m=mapping
            for i in range(left):
                c,t=path[i:i+2];swap.extend(_swap_gates(c,t));m=_swap(m,c,t)
            for i in range(right):
                c,t=path[-i-1],path[-i-2];swap.extend(_swap_gates(c,t));m=_swap(m,c,t)
            trial=tuple(swap)+route_local(graph,(_mapped(row,m),),mode='weighted' if mode=='risk' else 'depth' if mode=='depth' else 'cx')
            out.append((trial,m))
    unique={}
    for p,m in out:unique[(p,m)]=(p,m)
    return list(unique.values())

def _append(graph,state,rows,mapping):
    ready=list(state.ready);cx=state.cx;weight=state.weight;touches=state.touches
    for op,*w in rows:
        wires=_support((op,*w));tick=1+max((ready[i] for i in wires),default=0)
        for i in wires:ready[i]=tick
        touches+=len(wires)
        if op=='CX':cx+=1;weight+=graph.weights[tuple(sorted(w))]
    return _State(mapping,tuple(ready),cx,weight,state.gates+len(rows),touches,state.program+tuple(rows))

def _future(graph,tail,mapping,mode):
    cost=0.
    for j,row in enumerate(tail):
        support=_support(row)
        if len(support)<2:continue
        phys=[mapping[q] for q in support]
        # Lower-effort proxy for imminent pairwise or wide parity interaction.
        # Exactness is enforced by local synthesis, not by this heuristic.
        if mode=='risk':v=min(graph.paths(a,True)[b][0] for a in phys for b in phys if a!=b)
        else:v=min(graph.paths(a,False)[b][0] for a in phys for b in phys if a!=b)
        cost+=max(v-1,0)/(1+j*.12)
    return cost

def _rank(graph,state,tail,mode,look):
    depth=max(state.ready,default=0);idle=graph.n*depth-state.touches;risk=state.weight+.15*idle;future=_future(graph,tail,state.mapping,mode)*look
    if mode=='cx':return state.cx+future,depth,state.weight,state.gates,state.mapping
    if mode=='depth':return depth+future*.5,state.cx,state.weight,state.gates,state.mapping
    if mode=='risk':return risk+future,state.cx,depth,state.gates,state.mapping
    raise ValueError('routing mode')

def _restore(graph,state):
    # Bring each logical output back to its physical index. Swaps update only
    # placement, and we never disturb already restored locations silently.
    # Pair transpositions on a dirty path can preserve all intermediate labels.
    out=state;mapping=state.mapping
    for i in range(graph.n):
        p=mapping[i]
        if p==i:continue
        path=graph.path(p,i);edges=tuple(zip(path,path[1:]));swaps=edges+tuple(reversed(edges[:-1]));gates=tuple(g for a,b in swaps for g in _swap_gates(a,b));mapping=_swap(mapping,p,i);out=_append(graph,out,gates,mapping)
    if mapping!=tuple(range(graph.n)):raise ArithmeticError('restore mapping')
    return out

def dynamic_route(n,program,edges,*,weights=None,mode='cx',beam_width=8,lookahead=12,look_weight=2,restore_output=False):
    """Return certified local gate transformations with output wire mapping.

    Routing choices are heuristic; no universal optimum. The input mapping is
    identity, output permutation is returned and must be applied to readouts
    or physically restored. No clean auxiliary wire assumption.
    """
    if type(beam_width) is not int or not 1<=beam_width<=32 or type(lookahead) is not int or not 0<=lookahead<=64 or type(look_weight) is not int or not 0<=look_weight<=8:raise ValueError('routing search cap')
    if mode not in ('cx','depth','risk') or type(restore_output) is not bool:raise ValueError('mode')
    graph=Coupling(n,edges,weights);program=tuple(tuple(r) for r in program)
    if len(program)>4096:raise ValueError('program cap')
    compile_continuous(n,program,fold=False);states=[_State(tuple(range(n)),(0,)*n,0,0,0,0,())];expanded=0
    for i,row in enumerate(program):
        tail=program[i+1:i+1+lookahead];best={}
        for state in states:
            for p,mapping in _options(graph,row,state.mapping,mode):
                trial=_append(graph,state,p,mapping);rank=_rank(graph,trial,tail,mode,look_weight);expanded+=1
                if mapping not in best or rank<best[mapping][0]:best[mapping]=(rank,trial)
        states=[v[1] for v in sorted(best.values(),key=lambda v:v[0])[:beam_width]]
    if restore_output:states=[_restore(graph,s) for s in states]
    s=min(states,key=lambda v:_rank(graph,v,(),mode,0));graph.check(s.program)
    if sorted(s.mapping)!=list(range(n)):raise ArithmeticError('output permutation')
    return {'program':s.program,'final_layout':s.mapping,'cx':s.cx,'depth':max(s.ready,default=0),'weighted_cx':s.weight,'expanded':expanded,'mode':mode,'restored':restore_output}


def dynamic_routing_candidates(n,program,edges,*,weights=None,beam_width=8):
    return {f'dynamic_{mode}_{look}':dynamic_route(n,program,edges,weights=weights,mode=mode,beam_width=beam_width,lookahead=look,look_weight=2) for mode in ('cx','depth','risk') for look in (8,24)}
