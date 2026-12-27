"""Cancellation-free exact commutation DAG scheduling.

An exact sufficient condition for two positive controlled-X gates to commute
is that neither target is a control of the other. The original order of each
noncommuting pair is retained as a directed edge. Every resulting topological
order is therefore obtained by exchanges of commuting gates. Gates on a common
physical wire never share a layer, even when they commute algebraically.

Depth counts logical unit-duration layers, not mapped connectivity, fault
tolerance, physical device time, or a full decoder's depth.
"""
from random import Random


def build_dag(gates,width):
    """Return original immutable gates, successor lists, indegrees, edge count."""
    if type(width) is not int or not 1<=width<=72:
        raise ValueError('width')
    g=tuple(map(tuple,gates))
    if len(g)>5000:raise ValueError('gate bound')
    controls=[]
    target=[]
    for op,*w in g:
        if op not in ('CX','CCX') or len(w)!=(2 if op=='CX' else 3) or any(type(q) is not int or not 0<=q<width for q in w) or len(set(w))!=len(w):
            raise ValueError('invalid controlled-X')
        controls.append(tuple(w[:-1]));target.append(w[-1])
    succ=[[] for _ in g];indeg=[0]*len(g)
    # Index by previous control/target roles; form exact conservative
    # noncommuting pair edges, without unrelated wire-sharing constraints.
    past_c=[[] for _ in range(width)];past_t=[[] for _ in range(width)]
    for j in range(len(g)):
        predecessors=set(past_c[target[j]])
        for q in controls[j]:predecessors.update(past_t[q])
        for i in sorted(predecessors):succ[i].append(j)
        indeg[j]=len(predecessors)
        for q in controls[j]:past_c[q].append(j)
        past_t[target[j]].append(j)
    return g,tuple(tuple(x) for x in succ),tuple(indeg),sum(indeg)


def dependency_height(succ):
    h=[1]*len(succ)
    for i in range(len(succ)-1,-1,-1):
        if succ[i]:h[i]=1+max(h[j] for j in succ[i])
    return tuple(h)


def _validate_layers(dag,layers):
    """Check all original gate occurrences exactly once, disjoint wire layers,
    and every noncommutation edge in strict increasing-layer order.
    """
    g,succ,_,edge_count=dag
    seen={};out=[]
    for layer,items in enumerate(layers):
        if not items:raise ValueError('empty layer')
        used=set()
        for i in items:
            if type(i) is not int or not 0<=i<len(g) or i in seen:
                raise ValueError('gate occurrence')
            w=g[i][1:]
            if any(q in used for q in w):raise ValueError('layer wire collision')
            used.update(w);seen[i]=layer;out.append(g[i])
    if len(seen)!=len(g):raise ValueError('missing gate')
    for i,js in enumerate(succ):
        for j in js:
            if seen[i]>=seen[j]:raise ValueError('noncommuting pair reordered')
    return tuple(out),{'gates':len(g),'depth':len(layers),'dependency_edges':edge_count}


def validate_layers(gates,layers,width):
    """Public validation rebuilds all dependencies from the supplied source."""
    return _validate_layers(build_dag(gates,width),layers)


def fixed_layers(gates,width):
    """Gate-order preserving earliest wire slots; useful conservative control.

    It may reorder only disjoint-wire operations by grouping equal levels.
    Noncommuting gates always share a wire, so their order is retained.
    """
    g,_,_,_=build_dag(gates,width)
    levels=[0]*width;layers=[]
    for i,x in enumerate(g):
        w=x[1:];z=max(levels[q] for q in w)+1
        for q in w:levels[q]=z
        while len(layers)<z:layers.append([])
        layers[z-1].append(i)
    return tuple(tuple(l) for l in layers)


def schedule(dag,width,policy='critical',seed=0):
    """Bounded ready-frontier maximal disjoint-wire layer selection.

    Policies differ only in selection priority; they never modify the graph.
    """
    if policy not in ('critical','pressure','critical_pressure','fanout','random','blend1','blend2','blend3'):
        raise ValueError('policy')
    g,succ,indeg,edge_count=dag
    h=dependency_height(succ);pending=list(indeg)
    ready={i for i,x in enumerate(indeg) if x==0};rng=Random(seed);layers=[]
    remaining_load=[0]*width
    for x in g:
        for q in x[1:]:remaining_load[q]+=1
    while ready:
        def key(i):
            p=sum(remaining_load[q] for q in g[i][1:]);m=max(remaining_load[q] for q in g[i][1:])
            t=rng.random()
            if policy=='critical':return(-h[i],-len(succ[i]),t)
            if policy=='pressure':return(-m,-p,-h[i],t)
            if policy=='critical_pressure':return(-h[i],-m,-p,t)
            if policy=='fanout':return(-len(succ[i]),-h[i],-p,t)
            if policy=='blend1':return(-(h[i]+m),-p,t)
            if policy=='blend2':return(-(2*h[i]+m),-p,t)
            if policy=='blend3':return(-(h[i]+2*m),-p,t)
            return(t,)
        chosen=[];used=set()
        for i in sorted(sorted(ready),key=key):
            w=g[i][1:]
            if not any(q in used for q in w):
                chosen.append(i);used.update(w)
        if not chosen:raise AssertionError('ready frontier deadlock')
        for i in chosen:
            ready.remove(i)
            for q in g[i][1:]:remaining_load[q]-=1
        for i in chosen:
            for j in succ[i]:
                pending[j]-=1
                if pending[j]==0:ready.add(j)
        layers.append(tuple(chosen))
    if sum(map(len,layers))!=len(g):raise AssertionError('DAG incomplete')
    return tuple(layers)


def depth_search(gates,width,*,seeds=range(16)):
    """Use a fixed equal-candidate set; retain the exact baseline unless better."""
    seeds=tuple(seeds)
    if not 1<=len(seeds)<=128 or any(type(x) is not int for x in seeds):raise ValueError('seeds')
    dag=build_dag(gates,width);g,succ,_,edges=dag
    reverse_dag=build_dag(g[::-1],width)
    base=fixed_layers(g,width);best=(len(base),'fixed',None,'forward',base)
    height=max(dependency_height(succ),default=0)
    loads=[sum(q in x[1:] for x in g) for q in range(width)]
    lower=max([height,*loads],default=0)
    rows=[]
    for seed in seeds:
        for direction,d in (('forward',dag),('backward',reverse_dag)):
            for p in ('critical','pressure','critical_pressure','fanout','random','blend1','blend2','blend3'):
                layers=schedule(d,width,p,seed)
                if direction=='backward':layers=tuple(tuple(len(g)-1-i for i in layer) for layer in reversed(layers))
                out,receipt=_validate_layers(dag,layers)
                rows.append([seed,direction,p,len(layers)])
                if len(layers)<best[0]:best=(len(layers),p,seed,direction,layers)
    z,p,seed,direction,layers=best
    out,receipt=_validate_layers(dag,layers)
    return out,{'source_depth':len(base),'depth':z,'policy':p,'seed':seed,'direction':direction,'layer_indices':layers,
                'rows':rows,'dependency_edge_count':edges,'critical_path_lower_bound':height,
                'wire_load_lower_bound':max(loads,default=0),'combined_lower_bound':lower,
                'gate_occurrences':len(g),'width':width}
