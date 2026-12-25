"""Exact bounded-space reversible scheduling of a fixed XOR/AND DAG.
A pebble can be removed only when its parents are materialized. Measurement
uncomputation of AND uses a fresh outcome and conditional CZ, not free
erasure of an unknown quantum value. No claim of global Boolean optimality.
"""
from heapq import heappush,heappop

def _validate(n,nodes,outputs,budget):
    if not 2<=n<=64 or not 1<=len(nodes)<=16 or not 1<=budget<=len(nodes):raise ValueError('bounds')
    for i,(op,a,b) in enumerate(nodes,n):
        if op not in ('AND','XOR') or not 0<=a<i or not 0<=b<i or a==b:raise ValueError('DAG')
    if not outputs or any(not 0<=v<n+len(nodes) for v in outputs) or len(set(outputs))!=len(outputs):raise ValueError('outputs')

def plan(n,nodes,outputs,budget,*,measurement=True,max_states=500000):
    _validate(n,nodes,outputs,budget);k=len(nodes)
    parent=[sum(1<<(q-n) for q in (a,b) if q>=n) for _,a,b in nodes]
    outmask=sum(1<<(v-n) for v in outputs if v>=n)
    start=(0,0);dist={start:(0,0)};prev={};todo=[(0,0,start)]
    while todo:
        c,l,s=heappop(todo)
        if dist[s]!=(c,l):continue
        p,h=s
        if p==0 and h==outmask:break
        for i,(op,_,__) in enumerate(nodes):
            b=1<<i
            if (p&parent[i])!=parent[i]:continue
            add=not p&b
            if add and p.bit_count()>=budget:continue
            cost=int(op=='AND' and (add or not measurement))
            length=1 if op=='AND' and (add or not measurement) else 2
            q=p^b;hh=h|(q&outmask);ns=(q,hh);val=(c+cost,l+length)
            if val<dist.get(ns,(10**9,10**9)):
                dist[ns]=val;prev[ns]=(s,i,add)
                if len(dist)>max_states:raise ValueError('search state budget')
                heappush(todo,(*val,ns))
    else:raise ValueError('unreachable with declared workspace')
    path=[];s=(0,outmask)
    while s!=start:
        old,i,add=prev[s];path.append(('add' if add else 'drop',i+n));s=old
    path.reverse()
    return {'path':path,'optimal_costed':dist[(0,outmask)][0],'states':len(dist),'budget':budget,'measurement':measurement}

def lower(n,nodes,outputs,budget,proof,*,random_base=0):
    _validate(n,nodes,outputs,budget);loc={q:q for q in range(n)};free=set(range(n,n+budget));ops=[];done=set();rb=random_base;peak=n
    def emit_outputs():
        for q in outputs:
            if q in loc and q not in done:ops.append(('Z',(loc[q],),None,None));done.add(q)
    emit_outputs()
    for action,q in proof['path']:
        op,a,b=nodes[q-n]
        if a not in loc or b not in loc:raise ValueError('missing parents')
        x,y=loc[a],loc[b]
        if action=='add':
            if q in loc or not free:raise ValueError('slot ownership')
            t=min(free);free.remove(t);loc[q]=t
            if op=='AND':ops.append(('CCX',(x,y,t),None,None))
            else:ops.extend([('CX',(x,t),None,None),('CX',(y,t),None,None)])
            peak=max(peak,n+budget-len(free));emit_outputs()
        elif action=='drop':
            if q not in loc:raise ValueError('missing pebble')
            t=loc.pop(q)
            if op=='AND' and proof['measurement']:
                ops.extend([('HMR',(t,),rb,None),('CZ',(x,y),None,rb)]);rb+=1
            elif op=='AND':ops.append(('CCX',(x,y,t),None,None))
            else:ops.extend([('CX',(y,t),None,None),('CX',(x,t),None,None)])
            free.add(t)
        else:raise ValueError('action')
    if len(loc)!=n or done!=set(outputs):raise ValueError('incomplete schedule')
    count=sum(g[0]=='CCX' for g in ops)
    if count!=proof['optimal_costed']:raise ValueError('cost')
    return {'operations':ops,'width':peak,'costed':count,'measurements':rb-random_base,'random_base':random_base,'proof':proof}
