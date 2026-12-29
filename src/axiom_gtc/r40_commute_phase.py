"""Proof-checked commutation scheduling for CNOT / local Z-rotation laws.

Noncommuting gate pairs induce the only semantic ordering constraints.
Same-target/control CNOTs and Z rotations on a CNOT control commute,
but still cannot run simultaneously on the same physical wire. Schedule
ready gates on disjoint wires; verify pair order and the full signature.
Commuting involution cancellation is a separate, independently verified
route.
"""
from collections import defaultdict
from .intrinsic_phase_rank import stream_phase_signature
from .continuous_heisenberg import PhaseAngle as A
from .r38_phase_portfolio import _cost
from .r39_phase_chart import _continuous_cost

def _wires(g):
    if g[0]=='CX' and len(g)==3:return (g[1],g[2])
    if g[0]=='R' and len(g)==4 and g[1]==0 and type(g[2]) is int and g[2]>0 and g[2].bit_count()==1:return (g[2].bit_length()-1,)
    raise ValueError('local CNOT / Z rotation grammar')

def commute(a,b):
    qa,qb=_wires(a),_wires(b)
    if a[0]==b[0]=='CX':return qa[0]!=qb[1] and qb[0]!=qa[1]
    if a[0]=='CX':return qa[1]!=qb[0]
    if b[0]=='CX':return qb[1]!=qa[0]
    return True


def simplify_commuting(gates):
    out=[];indices=defaultdict(list);removed=0;fused=0
    for g in gates:
        key=g[:3]
        stack=indices[key]
        if stack:
            j=stack[-1]
            if all(h is None or commute(g,h) for h in out[j+1:]):
                if g[0]=='CX':stack.pop();out[j]=None;removed+=2;continue
                a=out[j][3]+g[3];fused+=1
                if a==A():stack.pop();out[j]=None;fused+=1
                else:out[j]=('R',0,g[2],a)
                continue
        stack.append(len(out));out.append(g)
    return tuple(g for g in out if g is not None),removed,fused


def _dag(gates):
    controls=defaultdict(list);targets=defaultdict(list);rotations=defaultdict(list)
    outgoing=[[] for _ in gates];indegree=[0]*len(gates);wires=[]
    for i,g in enumerate(gates):
        qs=_wires(g);wires.append(qs)
        if g[0]=='CX':
            c,t=qs;prior=set(targets[c])|set(controls[t])|set(rotations[t])
            controls[c].append(i);targets[t].append(i)
        else:
            q=qs[0];prior=set(targets[q]);rotations[q].append(i)
        for j in sorted(prior):outgoing[j].append(i);indegree[i]+=1
    critical=[1]*len(gates)
    for i in range(len(gates)-1,-1,-1):
        critical[i]=1+max((critical[j] for j in outgoing[i]),default=0)
    return outgoing,indegree,critical,wires


def _schedule(gates,mode,dag):
    outgoing,base,critical,wires=dag;indegree=list(base);ready={i for i,d in enumerate(indegree) if not d}
    layers=[];order=[];remaining=defaultdict(int)
    for q in wires:
        for i in q:remaining[i]+=1
    while ready:
        def key(i):
            pressure=sum(remaining[q] for q in wires[i])
            if mode=='critical':return (-critical[i],-pressure,i)
            if mode=='age':return (i,)
            if mode=='pressure':return (-pressure,-critical[i],i)
            return (-critical[i],len(wires[i]),-pressure,i)
        used=set();layer=[]
        for i in sorted(ready,key=key):
            if used.intersection(wires[i]):continue
            used.update(wires[i]);layer.append(i)
        if not layer:raise ArithmeticError('scheduler empty layer')
        layers.append(tuple(layer));order.extend(layer);ready.difference_update(layer)
        for i in layer:
            for q in wires[i]:remaining[q]-=1
            for j in outgoing[i]:
                indegree[j]-=1
                if not indegree[j]:ready.add(j)
    if len(order)!=len(gates):raise ArithmeticError('dependency cycle')
    if not verify_order(gates,order):raise ArithmeticError('noncommuting reorder')
    return tuple(gates[i] for i in order),len(layers)


def verify_order(gates,order):
    """Independent max-position check of every forbidden pair order."""
    if len(order)!=len(gates) or set(order)!=set(range(len(gates))):return False
    pos={q:i for i,q in enumerate(order)}
    cmax=defaultdict(lambda:-1);tmax=defaultdict(lambda:-1);rmax=defaultdict(lambda:-1)
    for i,g in enumerate(gates):
        q=_wires(g);v=pos[i]
        if g[0]=='CX':
            c,t=q
            if max(tmax[c],cmax[t],rmax[t])>=v:return False
            cmax[c]=max(cmax[c],v);tmax[t]=max(tmax[t],v)
        else:
            q=q[0]
            if tmax[q]>=v:return False
            rmax[q]=max(rmax[q],v)
    return True

def optimize_commutation(n,program,*,continuous=False,bidirectional=False):
    program=tuple(program)
    if len(program)>20000:raise ValueError('scheduling work cap')
    sig=stream_phase_signature(n,program);costfn=_continuous_cost if continuous else _cost
    # Gate grammar and width checked by phase parser and cost function.
    base=costfn(n,program);options={'literal':dict(circuit=program,cost=base)}
    simple,removed,fused=simplify_commuting(program)
    if stream_phase_signature(n,simple)!=sig:raise ArithmeticError('commutation simplification signature')
    for prefix,gates in [('original',program)]+([('simplified',simple)] if simple!=program else []):
        for rev in ((False,True) if bidirectional else (False,)):
            gg=gates[::-1] if rev else gates;dag=_dag(gg)
            for mode in ('critical','age','pressure','rotation'):
                c,layers=_schedule(gg,mode,dag)
                if rev:c=c[::-1]
                cost=costfn(n,c)
                if cost[2]>layers:raise ArithmeticError('logical schedule depth')
                if stream_phase_signature(n,c)!=sig:raise ArithmeticError('independent phase law')
                if any(all(a<=b for a,b in zip(o['cost'],cost)) for o in options.values()):continue
                options[f'{prefix}-{mode}'+('-reverse' if rev else '')]=dict(circuit=c,cost=cost,layers=layers)
    selected=min((k for k,o in options.items() if all(a<=b for a,b in zip(o['cost'],base))),key=lambda k:(options[k]['cost'][0],options[k]['cost'][1],options[k]['cost'][2]))
    return dict(selected=selected,circuit=options[selected]['circuit'],cost=options[selected]['cost'],options=options,cancelled_cx=removed,fused_rotations=fused)
