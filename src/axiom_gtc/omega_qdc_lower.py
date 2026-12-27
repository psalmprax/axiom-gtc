"""Exact-candidate generators for Boolean XOR/phase oracles.

Target bits are arbitrary, scratch bits start at zero and must be restored.
Verification and resource admission are deliberately external.
"""
from collections import defaultdict
from .gf2_quadratic import decompose,joint_decompose
from .omega_dataflow_frames import linear_network
MAX_GATES=200000
def bits(v):return [i for i in range(v.bit_length()) if v>>i&1]

def _result(n,k,phase,scratch,gates):
    if len(gates)>MAX_GATES:raise ValueError('gate budget')
    return {'width':n+(0 if phase else k)+scratch,'scratch':scratch,'gates':tuple(gates)}

def _fanout(controls,targets,base,phase=False):
    """Apply one monomial to an output direction via dirty-target conjugation."""
    q=list(controls);pre=[]
    if phase:
        if not q:return [('NEG',)],0
        if len(q)<=3:return [({1:'Z',2:'CZ',3:'CCZ'}[len(q)],*q)],0
        while len(q)>3:
            t=base+len(pre);pre.append(('CCX',q[0],q[1],t));q=[t,*q[2:]]
        return pre+[('CCZ',*q)]+pre[::-1],len(pre)
    if not targets:return [],0
    p=targets[0];frame=[('CX',p,t) for t in targets[1:]]
    while len(q)>2:
        t=base+len(pre);pre.append(('CCX',q[0],q[1],t));q=[t,*q[2:]]
    op={0:'X',1:'CX',2:'CCX'}[len(q)]
    return frame+pre+[(op,*q,p)]+pre[::-1]+frame[::-1],len(pre)

def lower_anf(n,polys,*,phase=False,shared=True):
    k=len(polys);base=n+(0 if phase else k);ops=[];scratch=0
    groups=defaultdict(list)
    for j,p in enumerate(polys):
        for m in p:groups[m].append(n+j)
    for m,ts in sorted(groups.items()):
        targets=[ts] if shared or phase else [[t] for t in ts]
        for t in targets:
            g,s=_fanout(bits(m),t,base,phase);ops.extend(g);scratch=max(scratch,s)
    return _result(n,k,phase,scratch,ops)

def _control_frame(n,a,b):
    # Replacing two identity rows gives an invertible frame exactly when
    # their 2x2 minor is nonsingular. Prefer minimum explicit CX count.
    choices=[]
    for i in range(n):
        for j in range(i+1,n):
            if (((a>>i)&1)*((b>>j)&1))^(((a>>j)&1)*((b>>i)&1)):
                rows=[1<<k for k in range(n)];rows[i]=a;rows[j]=b
                g=linear_network(rows);choices.append((len(g),i,j,g))
    if not choices:raise ValueError('dependent controls')
    _,i,j,g=min(choices);return i,j,g

def lower_quadratic(n,polys,*,phase=False,joint=True,pivot=0):
    if joint and n<=6:
        terms,linear,_=joint_decompose(polys,n,pivot=pivot,max_trials=30000)
    else:
        ts=[];ls=[]
        for i,p in enumerate(polys):
            factors,l,_=decompose(p,n,pivot=pivot);ts.extend((a,b,(i,)) for a,b in factors);ls.append(l)
        terms,linear=ts,ls
    ops=[];groups=defaultdict(set)
    for a,b,ts in terms:
        for t in ts:
            key=tuple(sorted((a,b)))
            if t in groups[key]:groups[key].remove(t)
            else:groups[key].add(t)
    for (a,b),ts in sorted(groups.items()):
        if not ts:continue
        i,j,frame=_control_frame(n,a,b)
        emit,_=_fanout([i,j],[n+t for t in sorted(ts)],n+len(polys),phase)
        ops.extend(frame+tuple(emit)+frame[::-1])
    ops.extend(lower_anf(n,linear,phase=phase)['gates'])
    return _result(n,len(polys),phase,0,ops)

def lower_xag(n,network,*,phase=False,group_size=1):
    """Collapse all XOR intermediates into affine frames of AND nodes.
    Materialize only the reachable nonlinear DAG per output group; uncompute
    in reverse order. Group size exposes a workspace/Toffoli trade-off.
    Two temporary parity wires suffice for each AND, reused throughout.
    """
    nodes=network['nodes'];outputs=network['outputs'];k=len(outputs);base=n+(0 if phase else k)
    expr=[];products={}
    # expression is a set of atoms; -1 is the constant 1, input atoms 0..n-1,
    # product atoms n+physical node number (never aliased with inputs).
    for i,(op,*args) in enumerate(nodes):
        if op=='CONST':e={-1} if args[0] else set()
        elif op=='INPUT':e={args[0]}
        elif op=='XOR':e=expr[args[0]]^expr[args[1]]
        elif op=='AND':
            a,b=expr[args[0]],expr[args[1]]
            if not a or not b:e=set()
            elif a=={-1}:e=set(b)
            elif b=={-1} or a==b:e=set(a)
            else:
                e={n+i};products[n+i]=(frozenset(a),frozenset(b))
        else:raise ValueError('network node')
        expr.append(e)
    allops=[];scratch=0
    for start in range(0,k,group_size):
        indices=range(start,min(k,start+group_size));needed=set()
        def visit(atom):
            if atom<n or atom in needed:return
            needed.add(atom)
            for e in products[atom]:
                for a in e:visit(a)
        for j in indices:
            for a in expr[outputs[j]]:visit(a)
        order=sorted(needed);loc={i:i for i in range(n)}
        loc.update({a:base+i for i,a in enumerate(order)})
        temp=base+len(order);compute=[];temps=0
        def control(e,t):
            if len(e)==1 and -1 not in e:return loc[next(iter(e))],[]
            return t,[('X',t) if v==-1 else ('CX',loc[v],t) for v in sorted(e)]
        for node in order:
            a,b=products[node];x,g=control(a,temp)
            y,h=control(b,temp+int(bool(g)))
            if x==y:raise ValueError('aliased product')
            temps=max(temps,int(bool(g))+int(bool(h)))
            compute.extend(g+h+[('CCX',x,y,loc[node])]+h[::-1]+g[::-1])
        emit=[]
        for j in indices:
            for a in sorted(expr[outputs[j]]):
                if phase:emit.append(('NEG',) if a==-1 else ('Z',loc[a]))
                else:emit.append(('X',n+j) if a==-1 else ('CX',loc[a],n+j))
        allops.extend(compute+emit+compute[::-1]);scratch=max(scratch,len(order)+temps)
        if len(allops)>MAX_GATES:raise ValueError('gate budget')
    return _result(n,k,phase,scratch,allops)

def lower_dirty_anf(n,polys,*,phase=False):
    """No clean workspace: recursive borrowed-bit commutators.
    A toggles b by P, B toggles target by b*Q (or adds that phase);
    A B A B cancels b's unknown state and yields P*Q. Subcalls
    restore all other wires. Extra gates trade for fewer clean qubits.
    """
    k=len(polys);w=n+(0 if phase else k);ops=[]
    def extend(*parts):
        if sum(map(len,parts))>MAX_GATES:raise ValueError('dirty gate budget')
        return [g for part in parts for g in part]
    def spare(q,t=None):
        b=next((i for i in range(w) if i not in q and i!=t),None)
        if b is None:raise ValueError('no borrowed bit')
        return b
    def mx(q,t):
        if len(q)<=2:return [({0:'X',1:'CX',2:'CCX'}[len(q)],*q,t)]
        b=spare(q,t);i=(len(q)+1)//2
        a=mx(q[:i],b);c=mx([b,*q[i:]],t)
        return extend(a,c,a,c)
    def mz(q):
        if len(q)<=3:return [({0:'NEG',1:'Z',2:'CZ',3:'CCZ'}[len(q)],*q)]
        b=spare(q);i=(len(q)+1)//2
        a=mx(q[:i],b);c=mz([b,*q[i:]])
        return extend(a,c,a,c)
    groups=defaultdict(list)
    for i,p in enumerate(polys):
        for m in p:groups[m].append(n+i)
    for m,ts in sorted(groups.items()):
        if phase:g=mz(bits(m))
        else:
            t=ts[0];frame=[('CX',t,b) for b in ts[1:]]
            g=extend(frame,mx(bits(m),t),frame[::-1])
        if len(ops)+len(g)>MAX_GATES:raise ValueError('dirty gate budget')
        ops.extend(g)
    return _result(n,k,phase,0,ops)
