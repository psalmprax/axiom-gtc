"""Experimental native Clifford+T lowering and parity-frame synthesis."""
from collections import defaultdict

PHASE=((),('T',),('S',),('S','T'),('Z',),('Z','T'),('SDG',),('TDG',))
INV={'S':'SDG','SDG':'S','T':'TDG','TDG':'T'}

def invert(g):
    return tuple((INV.get(op,op),*q) if not op.startswith('G') else ('G'+str(-int(op[1])%8),) for op,*q in reversed(g))
def phase(k,q):return tuple((op,q) for op in PHASE[k%8])
def ccx(a,b,t):
    return (('H',t),('CX',b,t),('TDG',t),('CX',a,t),('T',t),('CX',b,t),('TDG',t),('CX',a,t),('T',b),('T',t),('H',t),('CX',a,b),('T',a),('TDG',b),('CX',a,b))
def rccx(a,b,t):
    # Relative-phase implementation, used ONLY as conjugating compute/uncompute.
    return (('H',t),('T',t),('CX',b,t),('TDG',t),('CX',a,t),('T',t),('CX',b,t),('TDG',t),('H',t))
def native(g,relative=False):
    out=[];i=0
    while i<len(g):
        op,*q=g[i]
        if relative and op=='CCX' and i+2<len(g) and tuple(g[i])==tuple(g[i+2]) and g[i+1][0] in ('T','TDG','S','SDG','Z',*('P'+str(k) for k in range(8))) and tuple(g[i+1][1:])==(q[-1],):
            r=rccx(*q);out+=r+native([g[i+1]])+invert(r);i+=3;continue
        if op=='CCX':out+=ccx(*q)
        elif op=='CCZ':out+=(('H',q[-1]),)+ccx(*q)+(('H',q[-1]),)
        elif op=='CZ':out+=(('H',q[1]),('CX',*q),('H',q[1]))
        elif op=='SWAP':a,b=q;out+=(('CX',a,b),('CX',b,a),('CX',a,b))
        elif op=='Y':out+=(('Z',q[0]),('X',q[0]),('G2',))
        elif op.startswith('P'):out+=phase(int(op[1]),q[0])
        else:out.append((op,*q))
        i+=1
    return tuple(out)

def simplify(g):
    # Can cross only disjoint supports (or global phase). Fuse one-wire Z phases.
    powers={'T':1,'S':2,'Z':4,'SDG':6,'TDG':7};out=[];global_phase=0
    for gate in g:
        op,*q=gate
        if op.startswith('G'):global_phase+=int(op[1]);continue
        hit=None
        for i in range(len(out)-1,-1,-1):
            if set(q)&set(out[i][1:]):hit=i;break
        if hit is not None:
            p,*r=out[hit]
            if r==q and op in powers and p in powers:
                out[hit:hit+1]=phase(powers[op]+powers[p],q[0]);continue
            if tuple(out[hit])==tuple(gate) and op in ('H','X','CX'):
                out.pop(hit);continue
        out.append(tuple(gate))
    if global_phase%8:out.append(('G'+str(global_phase%8),))
    return tuple(out)

def basis(frame):
    out=[]
    for i,c in enumerate(frame):
        if c=='X':out.append(('H',i))
        elif c=='Y':out.extend((('SDG',i),('H',i)))
    return tuple(out)

def pauli_individual(rotations,pivot='last'):
    out=[]
    for p,k in rotations:
        qs=[i for i,c in enumerate(p) if c!='I']
        if not qs or not k:continue
        t=qs[-1] if pivot=='last' else qs[0];b=basis(p);c=tuple(('CX',i,t) for i in qs if i!=t)
        out+=b+c+phase(k,t)+invert(c)+invert(b)
    return tuple(out)

def pauli_blocks(blocks,pivot='last',reorder=False):
    out=[]
    for frame,rots in blocks:
        b=basis(frame);out+=b;current=set();t=None
        if reorder:
            combined=defaultdict(int)
            for p,k in rots:combined[p]=(combined[p]+k)%8
            rots=sorted(combined.items(),key=lambda z:(z[0],z[1]))
        for p,k in rots:
            qs={i for i,c in enumerate(p) if c!='I'}
            if not qs or not k:continue
            target=(t if t in qs else (max(qs) if pivot=='last' else min(qs)))
            if t!=target:
                if t is not None:out+= [('CX',i,t) for i in sorted(current)]
                current=set();t=target
            want=qs-{t};out+= [('CX',i,t) for i in sorted(current^want)];out+=phase(k,t);current=want
        if t is not None:out+= [('CX',i,t) for i in sorted(current)]
        out+=invert(b)
    return tuple(out)

def qft(n,relative=False):
    out=[]
    for j in range(n-1,-1,-1):
        out.append(('H',j))
        for i in range(j-1,-1,-1):
            if j-i==1:out.extend((('T',i),('T',j),('CX',i,j),('TDG',j),('CX',i,j)))
            else:out.extend((('CCX',i,j,n),('T',n),('CCX',i,j,n)))
    for i in range(n//2):out.append(('SWAP',i,n-1-i))
    return native(out,relative=relative)
