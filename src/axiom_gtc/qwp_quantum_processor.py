"""Typed deterministic execution dispatch using existing exact and MPS engines."""
import numpy as np
from .exact_frame_simulator import FactoredFrameSimulator
from .mps import MatrixProductState
ARITY={"H":1,"X":1,"Z":1,"S":1,"SDG":1,"T":1,"TDG":1,"CX":2,"CZ":2}
INVERSE={"H":"H","X":"X","Z":"Z","S":"SDG","SDG":"S","T":"TDG","TDG":"T","CX":"CX","CZ":"CZ"}
def compile_gates(n,words):
    if type(n)is not int or not 1<=n<=256:raise ValueError("width")
    ops=[];count=0
    for g in words:
        if not isinstance(g,(tuple,list)) or not g or g[0] not in ARITY or len(g)!=1+ARITY[g[0]] or len(set(g[1:]))!=len(g[1:]) or any(type(q)is not int or not 0<=q<n for q in g[1:]):raise ValueError("gate domain")
        g=tuple(g);count+=1
        if ops and ops[-1]==(INVERSE[g[0]],*g[1:]):ops.pop()
        else:ops.append(g)
    return dict(n=n,source_gates=count,gates=ops)
def execute(program,backend="exact",max_support=65536,max_bond=64,max_total_support=None):
    n=program["n"];compiled=compile_gates(n,program["gates"]);ops=compiled["gates"]
    if backend=="exact":
        return FactoredFrameSimulator(n,max_support=max_support,max_steps=max(1,len(ops)),max_total_support=max_total_support).run(ops)
    if backend!="mps" or n<2 or n>64:raise ValueError("backend")
    h=np.array([[1,1],[1,-1]],complex)/np.sqrt(2);x=np.array([[0,1],[1,0]],complex)
    one={"H":h,"X":x,"Z":np.diag([1,-1]),"S":np.diag([1,1j]),"SDG":np.diag([1,-1j]),"T":np.diag([1,np.exp(1j*np.pi/4)]),"TDG":np.diag([1,np.exp(-1j*np.pi/4)])}
    cx=np.eye(4,dtype=complex);cx[[2,3]]=cx[[3,2]]
    swap=np.eye(4,dtype=complex);swap[[1,2]]=swap[[2,1]]
    cz=np.diag([1,1,1,-1]).astype(complex)
    steps=sum(1 if len(g)==2 else 2*abs(g[1]-g[2])-1 for g in ops)
    m=MatrixProductState(n,max_bond=max_bond,max_steps=max(1,steps))
    for op,*qs in ops:
        if len(qs)==1:m.one(qs[0],one[op]);continue
        i,j=sorted(qs);g=cx if op=="CX" else cz
        if qs[0]!=i:g=swap@g@swap
        m.distant_two(i,j,g)
    return m
