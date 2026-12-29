"""Small exact density-matrix QEC control under local coherent/non-Pauli noise.

Five-qubit perfect code, sequential physical ancilla extraction and
observed syndrome correction, then ideal terminal recovery. Not a qLDPC
family threshold, not a model of R40's large-code coherent dynamics.
"""
import numpy as np
from itertools import product
from functools import reduce

I=np.eye(2,dtype=complex);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1,-1]).astype(complex)
P={"I":I,"X":X,"Y":Y,"Z":Z}
GEN=("XZZXI","IXZZX","XIXZZ","ZXIXZ")

def kron_word(w):return reduce(np.kron,(P[a] for a in w))
def code():
    s=tuple(kron_word(w) for w in GEN);lx=kron_word("XXXXX");lz=kron_word("ZZZZZ");d=32
    proj=np.eye(d,dtype=complex)
    for a in (*s,lz):proj=proj@(np.eye(d)+a)/2
    vals,vec=np.linalg.eigh(proj);a=vec[:,np.argmax(vals)];b=lx@a;v=np.column_stack((a,b))
    if not np.allclose(v.conj().T@v,np.eye(2)):raise ArithmeticError("code isometry")
    if any(not np.allclose(g@v,v) for g in s):raise ArithmeticError("stabilizer")
    corr={0:(None,"I")}
    for q in range(5):
        for p in "XYZ":
            word="I"*q+p+"I"*(4-q);e=kron_word(word)
            syndrome=sum(int(not np.allclose(e@g,g@e))<<j for j,g in enumerate(s))
            if syndrome in corr:raise ArithmeticError("syndrome collision")
            corr[syndrome]=(q,p)
    if len(corr)!=16:raise ArithmeticError("perfect code syndromes")
    bell=np.zeros((32,2),complex);bell[:,0]=a/np.sqrt(2);bell[:,1]=b/np.sqrt(2);psi=bell.ravel()
    return s,v,corr,psi

def left(r,u,sites,n):
    sites=tuple(sites);rest=tuple(i for i in range(2*n) if i not in sites);perm=sites+rest
    a=np.transpose(r.reshape((2,)*(2*n)),perm).reshape(1<<len(sites),-1)
    b=(u@a).reshape((2,)*(2*n))
    return np.transpose(b,np.argsort(perm)).reshape(r.shape)
def apply(r,u,sites,n):
    a=left(r,u,sites,n)
    # Right multiplication via transpose, avoiding conjugation mistakes.
    return left(a.T,u.conj(),sites,n).T
def channel(r,kraus,sites,n):
    return sum((apply(r,k,sites,n) for k in kraus),np.zeros_like(r))
def local_channel(kind,p):
    if not 0<=p<=1:raise ValueError("noise strength")
    if kind=="off":return (I,)
    if kind=="coherent":return (np.sqrt(1-p)*I-1j*np.sqrt(p)*X,)
    if kind=="coherent_twirl":return (np.sqrt(1-p)*I,np.sqrt(p)*X)
    if kind=="damping":
        return (np.diag([1,np.sqrt(1-p)]).astype(complex),np.array([[0,np.sqrt(p)],[0,0]],complex))
    if kind=="damping_twirl":
        a=(1+np.sqrt(1-p))**2/4;b=p/4;c=(1-np.sqrt(1-p))**2/4
        return (np.sqrt(a)*I,np.sqrt(b)*X,np.sqrt(b)*Y,np.sqrt(c)*Z)
    if kind=="depolarizing":return (np.sqrt(1-p)*I,*(np.sqrt(p/3)*a for a in (X,Y,Z)))
    raise ValueError("channel")

def controlled(p):
    u=np.zeros((4,4),complex);u[:2,:2]=I;u[2:,2:]=P[p];return u

def extract(r,word,kraus,readout):
    # data5, reference1, ancilla1; ancilla preparation +, then CP gates,
    # local channel on each of the two acted-on wires; all other data idle
    # channels deliberately omitted from this representative circuit.
    plus=np.ones(2,complex)/np.sqrt(2);minus=np.array([1,-1],complex)/np.sqrt(2)
    a=np.kron(r,np.outer(plus,plus.conj()));a=channel(a,kraus,(6,),7)
    for q,p in enumerate(word):
        if p=="I":continue
        a=apply(a,controlled(p),(6,q),7)
        a=channel(a,kraus,(6,),7);a=channel(a,kraus,(q,),7)
    # One final local ancilla channel before measurement.
    a=channel(a,kraus,(6,),7)
    a=a.reshape(64,2,64,2)
    r0=np.einsum("a,iajb,b->ij",plus.conj(),a,plus,optimize=True)
    r1=np.einsum("a,iajb,b->ij",minus.conj(),a,minus,optimize=True)
    return ((1-readout)*r0+readout*r1-1j*0,(1-readout)*r1+readout*r0-1j*0)

def observed_cycle(r,kind,p,corr):
    k=local_channel(kind,p);readout=0 if kind=="off" else p
    branches={0:r}
    for j,w in enumerate(GEN):
        out={}
        for s,a in branches.items():
            for bit,b in enumerate(extract(a,w,k,readout)):out[s|(bit<<j)]=b
        branches=out
    ans=np.zeros_like(r)
    for s,a in branches.items():
        q,pau=corr[s]
        if q is not None:a=apply(a,P[pau],(q,),6);a=channel(a,k,(q,),6)
        ans+=a
    return ans

def ideal_terminal(r,stabilizers,corr):
    ans=np.zeros_like(r);d=32
    for s in range(16):
        proj=np.eye(d,dtype=complex)
        for j,g in enumerate(stabilizers):proj=proj@(np.eye(d)+(-1 if s>>j&1 else 1)*g)/2
        a=apply(r,proj,tuple(range(5)),6);q,p=corr[s]
        if q is not None:a=apply(a,P[p],(q,),6)
        ans+=a
    return ans

def metrics(r,psi):
    pure=np.outer(psi,psi.conj());trace=np.trace(r);herr=np.max(np.abs(r-r.conj().T))
    ev=np.linalg.eigvalsh((r+r.conj().T)/2)
    if abs(trace-1)>1e-9 or herr>1e-9 or ev[0]<-1e-9:raise ArithmeticError("density nonphysical")
    fid=float(np.real(psi.conj()@r@psi))
    td=float(np.sum(np.abs(np.linalg.eigvalsh((r-pure+(r-pure).conj().T)/2)))/2)
    return {"entanglement_infidelity":max(0.,1-fid),"bell_choi_trace_distance":td,
        "trace_error":abs(float(trace.real)-1),"min_eigenvalue":float(ev[0])}

def knill_laflamme(v):
    errors=[np.eye(32,dtype=complex)]
    for q in range(5):
        for p in "XYZ":errors.append(kron_word("I"*q+p+"I"*(4-q)))
    maxerr=0.
    for a,b in product(errors,repeat=2):
        m=v.conj().T@a.conj().T@b@v;maxerr=max(maxerr,float(np.max(np.abs(m-np.trace(m)*np.eye(2)/2))))
    best=None
    for q in range(5):
        for r in range(q+1,5):
            for a,b in product("XYZ",repeat=2):
                w=["I"]*5;w[q]=a;w[r]=b;e=kron_word("".join(w))
                for i,f in enumerate(errors):
                    m=v.conj().T@e.conj().T@f@v;err=float(np.max(np.abs(m-np.trace(m)*np.eye(2)/2)))
                    if err>.5:best={"two_site_pauli":"".join(w),"single_error_index":i,"nonscalar_residual":err};break
                if best:break
            if best:break
        if best:break
    return {"single_error_pair_count":len(errors)**2,"maximum_nonscalar_residual":maxerr,"negative_control":best}
