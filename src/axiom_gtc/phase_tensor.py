"""Binary tensor-train phase-function compression; numerical, not a gate compiler."""
import numpy as np

def tensor_train(values, max_rank):
    """Binary tensor-train SVD; return cores and reconstruction function input.
    Rank clipping is a numerical approximation, not an operator certificate.
    """
    v=np.asarray(values);n=v.size
    if n<2 or n&(n-1) or max_rank<1:raise ValueError("power of two and positive rank required")
    d=n.bit_length()-1;r=1;a=v.reshape(1,n);cores=[]
    for _ in range(d-1):
        a=a.reshape(r*2,-1)
        u,s,vh=np.linalg.svd(a,full_matrices=False)
        nr=min(max_rank,len(s));cores.append(u[:,:nr].reshape(r,2,nr))
        a=s[:nr,None]*vh[:nr,:];r=nr
    cores.append(a.reshape(r,2,1))
    return cores

def decode_train(cores):
    a=cores[0]
    for b in cores[1:]:a=np.tensordot(a,b,axes=([-1],[0]))
    return a.reshape(-1)
