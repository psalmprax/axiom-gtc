"""Exact random-access execution of finite-field recurrence candidates.

A caller must use an independently certified candidate for a system claim;
these routines evaluate the declared recurrence, not an arbitrary model.
"""
import numpy as np

P=1_000_003


def _validate(candidate,n):
    lag,initial=candidate["lag"],candidate["initial"]
    if (candidate.get("modulus")!=P or type(n) is not int or not 0<=n<2**63 or
            type(lag) is not list or type(initial) is not list or
            not 0<=len(lag)<=128 or len(lag)!=len(initial) or
            any(type(v) is not int or not 0<=v<P for v in lag+initial)):
        raise ValueError("invalid finite-field recurrence or index")
    return np.array(lag,dtype=np.int64),np.array(initial,dtype=np.int64)


def polynomial_jump(candidate,n):
    """Binary powering of x modulo the monic annihilator."""
    lag,a=_validate(candidate,n)
    k=len(lag)
    if not k:
        return 0
    if n<k:
        return int(a[n])
    def mul(x,y):
        # k<=128, product/sum <=128*(P-1)^2 < int64 max.
        z=np.convolve(x,y)%P
        for i in range(len(z)-1,k-1,-1):
            z[i-k:i]=(z[i-k:i]-z[i]*lag[::-1])%P
        return z[:k].copy()
    out=np.zeros(k,dtype=np.int64)
    out[0]=1
    base=np.zeros(k,dtype=np.int64)
    if k==1:
        base[0]=(-lag[0])%P
    else:
        base[1]=1
    while n:
        if n&1:
            out=mul(out,base)
        n>>=1
        if n:
            base=mul(base,base)
    return int(out@a%P)


def bostan_mori(candidate,n):
    """Strong independent recurrence execution baseline using parity extraction."""
    lag,a=_validate(candidate,n)
    k=len(lag)
    if not k:
        return 0
    if n<k:
        return int(a[n])
    Q=np.r_[np.int64(1),lag]
    N=(np.convolve(a,Q)%P)[:k]
    while n:
        reverse=Q.copy()
        reverse[1::2]=(-reverse[1::2])%P
        N=(np.convolve(N,reverse)%P)[n&1::2].copy()
        Q=(np.convolve(Q,reverse)%P)[::2].copy()
        n>>=1
    if not len(N):
        return 0
    return int(int(N[0])*pow(int(Q[0]),-1,P)%P)


def prepare_matrix(system):
    """Validate an input once outside the timed random-access queries."""
    if system.get("modulus")!=P:
        raise ValueError("invalid field")
    rows=system["matrix"]
    if type(rows) is not list or not 1<=len(rows)<=128:
        raise ValueError("invalid dimension")
    d=len(rows)
    for row in rows+[system["left"],system["right"]]:
        if (type(row) is not list or len(row)!=d or
                any(type(x) is not int or not 0<=x<P for x in row)):
            raise ValueError("noncanonical matrix")
    return tuple(np.asarray(x,dtype=np.int64) for x in
                 (rows,system["left"],system["right"]))


def _index(n):
    if type(n) is not int or not 0<=n<2**63:
        raise ValueError("invalid matrix powering request")


def dense_jump(prepared,n):
    """Strong dense binary powering baseline with prepared matrix."""
    _index(n)
    A,u,v=prepared
    while n:
        if n&1:
            v=(A@v)%P
        n>>=1
        if n:
            A=(A@A)%P
    return int(u@v%P)


def matrix_jump(system,n):
    return dense_jump(prepare_matrix(system),n)


def prepare_powers(prepared,bits):
    if type(bits) is not int or not 1<=bits<=63:
        raise ValueError("invalid horizon")
    A,u,v=prepared
    powers=[A]
    for _ in range(bits-1):
        a=powers[-1]
        powers.append((a@a)%P)
    return powers,u,v


def cached_jump(cache,n):
    _index(n)
    powers,u,v=cache
    if n.bit_length()>len(powers):
        raise ValueError("index exceeds cached horizon")
    for j in range(n.bit_length()):
        if n>>j&1:
            v=(powers[j]@v)%P
    return int(u@v%P)


def prepare_compact(candidate,bits):
    """Compile the observed recurrence into a smaller companion realization.

    Call only after independent proof of the recurrence for the original
    system. All precomputed powers have order k rather than state size d.
    """
    lag,initial=_validate(candidate,0)
    k=len(lag)
    if type(bits) is not int or not 1<=bits<=63:
        raise ValueError("invalid horizon")
    if k==0:
        return None,initial,bits
    A=np.zeros((k,k),dtype=np.int64)
    A[0]=(-lag)%P
    if k>1:
        A[1:,:-1]=np.eye(k-1,dtype=np.int64)
    u=np.zeros(k,dtype=np.int64)
    u[-1]=1
    v=initial[::-1].copy()
    return prepare_powers((A,u,v),bits),initial,bits


def compact_jump(compiled,n):
    _index(n)
    cache,initial,bits=compiled
    if n.bit_length()>bits:
        raise ValueError("index exceeds cached horizon")
    if n<len(initial):
        return int(initial[n])
    return 0 if cache is None else cached_jump(cache,n)


def cache_bytes(cache):
    powers,u,v=cache
    return sum(a.nbytes for a in powers)+u.nbytes+v.nbytes
