"""Opt-in fixed integer matrix certificates and exact rank-at-most-two execution."""
from dataclasses import dataclass
from math import gcd

CAP=256_000
WORD=(1<<63)-1

@dataclass(frozen=True)
class Rank2SkeletonCertificate:
    rows: tuple
    columns: tuple

def _matrix(a, cap=CAP):
    if type(a) is not tuple or not a or type(a[0]) is not tuple or not a[0]:
        raise ValueError("matrix must be a nonempty rectangular tuple")
    m,k=len(a),len(a[0])
    if m*k>cap:raise ValueError("entry cap")
    for row in a:
        if type(row) is not tuple or len(row)!=k:
            raise ValueError("matrix shape")
        if any(type(x) is not int or abs(x)>WORD for x in row):
            raise ValueError("coefficient not bounded int64")
    return m,k

def _discover(a, m, k):
    for i,row in enumerate(a):
        j=next((x for x,v in enumerate(row) if v),None)
        if j is not None:break
    else:return Rank2SkeletonCertificate((),())
    p=a[i][j]
    for r in range(i+1,m):
        for s in range(k):
            if p*a[r][s]!=a[r][j]*a[i][s]:
                return Rank2SkeletonCertificate((i,r),(j,s))
    return Rank2SkeletonCertificate((i,),(j,))

def _canonical_indices(indices,n,rank):
    return (type(indices) is tuple and len(indices)==rank and
            all(type(x) is int and 0<=x<n for x in indices) and len(set(indices))==rank)

def _verify(a, cert, m, k):
    if type(cert) is not Rank2SkeletonCertificate or type(cert.rows) is not tuple:raise ValueError("invalid certificate")
    r=len(cert.rows)
    if r>2 or not _canonical_indices(cert.rows,m,r) or not _canonical_indices(cert.columns,k,r):
        raise ValueError("invalid skeleton")
    if not r:
        if any(any(row) for row in a):raise ValueError("forged rank zero")
        return 1,(),tuple(() for _ in a)
    basis=tuple(a[i] for i in cert.rows)
    j=cert.columns[0]
    p=basis[0][j]
    if r==1:
        d=p
        coeff=tuple((row[j],) for row in a)
    else:
        s=cert.columns[1]
        q,u,v=basis[0][s],basis[1][j],basis[1][s]
        d=p*v-q*u
        coeff=tuple((row[j]*v-row[s]*u,p*row[s]-q*row[j]) for row in a)
    if not d:raise ValueError("singular certificate")
    # A common divisor does not alter any reconstruction equation.
    common = abs(d)
    for row in coeff:
        for value in row:
            common = gcd(common, value)
    if common > 1:
        d //= common
        coeff = tuple(tuple(z // common for z in row) for row in coeff)
    if d<0:
        d=-d
        coeff=tuple(tuple(-z for z in row) for row in coeff)
    # Exact unbounded products, bounded by the validated input/coeff sizes.
    # Replay every entry, not only pivots or modular residues.
    for row,c in zip(a,coeff):
        if r==1:
            ok=all(d*x==c[0]*y for x,y in zip(row,basis[0]))
        else:
            ok=all(d*x==c[0]*y+c[1]*z for x,y,z in zip(row,basis[0],basis[1]))
        if not ok:raise ValueError("certificate reconstruction mismatch")
    return d,basis,coeff

def discover_rank2_skeleton(matrix):
    """Propose first lexicographic pivot and witness minor; verify separately."""
    return _discover(matrix, *_matrix(matrix))


def verify_rank2_skeleton(matrix, certificate):
    """Check all entries with exact stdlib integer arithmetic, with no NumPy."""
    try:
        _verify(matrix, certificate, *_matrix(matrix))
    except ValueError:
        return False
    return True


def prepare_rank2_skeleton(matrix, certificate=None):
    """Verify once, then return an exact executor for changing int64 RHS arrays.

    Invalid certificates and requests, or arithmetic outside conservative
    signed-word bounds, raise ValueError. There is no implicit default adoption.
    The input matrix and certificate are immutable; the RHS is snapshotted
    before admission checks. Callers must not mutate it during that copy.
    """
    m,k=_matrix(matrix)
    if certificate is None:
        certificate=_discover(matrix,m,k)
    d,b,c=_verify(matrix,certificate,m,k)
    r=len(b)
    if d>WORD or any(abs(z)>WORD for row in c for z in row):
        raise ValueError("packed replay arithmetic cap")
    width=k*max((abs(x) for row in b for x in row),default=0)
    weight=max((sum(map(abs,row)) for row in c),default=0)
    packed=None
    float_packed=None

    def execute(rhs):
        nonlocal packed,float_packed
        import numpy as np
        if type(rhs) is not np.ndarray or rhs.ndim!=2 or rhs.dtype!=np.int64 or rhs.shape[0]!=k:
            raise ValueError("expected exact int64 matrix")
        n=rhs.shape[1]
        if n<1 or max(k,m)*n>CAP:
            raise ValueError("right/output entry cap")
        rhs=rhs.copy(order="C")
        rhsmax=max(abs(int(rhs.min())),abs(int(rhs.max())))
        if max(width*rhsmax,weight*width*rhsmax)>WORD:
            raise ValueError("int64 accumulation cap")
        if not r:
            return np.zeros((m,n),dtype=np.int64)
        if packed is None:
            packed=(np.array(b,dtype=np.int64),np.array(c,dtype=np.int64))
        bb,cc=packed
        limit=1<<53
        if max(width*rhsmax,weight*width*rhsmax,width,weight,rhsmax)<=limit:
            # The absolute bounds cover all BLAS partial sums and products.
            if float_packed is None:
                float_packed=(bb.astype(np.float64),cc.astype(np.float64))
            bf,cf=float_packed
            raw=(cf@(bf@rhs.astype(np.float64))).astype(np.int64)
        else:
            raw=cc@(bb@rhs)
        # Exact reconstruction proves divisibility before any division.
        return raw if d==1 else raw//d

    return execute
