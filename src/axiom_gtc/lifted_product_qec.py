"""Small abelian lifted products beyond two-block scalar bicycle codes."""
from .binomial_bicycle_bound import abelian_tables,polynomial_rows
from .sparse_geometry_qec import independent_rows,css_from_rows

def lifted_product_rows(factors,A,B):
    """Two 2x2 group-algebra matrices produce eight group data blocks.

    X checks (u,j) couple data (i,j) through A[u,i] and (u,v)
    through B[v,j]^T. Z checks (i,v) use B[v,j] and A[u,i]^T.
    Commutation follows from distributivity and commuting translations.
    """
    t=abelian_tables(factors);n=len(t[0])
    if n!=8 or len(A)!=4 or len(B)!=4:raise ValueError("64-data 2x2 lifted product")
    if any(type(x) is not int or not 0<=x<1<<n for x in (*A,*B)):raise ValueError("entry")
    def rows(m,transpose=False):
        return [polynomial_rows(x,t,transpose) if x else (0,)*n for x in m]
    a,b,at,bt=rows(A),rows(B),rows(A,True),rows(B,True)
    sx=[];sz=[]
    for u in range(2):
        for j in range(2):
            for g in range(n):
                x=0
                for i in range(2):x|=a[2*u+i][g]<<(n*(2*i+j))
                for v in range(2):x|=bt[2*v+j][g]<<(n*(4+2*u+v))
                if x:sx.append(x)
    for i in range(2):
        for v in range(2):
            for g in range(n):
                z=0
                for j in range(2):z|=b[2*v+j][g]<<(n*(2*i+j))
                for u in range(2):z|=at[2*u+i][g]<<(n*(4+2*u+v))
                if z:sz.append(z)
    return tuple(sx),tuple(sz)

def lifted_product_code(factors,A,B):
    return css_from_rows(64,*lifted_product_rows(factors,A,B))
