"""Finite exact Fourier experiment, not a sub-n-log-n algorithm.

Radix-two NTT and rectangular Cooley-Tukey layout over F_998244353.
The grid changes movement/schedule, not asymptotic complexity. Base-256
integer multiplication rejects before modular coefficient ambiguity.
"""
P=998244353
ROOT=3
MAX_N=16384

def _radix(a, inverse):
    n=len(a);a=list(a);j=0
    for i in range(1,n):
        bit=n>>1
        while j&bit:j^=bit;bit>>=1
        j^=bit
        if i<j:a[i],a[j]=a[j],a[i]
    m=2
    while m<=n:
        w=pow(ROOT,(P-1)//m,P)
        if inverse:w=pow(w,P-2,P)
        for i in range(0,n,m):
            v=1
            for j in range(i,i+m//2):
                x,y=a[j],a[j+m//2]*v%P
                a[j]=(x+y)%P;a[j+m//2]=(x-y)%P;v=v*w%P
        m*=2
    if inverse:
        inv=pow(n,P-2,P);a=[x*inv%P for x in a]
    return a

def transform(values, *, inverse=False, grid=False):
    """Exact bounded transform; grid uses two batches of shorter NTTs."""
    from itertools import islice
    a=list(islice(values,MAX_N+1));n=len(a)
    if not n or n>MAX_N or n&(n-1):raise ValueError('require bounded power-of-two length')
    if any(type(x) is not int or not 0<=x<P for x in a):raise ValueError('require canonical field residues')
    if not grid:return _radix(a,inverse)
    r=1<<((n.bit_length()-1)//2);c=n//r
    omega=pow(ROOT,(P-1)//n,P)
    if inverse:omega=pow(omega,P-2,P)
    rows=[_radix(a[i::r],inverse) for i in range(r)]
    out=[0]*n
    for k in range(c):
        step=pow(omega,k,P);twiddle=1;column=[]
        for i in range(r):
            column.append(rows[i][k]*twiddle%P);twiddle=twiddle*step%P
        col=_radix(column,inverse)
        for j,x in enumerate(col):out[k+c*j]=x
    return out

def multiply(a,b,*,grid=False):
    """Exact signed base-256 integer multiplication, up to 8192 bytes/input."""
    if type(a) is not int or type(b) is not int:raise TypeError('exact integers required')
    if max(a.bit_length(),b.bit_length())>65536:raise ValueError('research operand ceiling')
    if not a or not b:return 0
    x=list(abs(a).to_bytes((a.bit_length()+7)//8,'little'))
    y=list(abs(b).to_bytes((b.bit_length()+7)//8,'little'))
    if min(len(x),len(y))*max(x)*max(y)>=P:raise ValueError('coefficient bound exceeds modulus')
    need=len(x)+len(y)-1;n=1<<(need-1).bit_length()
    u=transform(x+[0]*(n-len(x)),grid=grid);v=transform(y+[0]*(n-len(y)),grid=grid)
    coeff=transform([i*j%P for i,j in zip(u,v)],inverse=True,grid=grid)
    if any(coeff[need:]):raise ArithmeticError('nonzero padding')
    carry=0;out=bytearray()
    for c in coeff[:need]:
        carry+=c;out.append(carry&255);carry>>=8
    while carry:out.append(carry&255);carry>>=8
    z=int.from_bytes(out,'little');return -z if (a<0)!=(b<0) else z
