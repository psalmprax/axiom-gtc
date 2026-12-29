"""Word-level shared half-degree derivative normalization with exact checks.

For D=a²+x b² and N=n0²+x n1², solve a*t_j=n_j mod b.
Then r0=quotient(n0+a*t0,b)+x*t1, r1=quotient(n1+a*t1,b)+t0.
R=r0²+x*r1² satisfies R D'=N mod D. Works with unscaled nonmonic D.
This is a new evaluator algorithm at the word level, not reversible lowering.
"""
from collections import Counter
from .r45_projective import F
from .r42_syndrome_character import dual_tables

class Arithmetic:
    def __init__(self):self.counts=Counter()
    def mul(self,a,b):
        if not a or not b:return 0
        if a==1:return b
        if b==1:return a
        self.counts['nontrivial_products']+=1
        return F.mul(a,b)
    def inv(self,a):
        if not a:raise ValueError('zero inverse')
        if a!=1:self.counts['nontrivial_inverses']+=1
        return F.inv(a)
    def sqrt(self,a):
        self.counts['linear_sqrt']+=1;return F.power(a,2048)
    def sq(self,a):
        self.counts['linear_square']+=1;return F.square(a)
    @staticmethod
    def trim(x):
        x=list(x)
        while x and not x[-1]:x.pop()
        return x
    def add(self,a,b):return self.trim([(a[i] if i<len(a) else 0)^(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b)))])
    def product(self,a,b):
        if not a or not b:return []
        o=[0]*(len(a)+len(b)-1)
        for i,u in enumerate(a):
            for j,v in enumerate(b):o[i+j]^=self.mul(u,v)
        return self.trim(o)
    def div(self,a,b,lead_inv=None):
        a=self.trim(a);b=self.trim(b)
        if not b:raise ValueError('zero divisor')
        q=[0]*max(0,len(a)-len(b)+1)
        if not q:return [],a
        inv=self.inv(b[-1]) if lead_inv is None else lead_inv
        while len(a)>=len(b):
            k=len(a)-len(b);v=self.mul(a[-1],inv);q[k]=v
            for i,u in enumerate(b[:-1]):a[i+k]^=self.mul(v,u)
            a.pop();a=self.trim(a)
        return self.trim(q),a
    def mod(self,a,b):return self.div(a,b)[1]
    def inverse_mod(self,B,A):
        A=self.trim(A);B=self.trim(B);u=[];v=[1]
        while B:
            q,R=self.div(A,B);A,B=B,R;u,v=v,self.add(u,self.product(q,v))
        if len(A)!=1:raise ValueError('non-squarefree locator')
        inv=self.inv(A[0])
        return self.trim([self.mul(z,inv) for z in u])

def _check(N,D):
    if not D or not D[-1] or len(D)%2 or len(D)<4 or len(N)>=len(D):raise ValueError('odd nonconstant locator and proper numerator')

def baseline(N,D):
    _check(N,D);A=Arithmetic();der=[D[j] if j&1 else 0 for j in range(1,len(D))]
    i=A.inverse_mod(der,D);R=A.mod(A.product(N,i),D)
    return R,dict(A.counts)

def joint(N,D):
    _check(N,D);A=Arithmetic();a=[A.sqrt(c) for c in D[::2]];b=[A.sqrt(c) for c in D[1::2]]
    n0=[A.sqrt(c) for c in N[::2]];n1=[A.sqrt(c) for c in N[1::2]]
    # Shared inverse and quotient divisor. One inverse for both RHS solves.
    p=A.inverse_mod(a,b);ci=A.inv(b[-1]);ts=[];qs=[]
    for n in (n0,n1):
        _,t=A.div(A.product(p,n),b,ci)
        q,r=A.div(A.add(n,A.product(a,t)),b,ci)
        if r:raise ArithmeticError('joint modular solve remainder')
        ts.append(t);qs.append(q)
    r0=A.add(qs[0],[0]+ts[1]);r1=A.add(qs[1],ts[0]);R=[0]*(2*max(len(r0),len(r1)))
    for i,c in enumerate(r0):R[2*i]=A.sq(c)
    for i,c in enumerate(r1):R[2*i+1]=A.sq(c)
    return A.trim(R),dict(A.counts)

def transformed_mask(x,original,Ux):
    """Classically map binary dot-product mask to evaluator N/D'."""
    den=F.mul(x,Ux)
    if not den:raise ValueError('zero fixed root denominator')
    fw,rv=dual_tables(12)
    return fw[F.mul(rv[original],F.inv(den))]
