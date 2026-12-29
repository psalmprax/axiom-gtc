"""Bounded reversible polynomial transfer-tree experiment.

Every variable DAG node has its own initially-clean coefficient bank. Pure
linear or bilinear operations are emitted in exact native monomial gates;
measured cleanup visits nodes in reverse topological order while every parent
operand is still available. No claimed in-place overwrite or hidden pebble.
The large clean-bank cost is reported, not optimized away.
"""
from dataclasses import dataclass
from collections import Counter
from .r45_projective import F, kappa, lx, Emitter
from .r46_convolution import convolution_gates, convolution_cleanup, convolution_cost, reference

@dataclass(frozen=True)
class Poly:
    coeff: tuple
    wires: tuple=()
    @property
    def known(self):return not self.wires
    @property
    def n(self):return len(self.coeff)


class Tree:
    def __init__(self,m):
        if type(m) is not int or not 1<=m<=35:raise ValueError('head count')
        self.m=m;self.width=24*m;self.nodes=[]
        self.input_ccx=0
    def const(self,v):
        v=list(v)
        while len(v)>1 and not v[-1]:v.pop()
        return Poly(tuple(v or [0]))
    def new(self,coeff,op,args):
        n=12*len(coeff);p=Poly(tuple(coeff),tuple(range(self.width,self.width+n)));self.width+=n
        self.nodes.append((p,op,args));return p
    def add(self,*args):
        args=tuple(a for a in args if not (a.known and a.coeff==(0,)))
        if not args:return self.const([0])
        if len(args)==1:return args[0]
        # Repeated identical symbols over characteristic two cancel exactly.
        unique=[]
        for a in args:
            if a in unique:unique.remove(a)
            else:unique.append(a)
        args=tuple(unique)
        if not args:return self.const([0])
        if len(args)==1:return args[0]
        n=max(a.n for a in args);z=[0]*n
        for a in args:
            for i,v in enumerate(a.coeff):z[i]^=v
        if all(a.known for a in args):return self.const(z)
        return self.new(z,'add',args)
    def mul(self,a,b):
        if a.known and a.coeff==(0,) or b.known and b.coeff==(0,):return self.const([0])
        if a.known and a.coeff==(1,):return b
        if b.known and b.coeff==(1,):return a
        z=reference(12,a.coeff,b.coeff)
        if a.known and b.known:return self.const(z)
        if a.known or b.known:
            if not a.known:a,b=b,a
            return self.new(z,'linmul',(a,b))
        if set(a.wires)&set(b.wires):raise ValueError('overlapping bilinear operands')
        return self.new(z,'mul',(a,b))
    def heads(self,heads):
        return tuple(Poly(((h&4095)^F.mul(2*i,h>>12),h>>12),tuple(range(24*i,24*(i+1)))) for i,h in enumerate(heads))
    def leaf(self,i):return (self.const([0]),self.const([1]),self.const([kappa(i),1,1]),self.P[i])
    def mm(self,A,B,mode):
        a,b,c,d=A;e,f,g,h=B
        if mode=='strassen' and not any(x.known for x in A+B):
            s1=self.mul(self.add(a,d),self.add(e,h));s2=self.mul(self.add(c,d),e)
            s3=self.mul(a,self.add(f,h));s4=self.mul(d,self.add(g,e));s5=self.mul(self.add(a,b),h)
            s6=self.mul(self.add(c,a),self.add(e,f));s7=self.mul(self.add(b,d),self.add(g,h))
            return (self.add(s1,s4,s5,s7),self.add(s3,s5),self.add(s2,s4),self.add(s1,s2,s3,s6))
        return (self.add(self.mul(a,e),self.mul(b,g)),self.add(self.mul(a,f),self.mul(b,h)),
                self.add(self.mul(c,e),self.mul(d,g)),self.add(self.mul(c,f),self.mul(d,h)))
    def mv(self,A,v):
        a,b,c,d=A;x,y=v
        return self.add(self.mul(a,x),self.mul(b,y)),self.add(self.mul(c,x),self.mul(d,y))
    def matrix(self,l,r,mode):
        if r-l==1:return self.leaf(l)
        k=(l+r)//2;return self.mm(self.matrix(l,k,mode),self.matrix(k,r,mode),mode)
    def apply_interval(self,l,r,v,mode,cutoff):
        if r-l<=cutoff:
            for i in range(r-1,l-1,-1):v=self.mv(self.leaf(i),v)
            return v
        k=(l+r)//2;tail=self.apply_interval(k,r,v,mode,cutoff);return self.mv(self.matrix(l,k,mode),tail)
    def synth(self,heads,mode='direct',cutoff=1):
        if len(heads)!=self.m or mode not in ('direct','strassen') or not 1<=cutoff<=35:raise ValueError('synthesis shape')
        self.P=self.heads(heads);v=(self.const([1]),self.P[-1]);return self.apply_interval(0,self.m-1,v,mode,cutoff)
    def _lin_spec(self,p,op,args):
        """Return exact constant bits and (source bit, output parity) rows.
        This is linear-affine in actual input coefficient bits.
        """
        constant=0;rows={}
        if op=='add':
            for a in args:
                if a.known:
                    constant^=sum(x<<(12*i) for i,x in enumerate(a.coeff))
                else:
                    for i,q in enumerate(a.wires):rows[q]=rows.get(q,0)^(1<<i)
        elif op=='linmul':
            a,b=args
            assert a.known and not b.known
            for i,q in enumerate(b.wires):
                j,bit=divmod(i,12);v=sum(F.mul(x,1<<bit)<<(12*(j+k)) for k,x in enumerate(a.coeff));rows[q]=v
        else:raise ValueError(op)
        return constant,rows
    def input_chart(self):
        for i,p in enumerate(self.P):
            yield from lx(tuple(F.mul(2*i,1<<j) for j in range(12)),p.wires[12:],p.wires[:12])
    def compute(self):
        yield from self.input_chart()
        for p,op,args in self.nodes:
            if op=='mul':a,b=args;yield from convolution_gates(12,a.n,b.n,a.wires,b.wires,p.wires)
            else:
                c,rows=self._lin_spec(p,op,args)
                for i,q in enumerate(p.wires):
                    if c>>i&1:yield 'X',(q,),()
                for q,v in rows.items():
                    while v:
                        j=(v&-v).bit_length()-1;yield 'CX',(q,p.wires[j]),();v^=1<<j
    def cleanup(self,builder):
        for p,op,args in reversed(self.nodes):
            if op=='mul':a,b=args;yield from convolution_cleanup(12,a.n,b.n,a.wires,b.wires,p.wires,builder)
            else:
                c,rows=self._lin_spec(p,op,args)
                # Remove known constant offsets before HMR, avoiding a global
                # classically conditioned sign. Parent inputs remain intact.
                for i,q in enumerate(p.wires):
                    if c>>i&1:yield 'X',(q,),()
                mask,g=builder.hmr(p.wires);yield from g
                for q,v in rows.items():
                    bits=[]
                    while v:
                        j=(v&-v).bit_length()-1;bits.append(mask[j]);v^=1<<j
                    if bits:yield 'PZ',(q,),tuple(bits)
        # Same shear is self-inverse; blocks disjoint.
        yield from self.input_chart()
    def cost(self):
        ccx=0;field_products=0;clean_words=0;shape_hist=Counter()
        for p,op,args in self.nodes:
            clean_words+=p.n
            if op=='mul':
                a,b=args;n=a.n+b.n-1;field_products+=n;ccx+=42*n;shape_hist[f'{a.n}x{b.n}']+=1
        return dict(width=self.width,input_words=2*self.m,clean_words=clean_words,field_products=field_products,
                    compute_ccx=ccx,measured_cleanup_ccx=0,coherent_cleanup_ccx=ccx,
                    measured_total_ccx=ccx,hmr=12*clean_words,bilinear_nodes=sum(shape_hist.values()),
                    nodes=len(self.nodes),shape_hist=dict(shape_hist),
                    scope='all variable DAG nodes retained, then measured-cleaned with parents present; excludes integration carry/phase stage')
