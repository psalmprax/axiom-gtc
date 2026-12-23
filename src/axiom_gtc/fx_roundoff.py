"""Replayable forward-error certificates for bounded binary32 FX graphs.

One tensor input. The reference uses real arithmetic with stored FP32
coefficients. The candidate uses binary32 rounded products/additions or
fused multiply-adds, RNE, gradual underflow, no reassociation across nodes.
No TF32, autocast, approximate activation or arbitrary BLAS guarantee.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import operator
from .graph_verifier import expression_signature
from .roundoff import ETA, U, MAX


@dataclass(frozen=True)
class Bound:
    magnitude: F
    error: F
    width: int


@dataclass(frozen=True)
class Certificate:
    source: str
    candidate: str
    radius: F
    nodes: tuple


def _align(source,candidate):
    """Match by output dependency, allowing renamed nodes and shared calls."""
    import torch
    from torch import nn
    from torch.fx import Node
    funcs = {operator.add:'add',torch.add:'add',operator.mul:'mul',torch.mul:'mul',
             torch.relu:'relu',nn.functional.relu:'relu'}
    def op(g,n):
        if not isinstance(n,Node) or n.kwargs:
            raise ValueError('tensor operands only')
        if n.op == 'placeholder' and not n.args:
            return 'input',None
        if n.op == 'call_function' and n.target in funcs:
            return funcs[n.target],None
        if n.op == 'call_module':
            m = g.get_submodule(n.target)
            if type(m) is nn.ReLU and not m.inplace:
                return 'relu',None
            if (type(m) is nn.Linear and m.weight.dtype==torch.float32 and
                    m.weight.ndim == 2 and min(m.weight.shape)>0 and max(m.weight.shape)<=512 and
                    (m.bias is None or m.bias.dtype==torch.float32 and
                     m.bias.shape==(m.weight.shape[0],))):
                return 'linear',m
        raise ValueError('unsupported binary32 operation')
    def root(g):
        nodes=list(g.graph.nodes)
        if len(nodes)>128 or sum(n.op=='placeholder' for n in nodes)!=1:
            raise ValueError('FX proof budget')
        return nodes[-1].args[0]
    pairs = []
    memo = {}
    def visit(a,b):
        if (a,b) in memo:
            return memo[a,b]
        code,m = op(source,a)
        other,n = op(candidate,b)
        if code!=other or len(a.args)!=len(b.args) or len(a.args)!=(0 if code=='input'
                else 2 if code in ('mul','add') else 1):
            raise ValueError('unmatched topology')
        if code=='linear' and m.weight.shape!=n.weight.shape:
            raise ValueError('linear shape')
        deps = tuple(visit(x,y) for x,y in zip(a.args,b.args))
        if len(pairs)>=128:
            raise ValueError('pair budget')
        memo[a,b]=len(pairs)
        pairs.append((code,deps,m,n))
        return memo[a,b]
    visit(root(source),root(candidate))
    return pairs


def _rows(layer):
    bias = [0]*len(layer.weight) if layer.bias is None else layer.bias.tolist()
    for row,b in zip(layer.weight.tolist(),bias,strict=True):
        yield tuple(map(F,row)),F(b)


def _up(x):
    scale=1<<96
    y=F(-((-x.numerator*scale)//x.denominator),scale)
    if not 0<=y<=MAX:
        raise OverflowError('unbounded intermediate')
    return y


def certify(source,candidate,width,radius):
    if (type(width) is not int or not 1<=width<=512 or type(radius) not in (int,F)
            or not 0<=radius<=MAX):
        raise ValueError('proof input')
    a,b=expression_signature(source),expression_signature(candidate)
    bounds=[]
    for op,deps,src,dst in _align(source,candidate):
        if op=='input':
            bounds.append(Bound(_up(F(radius)),F(0),width))
            continue
        x=bounds[deps[0]]
        m,e,n=x.magnitude,x.error,x.width
        if op=='linear':
            if src.weight.shape[1]!=n:
                raise ValueError('input width')
            peak=gap=F(0)
            for (w,c),(v,d) in zip(_rows(src),_rows(dst),strict=True):
                peak=max(peak,sum(map(abs,w))*m+abs(c))
                drift=sum(abs(i-j) for i,j in zip(w,v))*m+abs(c-d)
                gain=sum(map(abs,v))
                work=gain*(m+e)+abs(d)
                k=2*n+1
                rounding=k*(U*work+ETA)/(1-k*U)
                _up(work+rounding)
                gap=max(gap,drift+gain*e+rounding)
            m,e,n=peak,gap,len(src.weight)
        elif op in ('add','mul'):
            y=bounds[deps[1]]
            if n!=y.width:
                raise ValueError('broadcast not certified')
            if op=='add':
                m,e=m+y.magnitude,e+y.error
            else:
                m,e=m*y.magnitude,m*y.error+e*(y.magnitude+y.error)
            e+=U*(m+e)+ETA
        if m+e>MAX:
            raise OverflowError('binary32 range')
        bounds.append(Bound(_up(m),_up(e),n))
    result=Certificate(a,b,F(radius),tuple(bounds))
    if not verify(source,candidate,width,radius,result):
        raise ValueError('independent inequality replay failed')
    return result


def verify(source,candidate,width,radius,proof):
    """Check all inequalities from the two graphs, without running certify."""
    try:
        if (type(proof) is not Certificate or type(width) is not int or not 1<=width<=512
                or type(radius) not in (int,F) or not 0<=radius<=MAX or type(proof.radius) is not F or proof.radius!=radius
                or proof.source!=expression_signature(source)
                or proof.candidate!=expression_signature(candidate)):
            return False
        pairs=_align(source,candidate)
        if type(proof.nodes) is not tuple or len(proof.nodes)!=len(pairs):
            return False
        for z,(op,parents,src,dst) in zip(proof.nodes,pairs):
            if (type(z) is not Bound or type(z.width) is not int or
                    any(type(t) is not F or t<0 or t.denominator.bit_length()>97
                        for t in (z.magnitude,z.error)) or z.magnitude+z.error>MAX):
                return False
            if op=='input':
                if z.width!=width or z.magnitude<radius:
                    return False
                continue
            x=proof.nodes[parents[0]]
            if op=='linear':
                if src.weight.shape!=(z.width,x.width):
                    return False
                for (w,b),(v,c) in zip(_rows(src),_rows(dst),strict=True):
                    reference=abs(b)
                    candidate_mag=abs(c)
                    difference=abs(b-c)
                    for wi,vi in zip(w,v):
                        reference+=abs(wi)*x.magnitude
                        candidate_mag+=abs(vi)*(x.magnitude+x.error)
                        difference+=abs(wi-vi)*x.magnitude+abs(vi)*x.error
                    k=2*x.width+1
                    need=k*(candidate_mag*U+ETA)
                    if (reference>z.magnitude or (z.error-difference)*(1-k*U)<need
                            or (MAX-candidate_mag)*(1-k*U)<need):
                        return False
                continue
            if z.width!=x.width:
                return False
            m,e=x.magnitude,x.error
            if op!='relu':
                y=proof.nodes[parents[1]]
                if y.width!=z.width:
                    return False
                if op=='mul':
                    upper=(m+e)*(y.magnitude+y.error)
                    m*=y.magnitude
                elif op=='add':
                    upper=m+e+y.magnitude+y.error
                    m+=y.magnitude
                else:
                    return False
                e=(1+U)*upper+ETA-m
            if z.magnitude<m or z.error<e:
                return False
        return True
    except (ValueError,TypeError,OverflowError,IndexError,KeyError,AttributeError,RuntimeError):
        return False
