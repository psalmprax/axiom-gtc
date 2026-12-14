"""Bounded dense exact reference tensors, with explicit contraction axes."""
from dataclasses import dataclass
from itertools import product
from math import prod
from .bounds import MAX_ENTRIES, MAX_DIM, bounded_items, exact, budget, dot

@dataclass(frozen=True)
class Tensor:
    shape: tuple
    data: tuple

    def __post_init__(self):
        shape = tuple(bounded_items(self.shape, 16))
        if any(type(n) is not int or not 1 <= n <= MAX_DIM for n in shape):
            raise ValueError('invalid tensor shape')
        size = prod(shape)
        if size > MAX_ENTRIES:
            raise ValueError('tensor entry budget exceeded')
        data = tuple(bounded_items(self.data, size))
        if len(data) != size:
            raise ValueError('shape/data mismatch')
        for x in data:
            exact(x)
        object.__setattr__(self, 'shape', shape)
        object.__setattr__(self, 'data', data)

    def at(self, indices):
        indices = tuple(bounded_items(indices, len(self.shape)))
        if len(indices) != len(self.shape):
            raise ValueError('index rank mismatch')
        offset = 0
        for i,n in zip(indices,self.shape):
            if type(i) is not int or not 0 <= i < n:
                raise IndexError('index out of range')
            offset = offset*n+i
        return self.data[offset]


def contract(a, b, axes_a, axes_b, *, max_multiplications=1_000_000):
    """Exact contraction; remaining axes retain A then B order."""
    if type(a) is not Tensor or type(b) is not Tensor:
        raise TypeError('Tensor operands required')
    aa = tuple(bounded_items(axes_a,len(a.shape)))
    ab = tuple(bounded_items(axes_b,len(b.shape)))
    def check(axes,shape):
        if any(type(i) is not int or not 0 <= i < len(shape) for i in axes) or len(set(axes)) != len(axes):
            raise ValueError('invalid contraction axes')
    check(aa,a.shape); check(ab,b.shape)
    shared = tuple(a.shape[i] for i in aa)
    if shared != tuple(b.shape[i] for i in ab):
        raise ValueError('incompatible contraction axes')
    fa = [i for i in range(len(a.shape)) if i not in aa]
    fb = [i for i in range(len(b.shape)) if i not in ab]
    out = tuple(a.shape[i] for i in fa)+tuple(b.shape[i] for i in fb)
    if len(out)>16 or prod(out)>MAX_ENTRIES or prod(out)*prod(shared)>budget(max_multiplications):
        raise ValueError('contraction budget exceeded')
    def indices(shape):
        return product(*(range(n) for n in shape))
    def values():
        for oi in indices(out):
            ia,ib = [0]*len(a.shape),[0]*len(b.shape)
            for i,v in zip(fa,oi): ia[i]=v
            for i,v in zip(fb,oi[len(fa):]): ib[i]=v
            def pairs():
                for si in indices(shared):
                    for i,j,v in zip(aa,ab,si): ia[i]=ib[j]=v
                    yield a.at(ia),b.at(ib)
            yield dot(pairs())
    return Tensor(out,values())
