"""Canonical coordinate sparse exact tensors; no dense shape allocation."""
from dataclasses import dataclass
from fractions import Fraction
from .bounds import MAX_BITS,MAX_DIM,MAX_ENTRIES,bounded_items,exact,budget


@dataclass(frozen=True)
class SparseTensor:
    shape: tuple
    entries: tuple

    def __post_init__(self):
        shape=tuple(bounded_items(self.shape,16))
        if any(type(n) is not int or not 1<=n<=MAX_DIM for n in shape):
            raise ValueError('invalid sparse shape')
        # Most native and compressed inputs are already canonical. Validate
        # in one pass; only sort if an out-of-order coordinate is encountered.
        values=[]
        previous=None
        ordered=True
        rank=len(shape)
        for ix,value in bounded_items(self.entries,MAX_ENTRIES):
            if type(ix) is not tuple:
                ix=tuple(bounded_items(ix,rank))
            if len(ix)!=rank:
                raise ValueError('invalid sparse coordinate')
            if rank==2:
                i,j=ix
                valid=type(i) is int and type(j) is int and 0<=i<shape[0] and 0<=j<shape[1]
            else:
                valid=all(type(i) is int and 0<=i<n for i,n in zip(ix,shape))
            if not valid:
                raise ValueError('invalid sparse coordinate')
            if type(value) is int:
                if value.bit_length()>MAX_BITS:
                    raise ValueError('coefficient bit budget exceeded')
            else:
                exact(value)
            if not value or ix==previous:
                raise ValueError('sparse entries must be unique and nonzero')
            if previous is not None and ix<previous:
                ordered=False
            values.append((ix,value))
            previous=ix
        if not ordered:
            values.sort(key=lambda item:item[0])
            if any(values[i-1][0]==values[i][0] for i in range(1,len(values))):
                raise ValueError('sparse entries must be unique and nonzero')
        object.__setattr__(self,'shape',shape)
        object.__setattr__(self,'entries',tuple(values))

    @classmethod
    def _from_native_rank2(cls, shape, rows):
        """Decode canonical native output in one pass, checking the contract.

        The caller already validated shape, line count and entry budget.
        This path avoids reconstructing and sorting a second coordinate list.
        """
        m,n=shape
        result=[]
        previous=(-1,-1)
        for coordinate,value in zip(rows[::2],rows[1::2]):
            i,j=map(int,coordinate.split(','))
            ix=(i,j)
            if not (0<=i<m and 0<=j<n and ix>previous):
                raise RuntimeError('invalid native sparse coordinate order or range')
            v=Fraction(value) if '/' in value else int(value)
            if not v:
                raise RuntimeError('invalid native sparse zero entry')
            if type(v) is int:
                if v.bit_length()>MAX_BITS:
                    raise RuntimeError('invalid native sparse coefficient size')
            else:
                exact(v)
            result.append((ix,v))
            previous=ix
        obj=object.__new__(cls)
        object.__setattr__(obj,'shape',shape)
        object.__setattr__(obj,'entries',tuple(result))
        return obj


def _contract_arguments(a,b,axes_a,axes_b,work,cap):
    if type(a) is not SparseTensor or type(b) is not SparseTensor:
        raise TypeError('SparseTensor operands required')
    aa,ba=tuple(bounded_items(axes_a,len(a.shape))),tuple(bounded_items(axes_b,len(b.shape)))
    for ax,s in ((aa,a.shape),(ba,b.shape)):
        if any(type(i) is not int or not 0<=i<len(s) for i in ax) or len(set(ax))!=len(ax):
            raise ValueError('invalid contraction axes')
    if tuple(a.shape[i] for i in aa)!=tuple(b.shape[i] for i in ba):
        raise ValueError('incompatible contraction axes')
    fa,fb=tuple(i for i in range(len(a.shape)) if i not in aa),tuple(i for i in range(len(b.shape)) if i not in ba)
    shape=tuple(a.shape[i] for i in fa)+tuple(b.shape[i] for i in fb)
    if len(shape)>16: raise ValueError('result rank budget exceeded')
    return aa,ba,fa,fb,shape,budget(work),budget(cap,MAX_ENTRIES)


def contract_sparse(a,b,axes_a,axes_b,*,max_multiplications=1_000_000,max_output_entries=MAX_ENTRIES):
    """Join matching contracted coordinates. Cap nonzero accumulator entries
    at every step (not just final result); charge every matching product.
    Canonical input traversal defines accumulation order for coefficient limits.
    """
    aa,ba,fa,fb,shape,work,cap=_contract_arguments(a,b,axes_a,axes_b,max_multiplications,max_output_entries)
    grouped={}
    for ix,value in b.entries:
        grouped.setdefault(tuple(ix[i] for i in ba),[]).append((ix,value))
    output={}
    for ix,x in a.entries:
        for jx,y in grouped.get(tuple(ix[i] for i in aa),()):
            if not work: raise ValueError('sparse work budget exceeded')
            work-=1
            key=tuple(ix[i] for i in fa)+tuple(jx[i] for i in fb)
            z=exact(output.get(key,0)+exact(x*y))
            if z:
                if key not in output and len(output)>=cap: raise ValueError('sparse output entry budget exceeded')
                output[key]=z
            else:
                output.pop(key,None)
    return SparseTensor(shape,output.items())
