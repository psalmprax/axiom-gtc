"""Exact integer low-rank activation algebra (bounded reference path)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class FactoredActivation:
    left:tuple
    right:tuple
    def __post_init__(self):
        if type(self.left) is not tuple or type(self.right) is not tuple or not 1<=len(self.left)<=256 or not 1<=len(self.right)<=64:raise ValueError('activation shape')
        k=len(self.right)
        if any(type(row) is not tuple or len(row)!=k for row in self.left) or type(self.right[0]) is not tuple or not 1<=len(self.right[0])<=256 or any(type(row) is not tuple or len(row)!=len(self.right[0]) for row in self.right) or any(type(v) is not int or v.bit_length()>128 for row in (*self.left,*self.right) for v in row):raise ValueError('activation domain')
    @property
    def stored_coefficients(self):return len(self.left)*len(self.right)+len(self.right)*len(self.right[0])
    def materialize(self):
        return tuple(tuple(sum(x*y for x,y in zip(a,b)) for b in zip(*self.right)) for a in self.left)
    def linear(self,weight):
        """Apply W to the right factor, retaining the shared left factor."""
        if type(weight) is not tuple or not 1<=len(weight)<=256 or any(type(row) is not tuple or len(row)!=len(self.right[0]) or any(type(v) is not int or v.bit_length()>64 for v in row) for row in weight):raise ValueError('linear domain')
        r=tuple(tuple(sum(a*b for a,b in zip(row,w)) for w in weight) for row in self.right)
        return FactoredActivation(self.left,r)
    def add(self,other):
        if type(other) is not FactoredActivation or len(self.left)!=len(other.left) or len(self.right[0])!=len(other.right[0]):raise ValueError('activation shape mismatch')
        if self.left==other.left:
            return FactoredActivation(self.left,tuple(tuple(a+b for a,b in zip(x,y)) for x,y in zip(self.right,other.right)))
        return FactoredActivation(tuple(a+b for a,b in zip(self.left,other.left)),self.right+other.right)

    def hadamard(self,other):
        """Exact elementwise product in factored form; rank can multiply."""
        if type(other) is not FactoredActivation or len(self.left)!=len(other.left) or len(self.right[0])!=len(other.right[0]) or len(self.right)*len(other.right)>64:raise ValueError('Hadamard rank or shape budget')
        left=tuple(tuple(a*b for a in u for b in v) for u,v in zip(self.left,other.left))
        right=tuple(tuple(a*b for a,b in zip(u,v)) for u in self.right for v in other.right)
        return FactoredActivation(left,right)
