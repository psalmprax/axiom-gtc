"""Exact shared continuous bias for digitized interval measurements."""
from dataclasses import dataclass
import numpy as np
from .resolution import _problem, infer
from .optimal_resolution import optimize


@dataclass(frozen=True)
class DigitalModel:
    lower: np.ndarray
    upper: np.ndarray
    targets: np.ndarray
    # (source world, twice a representative continuous bias in input ticks)
    witnesses: tuple
    quantum: int
    scanned: int

    def plan(self, prices, **options):
        return optimize(self.lower,self.upper,prices,self.targets,**options)

    def decode(self, prices, design, observe, *, depth):
        return infer(self.lower,self.upper,prices,self.targets,design,observe,depth=depth)


def digitize(lower,upper,targets,*,bias,quantum,budget=200000):
    """Expand a shared additive bias without a sampled grid.

    Report k when |value + bias - k*quantum| <= quantum/2. Both choices
    are possible at ties. The bias is a real number in a closed interval,
    fixed over the whole episode. Each analog channel interval is otherwise
    independent conditional on a source world. Quantum must be even to
    keep partitions on the integer input-tick lattice.
    """
    if (len(bias)!=2 or any(type(v) is not int or abs(v)>=2**31 for v in bias)
            or bias[0]>bias[1] or type(quantum) is not int or quantum<2 or quantum%2
            or type(budget) is not int or not 1<=budget<=2000000):
        raise ValueError('invalid bias, even quantum or expansion budget')
    lo,hi,t=_problem(lower,upper,[1]*len(lower),targets,1)
    left,right=bias
    q=quantum
    half=q//2
    kept=[]
    visits=0
    for i in range(len(t)):
        low=list(map(int,lo[:,i]))
        high=list(map(int,hi[:,i]))
        edges={left,right}
        for v in low+high:
            start=left+(half-v-left)%q
            if (right-start)//q+1>budget:
                raise ValueError('bias expansion budget exceeded')
            edges.update(range(start,right+1,q))
            if len(edges)>budget:
                raise ValueError('bias expansion budget exceeded')
        # Between consecutive events the digit boxes are constant. At a
        # closed endpoint they can only gain choices. It suffices to keep
        # endpoints, including those with simultaneous entry/exit events.
        unique={}
        for b in sorted(edges):
            visits+=1
            if visits>budget:
                raise ValueError('bias expansion budget exceeded')
            a=tuple(-((half-v-b)//q) for v in low)
            z=tuple((v+b+half)//q for v in high)
            unique.setdefault((a,z),b)
        # Boxes are monotone in b. A dominating earlier one has the same
        # upper vector; a dominating later one has the same lower vector.
        boxes=list(unique.items())
        for j,((a,z),b) in enumerate(boxes):
            if j and boxes[j-1][0][1]==z: continue
            if j+1<len(boxes) and boxes[j+1][0][0]==a: continue
            kept.append((i,b,a,z))
            if len(kept)>4096:
                raise ValueError('too many distinct worlds for exact planner')
    a=np.asarray([r[2] for r in kept],dtype=np.int64).T
    z=np.asarray([r[3] for r in kept],dtype=np.int64).T
    goals=t[[r[0] for r in kept]]
    _problem(a,z,[1]*len(lo),goals,1)
    for arr in (a,z,goals):
        arr.flags.writeable=False
    return DigitalModel(a,z,goals,tuple((i,2*b) for i,b,_,_ in kept),q,visits)
