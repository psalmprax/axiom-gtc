"""Depth-reducing dirty-wire fanout and fanin, exact on arbitrary inputs.

Conjugate a smaller star by disjoint target-to-target CX pairs. In a pair
(a,b), pre-XOR b by a, fanout to a, post-XOR b by a: b receives only the
control, regardless of a's unknown input. Transpose gives fanin. No added
wires, measurement, or clean-ancilla assumption.
"""
from .clifford_reconciliation import signed_tableau
from .rolling_pauli_frame import _depth
from .continuous_heisenberg import compile_continuous


def _fanout(c,targets):
    targets=tuple(targets)
    direct=tuple(('CX',c,t) for t in targets)
    if len(targets)<=4:return direct
    a=targets[::2];b=targets[1::2]
    layer=tuple(('CX',x,y) for x,y in zip(a,b))
    tree=layer+_fanout(c,a)+layer
    return min((direct,tree),key=lambda p:(_depth(p),len(p)))


def parallel_stars(n,program):
    """Replace contiguous CX stars with certified lower-depth dirty-wire trees."""
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    program=tuple(program);compile_continuous(n,program,fold=False)
    out=[];records=[];i=0
    while i<len(program):
        if program[i][0] not in ('CX','CNOT'):
            out.append(program[i]);i+=1;continue
        options=[]
        for centerpos in (1,2):
            c=program[i][centerpos];j=i;parity=set()
            while j<len(program) and program[j][0] in ('CX','CNOT') and program[j][centerpos]==c:
                t=program[j][3-centerpos]
                if t in parity:parity.remove(t)
                else:parity.add(t)
                j+=1
            if j-i<2:continue
            original=program[i:j];targets=sorted(parity)
            if centerpos==1:candidate=_fanout(c,targets)
            else:candidate=tuple(('CX',b,a) for _,a,b in reversed(_fanout(c,targets)))
            gain=_depth(original)-_depth(candidate)
            if gain>0:options.append((gain,j,candidate,centerpos))
        if not options:out.append(program[i]);i+=1;continue
        _,j,candidate,pos=max(options,key=lambda row:(row[0], row[1]-i,-len(row[2])))
        if signed_tableau(n,program[i:j])!=signed_tableau(n,candidate):raise ArithmeticError('dirty star certificate')
        records.append({'start':i,'stop':j,'orientation':'fanout' if pos==1 else 'fanin','before_cx':j-i,'after_cx':len(candidate),'before_depth':_depth(program[i:j]),'after_depth':_depth(candidate),'verified_generators':2*n})
        out.extend(candidate);i=j
    return {'program':tuple(out),'blocks':tuple(records)}
