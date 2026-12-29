"""Actual integrated extraction, polynomial synthesis and projective Bezout.

For the generic full-weight domain only, all 3 paired charts share 889
addressed qubits. The previously separate carry-high word becomes a
nonzero projective Bezout seed, rather than allocate a separate 12-bit one.
If seed A != 0, the resulting p,q obey p*a+q*b=A, not 1.
The inner mark is a fixed diagonal sign on the chart; this is NOT the
competition's root phase nor a complete normalized evaluator.
"""
from .r45_projective import F
from .r46_synthesis import layout as synth_layout,flat,bank,synth_gates
from .r46_half_bezout import layout as bezout_layout,gates as bezout_gates
from .r47_extraction_debt import _paired_core
from .r48_phase_credit import divide_value,multiply_exact_credit,divide_exact

def wire_map(m):
    N,D,_=synth_layout(m)
    carry_high=bank(24*m+12);scratch=bank(24*m+24,25)
    result=flat(D[:-1])+flat(N)+D[-1]+carry_high+scratch[:24]
    if len(result)!=24*m+48 or len(set(result))!=len(result):raise ValueError('incompatible projective chart layout')
    return result

def _mapped(g,wire):
    for o,q,c in g:yield o,tuple(wire[i] for i in q),c

def marker_wires(m):
    L=bezout_layout(m,True,True,True);wire=wire_map(m)
    return (wire[12*L.p[0]],wire[12*L.q[-1]+1],wire[12*m+3],wire[12*L.g+2])

def paired_chart(m,builder):
    """Fixed phase-comparison marker and paired restoration; generic domain."""
    if type(m) is not int or not 3<=m<=35 or m%2!=1:raise ValueError('odd degree')
    wire=wire_map(m);opt=dict(interpolated=True,compact=True,defer_cleanup=True,recursive_credit=True,projective=True,borrowed_base=True)
    def middle():
        ledger={}
        yield from synth_gates(m,builder,optimized=True,debt=ledger,recursive_credit=True)
        yield from _mapped(bezout_gates(m,builder,**opt),wire)
        a,b,c,d=marker_wires(m)
        yield 'CZ',(a,b),()
        yield 'CZ',(c,d),()
        yield from _mapped(bezout_gates(m,builder,True,**opt),wire)
        yield from synth_gates(m,builder,True,optimized=True,debt=ledger,recursive_credit=True)
        if ledger:raise ValueError('synthesis debt remains')
    yield from _paired_core(m,builder,middle,True,True,(divide_value,multiply_exact_credit,divide_exact))
