"""Full generic phase pipeline with coherent normalization and raw masks.

The generic nonzero chart and Euclid degree promises are not dynamically
enforced. Exceptional inputs remain the separate dynamic research path.
No host-normalized evaluator, preprocessed quantum input or surrogate mark.
"""
from .r46_synthesis import layout,flat,bank,synth_gates
from .r47_extraction_debt import _paired_core
from .r48_phase_credit import divide_value,multiply_exact_credit,divide_exact
from .r49_normalizer import mapped_gates
from .r49_normalized_phase import BASIS,character_compute,character_phase,scan

def decoder(m,builder,basis=BASIS,maskbase=0,character=True,series=True,direct_series=True,defer_cleanup=True):
    if type(m) is not int or not 3<=m<=35 or m%2!=1:raise ValueError('odd degree')
    if builder.cbit<maskbase+4095*12:raise ValueError('mask namespace')
    coeffbase=None
    if character:
        coeffbase=builder.cbit;builder.cbit+=24*m
        yield from character_compute(m,maskbase,coeffbase,basis)
        yield from character_phase(m,coeffbase)
    N,D,_=layout(m);wire=flat(N)+flat(D)+bank(24*m+24,11)
    if len(set(wire))!=len(wire):raise ValueError('root wire alias')
    def middle():
        ledger={}
        yield from synth_gates(m,builder,optimized=True,debt=ledger,recursive_credit=True)
        yield from mapped_gates(m,builder,series=series,direct_series=direct_series,defer_cleanup=defer_cleanup)
        for o,q,c in scan(m,builder,basis,maskbase,True,coeffbase):
            yield o,tuple(wire[i] for i in q),c
        yield from mapped_gates(m,builder,True,series=series,direct_series=direct_series,defer_cleanup=defer_cleanup)
        yield from synth_gates(m,builder,True,optimized=True,debt=ledger,recursive_credit=True)
        if ledger:raise ValueError('unsettled synthesis ledger')
    yield from _paired_core(m,builder,middle,True,True,(divide_value,multiply_exact_credit,divide_exact))
    if character:yield from character_compute(m,maskbase,coeffbase,basis,True)
