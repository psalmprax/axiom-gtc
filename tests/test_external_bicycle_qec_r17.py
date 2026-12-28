import pytest
from random import Random
from axiom_gtc.external_bicycle_qec import *
from axiom_gtc.sparse_geometry_qec import exact_distance_through,span_basis,reduce_word,R16_RECIPES,bicycle_code
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.multi_css_observables import MultiCSSBatch
from axiom_gtc.batched_css_sector import BatchedCSSSector

@pytest.mark.parametrize('n', [72,144])
def test_external_full_native_round_and_wide_masks(n):
    s,r,cert=bb_native_extraction(n);c=s.code
    assert (c.n,c.k,s.max_wire,len(s.ticks))==(n,12,2*n,9)
    assert s.counts['cnot']==6*n and cert['observed_operators']==n
    for q in range(n):
        for x,z in [(1<<q,0),(0,1<<q)]:
            v=s.execute(x,z);assert(v.history,v.x,v.z)==(r(quotient(c,x,z)),x,z)
    assert c.syndrome(1<<(n-1),0)==(sum(((row>>(n-1))&1)<<i for i,row in enumerate(c.sz)),0)
    with pytest.raises(ValueError):MultiCSSSector(c)
    with pytest.raises(ValueError):MultiCSSBatch(c)
    with pytest.raises(ValueError):BatchedCSSSector(c,1)

@pytest.mark.parametrize('recipe,width,red', [
    ('distance',20,False),('distance',28,False),('distance',52,False),('distance',64,True),
    ('risk',28,False),('risk',64,True),('shear8',20,False),('shear8',28,False),('shear8',52,False),('shear8',64,True)])
def test_parallel_translation_preserves_both_axes_and_actual_faults(recipe,width,red):
    s,r,cert=translation_parallel_extraction(recipe,ancillas=width,redundant=red)
    v=SHEAR_RECIPES[recipe] if recipe in SHEAR_RECIPES else R16_RECIPES[recipe];c=bicycle_code(*v['group'],v['a'],v['b'])
    assert c==s.code and s.max_wire==64+width
    assert cert['all_check_and_flag_pullbacks_exact']
    for i in range(c.n):
        for x,z in [(1<<i,0),(0,1<<i)]:
            z0=s.execute(x,z);assert(z0.history,z0.x,z0.z)==(r(quotient(c,x,z)),x,z)
    for e in Random(123).sample(event_signatures(s),64):
        v=s.execute(faults={e.location:e.pauli});assert(v.history,v.x,v.z)==(e.history,e.x,e.z)

def test_native_external_distance_certificate():
    c,_,_=bb_reference(72)
    for ss,cc in ((c.sx,c.sz),(c.sz,c.sx)):
        d=exact_distance_through(ss,cc,c.n,6);assert d['lower']==d['upper']==6
        w=d['witness'];assert not any((w&q).bit_count()&1 for q in cc) and reduce_word(w,span_basis(ss))

def test_parallel_runtime_actual_entrypoint():
    m=parallel_geometry_spacetime_circuit(ancillas=28,beam=32)
    assert (m.code.n,m.code.k)==(64,12)
    out=m.execute();assert out['known'] and not out['aborted'] and (out['correction_x'],out['correction_z'])==(0,0)
    assert out['ticks']==28 and out['cnots']==624


def test_shear8_exact_distance_and_lower_readout_cost():
    r=SHEAR_RECIPES['shear8'];c=bicycle_code(*r['group'],r['a'],r['b'])
    assert (c.k,c.n,sum(x.bit_count() for x in c.sx+c.sz))==(12,64,416)
    for ss,cc in ((c.sx,c.sz),(c.sz,c.sx)):
        d=exact_distance_through(ss,cc,64,8);assert d['lower']==d['upper']==8
    m=parallel_geometry_spacetime_circuit(recipe='shear8',ancillas=28,beam=32)
    o=m.execute();assert o['known'] and o['cnots']==416 and o['ticks']==20
