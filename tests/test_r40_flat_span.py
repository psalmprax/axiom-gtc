from random import Random
from itertools import product
from axiom_gtc.r40_flat_span import span_maximum,optimize_flat_span
from axiom_gtc.intrinsic_phase_rank import _odd_tensor

def test_exact_span_exhaustive():
    rng=Random(4002)
    for _ in range(30):
        s=rng.randrange(1<<24);gens=[rng.randrange(1<<24) for i in range(8)]
        r=span_maximum(s,gens)
        words=[]
        for bits in product((0,1),repeat=len(gens)):
            w=0
            for b,g in zip(bits,gens):
                if b:w^=g
            words.append(w)
        assert r[0]==max(2*(s&w).bit_count()-w.bit_count() for w in words)
        w=0
        for i in r[2]:w^=gens[i]
        assert w==r[1]

def test_span_geometry_exact():
    rng=Random(4003)
    for _ in range(10):
        m=rng.sample(range(1,64),rng.randrange(16,40));r=optimize_flat_span(6,m,direction_cap=16,rank_cap=8)
        assert r['t']<=len(m) and _odd_tensor(r['masks'])==_odd_tensor(m)
