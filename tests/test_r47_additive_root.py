import unittest
from itertools import product
from random import Random
from collections import Counter
from axiom_gtc.r45_projective import Emitter,simulate_lanes
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.omega_tower_field import mul
from axiom_gtc.r47_additive_root import (scan,choose_basis,subspace_values,basis_polynomials,
    predicted_cost,_xor_gates_optimized,_xor_gates,_powerset_xors)


def eval_reference(coeff,x,d):
    z=0
    for a in reversed(coeff):z=mul(z,x,d)^a
    return z


def replay(d,m,polynomials,basis,optimize=True,seed=47088,maskbase=0):
    f=Field(d);r=Random(seed);inputs=[];cb={maskbase+j:0 for j in range(f.order*d)};want=0
    for lane,(a,b) in enumerate(polynomials):
        masks=[r.randrange(f.size) for _ in range(f.order)]
        inputs.append(sum(v<<(i*d) for i,v in enumerate(list(a)+list(b))))
        for j,x in enumerate(f.anti[:f.order]):
            v=eval_reference(list(b)+[1],x,d)
            if not v:want^=((eval_reference(a,x,d)&masks[j]).bit_count()%2)<<lane
            for k in range(d):cb[maskbase+j*d+k]|=((masks[j]>>k)&1)<<lane
    builder=Emitter();builder.cbit=maskbase+f.order*d
    out,phase,c=simulate_lanes(inputs,2*m*d+d-1,scan(m,d,builder,basis,maskbase,optimize),seed=seed+1,initial_classical=cb)
    assert inputs==out and phase==want
    expected=predicted_cost(m,d,basis,optimize)
    assert all(c.get(k,0)==v for k,v in expected.items())
    return len(inputs),c

class AdditiveRoot(unittest.TestCase):
    def test_constant_matrix_exhaustive(self):
        for d in (3,6,12):
            for c in range(1<<d):
                g=_xor_gates_optimized(d,c)
                self.assertLessEqual(len(g),len(_xor_gates(d,c)))
                # Separate binary row tracking, verify every basis vector.
                rows=[1<<i for i in range(2*d)]
                for o,(i,j),cl in g:
                    self.assertEqual((o,cl),('CX',()));rows[j]^=rows[i]
                expected=[1<<i for i in range(d)]+[(1<<(d+j))|sum(((mul(c,1<<i,d)>>j)&1)<<i for i in range(d)) for j in range(d)]
                self.assertEqual(rows,expected)

    def test_subspace_product_reference(self):
        for d,b in ((3,(5,6,2)),(6,(14,1,47,49,2,38))):
            t=subspace_values(d,b);p=basis_polynomials(min((1<<d)-1,35),d,b)
            def sub(k,x):
                out=1
                for y in _powerset_xors(b[:k]):out=mul(out,x^y,d)
                return out
            f=Field(d)
            for k in range(d):
                for j in range(d):self.assertEqual(t[k][j],mul(sub(k,b[j]),f.inv(sub(k,b[k])),d))
            for i,poly in enumerate(p):
                for x in range(f.size):
                    out=1
                    for j in range(d):
                        if i>>j&1:out=mul(out,mul(sub(j,x),f.inv(sub(j,b[j])),d),d)
                    self.assertEqual(eval_reference(poly,x,d),out)

    def test_exhaustive_small_locator_words(self):
        d,m=3,3;r=Random(47061)
        polys=[([r.randrange(8) for _ in range(m)],b) for b in product(range(8),repeat=m)]
        self.assertEqual(replay(d,m,polys,(5,6,2))[0],512)
        self.assertEqual(replay(d,m,polys,(1,2,4),False,maskbase=17)[0],512)

    def test_truncated_unequal_degree_and_mask(self):
        d=6;r=Random(47062)
        for m in (1,2,5,17,31,35):
            polys=[([r.randrange(64) for _ in range(m)],[r.randrange(64) for _ in range(m)]) for _ in range(24)]
            for option in (False,True):
                basis=(14,1,47,49,2,38)
                self.assertEqual(replay(d,m,polys,basis,option)[0],24)

    def test_negative_mask_and_basis_controls(self):
        # D=x+1 means only x=1 is marked. R=1. Shift a unit runtime
        # mask to another location: the phase must change.
        for k,want in ((0,1),(1,0)):
            builder=Emitter();builder.cbit=21
            cb={j:0 for j in range(21)};cb[3*k]=1
            out,phase,_=simulate_lanes([1|(1<<3)],8,scan(1,3,builder,(5,6,2)),initial_classical=cb)
            self.assertEqual((out,phase),([9],want))
        with self.assertRaises(ValueError):
            list(scan(3,3,Emitter(),(1,2,4)))
        builder=Emitter();builder.cbit=21
        with self.assertRaises(ValueError):
            list(scan(3,3,builder,(1,2,3)))

if __name__=='__main__':unittest.main()
