import unittest
from fractions import Fraction
from itertools import product
import numpy as np
from axiom_gtc.prime_qudit_qec_r46 import (
    MHC2Decoder, mhc2, validate_code, entropy_q, inverse_entropy_q,
    rank_mod, llmd_labels, verify_sum, sum_exponents, HZ1, HX1, LZ1, LX1, weight2_analytic_certificate)


class PrimeQuditQEC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoders = {q:MHC2Decoder(q) for q in (2,3,5,13)}

    def test_prime_and_symplectic_contract(self):
        for q,d in self.decoders.items():
            c=validate_code(d.code)
            self.assertEqual((c['hx_rank'],c['hz_rank']), (10,10))
            self.assertEqual((c['logical_x_witness_weight'],c['logical_z_witness_weight']), (4,4))
            self.assertEqual(d.audit_x['distance_lower_bound'],4)
            self.assertEqual(d.audit_z['distance_lower_bound'],4)
        for q in (0,1,4,9,12):
            with self.assertRaises(ValueError):
                mhc2(q)
        self.assertEqual(rank_mod(np.array([[2,1],[1,2]]),3),1)

    def test_local_representatives_independent_brute(self):
        # Exhaustive small q physical codeword space, separate scalar arithmetic.
        for q in (2,3):
            reps={}
            for v in product(range(q),repeat=6):
                if sum(v)%q:continue
                label=tuple((v[i]+v[j])%q for i,j in ((0,1),(1,2),(3,4),(4,5)))
                reps.setdefault(label,set()).add(v)
            self.assertEqual(len(reps),q**4)
            for label,actual in reps.items():
                a,b,c,d=label
                expected={(a1,a-a1,b-a+a1,c2,c-c2,d-c+c2) for a1 in range(q) for c2 in range(q) if (a1+(a-a1)+(b-a+a1)+c2+(c-c2)+(d-c+c2))%q==0}
                expected={tuple(z%q for z in v) for v in expected}
                self.assertEqual(actual,expected)
                pre=np.array(label)@LX1
                constructed={tuple((pre+t*HX1[0])%q) for t in range(q)}
                self.assertEqual(actual,constructed)

    def test_exact_low_weight_census_formula(self):
        for q,d in self.decoders.items():
            rec=weight2_analytic_certificate(q,d.lookup,d.code)
            self.assertEqual(rec["tie_counts"]["distinct_outer_inner_equal_tie2"],450)
            for audit in (d.audit_x,d.audit_z):
                rows=audit['conditional_by_weight']
                self.assertEqual([x['patterns'] for x in rows],[1,36*(q-1),630*(q-1)**2])
                self.assertEqual([x['failure_fraction'] for x in rows][:2],['0','0'])
                self.assertEqual(Fraction(rows[2]['failure_fraction']),Fraction(25,42*(q-1)))

    def test_lookup_matches_direct_llmd_and_gauge(self):
        rng=np.random.default_rng(4616)
        for q,d in self.decoders.items():
            for shot in range(72):
                w=shot%5
                raw=np.zeros(36,dtype=np.int64)
                raw[rng.choice(36,size=w,replace=False)]=rng.integers(1,q,w)
                # Logical-label candidates must agree, not only success on zero.
                synd=(d.code.hz@raw%q).astype(np.uint8).tobytes()
                cost,actual=llmd_labels(raw,q)
                if synd in d.lookup:
                    bucket=d.lookup[synd]; label=d.code.lz@raw%q
                    expected={((label-np.frombuffer(x,dtype=np.uint8).astype(np.int64))%q).astype(np.uint8).tobytes() for x in bucket.classes}
                    self.assertEqual(cost,bucket.weight)
                    self.assertEqual(expected,actual)
                gauge=rng.integers(0,q,10)@d.code.hx
                self.assertEqual(llmd_labels((raw+gauge)%q,q),(cost,actual))
                self.assertEqual(d.success_probability(raw),d.direct_success_probability(raw))
                self.assertEqual(d.success_probability(raw),d.success_probability((raw+gauge)%q))

    def test_sum_and_negative_controls(self):
        for q,d in self.decoders.items():
            rec=verify_sum(d.code,d)
            self.assertEqual(rec['post_SUM_single_location_pauli_fault_alternatives'],36*(q**4-1))
            self.assertEqual(rec['uncorrectable_alternatives_under_ideal_separate_axis_recovery'],0)
            self.assertEqual(d.success_probability(d.code.lx[0]),0)
            self.assertEqual(d.success_probability(d.code.lz[0],z_axis=True),0)
            broken=mhc2(q)
            from dataclasses import replace
            wrong=broken.hz.copy(); wrong[0,0]=(wrong[0,0]+1)%q
            with self.assertRaises(AssertionError):
                validate_code(replace(broken,hz=wrong))
            # Exact sum exponents for arbitrary Pauli products, independently scalar.
            for a,b,c,e in product(range(q),repeat=4):
                u,v=1%q,2%q
                predicted=sum_exponents(a,b,c,e,q)
                result=((u+a)%q,(v+c+a)%q,(b*u+e*(v-u))%q)
                self.assertEqual(result,((u+predicted[0])%q,(v+predicted[2])%q,(predicted[1]*u+predicted[3]*v)%q))

    def test_entropy_and_normalized_comparison(self):
        for q in self.decoders:
            for p in (0,.01,.05,.1,(q-1)/q):
                self.assertAlmostEqual(inverse_entropy_q(entropy_q(p,q),q),p,places=7)
        self.assertLess(entropy_q(.01,13),entropy_q(.01,2))
        self.assertGreater(inverse_entropy_q(entropy_q(.01,2),13),.01)

if __name__ == '__main__': unittest.main()
