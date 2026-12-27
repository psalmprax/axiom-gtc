import unittest
from random import Random
import numpy as np
from axiom_gtc.exact_symmetry_gate_filter import ConservedSymmetrySimulator,fold_phase_blocks
from axiom_gtc.exact_separator_tensor import SeparatorTensorSimulator
from axiom_gtc.exact_frame_simulator import CZERO
from axiom_gtc.parity_hamiltonian import ParitySectorHamiltonian,CommutingCSSExponential
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.symmetry_cli import simulate_json as sym_cli
from axiom_gtc.parity_hamiltonian_cli import simulate_json as ham_cli

class TestSymmetryR10(unittest.TestCase):
    def test_exact_folding_and_hidden_subgroup_kernel(self):
        g=[['H',0],['H',1],['CX',0,1],['T',1]]
        s=ConservedSymmetrySimulator(2).run(g)
        self.assertIn([1,0,0],s.certificate()['conserved_paulis'])
        g=[['H',0],['H',1],['T',0],['CZ',0,1],['T',0],['CZ',1,0],['P8',1,8]]
        f=fold_phase_blocks(g,2);self.assertEqual(f,(('H',0),('H',1),('S',0)))
        self.assertEqual(sym_cli({'n':2,'gates':g,'queries':{'amplitudes':[0,1,2,3]}})['amplitudes'][0]['value'],{'coeffs':[1,0,0,0],'exp':1})

    def test_zero_bypass_without_backend_and_partial_marginal(self):
        s=ConservedSymmetrySimulator(64,max_table_entries=2).run([['H',0]]+[['CX',0,q] for q in range(1,64)]+[['T',0]])
        self.assertEqual(s.basis_probability(1),CZERO)
        self.assertEqual(s.pauli_expectation(1,0),CZERO)
        self.assertEqual(s.marginal_probability([0,63],1),CZERO)
        self.assertFalse(s.metrics()['backend_compiled'])
        self.assertEqual(s.metrics()['diagonal_parity_rank'],63)

    def test_fresh_mixed_differential(self):
        for seed in range(60):
            r=Random(seed);g=[]
            for _ in range(30):
                op=r.choice(['H','S','SDG','X','Y','Z','T','TDG','CX','CZ','SWAP','CCX','CCZ'])
                k=3 if op.startswith('CC') else 2 if op in ('CX','CZ','SWAP') else 1
                g.append([op,*r.sample(range(4),k)])
            a=SeparatorTensorSimulator(4).run(g);b=ConservedSymmetrySimulator(4).run(g)
            self.assertEqual([a.basis_amplitude(i) for i in range(16)],[b.basis_amplitude(i) for i in range(16)])
            for _ in range(4):
                x,z=r.randrange(16),r.randrange(16);self.assertEqual(a.pauli_expectation(x,z),b.pauli_expectation(x,z))
            for bits in range(4):self.assertEqual(a.marginal_probability([2,0],bits),b.marginal_probability([2,0],bits))

    def test_hamiltonian_sector_exact_power_and_exponent(self):
        terms=[(-1,3,0),(-2,12,0),(3,0,3)]
        a=ParitySectorHamiltonian(4,terms);b=CommutingCSSExponential(4,terms)
        self.assertEqual(a.dimension,4);self.assertEqual(len(a.parity_checks),2)
        for k in range(8):
            v=a.power(k);self.assertEqual([complex(b.power_amplitude(w,k)) for w in a.words],list(v))
        for imaginary in (False,True):
            v=a.exponential(.4,imaginary=imaginary)
            np.testing.assert_allclose(v,[b.exponential_amplitude(w,.4,imaginary=imaginary) for w in a.words],atol=1e-12,rtol=0)

    def test_odd_even_chiral_and_negative_controls(self):
        a=ParitySectorHamiltonian(4,[(1,3,0),(1,6,0),(1,12,0)])
        self.assertIsNotNone(a.chiral_mask)
        for k in range(1,5):
            v=a.power(k)
            for w,x in zip(a.words,v):
                if (w&a.chiral_mask).bit_count()%2!=k%2:self.assertEqual(x,0)
        self.assertIsNone(ParitySectorHamiltonian(3,[(1,3,0),(1,6,0),(1,5,0)]).chiral_mask)
        with self.assertRaises(ValueError):CommutingCSSExponential(2,[(1,1,0),(1,0,1)])
        with self.assertRaises(ValueError):CommutingCSSExponential(3,[(1,1,0),(1,2,0),(1,3,0)])

    def test_actual_css64_and_cli(self):
        c=rank_exchange_css64();d=ham_cli({'mode':'rank-exchange-css64','indices':[0,c.sx[0]],'times':[np.pi/4],'imaginary_times':[.1],'powers':[32]})
        self.assertEqual(d['certificate']['support_dimension'],1<<20)
        self.assertEqual(d['certificate']['stored_factor_coefficients'],40)
        for a in d['times'][0]['amplitudes']:self.assertAlmostEqual(abs(complex(*a['value'])),2**-10,places=15)
        self.assertEqual(d['powers'][0]['semantics'],'exact integer decimal')
