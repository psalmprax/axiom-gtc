"""Tests for actual phase sequences and independent matrix-polynomial controls."""
import unittest
import numpy as np
from numpy.polynomial import chebyshev as cheb
from axiom_gtc.r36_qsvt import (
    SingularChart, chebyshev_action, coherent_extraction_matrix, dilation,
    polynomial_from_phases, ridge_coefficients, scalar_unitary, signal_oracle,
    synthesize, validate_polynomial
)
try:
    import scipy
except ModuleNotFoundError:
    scipy=None

class R36QSVTTests(unittest.TestCase):
    def test_exact_known_monomial_and_parity(self):
        for d in (1,3,7):
            x=np.linspace(-1,1,1001);p=np.zeros(d+1)
            u=scalar_unitary(x,p)
            target=cheb.chebval(x,np.eye(1,d+1,d).ravel())
            np.testing.assert_allclose(u[...,0,0].real,target,atol=2e-14)
            np.testing.assert_allclose(polynomial_from_phases(p),np.eye(1,d+1,d).ravel(),atol=1e-12)

    def test_block_encoding_and_coherent_branch(self):
        H=np.array([[.25,.4],[.4,-.1]])
        W=signal_oracle(H)
        np.testing.assert_allclose(W.conj().T@W,np.eye(4),atol=1e-12)
        phases=np.array([.321,-.2,.43,.01])
        C=coherent_extraction_matrix(H,phases)
        np.testing.assert_allclose(C.conj().T@C,np.eye(8),atol=1e-12)
        c=polynomial_from_phases(phases)
        np.testing.assert_allclose(C[:2,:2],chebyshev_action(H,c,np.eye(2)),atol=1e-12)
        self.assertGreater(np.max(abs(C[4:6,:2])),1e-3) # branch complement is meaningful

    @unittest.skipUnless(scipy is not None,'optional SciPy phase synthesis')
    def test_synthesis_all_fixed_degrees(self):
        x=np.linspace(-1,1,8193)
        for d in (7,11,15,19):
            with self.subTest(degree=d):
                c=ridge_coefficients(d); sol=synthesize(c)
                actual=scalar_unitary(x,sol.phases)[...,0,0].real
                np.testing.assert_allclose(actual,cheb.chebval(x,c),atol=1e-8)
                self.assertLess(sol.coefficient_l1_error,1e-8)
                bad=sol.phases.copy();bad[0]+=.025
                self.assertGreater(np.max(abs(scalar_unitary(x,bad)[...,0,0].real-actual)),1e-3)

    @unittest.skipUnless(scipy is not None,'optional SciPy phase synthesis')
    def test_actual_dilation_vs_low_rank_chart(self):
        rng=np.random.default_rng(59)
        u=np.linalg.qr(rng.normal(size=(5,2)))[0];v=np.linalg.qr(rng.normal(size=(7,2)))[0]
        M=(u*np.array([1,.2]))@v.T
        chart=SingularChart.from_matrix(M,rank=2)
        c=ridge_coefficients(11);sol=synthesize(c)
        H=dilation(M/chart.scale)
        C=coherent_extraction_matrix(H,sol.phases)
        rhs=rng.normal(size=(5,3));vec=np.vstack([rhs,np.zeros((7,3))])
        selected=C[:12,:12]@vec
        np.testing.assert_allclose(selected,chebyshev_action(H,c,vec),atol=1e-8)
        np.testing.assert_allclose(selected[5:],chart.ridge_action(rhs,sol.phases),atol=1e-8)
        np.testing.assert_allclose(selected[:5],0,atol=1e-8)
        self.assertLess(chart.residual_norm,1e-12)

    def test_negative_controls(self):
        with self.assertRaises(ValueError):validate_polynomial([.1,.2])
        with self.assertRaises(ValueError):validate_polynomial([0,2.1])
        for H in ([[1.1]],[[0,1],[0,0]],[[1,2,3]]):
            with self.assertRaises(ValueError):signal_oracle(H)
        with self.assertRaises(ValueError):SingularChart.from_matrix(np.diag([1,.2]),rank=1)
        with self.assertRaises(ValueError):scalar_unitary([1.1],[0,0])
        with self.assertRaises(ValueError):dilation(np.empty((0,2)))

if __name__=='__main__':unittest.main()
