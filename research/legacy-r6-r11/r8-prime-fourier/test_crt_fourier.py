import unittest
from math import gcd
import numpy as np
from crt_fourier import CRTPlan,CRTExecutor,CRTProductState,prime_powers,prime_phase,separability_witness

class TestCRT(unittest.TestCase):
    def test_exact_coprime_phase_identity(self):
        for n in (30,60,105,127,256,315):
            p=CRTPlan.build(n)
            for x in range(n):
                self.assertEqual(p.merge(p.coordinates(x)),x)
                self.assertEqual(p.quadratic_exponent(x,-11),-11*x*x%n)
                for y in range(n):
                    self.assertEqual(p.phase_exponent(x,y),x*y%n)
            self.assertTrue(all(gcd(a,b)==1 for i,a in enumerate(p.factors) for b in p.factors[i+1:]))
    def test_numeric_transform_inverse_and_chirp(self):
        rng=np.random.default_rng(42)
        for n in (30,105,127,256,315):
            p=CRTPlan.build(n);e=CRTExecutor(p);a=rng.normal(size=n)+1j*rng.normal(size=n)
            expected=np.fft.fft(a,norm='ortho')
            for local in (False,True):
                out=e.transform(a,local_dense=local)
                np.testing.assert_allclose(out,expected,rtol=0,atol=1e-12)
                np.testing.assert_allclose(e.transform(out,inverse=True,local_dense=local),a,rtol=0,atol=1e-12)
            np.testing.assert_allclose(e.chirp(a,-7),a*np.exp(2j*np.pi*((-7*np.arange(n)**2)%n)/n),rtol=0,atol=1e-12)
    def test_prime_phase_not_factorable(self):
        for n in (30,105,315,1155):
            p=CRTPlan.build(n);w=separability_witness(p)
            self.assertNotEqual(*w['minor_products'])
            self.assertEqual(w['signs'],[int(prime_phase(n)[i]) for i in w['indices']])
        self.assertIsNone(separability_witness(CRTPlan.build(127)))
    def test_exact_structure_admission_and_large_basis_state(self):
        p=CRTPlan.build(9699690)
        s=CRTProductState(p,[np.eye(1,m,0,dtype=complex).ravel() for m in p.factors])
        self.assertEqual(s.stored_coefficients,77)
        out=s.transform()
        for y in (0,1,1234567,p.n-1):self.assertAlmostEqual(abs(out.amplitude(y)),1/np.sqrt(p.n),places=15)
        with self.assertRaises(ValueError):s.materialize()
        with self.assertRaises(ValueError):CRTProductState(p,[np.ones(m) for m in p.factors])
        with self.assertRaises(ValueError):CRTPlan.build(1)
if __name__=='__main__':unittest.main()
