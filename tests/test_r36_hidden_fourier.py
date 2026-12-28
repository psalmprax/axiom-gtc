import itertools,random,unittest
from dataclasses import replace
import numpy as np
from axiom_gtc.r36_hidden_fourier import HiddenFourierChart,verify_smith,cyclotomic
from axiom_gtc.r36_spectral_quotient import SpectralQuotient
from axiom_gtc.r36_certified_spectral_search import solve,verify,coherent_check

class FourierTests(unittest.TestCase):
    def test_prime_power_and_composite(self):
        for m in (2,3,4,6,8,9,12,18,30,36):
            x=np.array([[2,4],[0,6]])
            a=HiddenFourierChart(m,2,x,[((1,1),2),((0,0),-1)])
            h={tuple((i*x[0]+j*x[1])%m) for i in range(m) for j in range(m)}
            state=np.zeros((m,m),complex)
            for k,v in a.cosets:
                for h0 in h:state[tuple((k+h0)%m)]+=v
            state/=np.linalg.norm(state);ref=np.fft.ifftn(state,norm="ortho")
            self.assertEqual(len(h),a.subgroup_size)
            for k in np.ndindex(ref.shape):self.assertLess(abs(a.amplitude(k)-ref[k]),1e-10)
            r=random.Random(1)
            for _ in range(16):self.assertTrue(a.annihilates(a.sample_character(r)))

    def test_tamper_and_budget(self):
        a=HiddenFourierChart(6,3,[[2,0,0]],[((0,0,0),1)])
        w=a.factors[0]
        self.assertFalse(verify_smith(a.generators,3,replace(w,modulus=6)))
        b=w.right.copy();b[0,0]=(b[0,0]+1)%w.modulus
        self.assertFalse(verify_smith(a.generators,3,replace(w,right=b)))
        with self.assertRaises(ValueError):HiddenFourierChart(65,3,[],[])
        with self.assertRaises(ValueError):SpectralQuotient(0,3,[],[])

    def test_signed_cyclotomic(self):
        self.assertEqual(cyclotomic(6),(1,-1,1))
        a=HiddenFourierChart(3,2,[],[((0,0),1),((0,1),-1)])
        self.assertEqual(a.phase_polynomial((0,0)),(0,0))
        rng=random.Random(2)
        for _ in range(128):
            k,_=a.sample_fourier_exact(rng);self.assertNotEqual(int(k[1]),0)

    def test_packed_coordinates(self):
        rng=np.random.default_rng(42)
        for m in (2,3,4,6,12,36):
            f=SpectralQuotient(m,5,[[2,4,0,1,1],[0,2,0,0,2],[4,0,2,0,1]],[1,-2,3])
            x=rng.integers(0,m,(128,5))
            np.testing.assert_array_equal(f.labels(x),f.unpack(f.packed_labels(x)))
            y,_=f.evaluate_direct(x);z,_=f.evaluate_packed(x);np.testing.assert_array_equal(y,z)
        f=SpectralQuotient(3,3,[[0,0,0]],[2]);y,_=f.evaluate_packed(np.zeros((3,3),int))
        np.testing.assert_array_equal(y,[[2,0]]*3)

    def test_affine_solution(self):
        for m in (2,3,4,6,9,12):
            g=np.array([[2,1,3],[0,2,4]],int);a=HiddenFourierChart(m,3,g,[(np.zeros(3,int),1)])
            rng=random.Random(m)
            for x in itertools.product(range(m),repeat=3):
                if x[0]>1:break
                b=g@np.array(x)%m;y,obstruction=a.affine_sample(b,rng)
                self.assertIsNone(obstruction);np.testing.assert_array_equal(g@y%m,b)
        a=HiddenFourierChart(6,2,[[2,0],[2,0]],[((0,0),1)])
        y,obstruction=a.affine_solution([0,2])
        self.assertIsNone(y);self.assertNotEqual(obstruction["rhs"]%obstruction["divisor"],0)

    def test_exact_search(self):
        f=SpectralQuotient(6,4,[[1,2,0,0],[0,1,0,0],[0,0,1,0]],[3,-7,4])
        c,scores=solve(f);self.assertTrue(verify(f,c))
        self.assertFalse(verify(f,replace(c,optimum_twice=c.optimum_twice+1)))
        self.assertFalse(verify(f,replace(c,witness=tuple(x+6 for x in c.witness))))
        q=coherent_check(scores);self.assertLess(q["max_complex_error"],1e-10)
        self.assertGreaterEqual(q["amplified_success"],q["initial_success"]-1e-10)
        f=SpectralQuotient(2,20,np.eye(20,dtype=int),np.ones(20,dtype=int))
        with self.assertRaises(MemoryError):solve(f)

if __name__=="__main__":unittest.main()
