import unittest
import numpy as np
from axiom_gtc.state_ensemble import construct,optimize,ensemble_metrics,density_factor

class EnsembleTests(unittest.TestCase):
    def test_construct_qubit(self):
        rng=np.random.default_rng(42)
        for _ in range(48):
            a=rng.normal(size=(2,2))+1j*rng.normal(size=(2,2));rho=a@a.conj().T;rho/=rho.trace()
            a=rng.normal(size=(2,2))+1j*rng.normal(size=(2,2));sigma=a@a.conj().T;sigma/=sigma.trace()
            A,B,_=construct(rho,sigma);d=ensemble_metrics(rho,sigma,A,B)
            self.assertLess(d['reconstruction_error'],1e-10);self.assertLess(abs(d['upper_gap']),1e-10)
    def test_pure_mixed_and_degenerate(self):
        rho=np.diag([1.,0.,0.]);sigma=np.diag([.2,.3,.5]);a,b,_=construct(rho,sigma)
        self.assertLess(abs(ensemble_metrics(rho,sigma,a,b)['upper_gap']),1e-10)
        rho=np.eye(2)/2;sigma=rho.copy();a,b,_=construct(rho,sigma)
        self.assertLess(abs(ensemble_metrics(rho,sigma,a,b)['upper_gap']),1e-10)
    def test_numerical_and_invalid(self):
        rho=np.diag([.6,.3,.1]);sigma=np.diag([.2,.3,.5]);a,b,r=optimize(rho,sigma,sweeps=8)
        self.assertLessEqual(r['optimized']['upper_gap'],r['baseline']['upper_gap']+1e-12)
        with self.assertRaises(ValueError):density_factor(np.diag([1.1,-.1]))
if __name__=='__main__':unittest.main()
