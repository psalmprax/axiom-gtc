import unittest
from axiom_gtc.exact_pauli_exponential import *
from axiom_gtc.exact_pauli_exponential_cli import run

class TestExactPauliExponential(unittest.TestCase):
    def test_exact_integer_certificate(self):
        terms=[(Pauli(1,0),10**40),(Pauli(0,1),2),(Pauli(1,1),-3)]
        c=compile_operator(terms)
        self.assertEqual(c[1][0][1],10**80+13)
        self.assertTrue(verify_certificate(terms,c))
        self.assertFalse(verify_certificate(terms,(0,[(c[1][0][0],1)])))
    def test_cli_and_refusal(self):
        out=run({'qubits':64,'terms':[[1,1,0],[2,0,1]],'time':.2,'basis_index':0})
        self.assertEqual(out['components'][0]['radius_squared'],5)
        self.assertEqual(len(out['rotation_plan']['rotations']),3)
        self.assertEqual(len(out['sparse_result']['state']),2)
        with self.assertRaises(ValueError):run({'qubits':2,'terms':[[1,4,0]],'time':.2})
        with self.assertRaises(ValueError):compile_operator([(Pauli(1,0),1),(Pauli(0,1),2),(Pauli(2,0),1),(Pauli(3,0),2)])
    def test_numeric_independent_exponential(self):
        try:
            import numpy as np
            from scipy.linalg import expm
        except ImportError:self.skipTest('optional numpy and scipy')
        terms=jw_block(0,2,[-2,1,3,-4,2])+jw_block(2,1,[3,1,-1]);c=compile_operator(terms)
        # Independent tensor-product construction, conventional least-significant wire order.
        X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]);I=np.eye(2)
        h=np.zeros((8,8),complex)
        for p,w in terms:
            m=np.array([[1]],complex)
            for i in reversed(range(3)):
                x,z=(p.x>>i)&1,(p.z>>i)&1;m=np.kron(m,(I,Z,X,Y)[2*x+z])
            h+=w*m
        v=np.arange(1,9)+1j*np.arange(8);v=v/np.linalg.norm(v)
        for t in (-.6,.01,.5):
            ref=expm(-1j*t*h)@v
            np.testing.assert_allclose(evaluate_dense(c,v,t),ref,atol=1e-12,rtol=0)
            np.testing.assert_allclose(execute_rotations(rotation_plan(terms,t),v,t),ref,atol=1e-12,rtol=0)
            np.testing.assert_allclose(evaluate_dense(c,v,t,imaginary_time=True),expm(-t*h)@v,atol=1e-12,rtol=0)
