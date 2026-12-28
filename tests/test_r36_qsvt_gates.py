"""Independent gate matrix tests for uniform multiplex and signed charts."""
import unittest
import numpy as np
from axiom_gtc.r36_qsvt import coherent_extraction_matrix
from axiom_gtc.r36_qsvt_gates import (
    gate_matrix,gray_multiplex_rz,synthesize_signed_chart,signed_chart_values,gate_counts,
    optimize_cnot_runs,synthesize_directional_chart)
class R36GateTests(unittest.TestCase):
    def test_uniform_multiplex(self):
        angles=np.array([.01,.31,-.67,1.3])
        gates=gray_multiplex_rz(angles,[0,1],2)
        want=np.diag(np.r_[np.exp(-.5j*angles),np.exp(.5j*angles)])
        np.testing.assert_allclose(gate_matrix(3,gates),want,atol=1e-13)
        np.testing.assert_allclose(gate_matrix(3,optimize_cnot_runs(gates)),want,atol=1e-13)
    def test_signed_random_nonpalindromic_phases_and_padding(self):
        for s in ([1.],[.99,.3,.04],[.7,0.,.1,.2]):
            with self.subTest(singular=s):
                vals=signed_chart_values(s);p=[.12,.33,-.1,.42]
                ref=coherent_extraction_matrix(np.diag(vals),p)
                for factored in (False,True):
                    n,g=synthesize_signed_chart(s,p,factored=factored)
                    np.testing.assert_allclose(gate_matrix(n,g),ref,atol=1e-12)
                    if factored:
                        wrong=gate_matrix(n,[x for x in g if x[0]!='Z'])
                        self.assertGreater(np.max(abs(wrong-ref)),.1)
    def test_even_degree_control(self):
        s=[.2,.7];p=[.12,.33,-.1]
        ref=coherent_extraction_matrix(np.diag(signed_chart_values(s)),p)
        n,g=synthesize_signed_chart(s,p,factored=True)
        np.testing.assert_allclose(gate_matrix(n,g),ref,atol=1e-12)
    def test_positive_directional_odd_chart(self):
        for s in ([1.],[.99,.3,.04],[.7,0.,.1,.2]):
            with self.subTest(singular=s):
                vals=signed_chart_values(s);m=len(vals)//2;p=[.12,.33,-.1,.42]
                n0,g0=synthesize_signed_chart(s,p)
                n1,g1=synthesize_directional_chart(s,p)
                signed=gate_matrix(n0,g0)[:2*m,:2*m]
                pos=gate_matrix(n1,g1)[:m,:m]
                self.assertEqual(n0-n1,1)
                np.testing.assert_allclose(pos,(signed[:m,:m]-signed[m:,m:])/2,atol=1e-12)
                self.assertLessEqual(gate_counts(g1).get('CNOT',0),gate_counts(g0).get('CNOT',0))
        with self.assertRaises(ValueError):synthesize_directional_chart([.3,.7],[.1,.2,.3])

    def test_bounds(self):
        with self.assertRaises(ValueError):synthesize_signed_chart([1.2],[0.,0.])
        with self.assertRaises(ValueError):gate_matrix(9,[])
if __name__=='__main__':unittest.main()
