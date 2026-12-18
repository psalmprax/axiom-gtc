import shutil,unittest
import numpy as np
from axiom_gtc.linear_circuit import synthesize_linear
from axiom_gtc.compiler_portfolio import IntegerIR,NativeCandidate,select_compiler,BACKENDS,available_backends,superoptimise
class CompilerTests(unittest.TestCase):
    def test_matched(self):
        w=np.array([[1,-2,3],[2,-1,0],[1,-2,3]],np.int8);c=synthesize_linear(w);ir=IntegerIR.from_certificate(w,c)
        self.assertIn('arith.muli',ir.mlir());self.assertIn('define i32',ir.llvm())
        x=np.arange(12,dtype=np.int64).reshape(4,3);z=np.empty_like(x)
        avail=available_backends()
        if not avail:self.skipTest('no compilers')
        for b in avail:
            p=NativeCandidate(w,c,b);self.assertIs(p.apply_into(x,z),z);np.testing.assert_array_equal(z,x@w.astype(np.int64).T)
            with self.assertRaises(ValueError):p.apply_into(x,x)
            with self.assertRaises(OverflowError):p.apply(np.full((1,3),2**63-1,np.int64))
        p,r=select_compiler(w,c,x,x+1,backends=avail,repeats=5)
        self.assertTrue(r['candidates'][r['selected']]['verified']);np.testing.assert_array_equal(p.apply(x),x@w.astype(np.int64).T)

    def test_superoptimisation(self):
        if not shutil.which('g++'):self.skipTest('compiler')
        w=np.ones((8,16),np.int8);w[:,0]=np.arange(8,dtype=np.int8)
        x=np.arange(64,dtype=np.int64).reshape(4,16)
        p,r=superoptimise(w,x,x+1,x+2,pair_budgets=(0,16),backends=('gcc',),repeats=5)
        self.assertTrue(r['test_exact']);np.testing.assert_array_equal(p.apply(x),x@w.astype(np.int64).T)

    def test_version_timeout_retry(self):
        import subprocess
        from unittest.mock import patch
        from axiom_gtc.compiler_portfolio import _version
        _version.cache_clear()
        with patch('axiom_gtc.compiler_portfolio.subprocess.run',side_effect=[subprocess.TimeoutExpired('compiler',30),subprocess.CompletedProcess([],0,b'compiler 1.0',b'')]) as run:
            self.assertEqual(_version('/test/compiler'),'compiler 1.0')
            self.assertEqual(_version('/test/compiler'),'compiler 1.0')
            self.assertEqual(run.call_count,2)
        _version.cache_clear()
