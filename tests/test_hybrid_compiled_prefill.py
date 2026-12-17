import os,unittest,shutil
import numpy as np
try:import torch
except ImportError:torch=None

class AOTTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'),'local compiler')
    def test_compiled(self):
        from axiom_gtc.linear_circuit import synthesize_linear
        from axiom_gtc.compiled_circuit import CompiledLinearCircuit
        from dataclasses import replace
        rng=np.random.default_rng(42);w=rng.integers(-8,8,(32,31),dtype=np.int8);w[:,:16]=1
        c=synthesize_linear(w);op=CompiledLinearCircuit(w,c);self.addCleanup(op.close)
        x=rng.integers(-500,501,(17,31),dtype=np.int64)
        np.testing.assert_array_equal(op.apply(x),x@w.astype(np.int64).T)
        x[0,0]=np.iinfo(np.int64).min
        with self.assertRaises(OverflowError):op.apply(x)
        with self.assertRaises(ValueError):CompiledLinearCircuit(w,replace(c,outputs=(c.n,)+c.outputs[1:]))

@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class PrefillTests(unittest.TestCase):
    def test_prefill(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.packed_prefill import PackedPrefill
        torch.manual_seed(44);old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,old)
        for n,o in ((31,19),(128,64),(129,33)):
            w=torch.randint(-7,8,(o,n)).float()/8;w[o//2:]=torch.randint(-127,128,(o-o//2,n)).float()/128
            a,b=torch.randn(8,n),torch.randn(9,n);p=MixedLinear(w,a,b,atol=.001,rtol=.001);op=PackedPrefill(p,os.environ['GTC_NATIVE_LIBRARY'],scratch_bytes=n*4*7)
            for r in (1,4,16,32):
                x=torch.randn(r,n);torch.testing.assert_close(op.apply(x),p.apply(x),rtol=3e-4,atol=2e-4)
            self.assertLessEqual(op.workspace_bytes,n*4*7)
