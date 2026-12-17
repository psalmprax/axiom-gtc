import os,unittest
import numpy as np
try:import torch
except ImportError:torch=None

class NativeCircuitTests(unittest.TestCase):
    def test_native_circuit(self):
        from axiom_gtc.linear_circuit import synthesize_linear
        from axiom_gtc.native_circuit import NativeLinearCircuit
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library')
        rng=np.random.default_rng(42);w=rng.integers(-8,8,(32,31),dtype=np.int8);w[:,:16]=1
        c=synthesize_linear(w);op=NativeLinearCircuit(w,c,lib);x=rng.integers(-500,501,(17,31),dtype=np.int64)
        np.testing.assert_array_equal(op.apply(x),x@w.astype(np.int64).T)
        w=np.array([[-1]],np.int8);op=NativeLinearCircuit(w,synthesize_linear(w),lib)
        with self.assertRaises(OverflowError):op.apply(np.array([[np.iinfo(np.int64).min]],np.int64))

@unittest.skipIf(torch is None,'optional torch')
class AllocationTests(unittest.TestCase):
    def test_budget_and_actual_plans(self):
        from axiom_gtc.global_precision import choose_mixed_plans
        from axiom_gtc.route_feedback import calibrate_routes
        torch.manual_seed(71);p=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,p)
        w=torch.randint(-7,8,(32,32)).float()/8;a,b=torch.randn(8,32),torch.randn(9,32)
        plans,info=choose_mixed_plans([(w,a,b),(w,a,b)],error_quantum=.001,budget=2,tolerances=(.001,.01))
        self.assertLess(info['bytes'],2*w.numel()*4);self.assertLessEqual(info['error_units'],2)
        for plan in plans:torch.testing.assert_close(plan.apply(b),b@w.T,atol=.001,rtol=0)
        x,y=torch.randn(1,8),torch.randn(1,8)
        fn,info=calibrate_routes(lambda v:v+v,{'dense':lambda v:v*2,'packed':lambda v:v+v},x,y,extra_bytes={'reference':0,'dense':1024,'packed':0},max_extra_bytes=0)
        self.assertNotEqual(info['selected'],'dense');self.assertEqual(next(r for r in info['records'] if r.route=='dense').rejection,'retained-memory-budget')
