import os,tempfile,unittest
import numpy as np
try:
    import torch
except ImportError:torch=None
from axiom_gtc.recursive_structure import discover_separable,SeparableCertificate,shared_row_dictionary

class RecursiveTests(unittest.TestCase):
    def test_exact_and_reject(self):
        a=np.array([1,-2,3,1],np.int8);b=np.array([1,2,-1],np.int8);c=np.array([1,-1,2,1],np.int8)
        x=a[:,None,None]*b[None,:,None]*c[None,None,:]
        p=discover_separable(x);self.assertIsNotNone(p);self.assertTrue(p.verify(x));self.assertLess(p.stored_coefficients,x.size)
        y=x.copy();y[0,0,0]+=1;self.assertFalse(p.verify(y));self.assertIsNone(discover_separable(y))
        w=np.tile(np.arange(32,dtype=np.int8),(20,1));z=w.copy();z[0,0]=-1
        table,ids=shared_row_dictionary([w,z]);np.testing.assert_array_equal(table[ids[0]],w);np.testing.assert_array_equal(table[ids[1]],z)
        self.assertLess(table.nbytes+sum(i.nbytes for i in ids),w.nbytes+z.nbytes)

@unittest.skipIf(torch is None,'optional torch')
class IntegratedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(701);p=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,p)
    def test_batch_and_graph(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.packed_batch import PackedBatch
        from axiom_gtc.packed_graph import compile_packed_graph
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library missing')
        for n,o in ((1,9),(31,19),(128,64)):
            w=torch.randint(-7,8,(o,n)).float()/8;a,b=torch.randn(8,n),torch.randn(9,n)
            p=MixedLinear(w,a,b,atol=.001,rtol=.001);q=PackedBatch(p,lib,max_rows=16)
            for r in (1,3,16):
                x=torch.randn(r,n);torch.testing.assert_close(q.apply(x),p.apply(x),rtol=3e-4,atol=2e-4)
            self.assertEqual(q.workspace_bytes,16*o*4)
        m=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.ReLU()).eval().requires_grad_(False)
        m[0].weight.copy_(torch.randint(-7,8,(16,32)).float()/8)
        a,b=torch.randn(8,32),torch.randn(9,32);g,report=compile_packed_graph(m,{'0':(a,b)},lib)
        self.assertEqual(report['packed_linears'],1)
        torch.testing.assert_close(g(a),m(a),rtol=3e-4,atol=2e-4)
    def test_checkpoint(self):
        try:import safetensors
        except ImportError:self.skipTest('optional safetensors')
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.compressed_checkpoint import save_plan,load_plan
        w=torch.randint(-7,8,(64,31)).float()/8;a,b=torch.randn(8,31),torch.randn(9,31)
        p=MixedLinear(w,a,b,atol=.001,rtol=.001)
        with tempfile.TemporaryDirectory() as d:
            path=d+'/plan.safetensors';save_plan(p,path);q=load_plan(path)
            self.assertIsNone(q._dense);self.assertEqual(q.storage_bytes,p.storage_bytes)
            torch.testing.assert_close(q.apply(a),p.apply(a),rtol=0,atol=0)
    def test_adaptive_cache(self):
        from axiom_gtc.adaptive_kv import AdaptiveKVCache
        for u in (1,4,25):
            q=torch.randn(25,7,dtype=torch.float64);k=torch.randn(u,7,dtype=torch.float64)[torch.arange(25)%u];v=torch.randn(25,5,dtype=torch.float64)
            p=AdaptiveKVCache(7,5,max_tokens=25)
            ref=torch.nn.functional.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],is_causal=True)[0,0]
            for i in range(25):torch.testing.assert_close(p.step(q[i],k[i],v[i]),ref[i],atol=1e-12,rtol=1e-12)
            self.assertEqual(p.used,u)
            self.assertEqual(p.route,'sdpa_unique' if u==25 else 'grouped')
            with self.assertRaises(ValueError):p.step(q[0],k[0],v[0])
