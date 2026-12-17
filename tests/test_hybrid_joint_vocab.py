import os,tempfile,unittest
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class VocabularyTests(unittest.TestCase):
    def test_vocabulary_scale_selection(self):
        from axiom_gtc.packed_vocab import VocabTable
        torch.manual_seed(77)
        w=torch.randint(-97,98,(64,31)).float()/128
        tab,err=VocabTable.quantize(w,chunk=7)
        self.assertEqual(err,0.)
        torch.testing.assert_close(tab.lookup(torch.arange(64)),w,rtol=0,atol=0)
        z=torch.randn(64,31);tab,err=VocabTable.quantize(z,chunk=13)
        sc=z.abs().amax(1)/127
        old=(z-(z/sc[:,None]).round().clamp(-127,127)*sc[:,None]).abs().amax(1)
        actual=(z-tab.lookup(torch.arange(64))).abs().amax(1)
        self.assertTrue((actual<=old).all().item())
    def test_joint(self):
        from axiom_gtc.sharded_bundle import export_sharded,restore_sharded
        class M(torch.nn.Module):
            def __init__(self,device):
                super().__init__();self.e=torch.nn.Embedding(64,16,device=device);self.l=torch.nn.Linear(16,16,device=device);self.h=torch.nn.Linear(16,64,bias=False,device=device);self.h.weight=self.e.weight
            def get_input_embeddings(self):return self.e
            def get_output_embeddings(self):return self.h
            def forward(self,x):return self.h(self.l(self.e(x)))
        torch.manual_seed(45);m=M('cpu').eval().requires_grad_(False);m.e.weight.copy_(torch.randint(-127,128,m.e.weight.shape).float()/128);m.l.weight.copy_(torch.randint(-7,8,m.l.weight.shape).float()/8)
        x=torch.arange(16);a=m.e(x[:8]);b=m.e(x[8:])
        with tempfile.TemporaryDirectory() as d:
            root=d+'/bundle';info=export_sharded(m,{'l':(a,b)},root,atol=.001,rtol=.001,compress_vocab=True)
            z=restore_sharded(lambda:M('meta'),root,os.environ['GTC_NATIVE_LIBRARY']);self.assertTrue(info['vocab']['tied']);self.assertIs(z.e.table,z.h.table)
            torch.testing.assert_close(z(x),m(x),atol=.001,rtol=.001);self.assertLess(info['vocab']['logical_bytes'],m.e.weight.numel()*4)
            q=restore_sharded(lambda:M('meta'),root,os.environ['GTC_NATIVE_LIBRARY'],kernel='int8');torch.testing.assert_close(q(x),z(x),atol=.05,rtol=.01)
            self.assertTrue(q.h.route_counts);self.assertIs(q.e.table,q.h.table)
            self.assertEqual(q.h._ops[0].plan.parts[0][2].data_ptr(),q.h.table.q.data_ptr())
