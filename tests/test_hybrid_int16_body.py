import os,tempfile,unittest
import numpy as np
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None,'torch optional')
class Int16BodyTests(unittest.TestCase):
    def test_precision_ladder_and_roundtrip(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.compressed_checkpoint import save_plan,load_plan
        torch.manual_seed(55);w=torch.randn(31,67)*.1;a=torch.randn(5,67);b=torch.randn(7,67)
        p=MixedLinear(w,a,b,atol=.002,rtol=.002,precision_ladder=(16,32))
        self.assertGreater(p.counts.get(16,0),0);self.assertLess(p.storage_bytes,w.numel()*4)
        with tempfile.TemporaryDirectory() as d:
            save_plan(p,d+'/p.safetensors');q=load_plan(d+'/p.safetensors')
            torch.testing.assert_close(p.apply(b),q.apply(b),rtol=0,atol=0)
            lib=os.environ.get('GTC_NATIVE_LIBRARY')
            if lib:
                from axiom_gtc.packed_prefill import PackedPrefill
                from axiom_gtc.packed_tiled import PackedTiled
                from axiom_gtc.residual_int8 import ResidualInt8
                for op in (PackedPrefill(q,lib),PackedTiled(q,lib),ResidualInt8(q,lib,min_rows=1)):
                    torch.testing.assert_close(op.apply(b),q.apply(b),rtol=1e-5,atol=1e-5)
        with self.assertRaises(ValueError):MixedLinear(w,a,b,precision_ladder=(16,8,32))
    @unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native optional')
    def test_native_int16_body(self):
        try:
            from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
            import accelerate
        except ImportError:self.skipTest('transformers and accelerate optional')
        from axiom_gtc.sharded_bundle import export_sharded
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(55);c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=1,num_attention_heads=4,intermediate_size=64,max_position_embeddings=32,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        cal={n:(torch.randn(5,z.in_features),torch.randn(7,z.in_features)) for n,z in m.named_modules() if type(z) is torch.nn.Linear and z is not m.get_output_embeddings()}
        ids=np.arange(19,dtype=np.int64)
        with tempfile.TemporaryDirectory() as d:
            export_sharded(m,cal,d+'/bundle',atol=.002,rtol=.002,compress_vocab=True,vocab_bits=16,precision_ladder=(16,32))
            op=NativeNeoX.from_bundle(c,d+'/bundle',os.environ['GTC_NATIVE_LIBRARY'],capacity=32)
            try:
                with torch.no_grad():ref=m(torch.from_numpy(ids)[None],use_cache=False).logits[0].numpy()
                np.testing.assert_allclose(op.run(ids),ref,atol=.001,rtol=.001)
            finally:op.close()
