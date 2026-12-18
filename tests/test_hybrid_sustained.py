import copy
from dataclasses import replace
from fractions import Fraction
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from axiom_gtc.native_neox import NativeNeoX, blas_tile_rows

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
try:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
except ImportError:
    GPTNeoXForCausalLM = None

LIB = os.getenv('GTC_NATIVE_LIBRARY')


class ProjectionBudget(unittest.TestCase):
    def test_width_budget(self):
        for width, tile in [(2048,512),(10240,192),(16384,128)]:
            self.assertEqual(blas_tile_rows(width),tile)
            self.assertLessEqual(tile*width*4,8<<20)
        for width in (0,-1,True,16385,None):
            with self.assertRaises(ValueError):
                blas_tile_rows(width)


@unittest.skipUnless(LIB,'native scorer required')
class Scorer(unittest.TestCase):
    def test_fused_score(self):
        from axiom_gtc.corpus_score import CorpusScorer
        scorer = CorpusScorer(LIB,8)
        rng = np.random.default_rng(42)
        for n in (2,7,8,1025,50304,65536):
            x = rng.normal(0,7,(8,n)).astype(np.float32)
            x[0,0] = x[0,-1] = 100
            x[1] = 0
            x[2,0] = -1.e20
            tgt = np.arange(8,dtype=np.int64)%n
            a = x.astype(np.float64)
            ref = np.logaddexp.reduce(a,axis=1)-a[np.arange(8),tgt]
            loss, winners = scorer(x,tgt)
            self.assertEqual(winners,x.argmax(1).tolist())
            np.testing.assert_allclose(scorer.loss,ref,atol=2e-6,rtol=0.)
            self.assertAlmostEqual(loss,ref.sum(),places=5)
        for bad in (np.nan,np.inf,-np.inf):
            x[2,0] = bad
            with self.assertRaises(ValueError):
                scorer(x,tgt)
        for target in (tgt+65536,tgt-1,tgt.astype(np.float32),tgt[:-1]):
            with self.assertRaises(ValueError):
                scorer(np.zeros_like(x),target)


@unittest.skipIf(torch is None,'PyTorch required')
class ProofAndRestore(unittest.TestCase):
    def test_composed_error(self):
        from axiom_gtc.fx_roundoff import certify,verify
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Linear(4,4)
            def forward(self,x):
                y = torch.relu(self.w(x))
                return self.w(y*y+x)
        torch.manual_seed(55)
        a = torch.fx.symbolic_trace(Net().eval().requires_grad_(False))
        b = copy.deepcopy(a)
        b.w.weight[1,2] += 1.e-3
        proof = certify(a,b,4,1)
        self.assertTrue(verify(a,b,4,1,proof))
        x = torch.rand(100,4)*2-1
        ref = copy.deepcopy(a).double()(x.double())
        self.assertLess(float((ref-b(x)).abs().max()),float(proof.nodes[-1].error))
        forged = replace(proof,nodes=proof.nodes[:-1]+(replace(proof.nodes[-1],error=Fraction(0)),))
        self.assertFalse(verify(a,b,4,1,forged))
        self.assertFalse(verify(a,b,4,2,proof))
        b.w.bias[0] += .1
        self.assertFalse(verify(a,b,4,1,proof))
        with self.assertRaises(OverflowError):
            certify(a,a,4,2**100)
        with self.assertRaises(ValueError):
            certify(a,a,3,1)
        with self.assertRaises(ValueError):
            certify(a,torch.fx.symbolic_trace(nn.Sigmoid()),4,1)

    def test_adaptive_checkpoint(self):
        try:
            from safetensors.torch import load_file,save_file
        except ImportError:
            self.skipTest('safetensors required')
        from axiom_gtc.adaptive_checkpoint import quantize_rows,unpack_rows,save_adaptive,restore_adaptive
        class Rows(nn.Module):
            def forward(self,w):
                return unpack_rows(*quantize_rows(w))
        m = nn.Linear(100,4)
        with torch.no_grad():
            m.weight[0].zero_()
            m.weight[1].fill_(.0039)
            m.weight[1,0] = 1.
        nn.utils.parametrize.register_parametrization(m,'weight',Rows())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.safetensors'
            save_adaptive(m,path)
            restored = restore_adaptive(nn.Linear(100,4),path)
            self.assertTrue(torch.equal(m.weight,restored.weight))
            data = load_file(path)
            self.assertTrue(data['weight.low'][0])
            self.assertFalse(data['weight.low'][1])
            data['weight.scale'][1] = 0
            save_file(data,path,metadata={'format':'axiom-adaptive-v1'})
            with self.assertRaises(ValueError):
                restore_adaptive(restored,path)


@unittest.skipUnless(LIB and GPTNeoXForCausalLM is not None,'native transformers required')
class NativeBudget(unittest.TestCase):
    def model(self,width=64):
        torch.manual_seed(30)
        cfg = GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=1,
                            num_attention_heads=4,intermediate_size=width,rotary_pct=.5,
                            max_position_embeddings=4096,hidden_act='gelu')
        return GPTNeoXForCausalLM(cfg).eval().requires_grad_(False)

    def test_long_attention_and_28b_tile(self):
        for width,num in [(64,337),(10240,16)]:
            m = self.model(width)
            with self.assertRaises(ValueError):
                NativeNeoX(m,LIB,capacity=2049,kv_budget=2049*32*8-1)
            op = NativeNeoX(m,LIB,capacity=2049,threads=2,kv_budget=2049*32*8)
            self.addCleanup(op.close)
            if not op.blas_available:
                self.skipTest('two-thread OpenBLAS required')
            tile = blas_tile_rows(width)
            op.enable_blas_prefill(tile_rows=tile)
            self.assertEqual(op.blas_workspace_bytes,4*tile*width)
            ids = torch.arange(num)%97
            before = op.buffer_capacity_bytes()
            np.testing.assert_allclose(op.run(ids.numpy()),m(ids[None],use_cache=False).logits[0].numpy(),
                                       atol=5e-5,rtol=5e-5)
            self.assertEqual(before,op.buffer_capacity_bytes())

    def test_group_scaling(self):
        torch.manual_seed(317)
        cfg = GPTNeoXConfig(vocab_size=97,hidden_size=128,num_hidden_layers=1,
                            num_attention_heads=4,intermediate_size=512,
                            rotary_pct=.5,hidden_act='gelu')
        m = GPTNeoXForCausalLM(cfg).eval().requires_grad_(False)
        ids = torch.arange(24)
        with tempfile.TemporaryDirectory() as tmp:
            m.save_pretrained(tmp,safe_serialization=True)
            op = NativeNeoX.from_safetensors(cfg,tmp,LIB,threads=2,group_size=64)
            self.addCleanup(op.close)
            for name,w in m.named_parameters():
                if w.ndim!=2:
                    continue
                body = name.startswith('gpt_neox.layers.')
                rows = w.view(-1,64 if body else w.shape[1])
                scale = (rows.abs().amax(1,keepdim=True)/(127 if body else 32767)).clamp_min(1e-30)
                rows.copy_((rows/scale).round()*scale)
            ref = m(ids[None],use_cache=False).logits[0].numpy()
            with self.assertRaises(ValueError):
                op.enable_residual(.02)
            np.testing.assert_allclose(op.run(ids.numpy()),ref,atol=5e-5,rtol=5e-5)
            op.reset()
            if op.blas_available:
                op.enable_blas_prefill()
            np.testing.assert_allclose(op.run(ids[:-1].numpy()),ref[:-1],atol=5e-5,rtol=5e-5)
            np.testing.assert_allclose(op.run(ids[-1:].numpy()),ref[-1:],atol=5e-5,rtol=5e-5)

    def test_mapped_resident(self):
        m = self.model()
        ids = np.arange(25,dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            m.save_pretrained(tmp,safe_serialization=True,max_shard_size='16KB')
            op = NativeNeoX.from_safetensors(m.config,tmp,LIB,threads=1)
            self.addCleanup(op.close)
            y = op.run(ids)
            np.testing.assert_allclose(y,m(torch.from_numpy(ids)[None]).logits[0].numpy(),atol=.01)
            self.assertLess(op.weight_bytes,sum(4*p.numel() for p in m.parameters()))
            with self.assertRaises(ValueError):
                NativeNeoX.from_safetensors(m.config,tmp,LIB,bits=32)
            (Path(tmp)/'model.safetensors.index.json').write_text(
                '{"weight_map":{"gpt_neox.embed_in.weight":"../bad.safetensors"}}')
            with self.assertRaises(ValueError):
                NativeNeoX.from_safetensors(m.config,tmp,LIB)


class MixSelection(unittest.TestCase):
    def test_quality_then_cost(self):
        from axiom_gtc.model_resource import ModelReceipt,select_for_mix
        a = ModelReceipt('wide',(1,),1.,5.,4<<30,0.,1.,corpus_seconds=4.)
        b = ModelReceipt('small',(1,),10.,1.,1<<30,.004,.99,corpus_seconds=5.)
        c = ModelReceipt('bad',(1,),.1,.1,1<<29,0.,.97,corpus_seconds=.1)
        def select(n,d,k,cost=0):
            return select_for_mix((a,b,c),prefills=n,decodes=d,corpora=k,
                                  max_peak_bytes=6<<30,memory_ms_per_gib=cost)[1]['selected']
        self.assertEqual(select(1,0,0),'wide')
        self.assertEqual(select(1,0,0,4),'small')
        self.assertEqual(select(1,30,0),'small')
        self.assertEqual(select(1,30,1),'wide')
        with self.assertRaises(ValueError):
            select(0,0,0)
        with self.assertRaises(ValueError):
            select(1,2,1,float('nan'))
