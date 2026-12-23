import os,unittest
import numpy as np
try:
    import torch
    from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native transformers required')
class NativeNeoXTests(unittest.TestCase):
    def test_prefill_and_cache(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(77)
        for parallel in (True,False):
            c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=64,rotary_pct=.5,use_parallel_residual=parallel,hidden_act='gelu')
            m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
            x=np.arange(41,dtype=np.int64)%97
            with torch.no_grad():ref=m(torch.from_numpy(x)[None],use_cache=False).logits[0].numpy()
            op=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],capacity=64);q=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],bits=8,capacity=64)
            try:
                np.testing.assert_allclose(op.run(x),ref,atol=5e-5,rtol=5e-5)
                op.reset();z=np.concatenate([op.run(x[:8]),*[op.run(x[i:i+1]) for i in range(8,41)]])
                np.testing.assert_allclose(z,ref,atol=5e-5,rtol=5e-5)
                self.assertLess(q.weight_bytes,op.weight_bytes);err8=float(np.max(np.abs(q.run(x)-ref)));self.assertLess(err8,.05)
                r=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],bits=16,capacity=64)
                try:
                    self.assertLess(r.weight_bytes,op.weight_bytes);self.assertLess(float(np.max(np.abs(r.run(x)-ref))),err8)
                    r.reset();z=r.run(x,last_only=True);r.reset();np.testing.assert_allclose(z,r.run(x)[-1:],atol=1e-5,rtol=1e-5)
                finally:r.close()
            finally:op.close();q.close()

    def test_packed_bundle(self):
        import tempfile
        from axiom_gtc.native_neox import NativeNeoX
        from axiom_gtc.sharded_bundle import export_sharded,restore_sharded
        from accelerate import init_empty_weights
        torch.manual_seed(19);c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=32,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,old)
        layers={n:z for n,z in m.named_modules() if type(z) is torch.nn.Linear and z is not m.get_output_embeddings()}
        for z in layers.values():z.weight.copy_(torch.randint(-7,8,z.weight.shape).float()/128)
        cal={n:(torch.randn(5,z.in_features),torch.randn(6,z.in_features)) for n,z in layers.items()}
        lib=os.environ['GTC_NATIVE_LIBRARY'];ids=np.arange(19,dtype=np.int64)
        with tempfile.TemporaryDirectory() as d:
            root=d+'/bundle';export_sharded(m,cal,root,atol=.001,rtol=.001,compress_vocab=True)
            from unittest.mock import patch
            from axiom_gtc import sharded_bundle
            original=sharded_bundle.load_plan;calls=[]
            def tracked(path):
                calls.append(str(path));return original(path)
            with patch.object(sharded_bundle,'load_plan',side_effect=tracked):
                op=NativeNeoX.from_bundle(c,root,lib,capacity=32)
            import json
            manifest=json.loads((__import__('pathlib').Path(root)/'manifest.json').read_text())
            self.assertEqual(len(calls),sum(r['count'] for r in manifest['linears']))
            self.addCleanup(op.close)
            def factory():
                with init_empty_weights(include_buffers=False):return GPTNeoXForCausalLM(c)
            ref=restore_sharded(factory,root,lib,kernel='prefill')
            with torch.no_grad():y=ref(torch.from_numpy(ids)[None],use_cache=False).logits[0].numpy()
            np.testing.assert_allclose(op.run(ids),y,atol=5e-5,rtol=5e-5)

    def test_int16_vocabulary_and_mixed_native(self):
        import tempfile
        from axiom_gtc.packed_vocab import VocabTable
        from axiom_gtc.native_neox import NativeNeoX
        from axiom_gtc.sharded_bundle import export_sharded,restore_sharded
        from accelerate import init_empty_weights
        torch.manual_seed(29);c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=32,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        w=m.get_input_embeddings().weight.detach()
        a,e8=VocabTable.quantize(w,bits=8);b,e16=VocabTable.quantize(w,bits=16)
        self.assertLess(e16,e8);self.assertEqual(b.q.dtype,torch.int16);self.assertEqual(b.logical_bytes,w.numel()*2+len(w)*4)
        layers={n:z for n,z in m.named_modules() if type(z) is torch.nn.Linear and z is not m.get_output_embeddings()}
        cal={n:(torch.randn(5,z.in_features),torch.randn(6,z.in_features)) for n,z in layers.items()}
        lib=os.environ['GTC_NATIVE_LIBRARY'];ids=np.arange(19,dtype=np.int64)
        with tempfile.TemporaryDirectory() as d:
            root=d+'/bundle';export_sharded(m,cal,root,atol=.005,rtol=.005,compress_vocab=True,vocab_bits=16)
            op=NativeNeoX.from_bundle(c,root,lib,capacity=32);self.addCleanup(op.close)
            def factory():
                with init_empty_weights(include_buffers=False):return GPTNeoXForCausalLM(c)
            # Compare native FP32-activation execution to the same packed weights.
            ref=restore_sharded(factory,root,lib,kernel='prefill')
            with torch.no_grad():y=ref(torch.from_numpy(ids)[None],use_cache=False).logits[0].numpy()
            np.testing.assert_allclose(op.run(ids),y,atol=5e-5,rtol=5e-5)

    def test_parallel_projection_parity(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(31)
        c=GPTNeoXConfig(vocab_size=1025,hidden_size=256,num_hidden_layers=1,num_attention_heads=4,intermediate_size=1024,max_position_embeddings=32,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        ids=np.arange(13,dtype=np.int64);lib=os.environ['GTC_NATIVE_LIBRARY']
        a=NativeNeoX(m,lib,bits=8,capacity=32,threads=1);self.addCleanup(a.close)
        b=NativeNeoX(m,lib,bits=8,capacity=32,threads=2);self.addCleanup(b.close)
        self.assertIn(b.threads,(1,2))
        np.testing.assert_array_equal(a.run(ids[:8]),b.run(ids[:8]))
        for i in range(8,13):np.testing.assert_array_equal(a.run(ids[i:i+1]),b.run(ids[i:i+1]))

    def test_native_residual_opt_in(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(41);c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=32,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        lib=os.environ['GTC_NATIVE_LIBRARY'];a=NativeNeoX(m,lib,bits=8,capacity=32);self.addCleanup(a.close)
        b=NativeNeoX(m,lib,bits=8,capacity=32);self.addCleanup(b.close);b.enable_residual(.001)
        ids=np.arange(15,dtype=np.int64)
        np.testing.assert_array_equal(a.run(ids[:8]),b.run(ids[:8]))
        for i in range(8,15):np.testing.assert_allclose(a.run(ids[i:i+1]),b.run(ids[i:i+1]),atol=.005,rtol=.005)
        s=b.residual_stats()
        if s['integer_isa']!='unavailable':self.assertGreater(s['integer_rows'],0)
        else:self.assertEqual(s['integer_rows'],0)
        b.reset();b.enable_residual(0);a.reset();np.testing.assert_array_equal(a.run(ids),b.run(ids))

    def test_native_residual_prefill(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(42);c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=64,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        lib=os.environ['GTC_NATIVE_LIBRARY'];a=NativeNeoX(m,lib,bits=8,capacity=64);self.addCleanup(a.close)
        b=NativeNeoX(m,lib,bits=8,capacity=64);self.addCleanup(b.close)
        b.enable_residual(.001,prefill=True);ids=np.arange(41,dtype=np.int64)
        np.testing.assert_allclose(a.run(ids),b.run(ids),atol=.005,rtol=.005)
        s=b.residual_stats()
        if s['integer_isa']!='unavailable':self.assertGreater(s['integer_rows'],0)
        else:self.assertEqual(s['integer_rows'],0)
        b.reset();b.enable_residual(0);a.reset();np.testing.assert_array_equal(a.run(ids),b.run(ids))

    def test_integer_tile_exact_coefficients(self):
        import ctypes as C
        fn=C.CDLL(os.environ['GTC_NATIVE_LIBRARY']).gtc_neox_test_integer_tile
        fn.argtypes=[C.c_void_p]*3+[C.c_size_t]*2+[C.c_int]+[C.c_void_p]*2+[C.c_int];fn.restype=C.c_int
        rng=np.random.default_rng(42)
        for bits in (4,8):
            for n in (1,15,16,31,32,33,257,16384):
                w=rng.integers(-(2**(bits-1)),2**(bits-1),n,dtype=np.int8)
                if bits==4:
                    p=np.zeros((n+1)//2,np.uint8);p[:]=(w[::2].astype(np.uint8)&15);p[:n//2]|=(w[1::2].astype(np.uint8)&15)<<4
                else:p=w
                a=rng.integers(-128,128,(4,n),dtype=np.int8);b=rng.integers(-128,128,(4,n),dtype=np.int8)
                for rows in (1,3,4):
                    for isa in (1,2):
                        x=np.zeros(rows,np.int32);y=x.copy();rc=fn(a.ctypes.data,b.ctypes.data,p.ctypes.data,n,rows,bits,x.ctypes.data,y.ctypes.data,isa)
                        if rc==3:continue
                        self.assertEqual(rc,0)
                        np.testing.assert_array_equal(x,a[:rows].astype(np.int64)@w.astype(np.int64))
                        np.testing.assert_array_equal(y,b[:rows].astype(np.int64)@w.astype(np.int64))

    def test_bounded_blas_prefill(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(81);c=GPTNeoXConfig(vocab_size=1025,hidden_size=256,num_hidden_layers=1,num_attention_heads=4,intermediate_size=1024,max_position_embeddings=32,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False);lib=os.environ['GTC_NATIVE_LIBRARY']
        a=NativeNeoX(m,lib,bits=8,capacity=32,threads=2);self.addCleanup(a.close)
        b=NativeNeoX(m,lib,bits=8,capacity=32,threads=2);self.addCleanup(b.close)
        if not b.blas_available:self.skipTest('optional matched-thread OpenBLAS unavailable')
        b.enable_blas_prefill();ids=np.arange(19,dtype=np.int64)
        np.testing.assert_allclose(a.run(ids[:16]),b.run(ids[:16]),atol=5e-5,rtol=5e-5)
        for i in range(16,19):np.testing.assert_allclose(a.run(ids[i:i+1]),b.run(ids[i:i+1]),atol=5e-5,rtol=5e-5)
        b.reset();b.enable_blas_prefill(False);a.reset();np.testing.assert_array_equal(a.run(ids),b.run(ids))

    def test_selected_logits_and_cache(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(55);c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=64,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        lib=os.environ['GTC_NATIVE_LIBRARY'];a=NativeNeoX(m,lib,bits=8,capacity=64);self.addCleanup(a.close)
        b=NativeNeoX(m,lib,bits=8,capacity=64);self.addCleanup(b.close)
        ids=np.arange(43,dtype=np.int64)%97
        for first,count in ((0,1),(3,7),(30,5),(39,3),(0,43)):
            a.reset();b.reset()
            z=a.run(ids);out=np.empty((count,97),np.float32)
            self.assertIs(b.run_range(ids,first,count,out=out),out)
            np.testing.assert_allclose(out,z[first:first+count],atol=5e-5,rtol=5e-5)
            self.assertEqual(b.position,len(ids))
            np.testing.assert_allclose(a.run(np.array([1],np.int64)),b.run(np.array([1],np.int64)),atol=5e-5,rtol=5e-5)
        b.reset()
        for first,count in ((-1,1),(0,0),(42,2)):
            with self.assertRaises(ValueError):b.run_range(ids,first,count)
            self.assertEqual(b.position,0)

    def test_float_tile_parallel_attention(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(77)
        c=GPTNeoXConfig(vocab_size=97,hidden_size=128,num_hidden_layers=1,num_attention_heads=4,intermediate_size=256,max_position_embeddings=128,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        ids=np.arange(97,dtype=np.int64)%97;lib=os.environ['GTC_NATIVE_LIBRARY']
        a=NativeNeoX(m,lib,bits=32,capacity=128,threads=1);self.addCleanup(a.close)
        b=NativeNeoX(m,lib,bits=32,capacity=128,threads=2);self.addCleanup(b.close)
        y=a.run(ids);z=b.run(ids);np.testing.assert_array_equal(y,z)
        with torch.no_grad():ref=m(torch.from_numpy(ids)[None],use_cache=False).logits[0].numpy()
        np.testing.assert_allclose(z,ref,atol=5e-5,rtol=5e-5)
        np.testing.assert_array_equal(a.run(np.array([1],np.int64)),b.run(np.array([1],np.int64)))

    def test_prefill_64_boundary(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(65)
        c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=128,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        ids=np.arange(97,dtype=np.int64)%97;lib=os.environ['GTC_NATIVE_LIBRARY']
        a=NativeNeoX(m,lib,bits=16,capacity=128);self.addCleanup(a.close)
        b=NativeNeoX(m,lib,bits=16,capacity=128);self.addCleanup(b.close)
        y=a.run(ids)
        z=np.concatenate((b.run(ids[:64]),b.run(ids[64:])))
        np.testing.assert_array_equal(y,z)
        b.reset()
        np.testing.assert_allclose(b.run_range(ids,60,8),y[60:68],atol=5e-5,rtol=5e-5)
        np.testing.assert_allclose(a.run(np.array([1],np.int64)),b.run(np.array([1],np.int64)),atol=5e-5,rtol=5e-5)
        b.reset();b.enable_residual(.002,prefill=True)
        np.testing.assert_allclose(b.run(ids),y,atol=5e-5,rtol=5e-5)

    def test_blas_tile_budget(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(19)
        c=GPTNeoXConfig(vocab_size=97,hidden_size=256,num_hidden_layers=1,num_attention_heads=4,intermediate_size=1024,max_position_embeddings=64,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        op=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],bits=16,capacity=64,threads=2);self.addCleanup(op.close)
        if not op.blas_available:self.skipTest('matched-thread BLAS unavailable')
        ids=np.arange(64,dtype=np.int64)%97
        op.enable_blas_prefill(tile_rows=128);a=op.run(ids)
        self.assertEqual(op.blas_workspace_bytes,128*1024*4)
        op.reset();op.enable_blas_prefill(tile_rows=512)
        self.assertEqual(op.blas_workspace_bytes,512*1024*4)
        np.testing.assert_allclose(op.run(ids),a,atol=5e-5,rtol=5e-5)
        with self.assertRaises(ValueError):op.enable_blas_prefill(False)
        op.reset();op.enable_blas_prefill(False)
        self.assertEqual(op.blas_workspace_bytes,0)
        with self.assertRaises(ValueError):op.enable_blas_prefill(tile_rows=1025)

    def test_native_buffer_capacity_accounting(self):
        from axiom_gtc.native_neox import NativeNeoX
        c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=1,num_attention_heads=4,intermediate_size=64,max_position_embeddings=32,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        op=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],bits=16,capacity=32);self.addCleanup(op.close)
        r=op.buffer_capacity_bytes()
        self.assertGreaterEqual(r['weights'],op.weight_bytes);self.assertEqual(r['kv'],op.cache_bytes)
        self.assertGreater(r['scratch'],0);self.assertEqual(r['blas'],0)
        self.assertEqual(r['total'],sum(v for k,v in r.items() if k!='total'))
        before=op.weight_bytes;op.enable_residual(.02)
        self.assertEqual(op.weight_bytes,before)

    def test_final_layer_pruning_preserves_cache(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(73)
        lib=os.environ['GTC_NATIVE_LIBRARY'];ids=np.arange(97,dtype=np.int64)%97
        for parallel in (True,False):
            c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=128,rotary_pct=.5,hidden_act='gelu',use_parallel_residual=parallel)
            m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
            for bits in (16,32):
                a=NativeNeoX(m,lib,bits=bits,capacity=128);b=NativeNeoX(m,lib,bits=bits,capacity=128)
                try:
                    b.enable_final_layer_pruning()
                    for first,count in ((0,97),(96,1),(60,8),(2,5)):
                        a.reset();b.reset()
                        before=b.pruned_final_rows
                        np.testing.assert_allclose(a.run_range(ids,first,count),b.run_range(ids,first,count),atol=5e-5,rtol=5e-5)
                        self.assertEqual(b.pruned_final_rows-before,len(ids)-count)
                        np.testing.assert_allclose(a.run(np.array([2],np.int64)),b.run(np.array([2],np.int64)),atol=5e-5,rtol=5e-5)
                        with self.assertRaises(ValueError):b.enable_final_layer_pruning(False)
                    a.reset();b.reset()
                    np.testing.assert_allclose(a.run(ids,last_only=True),b.run(ids,last_only=True),atol=5e-5,rtol=5e-5)
                finally:a.close();b.close()
