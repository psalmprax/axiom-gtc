import os
import unittest
from dataclasses import replace
from axiom_gtc.model_resource import ModelReceipt, select_model
from axiom_gtc.competitive_admission import native_confirmation
try:
    import torch
except ImportError:
    torch = None


class Selection(unittest.TestCase):
    def test_pareto(self):
        opts = dict(max_nll_delta=.005,min_top1=.98,max_peak_bytes=100)
        a = ModelReceipt('decode',('a',),100,1,100,0,1,corpus_seconds=30)
        b = ModelReceipt('balanced',('a',),10,2,70,.005,.98,corpus_seconds=10)
        c = replace(b,name='fast',corpus_seconds=1,decode_ms=100)
        for k,r in [('balanced','balanced'),('decode','decode'),('corpus','fast')]:
            self.assertEqual(select_model((a,b,c),workload=k,**opts)[1]['selected'],r)
        for s in (None, float('nan'), -1):
            with self.assertRaises(ValueError):
                select_model((a,replace(b,corpus_seconds=s)),**opts)
        for loss in (replace(b,top1=.979),replace(b,nll_delta=.00501)):
            self.assertIsNone(select_model((loss,),**opts)[1]['selected'])

    def test_confirm_native(self):
        t = {'native_a':1,'native_b':2,'float':3,'int':4}
        q = {k:dict(top1_agreement=1.,minimum_prompt_agreement=1.,
                    nll_delta=0.,positions=6) for k in t}
        s = {k:[[v]*3 for _ in range(6)] for k,v in t.items()}
        self.assertTrue(native_confirmation(t,q,t,q,s)['faster_than_all_admitted'])
        bad = {**q,'native_a':dict(q['native_a'],nll_delta=.006)}
        self.assertIsNone(native_confirmation(t,q,t,bad,s)['confirmed_route'])
        for k in ('int','float'):
            q[k]['nll_delta'] = .01
        self.assertFalse(native_confirmation(t,q,t,q,s)['faster_than_all_admitted'])


@unittest.skipIf(torch is None,'optional torch')
class Evidence(unittest.TestCase):
    def test_independent_certificate(self):
        from axiom_gtc.whole_graph import compile_shared_graph
        from axiom_gtc.graph_verifier import verify_shared_graph
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l = torch.nn.Linear(8,8)
            def forward(self,x):
                return self.l(x)+self.l(x)
        model = Net().eval().requires_grad_(False)
        source = torch.fx.symbolic_trace(model)
        from axiom_gtc.fx_roundoff import verify
        g, report = compile_shared_graph(model,input_width=8,input_radius=1)
        self.assertTrue(verify(source,g,8,1,report['binary32_certificate']))
        self.assertEqual(verify_shared_graph(source,g),report['expression_sha256'])
        g.l.weight[0,0] += 1
        with self.assertRaises(ValueError):
            verify_shared_graph(source,g)
        g,_ = compile_shared_graph(model)
        next(n for n in g.graph.nodes if n.op == 'call_function').target = torch.mul
        with self.assertRaises(ValueError):
            verify_shared_graph(source,g)

    def test_batch_coverage(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
        from standard_corpus import evaluate,reference_score
        for n in (2,7,32,63,64,65,123,128,255,256,257):
            ids = torch.arange(n)[None]
            def selected(x, first, count):
                return torch.nn.functional.one_hot(x[:,first:first+count]+1,n).float()
            for batch in (1,2,4):
                preds = []
                evaluate(None,ids,window=32,stride=13,selected_logits=selected,
                         batch_size=batch,predictions=preds)
                self.assertEqual(preds,list(range(1,n)))
                replay = []
                checked = evaluate(None,ids,window=32,stride=13,selected_logits=selected,
                                   batch_size=batch,predictions=replay,scorer=reference_score)
                self.assertEqual(preds,replay)
                if os.getenv('GTC_NATIVE_LIBRARY'):
                    from axiom_gtc.corpus_score import CorpusScorer
                    scorer = CorpusScorer(os.environ['GTC_NATIVE_LIBRARY'],64,threads=1)
                    actual = evaluate(None,ids,window=32,stride=13,selected_logits=selected,
                                      batch_size=batch,scorer=scorer)
                    self.assertAlmostEqual(checked['nll'],actual['nll'],places=6)

    @unittest.skipUnless(os.getenv('GTC_NATIVE_LIBRARY'),'native optional')
    def test_native_boundaries(self):
        try:
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        except ImportError:
            self.skipTest('transformers optional')
        import numpy as np
        from axiom_gtc.native_neox import NativeNeoX
        c = GPTNeoXConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                          num_attention_heads=2,vocab_size=97)
        m = GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        op = NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],capacity=256,bits=8)
        self.addCleanup(op.close)
        rng = np.random.default_rng(42)
        for batch,width in ((4,64),(3,63),(2,8),(1,3)):
            x = rng.integers(0,97,size=(batch,width),dtype=np.int64)
            op.reset()
            y = op.windows(x,1,width-1)
            self.assertEqual(op.position,0)
            for i,seq in enumerate(x):
                op.reset()
                np.testing.assert_allclose(op.run(seq)[1:],y[i],atol=1e-5,rtol=1e-5)
        op.reset()
        with self.assertRaises(ValueError):
            op.windows(np.zeros((1,257),np.int64),0,1)
        self.assertEqual(op.position,0)

    @unittest.skipUnless(os.getenv('GTC_NATIVE_LIBRARY'),'native optional')
    def test_prefill_panels(self):
        try:
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        except ImportError:
            self.skipTest("transformers optional")
        import numpy as np
        from axiom_gtc.native_neox import NativeNeoX
        c = GPTNeoXConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                          num_attention_heads=2,vocab_size=96)
        m = GPTNeoXForCausalLM(c).eval().requires_grad_(False)
        for bits in (8,16):
            ref, fast = [NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],capacity=256,
                                    bits=bits) for _ in range(2)]
            self.addCleanup(ref.close)
            self.addCleanup(fast.close)
            before = fast.buffer_capacity_bytes()['weights']
            size = fast.prepare_panels()
            if not size:
                self.skipTest("AVX512F/BW optional")
            self.assertGreaterEqual(fast.buffer_capacity_bytes()['weights']-before,size)
            with self.assertRaises(ValueError):
                fast.enable_residual(.01,prefill=True)
            with self.assertRaises(ValueError):
                fast.enable_blas_prefill()
            for length in (4,8,11,12,13,16,19,64):
                x = (np.arange(4*length,dtype=np.int64)%96).reshape(4,length)
                np.testing.assert_allclose(fast.windows(x,1,length-1),
                                           ref.windows(x,1,length-1),rtol=5e-5,atol=5e-5)
            fast.enable_final_layer_pruning()
            for length in (8,65,128,255):
                x = np.arange(length+1,dtype=np.int64)%96
                ref.reset()
                fast.reset()
                expected = ref.run(x)
                y = fast.run(x[:-1],last_only=True)
                np.testing.assert_allclose(y[0],expected[-2],rtol=5e-5,atol=5e-5)
                np.testing.assert_allclose(fast.run(x[-1:])[0],expected[-1],rtol=5e-5,atol=5e-5)


class CorpusEvidence(unittest.TestCase):
    def test_receipt_identity_and_admission(self):
        import hashlib
        import json
        from pathlib import Path
        import sys
        import tempfile
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
        from compare_native_corpus import compare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('dense','native','packed'):
                data = bytes([int(name=='packed'),0,0,0])*10
                (root/f'predictions-{name}.bin').write_bytes(data)
                row = dict(dataset='test',dataset_revision='rev',dataset_sha256='sha',split='test',
                           token_ids_sha256='tokens',model_revision='revision',source_sha256='source',
                           corpus_tokens=11,evaluated_tokens=10,window=8,stride=4,full_test_split=True,
                           threads=2,batch_size=1,peak_rss_kib=100,nll=2.,perplexity=7.389,
                           logit_projection_policy='range',arm=name,
                           elapsed_seconds={'dense':2.,'native':1.,'packed':.25}[name],
                           prediction_sha256=hashlib.sha256(data).hexdigest())
                (root/f'corpus-{name}.jsonl').write_text(json.dumps(row))
            report = compare(root,root)
            self.assertEqual(report['corpus_only_selection'],'native')
            self.assertTrue(report['arms']['native']['passes_corpus_targets'])
            self.assertFalse(report['arms']['packed']['passes_corpus_targets'])
            for name in ('dense-windows','native-windows'):
                # Different top-1 than unbatched dense. Only the matched
                # window reference is a valid quality and speed control.
                data = bytes([2,0,0,0])*10
                (root/f'predictions-{name}.bin').write_bytes(data)
                sample = dict(row,arm=name,batch_size=4,nll=2.1,
                              elapsed_seconds=1.5 if name=='dense-windows' else 1.,
                              prediction_sha256=hashlib.sha256(data).hexdigest())
                (root/f'corpus-{name}.jsonl').write_text(json.dumps(sample))
            result = compare(root,root)['arms']['native-windows']
            self.assertTrue(result['passes_corpus_targets'])
            self.assertEqual(result['matched_dense_speedup'],1.5)
            self.assertEqual(result['nll_delta'],0)
            (root/'predictions-native.bin').write_bytes(bytes(1))
            with self.assertRaises(ValueError):
                compare(root,root)
