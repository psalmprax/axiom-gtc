import unittest
import numpy as np
from axiom_gtc.byte_decoder import Decoder, initialize, loss_grad, pretrain, validate
from axiom_gtc.native_byte import NativeDecoder


class ByteTests(unittest.TestCase):
    def test_derivatives_and_causality(self):
        w=initialize(13,width=12,context=8,layers=2)
        tokens=np.array([[4,23,14,8,2,2,9,38,12]])
        _,grad,logits=loss_grad(w,tokens)
        for k,t in w.items():
            i=np.unravel_index(abs(grad[k]).argmax(),t.shape)
            orig=t[i]
            eps=0.0005
            t[i]=orig+eps
            plus=loss_grad(w,tokens)[0]
            t[i]=orig-eps
            minus=loss_grad(w,tokens)[0]
            t[i]=orig
            self.assertAlmostEqual((plus-minus)/(2*eps),float(grad[k][i]),delta=.003,msg=k)
        d=Decoder(w)
        ref=np.asarray([d.step(int(v)) for v in tokens[0,:-1]])
        np.testing.assert_allclose(ref,logits[0],atol=5e-6,rtol=5e-6)
        with self.assertRaises(ValueError):d.step(0)
        d.reset()
        np.testing.assert_array_equal(d.step(4),ref[0])

    def test_native_precision_and_cache(self):
        rng=np.random.default_rng(16)
        for dim in (12,64,68):
            w=initialize(3,width=dim,context=19,layers=2)
            for packed in (False,True):
                try:
                    d=NativeDecoder(w,packed=packed)
                except (RuntimeError,FileNotFoundError) as e:
                    self.skipTest(str(e))
                rounded={k:v.astype('e').astype('f') for k,v in w.items()} if packed else w
                ref=Decoder(rounded)
                for _ in range(2):
                    d.reset()
                    ref.reset()
                    for x in rng.integers(0,256,19).tolist():
                        np.testing.assert_allclose(d.step(x),ref.step(x),atol=2e-5,rtol=2e-5)
                with self.assertRaises(ValueError):d.step(1)

    def test_native_int8_matches_independent_dequantized_reference(self):
        for width in (64,128,256):
            w=initialize(274,width=width,context=16,layers=2)
            w['up0'][0]=0
            for fp16_head in (False,True):
                try:
                    packed=NativeDecoder(w,packed=True,blocked=True,int8=True,keep_head_fp16=fp16_head)
                except (RuntimeError,FileNotFoundError) as error:
                    self.skipTest(str(error))
                reference={}
                for key, weight in w.items():
                    if key in ('positions','tokens') or (fp16_head and key=='head'):
                        reference[key]=weight.astype(np.float16).astype(np.float32)
                    else:
                        scale=np.max(np.abs(weight),axis=1,keepdims=True)/127
                        scale[scale==0]=1
                        reference[key]=np.rint(weight/scale).clip(-127,127)*scale
                dense=Decoder(reference)
                for token in np.random.default_rng(746).integers(0,256,16).tolist():
                    np.testing.assert_allclose(packed.step(token),dense.step(token),atol=2e-5,rtol=2e-5)

    def test_pretrain(self):
        w,loss=pretrain(b'abcde '*36,width=16,context=12,steps=40,batch=4)
        self.assertLess(np.mean(loss[-5:]),np.mean(loss[:5]))
        w['head'][1,1]=np.inf
        with self.assertRaises(ValueError):validate(w)

    def test_blocked_layout(self):
        for packed in (True,False):
            w=initialize(91,width=128,context=12,layers=2)
            try:
                session=NativeDecoder(w,packed=packed,blocked=True)
            except (RuntimeError,FileNotFoundError) as e:
                self.skipTest(str(e))
            baseline=NativeDecoder(w,packed=packed)
            self.assertEqual(session.weight_bytes,baseline.weight_bytes)
            for x in [0,255,1,1,50,73,112,3]:
                np.testing.assert_allclose(session.step(x),baseline.step(x),atol=2e-5,rtol=2e-5)
        with self.assertRaises(ValueError):
            NativeDecoder(initialize(1,width=68),packed=True,blocked=True)
        w128=initialize(91,width=128,context=12,layers=2)
        n16=NativeDecoder(w128,packed=True,blocked=True)
        ni8=NativeDecoder(w128,packed=True,blocked=True,int8=True)
        ni8h=NativeDecoder(w128,packed=True,blocked=True,int8=True,keep_head_fp16=True)
        self.assertLess(ni8.weight_bytes,ni8h.weight_bytes)
        self.assertLess(ni8h.weight_bytes,n16.weight_bytes)
        for dec in (ni8,ni8h):
            out_i8=dec.step(7)
            self.assertEqual(out_i8.shape,(256,))
            self.assertTrue(np.isfinite(out_i8).all())
        bad={k:v.copy() for k,v in w128.items()}
        bad['tokens'][0,0]=70000.0
        with self.assertRaises(ValueError):
            Decoder(bad,packed=True)


class ScaleAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        from pathlib import Path
        source = Path(__file__).resolve().parents[1]/'benchmarks'/'bench_scale_compression.py'
        spec = importlib.util.spec_from_file_location('bench_scale_compression', source)
        cls.bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.bench)

    def test_require_distinct_complete_holdouts_before_training(self):
        from unittest.mock import patch
        a, b = bytes(range(100)), bytes(range(100, 200))
        with patch.object(self.bench, 'pretrain') as train:
            for docs in ({}, {'a': a}, {'a': a, 'b': b[:74]}, {'a': a, 'b': a+b},
                         {'a': a, 'b': a}, {'a': a, 'b': b'', 'c': b},
                         {'a': a, 'b': b'abcde'+b}, {'a': a, 'b': b'Z'*100}):
                with self.subTest(names=tuple(docs)), self.assertRaises(ValueError):
                    self.bench.eval_config('bad', b'abcdefg', docs, width=64, context=4,
                                           layers=1, steps=1, batch=1)
            train.assert_not_called()
        rows = self.bench.evaluation_windows(b'abcdefg', {'a': a, 'b': b}, 4)
        self.assertEqual([len(x) for x in rows.values()], [20, 20])

    def test_constant_decoder_is_rejected_even_with_perfect_agreement(self):
        from unittest.mock import patch
        bench = self.bench
        class Constant:
            def __init__(self, weights, *, packed, **kwargs):
                self.weight_bytes = 10 if packed else 20
            def reset(self):
                pass
            def step(self, token):
                row = np.zeros(256)
                row[32] = 4
                return row
        docs = {'a': bytes(range(100)), 'b': bytes(range(100, 200))}
        with patch.object(bench, 'NativeDecoder', Constant), patch.object(
                bench.Evidence, 'passes', return_value=True):
            result = bench.eval_config('constant', b'abcdefg', docs, width=64, context=4,
                                       layers=1, steps=1, batch=1)
        self.assertFalse(any(result['admitted'].values()))
        self.assertEqual(result['reference']['a']['distinct_predictions'], 1)
        for group in result['corpora'].values():
            for record in group:
                self.assertEqual(record['agreement'], 1)
                self.assertFalse(record['passed'])

    def test_context_sensitive_reference_and_invalid_rates(self):
        x = np.eye(256)[:16]*10
        m = self.bench.prediction_metrics(x, np.arange(16), np.full(256, 1/256))
        self.assertTrue(m['passed'])
        self.assertEqual(m['accuracy'], 1)
        for rate in (0,-1,True,np.inf,np.nan):
            with self.assertRaises(ValueError):
                pretrain(b'abcdefg',context=4,steps=1,learning_rate=rate)

    def test_repeat_gate_needs_matching_inputs_and_every_trial(self):
        from copy import deepcopy
        routes = ('fp16','int8','int8_fp16head')
        model = dict(name='sample', width=64, layers=1, train_sha256='train',
                     train_steps=1, learning_rate=.002, batch=1, seed=3, context=4,
                     weight_bytes={}, admitted=dict.fromkeys(routes,True),
                     reference={k:dict(passed=True,input_sha256=k) for k in ('a','b')},
                     corpora={r:[dict(corpus=k,passed=True) for k in ('a','b')] for r in routes})
        combine=self.bench.repeat_summary
        for trials in ([],[[]],[[],[]],[[model]]):
            with self.assertRaises(ValueError):
                combine(trials)
        other=deepcopy(model)
        other['corpora']['int8'][1]['passed']=False
        flags=combine([[model],[other]])['admitted_every_run']['sample']
        self.assertEqual(flags,dict(fp16=True,int8=False,int8_fp16head=True))
        other['corpora']['int8'].pop()
        with self.assertRaises(ValueError):
            combine([[model],[other]])
        with self.assertRaises(ValueError):
            combine([[model],[dict(model,seed=5)]])
