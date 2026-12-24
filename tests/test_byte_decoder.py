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
