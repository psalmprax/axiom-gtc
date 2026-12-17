import os,unittest,copy
try:import numpy as np
except ImportError:np=None
from axiom_gtc.neural_backend import pack_int4
from axiom_gtc.neural_parity import Packed4,AttentionCPU,requantize,CompiledInt4Graph
@unittest.skipUnless(np is not None and os.environ.get('GTC_NATIVE_LIBRARY'),'optional numpy/native library')
class NeuralParityTests(unittest.TestCase):
    def test_packed(self):
        r=np.random.default_rng(7631);lib=os.environ['GTC_NATIVE_LIBRARY']
        for n in (1,3,4,5,15,16,17,63,64,65,257,65536):
            for o in (1,15,16,17,33):
                x=r.integers(-128,128,(5,n),dtype=np.int8);w=r.integers(-8,8,(o,n),dtype=np.int8)
                for z in (-128,127):
                    ref=(x.astype(np.int64)-z)@w.astype(np.int64).T
                    with Packed4(lib,pack_int4(w),n) as p:
                        np.testing.assert_array_equal(p.apply(x,zero_point=z),ref)
                        self.assertEqual(p.storage_bytes,((o+15)//16)*(((n+3)//4)*32+64))
        with Packed4(lib,pack_int4(w),n) as p:
            with self.assertRaises(TypeError):copy.copy(p)
        with self.assertRaises(ValueError):p.apply(x)
        with self.assertRaises(ValueError):Packed4(lib,np.array([[255]],np.uint8),1)
    def test_requant(self):
        r=np.random.default_rng(7631);lib=os.environ['GTC_NATIVE_LIBRARY']
        for _ in range(60):
            n,o,m=map(int,r.integers(1,65,3));x=r.integers(-128,128,(m,n),dtype=np.int8);w=r.integers(-8,8,(o,n),dtype=np.int8);b=r.integers(-500,501,o,dtype=np.int32);s=int(r.integers(0,32));zi,zo=map(int,r.integers(-128,128,2));relu=bool(r.integers(0,2));a=(x.astype(np.int64)-zi)@w.astype(np.int64).T+b
            if relu:a=np.maximum(a,0)
            ref=np.clip(np.rint(a.astype(np.float64)/(2**s))+zo,-128,127).astype(np.int8)
            with Packed4(lib,pack_int4(w),n) as p:
                np.testing.assert_array_equal(requantize(p,x,b,shift=s,zero_point=zi,output_zero=zo,relu=relu),ref)
                g=CompiledInt4Graph(((p,b,s,zi,zo,relu),))
                np.testing.assert_array_equal(g.apply(x),ref)
    def test_attention_independent_reference(self):
        r=np.random.default_rng(7631);a=AttentionCPU(os.environ['GTC_NATIVE_LIBRARY'])
        for causal in (False,True):
            q=r.normal(size=(2,2,7,5));k=r.normal(size=(2,2,7 if causal else 9,5));v=r.normal(size=(*k.shape[:3],3))
            s=q@k.swapaxes(-1,-2)/np.sqrt(5)
            if causal:s=np.where(np.arange(7)[None,:]>np.arange(7)[:,None],-np.inf,s)
            p=np.exp(s-s.max(axis=-1,keepdims=True));p/=p.sum(axis=-1,keepdims=True);ref=p@v
            np.testing.assert_allclose(a.forward(q,k,v,causal=causal),ref,rtol=1e-11,atol=1e-11)
            dy=r.normal(size=ref.shape);g=dy@v.swapaxes(-1,-2);ds=p*(g-(g*p).sum(axis=-1,keepdims=True))/np.sqrt(5)
            for x,y in zip(a.backward(q,k,v,dy,causal=causal),(ds@k,ds.swapaxes(-1,-2)@q,p.swapaxes(-1,-2)@dy)):np.testing.assert_allclose(x,y,rtol=1e-11,atol=1e-11)
        q[0,0,0,0]=np.inf
        with self.assertRaises(ValueError):a.forward(q,k,v)

    def test_packed_batch_tile_boundaries(self):
        r=np.random.default_rng(7631);lib=os.environ['GTC_NATIVE_LIBRARY']
        for rows in (1,3,4,7,8,15,16,17,31,32,33,64,127):
            for n in (1,7,65,257):
                x=r.integers(-128,128,(rows,n),dtype=np.int8);w=r.integers(-8,8,(33,n),dtype=np.int8)
                with Packed4(lib,pack_int4(w),n) as p:
                    np.testing.assert_array_equal(p.apply(x,zero_point=127),(x.astype(np.int64)-127)@w.astype(np.int64).T)
