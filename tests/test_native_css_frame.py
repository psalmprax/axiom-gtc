import numpy as np
import unittest
from axiom_gtc.native_css_frame import NativeFrameCSSSector
from axiom_gtc.batched_css_sector import BatchedCSSSector,NativeBatchParityDecoder
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_zml32 import NativePackedZML

def same(a,b):
    for name in ('x','z','sign','fixed','state'):
        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))

def words(rng,rows,n):
    return rng.bit_generator.random_raw(rows)&np.uint64((1<<n)-1)

def mul(masks,word):
    out=0
    for i,m in enumerate(masks):
        if word>>i&1:out^=m
    return out

def _check_exact_frame_and_residual(code,active):
    rng=np.random.default_rng(42);rows=32;d=1<<len(active);mask=sum(1<<j for j in active)
    fixed=words(rng,rows,code.k)&np.uint64(((1<<code.k)-1)^mask)
    state=rng.normal(size=(rows,d))+1j*rng.normal(size=(rows,d));state/=np.linalg.norm(state,axis=1)[:,None]
    base=BatchedCSSSector(code,rows,active,state,fixed=fixed)
    with NativeFrameCSSSector(code,rows,active,state,fixed=fixed) as native:
        for i in range(10):
            x,z=words(rng,rows,code.n),words(rng,rows,code.n)
            extra_x,extra_z=words(rng,rows,code.n),words(rng,rows,code.n)
            for q in (base,native):q.pauli(x,z).pauli(extra_x,extra_z)
            same(base,native)
            target=np.array([code.syndrome(int(a),int(b)) for a,b in zip(base.x,base.z)],np.uint64)
            for q in (base,native):np.testing.assert_array_equal(np.stack(q.syndrome(),axis=1),target)
            # A decoder deliberately returns an equivalent physical representative
            # with arbitrary logical residual, which must be propagated exactly.
            rx=np.array([mul(code.lx,int(v)) for v in words(rng,rows,code.k)],np.uint64)
            rz=np.array([mul(code.lz,int(v)) for v in words(rng,rows,code.k)],np.uint64)
            class Decoder:
                def representative_batch(self,*syn):return base.x^rx,base.z^rz,np.ones(rows,bool)
            dec=Decoder();dec.code=code;xx,zz,_=dec.representative_batch()
            class Fixed:
                def representative_batch(self,*syn):return xx,zz,np.ones(rows,bool)
            f=Fixed();f.code=code
            old=base.x.copy(),base.z.copy(),base.sign.copy(),base.fixed.copy(),base.state.copy()
            base.correct(f);native.correct(f);same(base,native)
            # Independent scalar full-logical reference, including inactive bits.
            for j in range(rows):
                x0,z0,s0,f0,v=old
                vec=np.zeros(1<<code.k,complex);ids=[int(f0[j])|sum(((i>>t)&1)<<q for t,q in enumerate(active)) for i in range(d)];vec[ids]=v[j]
                q=MultiCSSSector(code,vec);q.x=int(x0[j]);q.z=int(z0[j]);q.sign=int(s0[j]);q.pauli(int(xx[j]),int(zz[j])).canonicalize()
                ids=[int(native.fixed[j])|sum(((i>>t)&1)<<q for t,q in enumerate(active)) for i in range(d)]
                np.testing.assert_array_equal(q.state[ids],native.state[j])

def test_atomic_controls():
    code=parity_highrate_css64(137441055771);rows=2
    with NativeFrameCSSSector(code,rows,(0,)) as q:
        q.pauli(np.array([1,1],np.uint64),np.zeros(rows,np.uint64))
        arrays=[q.x,q.z,q.sign,q.fixed,q.state];saved=[a.copy() for a in arrays]
        class Bad:
            def representative_batch(self,*syn):return np.array([1,0],np.uint64),np.zeros(rows,np.uint64),np.ones(rows,bool)
        d=Bad();d.code=code
        with unittest.TestCase().assertRaises(ValueError):q.correct(d)
        with unittest.TestCase().assertRaises(ValueError):q.canonicalize()
        for a,b in zip(arrays,saved):np.testing.assert_array_equal(a,b)
        d.representative_batch=lambda *syn:(np.array([1,0],np.uint64),np.zeros(rows,np.uint64),np.array([True,False]))
        assert q.correct(d) is None
        for a,b in zip(arrays,saved):np.testing.assert_array_equal(a,b)
        with unittest.TestCase().assertRaises(ValueError):q.pauli(np.ones(rows,np.int64),np.zeros(rows,np.uint64))
        q.state=np.ones((rows,1),complex)
        with unittest.TestCase().assertRaises(ValueError):q.canonicalize()
    with unittest.TestCase().assertRaises(RuntimeError):q.syndrome()

def test_actual_native_decoder():
    mask=137441055771;code=parity_highrate_css64(mask);rng=np.random.default_rng(13);rows=32
    with NativeBCHX(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True) as x,NativePackedZML(code) as z,NativeFrameCSSSector(code,rows,tuple(range(8))) as q:
        d=NativeBatchParityDecoder(x,z);ref=BatchedCSSSector(code,rows,tuple(range(8)))
        for w in (0,1,3,5):
            xx=np.array([sum(1<<int(i) for i in rng.choice(64,w,replace=False)) for _ in range(rows)],np.uint64)
            zz=np.array([sum(1<<int(i) for i in rng.choice(64,3,replace=False)) for _ in range(rows)],np.uint64)
            for s in (q,ref):assert s.pauli(xx,zz).correct(d) is not None
            same(q,ref)

class TestNativeCSSFrame(unittest.TestCase):
    def test_exact(self):
        for c,active in [(MultiCSSCode(3,(3,),(4,),(1,),(3,)),(0,)),(parity_highrate_css64(137441055771),(0,2,4,7))]:
            _check_exact_frame_and_residual(c,active)
    def test_atomic(self):test_atomic_controls()
    def test_decoder(self):test_actual_native_decoder()

    def test_real_dispatch(self):
        code=parity_highrate_css64(137441055771);rng=np.random.default_rng(99);rows=32
        real=rng.normal(size=(rows,16));real/=np.linalg.norm(real,axis=1)[:,None]
        with NativeFrameCSSSector(code,rows,(0,1,2,3),real) as q:
            q.state=real.copy()
            ref=BatchedCSSSector(code,rows,(0,1,2,3),real)
            for _ in range(10):
                xx=np.array([mul(code.lx,int(v)) for v in words(rng,rows,code.k)],np.uint64)
                zz=np.array([mul(code.lz,int(v)) for v in words(rng,rows,code.k)],np.uint64)
                for s in (q,ref):s.pauli(xx,zz).canonicalize()
                self.assertEqual(q.state.dtype,np.float64);same(q,ref)
            q.state=q.state.astype(np.complex128)
            q.state*=1j;ref.state*=1j
            for s in (q,ref):s.pauli(xx,zz).canonicalize()
            same(q,ref)
