import ctypes as C,os,unittest
from fractions import Fraction as F
import numpy as np
from axiom_gtc.roundoff import reduction_envelope
class ReductionProofTests(unittest.TestCase):
    def test_layout_bounds(self):
        for n in (1,15,16,17,257,16384):
            a=(F(1),)*n;b=(F(2),)*n
            p=reduction_envelope(a,b,layout='avx2_fma');q=reduction_envelope(a,b)
            self.assertEqual(p.magnitude,2*n)
            self.assertGreater(p.rounding_error,0)
            if n>=257:self.assertLess(p.rounding_error,q.rounding_error)
    @unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native optional')
    def test_actual_compiled_dot(self):
        fn=C.CDLL(os.environ['GTC_NATIVE_LIBRARY']).gtc_neox_test_float_dot
        fn.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_int];fn.restype=C.c_int
        r=np.random.default_rng(4)
        for n in (1,15,16,17,257,16384):
            x=r.normal(size=n).astype(np.float32);w=r.normal(size=n).astype(np.float32)
            a=tuple(F(float(z)) for z in x);b=tuple(F(float(z)) for z in w);ref=sum((i*j for i,j in zip(a,b)),F(0))
            # The scalar kernel mirrors the AVX2 layout exactly (two 8-lane FMA
            # accumulators, ordered lane sum, fused tail), so both ISAs are
            # certified against the same 'avx2_fma' envelope; bit-identity is
            # asserted in test_neox_kernel_portability.
            for isa,layout in ((0,'avx2_fma'),(1,'avx2_fma')):
                y=np.empty(1,np.float32);rc=fn(x.ctypes.data,w.ctypes.data,n,y.ctypes.data,isa)
                if rc==3:continue
                self.assertEqual(rc,0)
                p=reduction_envelope(tuple(map(abs,a)),tuple(map(abs,b)),layout=layout)
                self.assertLessEqual(abs(F(float(y[0]))-ref),p.rounding_error)

    def test_quantized_projection_envelope(self):
        from axiom_gtc.roundoff import quantized_projection_envelope
        r=np.random.default_rng(21)
        w=r.normal(size=257).astype(np.float32);x=r.normal(size=257).astype(np.float32)
        scale=np.float32(np.max(np.abs(w))/32767);q=np.rint(w/scale).astype(np.int16)
        perturb=np.float32(.0001);xp=(x+perturb).astype(np.float32);bias=np.float32(.2)
        ref=sum((F(float(a))*F(float(b)) for a,b in zip(w,x)),F(float(bias)))
        err=max(abs(F(float(a))-F(float(b))) for a,b in zip(x,xp))
        p=quantized_projection_envelope(tuple(F(float(z)) for z in w),tuple(int(z) for z in q),F(float(scale)),tuple(abs(F(float(z))) for z in x),err,bias=F(float(bias)))
        z=np.float32(0)
        for a,b in zip(q,xp):z=np.float32(z+np.float32(np.float32(a)*b))
        out=np.float32(np.float32(z*scale)+bias)
        self.assertLessEqual(abs(F(float(out))-ref),p.total_error)
        self.assertGreater(p.weight_approximation,0)
        self.assertGreater(p.activation_approximation,0)
