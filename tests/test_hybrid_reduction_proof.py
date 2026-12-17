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
            for isa,layout in ((0,'scalar'),(1,'avx2_fma')):
                y=np.empty(1,np.float32);rc=fn(x.ctypes.data,w.ctypes.data,n,y.ctypes.data,isa)
                if rc==3:continue
                self.assertEqual(rc,0)
                p=reduction_envelope(tuple(map(abs,a)),tuple(map(abs,b)),layout=layout)
                self.assertLessEqual(abs(F(float(y[0]))-ref),p.rounding_error)
