import os,unittest
try:import numpy as np
except ImportError:np=None
from axiom_gtc.neural_training import ConvTrainingCPU
from axiom_gtc.neural_calibration import calibrate_int4
from axiom_gtc.neural_backend import NeuralCPU,pack_int4
@unittest.skipUnless(np is not None and os.environ.get('GTC_NATIVE_LIBRARY'),'optional numpy/native library')
class NeuralTrainingTests(unittest.TestCase):
    def test_conv_grad_finite_difference(self):
        r=np.random.default_rng(7631);a=ConvTrainingCPU(os.environ['GTC_NATIVE_LIBRARY'])
        for d in (1,2,3):
            x=r.normal(size=(1,2,*((4,)*d)));w=r.normal(size=(2,1,*((2,)*d)));kw=dict(groups=2,padding=1,dilation=2,stride=2);y=a.run(x,w,**kw);g=r.normal(size=y.shape);dx,dw=a.run(x,w,dy=g,**kw)
            for arr,grad in ((x,dx),(w,dw)):
                for idx in list(np.ndindex(arr.shape))[:8]:
                    old=arr[idx];arr[idx]=old+1e-5;u=(a.run(x,w,**kw)*g).sum();arr[idx]=old-1e-5;v=(a.run(x,w,**kw)*g).sum();arr[idx]=old
                    self.assertAlmostEqual((u-v)/2e-5,grad[idx],places=8)
    def test_calibration(self):
        lib=os.environ['GTC_NATIVE_LIBRARY'];e=NeuralCPU(lib);r=np.random.default_rng(631);w=r.integers(-8,8,(17,13),dtype=np.int8);x=r.integers(-128,128,(5,13),dtype=np.int8);y=r.integers(-128,128,(5,13),dtype=np.int8)
        p,info=calibrate_int4(e,lib,pack_int4(w),13,x,y,rounds=3,prefer_memory=True)
        with p:np.testing.assert_array_equal(p.apply(y),y.astype(np.int64)@w.astype(np.int64).T)
        self.assertEqual(info['route'],'packed')
        with self.assertRaises(ValueError):calibrate_int4(e,lib,pack_int4(w),13,x,x)
