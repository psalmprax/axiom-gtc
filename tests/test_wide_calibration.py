import os,unittest,random,math
from axiom_gtc import NativeEngine,WideWorkerProfile,calibrate_wide_workers

class WideCalibrationTests(unittest.TestCase):
    def test_explicit_calibration(self):
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library not configured')
        e=NativeEngine(lib);r=random.Random(631)
        a=[(1<<127)|r.getrandbits(127) for _ in range(32)]
        b=[(1<<127)|r.getrandbits(127) for _ in range(32)]
        p,q=map(e.prepare_product_packed,(a,b))
        with e.product_packed_workspace() as ws:
            profile,medians=calibrate_wide_workers(ws,p,q,rounds=3)
            self.assertIn(profile.workers,(1,2,3,4))
            self.assertEqual(ws.product(p,adaptive=True,workers=profile.choose(p)),math.prod(a))
            self.assertEqual(ws.product(q,adaptive=True,workers=profile.choose(q)),math.prod(b))
            self.assertEqual(profile.choose(e.prepare_product_packed([3,5])),1)
            with self.assertRaises(ValueError):calibrate_wide_workers(ws,p,p)
        with self.assertRaises(ValueError):WideWorkerProfile(32,1,5)
