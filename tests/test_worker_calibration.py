import unittest,os,struct
from axiom_gtc import SparseWorkerProfile,NativeEngine

class WorkerProfileTests(unittest.TestCase):
    def test_select_and_validate(self):
        p=SparseWorkerProfile(((128,'clustered',3),(128,'spread',2)))
        def pack(n,stride):
            return b''.join(struct.pack('<Ih',i*stride,1) for i in range(n))
        a=pack(128,1);b=pack(128,10000)
        self.assertEqual(p.choose(a,a),3)
        self.assertEqual(p.choose(b,b),2)
        self.assertEqual(p.choose(pack(127,1),a),1)
        with self.assertRaises(ValueError):p.choose(b'bad',b)
        with self.assertRaises(ValueError):SparseWorkerProfile(((128,'spread',5),))
        with self.assertRaises(ValueError):SparseWorkerProfile(((128,'spread',2),(128,'spread',3)))
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if lib:
            with NativeEngine(lib).sparse_arithmetic_workspace() as ws:
                self.assertEqual(ws.multiply_polynomial_calibrated(a,a,p),ws.multiply_polynomial(a,a,workers=1))
