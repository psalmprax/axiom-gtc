import os
import random
import unittest
from array import array
from axiom_gtc import NativeEngine, NativeInputLimit, NativeOutputLimit, SparseTensor, CSRMatrixI64


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class CSRChainPlanTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']
        self.e = NativeEngine(self.lib)

    def csr(self, shape, entries):
        return CSRMatrixI64.from_sparse(SparseTensor(shape, entries))

    def test_seeded_rectangular_repeated_vectors(self):
        rng = random.Random(261701)
        for _ in range(120):
            dims = [rng.randint(1,12) for _ in range(rng.randint(2,7))]
            entries = [[((i,j),rng.choice((-3,-1,1,3))) for i in range(m) for j in range(n)
                        if rng.random()<0.3] for m,n in zip(dims,dims[1:])]
            mats = [self.csr(s,e) for s,e in zip(zip(dims,dims[1:]),entries)]
            with self.e.prepare_csr_chain_i64(mats) as plan:
                self.assertEqual(plan.shape, (dims[0],dims[-1]))
                self.assertEqual(plan.stored_coefficients, sum(map(len,entries)))
                self.assertLessEqual(plan.retained_payload_bytes, sum(x.nbytes for x in mats))
                for _ in range(3):
                    vector = array('q',(rng.randint(-2,2) for _ in range(dims[-1])))
                    expected = list(vector)
                    for i in reversed(range(len(mats))):
                        y = [0]*dims[i]
                        for (r,c),v in entries[i]:
                            y[r]+=v*expected[c]
                        expected=y
                    self.assertEqual(plan.execute(vector).tolist(),expected)
                    self.assertEqual(self.e.csr_chain_apply_i64(mats,vector).tolist(),expected)

    def test_snapshot_compact_rows_and_lifetime(self):
        a=self.csr((8,3),[((0,0),3),((0,2),-3)])
        with self.e.prepare_csr_chain_i64([a]) as plan:
            self.assertEqual(plan.retained_payload_bytes,36)
            self.assertLess(plan.retained_payload_bytes,a.nbytes)
            a._values[0]=0; a._cols[1]=99; a._rows[1]=0
            del a
            self.assertEqual(plan.execute(array('q',[2,0,1])).tolist(),[3]+[0]*7)
        plan.close()
        with self.assertRaises(ValueError):
            plan.execute(array('q',[2,0,1]))
        with self.assertRaises(ValueError):
            plan.__enter__()

    def test_budgets_overflow_and_empty(self):
        a=self.csr((1,1),[((0,0),3)])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=39).prepare_csr_chain_i64([a,a])
        with NativeEngine(self.lib,max_input_bytes=40,max_output_bytes=8).prepare_csr_chain_i64([a,a]) as p:
            self.assertEqual(p.retained_payload_bytes,40)
            with self.assertRaises(ValueError):p.execute(array('q',[2]),max_multiplications=1)
            self.assertEqual(p.execute(array('q',[2]),max_multiplications=2).tolist(),[18])
        with NativeEngine(self.lib,max_output_bytes=7).prepare_csr_chain_i64([a]) as p:
            with self.assertRaises(NativeOutputLimit):p.execute(array('q',[2]))
        empty=self.csr((1,1),[]);huge=self.csr((1,1),[((0,0),2**63-1)])
        with self.e.prepare_csr_chain_i64([empty,huge]) as p:
            with self.assertRaises(ValueError):p.execute(array('q',[2]))
            with self.assertRaises(ValueError):p.execute(array('q',[-2**63]))
            self.assertEqual(p.execute(array('q',[0])).tolist(),[0])
        with self.e.prepare_csr_chain_i64([empty],max_multiplications=0) as p:
            self.assertEqual(p.retained_payload_bytes,0)
            self.assertEqual(p.execute(array('q',[3]),max_multiplications=0).tolist(),[0])

    def test_invalid_pattern_and_optional_symbol(self):
        a=self.csr((1,2),[((0,0),1),((0,1),2)])
        with self.assertRaises(ValueError):self.e.prepare_csr_chain_i64([a],max_multiplications=1)
        with self.assertRaises(ValueError):self.e.prepare_csr_chain_i64([a,a])
        a._cols[1]=0
        with self.assertRaises(ValueError):self.e.prepare_csr_chain_i64([a])
        a._cols[1]=1; a._values[0]=-(2**63)
        with self.assertRaises(ValueError):self.e.prepare_csr_chain_i64([a])
        with self.assertRaises(ValueError):self.e.prepare_csr_chain_i64([])
        # A library missing the optional symbol fails explicitly, not silently.
        original=self.e._lib
        try:
            self.e._lib=object()
            with self.assertRaises(NotImplementedError):self.e.prepare_csr_chain_i64([a])
        finally:self.e._lib=original
