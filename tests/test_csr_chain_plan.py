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

    def test_batch_layout_and_limits(self):
        a=self.csr((2,2),[((0,0),2),((0,1),3),((1,1),-1)])
        b=self.csr((2,2),[((0,1),1),((1,0),-2)])
        for lanes in (1,3,4,8,16,17,128):
            vectors=[array('q',[i%5-2,i%7-3]) for i in range(lanes)]
            block=array('q',(v[j] for j in range(2) for v in vectors))
            with self.e.prepare_csr_chain_i64([a,b]) as plan:
                expected=[plan.execute(v) for v in vectors]
                self.assertEqual(plan.execute_batch(block,lanes).tolist(),
                                 [v[j] for j in range(2) for v in expected])
                with self.assertRaises(ValueError):
                    plan.execute_batch(block,lanes,max_multiplications=5*lanes-1)
                with self.assertRaises(ValueError):plan.execute_batch(block,0)
                with self.assertRaises(ValueError):plan.execute_batch(block,True)
                with self.assertRaises(ValueError):plan.execute_batch(block[:-1],lanes)
        a=self.csr((1,1),[((0,0),3)])
        # Creation uses 20 bytes, execution input uses 32 bytes.
        with NativeEngine(self.lib,max_input_bytes=31).prepare_csr_chain_i64([a]) as plan:
            with self.assertRaises(NativeInputLimit):plan.execute_batch(array('q',[1]*4),4)
        with NativeEngine(self.lib,max_output_bytes=31).prepare_csr_chain_i64([a]) as plan:
            with self.assertRaises(NativeOutputLimit):plan.execute_batch(array('q',[1]*4),4)
        with NativeEngine(self.lib,max_input_bytes=32,max_output_bytes=32).prepare_csr_chain_i64([a]) as plan:
            self.assertEqual(plan.execute_batch(array('q',[1]*4),4).tolist(),[3]*4)
        with self.assertRaises(ValueError):plan.execute_batch(array('q',[1]*4),4)

    def test_batch_late_overflow_rejects_all_lanes(self):
        a=self.csr((1,1),[((0,0),2**31)])
        with self.e.prepare_csr_chain_i64([a,a]) as plan:
            for lanes in (4,8,16,17):
                x=array('q',[1]*lanes);x[-1]=2
                with self.assertRaises(ValueError):plan.execute_batch(x,lanes)
                x[-1]=-2**63
                with self.assertRaises(ValueError):plan.execute_batch(x,lanes)
                x[-1]=1
                self.assertEqual(plan.execute_batch(x,lanes).tolist(),[2**62]*lanes)

    def test_compact_intermediate_dependency_remap(self):
        a=self.csr((2,100),[((0,5),2),((0,99),3),((1,70),-1)])
        b=self.csr((100,3),[((5,0),3),((70,1),-4)])
        with self.e.prepare_csr_chain_i64([a,b]) as plan:
            self.assertEqual(plan.retained_payload_bytes,92)
            self.assertEqual(plan.execute(array('q',[2,1,-1])).tolist(),[12,4])
            for lanes in (1,3,4,8,16,17,128):
                x=array('q',list(range(lanes))+[1]*lanes+[-1]*lanes)
                self.assertEqual(plan.execute_batch(x,lanes).tolist(),
                                 [6*j for j in range(lanes)]+[4]*lanes)
        # Unreferenced active rows must still contribute to the conservative
        # stage magnitude bound. A remapped structural zero cannot hide overflow.
        a=self.csr((1,100),[((0,99),3)])
        b=self.csr((100,1),[((5,0),2**63-1)])
        with self.e.prepare_csr_chain_i64([a,b]) as plan:
            with self.assertRaises(ValueError):plan.execute(array('q',[1]))
            with self.assertRaises(ValueError):plan.execute_batch(array('q',[1]*4),4)

    def test_projected_endpoints_and_lifetime(self):
        a=self.csr((8,3),[((0,0),2),((0,2),-1)])
        b=self.csr((3,20),[((0,4),3),((2,19),4)])
        with self.e.prepare_projected_csr_chain_i64([a,b]) as plan:
            self.assertEqual(plan.shape,(8,20))
            self.assertEqual(tuple(plan.input_coordinates),(4,19))
            self.assertEqual(tuple(plan.output_coordinates),(0,))
            self.assertEqual(plan.execute(array('q',[2,1])).tolist(),[8])
            self.assertEqual(plan.execute_batch(array('q',[2,3,1,2]),2).tolist(),[8,10])
            a._values[0]=0;b._cols[0]=0
            self.assertEqual(plan.execute(array('q',[2,1])).tolist(),[8])
            with self.assertRaises(ValueError):plan.execute(array('q',[0]*20))
            with self.assertRaises(ValueError):plan.execute_batch(array('q',[2,3,1,2]),2,max_multiplications=7)
        with self.assertRaises(ValueError):plan.execute(array('q',[2,1]))

    def test_projected_budgets_and_empty_output(self):
        a=self.csr((8,3),[((0,0),2),((0,2),-1)])
        b=self.csr((3,20),[((0,4),3),((2,19),4)])
        with NativeEngine(self.lib,max_output_bytes=48).prepare_projected_csr_chain_i64([a,b]) as plan:
            self.assertEqual(plan.execute_batch(array('q',[2,3,1,2]),2).tolist(),[8,10])
        with NativeEngine(self.lib,max_output_bytes=47).prepare_projected_csr_chain_i64([a,b]) as plan:
            with self.assertRaises(NativeOutputLimit):plan.execute_batch(array('q',[2,3,1,2]),2)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=11).prepare_projected_csr_chain_i64([a,b])
        empty=self.csr((8,20),[])
        with self.e.prepare_projected_csr_chain_i64([empty]) as plan:
            self.assertEqual(tuple(plan.input_coordinates),())
            self.assertEqual(tuple(plan.output_coordinates),())
            self.assertEqual(plan.execute_batch(array('q'),16,max_multiplications=0).tolist(),[])
        left=self.csr((1,1),[]);right=self.csr((1,1),[((0,0),2**63-1)])
        with self.e.prepare_projected_csr_chain_i64([left,right]) as plan:
            with self.assertRaises(ValueError):plan.execute(array('q',[2]))
            self.assertEqual(plan.execute(array('q',[1])).tolist(),[])

    def test_projected_structural_zero_pruning_preserves_bounds(self):
        a=self.csr((1,8),[((0,0),1),((0,1),2**63-1)])
        b=self.csr((8,1),[((0,0),1)])
        with self.e.prepare_projected_csr_chain_i64([a,b]) as p:
            # Removed coefficient still contributes to original certification.
            for lanes in (1,4,8,16,17):
                with self.assertRaises(ValueError):
                    p.execute_batch(array('q',[2]*lanes),lanes)
        a=self.csr((1,8),[((0,0),1),((0,1),7)])
        with self.e.prepare_projected_csr_chain_i64([a,b]) as p:
            for lanes in (1,4,8,16,17):
                x=array('q',[2]*lanes)
                with self.assertRaises(ValueError):
                    p.execute_batch(x,lanes,max_multiplications=3*lanes-1)
                self.assertEqual(p.execute_batch(x,lanes,max_multiplications=3*lanes).tolist(),[2]*lanes)

    def test_projected_propagation_preserves_output_coordinates(self):
        a=self.csr((8,8),[((0,0),2),((1,1),3)])
        b=self.csr((8,8),[((0,1),5)])
        c=self.csr((8,1),[((0,0),1)])
        with self.e.prepare_projected_csr_chain_i64([a,b,c]) as p:
            self.assertEqual(tuple(p.input_coordinates),(0,))
            self.assertEqual(tuple(p.output_coordinates),(0,1))
            for lanes in (1,4,8,16,17):
                self.assertEqual(p.execute_batch(array('q',[2]*lanes),lanes).tolist(),[0]*(2*lanes))

    def test_large_batch_and_adaptive_pruning_bounds(self):
        a=self.csr((1,8),[((0,0),2),((0,7),7)])
        b=self.csr((8,1),[((i,0),1) for i in range(7)])
        with self.e.prepare_projected_csr_chain_i64([a,b]) as p:
            self.assertEqual(tuple(p.input_coordinates),(0,))
            self.assertEqual(tuple(p.output_coordinates),(0,))
            for lanes in (32,64,128):
                x=array('q',range(lanes))
                self.assertEqual(p.execute_batch(x,lanes).tolist(),[2*i for i in range(lanes)])
                with self.assertRaises(ValueError):
                    p.execute_batch(x,lanes,max_multiplications=9*lanes-1)
        a=self.csr((1,8),[((0,0),2),((0,7),2**63-1)])
        with self.e.prepare_projected_csr_chain_i64([a,b]) as p:
            for lanes in (32,64,128):
                with self.assertRaises(ValueError):p.execute_batch(array('q',[1]*lanes),lanes)
                self.assertEqual(p.execute_batch(array('q',[0]*lanes),lanes).tolist(),[0]*lanes)

    def test_prepared_hypersparse_validation(self):
        for offsets,columns in (([0,3]+[2]*15,[0,2]),
                                ([0,2]+[2]*15,[0,0]),
                                ([0,2]+[2]*15,[0,3])):
            a=CSRMatrixI64._from_buffers((16,3),array('I',offsets),array('I',columns),array('q',[1,1]))
            for prepare in (self.e.prepare_csr_chain_i64,self.e.prepare_projected_csr_chain_i64):
                with self.assertRaises(ValueError):prepare([a])

    def test_compact_i32_batch_certificate_and_fallback(self):
        # Two dense 16x16 stages reach the compact arithmetic threshold.
        # Their absolute bound is 256 times the input magnitude.
        a=self.csr((16,16),[((i,j),1) for i in range(16) for j in range(16)])
        for create in (self.e.prepare_csr_chain_i64,self.e.prepare_projected_csr_chain_i64):
            with create([a,a]) as p:
                for lanes in (32,64,128):
                    for magnitude in ((2**31-1)//256,(2**31-1)//256+1,2**40):
                        v=[magnitude if j%2==0 else -magnitude for j in range(lanes)]
                        x=array('q',v*16)
                        self.assertEqual(p.execute_batch(x,lanes).tolist(),[256*z for z in v]*16)
                    with self.assertRaises(ValueError):
                        p.execute_batch(array('q',[2**55]*(16*lanes)),lanes)
                    with self.assertRaises(ValueError):
                        p.execute_batch(array('q',[0]*(16*lanes-1)+[-2**63]),lanes)

    def test_mixed_width_prefix_and_arbitrary_lanes(self):
        low=self.csr((16,16),[((i,j),1) for i in range(16) for j in range(16)])
        high=self.csr((16,16),[((i,j),2**25) for i in range(16) for j in range(16)])
        huge=self.csr((16,16),[((i,j),2**60) for i in range(16) for j in range(16)])
        for create in (self.e.prepare_csr_chain_i64,self.e.prepare_projected_csr_chain_i64):
            with create([high,low,low]) as plan:
                for lanes in (5,7,9,17,24,32,48,64,96,127,128):
                    row=[i%5-2 for i in range(lanes)]
                    x=array('q',row*16)
                    self.assertEqual(plan.execute_batch(x,lanes).tolist(),
                                     [v*2**37 for v in row]*16)
                    x[-1]=-2**63
                    with self.assertRaises(ValueError):plan.execute_batch(x,lanes)
            with create([huge,low,low]) as plan:
                for lanes in (32,48,64,96,128):
                    with self.assertRaises(ValueError):
                        plan.execute_batch(array('q',[1]*(16*lanes)),lanes)
