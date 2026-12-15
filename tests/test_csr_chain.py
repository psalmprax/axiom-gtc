import os
import random
import unittest
from array import array
from axiom_gtc import NativeEngine, NativeInputLimit, NativeOutputLimit, SparseTensor, CSRMatrixI64


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class CSRChainTests(unittest.TestCase):
    def setUp(self):
        self.lib=os.environ['GTC_NATIVE_LIBRARY']
        self.e=NativeEngine(self.lib)

    def csr(self,shape,entries):
        return CSRMatrixI64.from_sparse(SparseTensor(shape,entries))

    def test_seeded_rectangular_chains(self):
        rng=random.Random(92173)
        for _ in range(120):
            dims=[rng.randint(1,8) for _ in range(rng.randint(2,7))]
            entries=[[((i,j),rng.choice((-3,-1,1,3))) for i in range(m) for j in range(n)
                      if rng.random()<0.3] for m,n in zip(dims,dims[1:])]
            mats=[self.csr(s,e) for s,e in zip(zip(dims,dims[1:]),entries)]
            vector=array('q',(rng.randint(-2,2) for _ in range(dims[-1])))
            expected=list(vector)
            for i in reversed(range(len(mats))):
                y=[0]*dims[i]
                for (r,c),v in entries[i]: y[r]+=v*expected[c]
                expected=y
            self.assertEqual(self.e.csr_chain_apply_i64(mats,vector).tolist(),expected)

    def test_aggregate_budgets_and_recovery(self):
        a=self.csr((1,1),[((0,0),3)])
        x=array('q',[2])
        for work in (0,1):
            with self.assertRaises(ValueError):
                self.e.csr_chain_apply_i64([a,a],x,max_multiplications=work)
        self.assertEqual(NativeEngine(self.lib,max_input_bytes=48,max_output_bytes=8)
                         .csr_chain_apply_i64([a,a],x,max_multiplications=2).tolist(),[18])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=47).csr_chain_apply_i64([a,a],x)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=7).csr_chain_apply_i64([a,a],x)
        self.assertEqual(self.e.csr_chain_apply_i64([a,a],x).tolist(),[18])

    def test_overflow_zero_and_shape_rejection(self):
        a=self.csr((1,1),[((0,0),2**31)])
        x=array('q',[2])
        with self.assertRaises(ValueError): self.e.csr_chain_apply_i64([a,a],x)
        with self.assertRaises(ValueError): self.e.csr_chain_apply_i64([a],array('q',[-2**63]))
        self.assertEqual(self.e.csr_chain_apply_i64([a,a],array('q',[0])).tolist(),[0])
        empty=self.csr((3,1),[])
        self.assertEqual(self.e.csr_chain_apply_i64([empty],x,max_multiplications=0).tolist(),[0,0,0])
        for mats,v in (([],x),([a,empty],x),([a],array('q',[1,2])),([a]*129,x)):
            with self.assertRaises(ValueError): self.e.csr_chain_apply_i64(mats,v)
        with self.assertRaises(ValueError): self.e.csr_chain_apply_i64([a],[2])

    def test_hypersparse_validation_and_zero_shortcut(self):
        # The optimized validation path must still check malformed patterns,
        # even when the dense input is zero.
        from array import array
        zero=array('q',[0,0,0])
        for offsets,indices in (
            ([0,3,2,2,2,2,2,2,2],[0,2]),
            ([0,2,2,2,2,2,2,2,2],[0,0]),
            ([0,2,2,2,2,2,2,2,2],[0,3])):
            bad=CSRMatrixI64._from_buffers((8,3),array('I',offsets),
                                           array('I',indices),array('q',[3,-3]))
            with self.assertRaises(ValueError):
                self.e.csr_chain_apply_i64([bad],zero)
        good=self.csr((8,3),[((0,0),3),((0,2),-3)])
        self.assertEqual(self.e.csr_chain_apply_i64([good],array('q',[2,0,2])).tolist(),[0]*8)
        self.assertEqual(self.e.csr_chain_apply_i64([good],zero).tolist(),[0]*8)
        # A left zero matrix cannot hide a right-stage overflow.
        empty=self.csr((1,1),[])
        huge=self.csr((1,1),[((0,0),2**63-1)])
        with self.assertRaises(ValueError):
            self.e.csr_chain_apply_i64([empty,huge],array('q',[2]))
