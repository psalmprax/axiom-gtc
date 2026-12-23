import ctypes as C
import os
import random
import unittest
from fractions import Fraction
from axiom_gtc import (NativeEngine, NativeInputLimit, NativeOutputLimit,
                       CSRMatrixI64, SparseTensor, contract_sparse)


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class CSRIntegerTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']
        self.e = NativeEngine(self.lib)

    def csr(self, shape, entries):
        return CSRMatrixI64.from_sparse(SparseTensor(shape, entries))

    def test_seeded_rectangular_and_reuse(self):
        rng = random.Random(731209)
        for _ in range(160):
            m,k,n = (rng.randint(1,12) for _ in range(3))
            def make(r,c):
                return SparseTensor((r,c), (((i,j),rng.choice((-11,-1,1,11)))
                    for i in range(r) for j in range(c) if rng.random()<0.25))
            a,b = make(m,k),make(k,n)
            ca,cb = CSRMatrixI64.from_sparse(a),CSRMatrixI64.from_sparse(b)
            expected=contract_sparse(a,b,[1],[0])
            for _ in range(2):
                self.assertEqual(self.e.csr_matmul_i64(ca,cb).to_sparse(),expected)
            self.assertEqual(self.e.contract_sparse(a,b,[1],[0]),expected)
            self.assertEqual(ca.to_sparse(),a)
            self.assertTrue(ca.values.readonly)

    def test_binary_byte_exact_boundaries(self):
        a=self.csr((1,1),[((0,0),2)])
        b=self.csr((1,1),[((0,0),3)])
        self.assertEqual(a.nbytes,20)
        self.assertEqual(NativeEngine(self.lib,max_input_bytes=40,max_output_bytes=20)
                         .csr_matmul_i64(a,b).values.tolist(),[6])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=39).csr_matmul_i64(a,b)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=19).csr_matmul_i64(a,b)
        # The existing COO/text contract still uses its historical byte limits.
        self.assertEqual(NativeEngine(self.lib,max_input_bytes=4,max_output_bytes=6)
                         .contract_sparse(a.to_sparse(),b.to_sparse(),[1],[0]).entries,(((0,0),6),))

    def test_cancellation_caps_and_empty(self):
        a=self.csr((2,2),[((0,0),1),((1,0),1),((1,1),-1)])
        b=self.csr((2,1),[((0,0),1),((1,0),1)])
        c=self.e.csr_matmul_i64(a,b,max_output_entries=2,max_multiplications=3)
        self.assertEqual(c.row_offsets.tolist(),[0,1,1])
        self.assertEqual(c.values.tolist(),[1])
        for opts in ({'max_output_entries':1},{'max_multiplications':2}):
            with self.assertRaises(ValueError): self.e.csr_matmul_i64(a,b,**opts)
        empty=self.csr((2,2),[])
        self.assertEqual(self.e.csr_matmul_i64(empty,b,max_output_entries=0,max_multiplications=0).nnz,0)

    def test_uncertified_bounds_and_legacy_fallback(self):
        a=SparseTensor((1,2),[((0,0),2**62),((0,1),2**62)])
        b=SparseTensor((2,1),[((0,0),2),((1,0),2)])
        with self.assertRaises(ValueError):
            self.e.csr_matmul_i64(CSRMatrixI64.from_sparse(a),CSRMatrixI64.from_sparse(b))
        self.assertEqual(self.e.contract_sparse(a,b,[1],[0]).entries,(((0,0),2**64),))
        with self.assertRaises(ValueError):
            self.csr((1,1),[((0,0),Fraction(1,2))])

    def test_direct_abi_invalid_and_no_partial_publication(self):
        u32,i64=C.c_uint32,C.c_int64
        rp=(u32*2)(0,1); ci=(u32*1)(0); v=(i64*1)(2)
        out_r=(u32*2)(99,99); out_c=(u32*1)(99); out_v=(i64*1)(99); count=C.c_size_t(99)
        def call(a_r=rp,a_c=ci,work=1,cap=1,capacity=1):
            return self.e._csr(1,1,1,a_r,a_c,v,1,rp,ci,v,1,work,cap,out_r,out_c,out_v,capacity,C.byref(count))
        for args,status in (({'a_r':(u32*2)(1,1)},1),({'a_c':(u32*1)(1)},1),({'work':0},1),({'capacity':0},4)):
            self.assertEqual(call(**args),status)
            self.assertEqual((list(out_r),list(out_c),list(out_v),count.value),([99,99],[99],[99],99))
        self.assertEqual(call(),0)
        self.assertEqual((list(out_r),list(out_c),list(out_v),count.value),([0,1],[0],[4],1))

    def test_older_abi_optional_extension(self):
        a=SparseTensor((1,1),[((0,0),2)])
        self.e._csr=None
        self.assertEqual(self.e.contract_sparse(a,a,[1],[0]).entries,(((0,0),4),))
        with self.assertRaises(NotImplementedError):
            self.e.csr_matmul_i64(CSRMatrixI64.from_sparse(a),CSRMatrixI64.from_sparse(a))

    def test_adaptive_row_emission_and_reused_result_bounds(self):
        # Dense touched row exercises scanning; wide hypersparse exercises sort.
        for n in (12, 100000):
            a = self.csr((1,2), [((0,0),2),((0,1),-2)])
            b = self.csr((2,n), [((0,0),3),((0,n-1),5),((1,0),3)])
            c = self.e.csr_matmul_i64(a,b)
            self.assertEqual(c.to_sparse().entries, (((0,n-1),10),))
            d = self.csr((n,1), [((n-1,0),7)])
            self.assertEqual(self.e.csr_matmul_i64(c,d).values.tolist(), [70])
            # Two live entries occur before the first one cancels. The
            # global transient cap must apply in either row strategy.
            with self.assertRaises(ValueError):
                self.e.csr_matmul_i64(a,b,max_output_entries=1)
            self.assertEqual(self.e.csr_matmul_i64(a,b,max_output_entries=2)
                             .to_sparse(), c.to_sparse())
        big = self.csr((1,1), [((0,0),2**31)])
        product = self.e.csr_matmul_i64(big,big)
        self.assertIsNone(product._max_abs)
        with self.assertRaises(ValueError):
            self.e.csr_matmul_i64(product,big)
        # Rejection cannot change reusable operands.
        self.assertEqual(product.values.tolist(), [2**62])

    def test_bulk_materialization_rejects_malformed_rows(self):
        from array import array
        for offsets, columns, values in (([0,2],[1,1],[2,3]),
                                         ([0,2],[1,0],[2,3]),
                                         ([0,1],[2],[3]),
                                         ([0,1],[1],[0])):
            bad = CSRMatrixI64._from_buffers((1,2), array('I',offsets),
                                            array('I',columns), array('q',values))
            with self.assertRaises(RuntimeError):
                bad.to_sparse()
        for cols, vals in ((list(range(8))+[7], [1]*9),
                           (list(range(7))+[8,7], [1]*9),
                           (list(range(8))+[10], [1]*9),
                           (list(range(9)), [1]*8+[0])):
            bad = CSRMatrixI64._from_buffers((1,10), array('I',[0,9]),
                                            array('I',cols), array('q',vals))
            with self.assertRaises(RuntimeError):
                bad.to_sparse()
        good = self.csr((1,16), [((0,j),j+1) for j in range(16)])
        self.assertEqual(good.to_sparse().entries,
                         tuple(((0,j),j+1) for j in range(16)))

    def test_mask_word_boundaries_and_transient_budget(self):
        for n in (130,100000):
            a=self.csr((1,2),[((0,0),2),((0,1),-2)])
            b=self.csr((2,n),[((0,0),3),((0,63),5),((0,64),7),((0,129),9),
                              ((1,0),3),((1,64),7),((1,129),10)])
            with self.assertRaises(ValueError):
                self.e.csr_matmul_i64(a,b,max_output_entries=3)
            c=self.e.csr_matmul_i64(a,b,max_output_entries=4,max_multiplications=7)
            self.assertEqual(c.to_sparse().entries,(((0,63),10),((0,129),-2)))
            with self.assertRaises(ValueError):
                self.e.csr_matmul_i64(a,b,max_multiplications=6)

    def test_zero_product_fast_path(self):
        a=self.csr((1,2),[((0,0),1)])
        b=self.csr((2,130),[((1,129),2)])
        for x in (a,self.csr((1,2),[])):
            c=self.e.csr_matmul_i64(x,b,max_multiplications=0,max_output_entries=0)
            self.assertEqual(c.row_offsets.tolist(),[0,0])
            self.assertEqual(c.nnz,0)
            with self.assertRaises(NativeOutputLimit):
                NativeEngine(self.lib,max_output_bytes=7).csr_matmul_i64(x,b)

    def test_direct_and_staged_publication_agree(self):
        for n in (130,100000):
            a=self.csr((1,2),[((0,0),2),((0,1),-2)])
            b=self.csr((2,n),[((0,0),3),((0,63),5),((0,64),7),((0,129),9),
                              ((1,0),3),((1,64),7),((1,129),10)])
            staged=self.e.csr_matmul_i64(a,b,max_output_entries=4)
            direct=self.e.csr_matmul_i64(a,b,max_output_entries=7)
            self.assertEqual(staged.to_sparse(),direct.to_sparse())
            self.assertEqual(direct.to_sparse().entries,(((0,63),10),((0,129),-2)))
            self.assertEqual(NativeEngine(self.lib,max_output_bytes=32)
                .csr_matmul_i64(a,b,max_output_entries=7).to_sparse(),direct.to_sparse())
            with self.assertRaises(NativeOutputLimit):
                NativeEngine(self.lib,max_output_bytes=31).csr_matmul_i64(a,b,max_output_entries=7)

    def test_empty_offsets_are_still_validated(self):
        u32,i64=C.c_uint32,C.c_int64
        ar=(u32*3)(0,1,0);br=(u32*2)(0,1)
        bc=(u32*1)(0);bv=(i64*1)(3)
        rr=(u32*3)(99,99,99);count=C.c_size_t(99)
        self.assertEqual(self.e._csr(2,1,1,ar,None,None,0,br,bc,bv,1,0,0,
                                    rr,None,None,0,C.byref(count)),1)
        self.assertEqual((list(rr),count.value),([99,99,99],99))
        ar[1]=0
        self.assertEqual(self.e._csr(2,1,1,ar,None,None,0,br,bc,bv,1,0,0,
                                    rr,None,None,0,C.byref(count)),0)
        self.assertEqual((list(rr),count.value),([0,0,0],0))

    def test_chained_native_result_bound_is_checked(self):
        # A native product carries no cached magnitude bound. Feeding it to
        # another product must still apply the Python accumulation check and
        # fail with its specific message, not a generic native rejection.
        a = self.csr((1, 1), [((0, 0), 2**31)])
        product = self.e.csr_matmul_i64(a, a)
        self.assertIsNone(product._max_abs)
        with self.assertRaisesRegex(ValueError, 'integer accumulation bound not certified'):
            self.e.csr_matmul_i64(product, self.csr((1, 1), [((0, 0), 4)]))
        self.assertEqual(product._max_abs, 2**62)   # computed once, then cached
        self.assertEqual(self.e.csr_matmul_i64(product, self.csr((1, 1), [((0, 0), 1)])).to_sparse().entries,
                         (((0, 0), 2**62),))

    def test_binary_byte_constants_match_native_budget(self):
        # Output capacity is derived from the ABI's uint32+int64 entry size.
        # Exactly one entry fits 8 offset bytes + 12 entry bytes; one byte
        # less cannot publish the nonzero result.
        from axiom_gtc.csr import CSR_INDEX_BYTES, CSR_ENTRY_BYTES, csr_bytes
        self.assertEqual((CSR_INDEX_BYTES, CSR_ENTRY_BYTES), (4, 12))
        a = self.csr((1, 1), [((0, 0), 3)])
        self.assertEqual(a.nbytes, csr_bytes(1, 1))
        self.assertEqual(NativeEngine(self.lib, max_output_bytes=20).csr_matmul_i64(a, a).to_sparse().entries,
                         (((0, 0), 9),))
        with self.assertRaises((NativeOutputLimit, ValueError)):
            NativeEngine(self.lib, max_output_bytes=19).csr_matmul_i64(a, a)
