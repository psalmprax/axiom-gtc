import unittest
from itertools import product
from fractions import Fraction as F
from axiom_gtc.finite_certificates import verify_restriction, flattening_rank, verify_two_error, verify_decomposition, all_cut_ranks, rank_bounds


class FiniteCertificates(unittest.TestCase):
    def test_restriction(self):
        self.assertTrue(verify_restriction((2,2),(1,2,3,4),(1,2),(3,4),((0,1),(1,0,0,1))))
        self.assertFalse(verify_restriction((2,2),(1,2,3,4),(1,2),(3,5),((0,1),(1,0,0,1))))
        self.assertTrue(verify_restriction((2,),(1,1),(1,),(0,),((1,1),),prime=2))

    def test_rank(self):
        self.assertEqual(flattening_rank((2,2),(1,1,1,-1),(0,)),2)
        self.assertEqual(flattening_rank((2,2),(1,1,1,1),(0,),prime=2),1)
        ghz=(1,0,0,0,0,0,0,1)
        for i in range(3):
            self.assertEqual(flattening_rank((2,2,2),ghz,(i,)),2)
        self.assertEqual(flattening_rank((2,2),(0,0,0,0),(1,)),0)

    def test_two_error(self):
        args=((2,), (9,2), (1,F(3,2)), (8,0), (0,F(1,2)))
        self.assertTrue(verify_two_error(*args,b=1,q=3,epsilon=F(1,10)))
        self.assertFalse(verify_two_error(*args,b=0,q=3,epsilon=F(1,10)))
        self.assertFalse(verify_two_error(*args,b=1,q=4,epsilon=F(1,10)))
        self.assertFalse(verify_two_error(*args,b=1,q=3,epsilon=0))
        self.assertFalse(verify_two_error((1,),(1,),(0,),(0,),(0,),b=0,q=1,epsilon=0))

    def test_rejections(self):
        for p in (1,4,65522,True):
            with self.assertRaises(ValueError):
                flattening_rank((1,1),(0,),(0,),prime=p)
        with self.assertRaises(ValueError):
            flattening_rank((2,2),(0,)*4,(0,0))
        with self.assertRaises(ValueError):
            verify_restriction((16,16),(0,)*256,(16,16),(0,)*256,((0,)*256,)*2)
        with self.assertRaises(ValueError):
            verify_two_error((1,),(1,),(1,),(0,),(0,),b=0,q=1,epsilon=0.1)
        with self.assertRaises(ValueError):
            flattening_rank((1,1),(1<<256,),(0,))


    def test_decomposition(self):
        terms=(((1,0),(1,0),(1,0)),((0,1),(0,1),(0,1)))
        ghz=(1,0,0,0,0,0,0,1)
        self.assertTrue(verify_decomposition((2,2,2),ghz,terms))
        self.assertFalse(verify_decomposition((2,2,2),ghz,terms[:1]))
        self.assertTrue(verify_decomposition((2,2),(0,)*4,()))
        self.assertTrue(verify_decomposition((1,1),(0,),(((1,),(1,)),)*2,prime=2))
        with self.assertRaises(ValueError):
            verify_decomposition((2,2),(0,)*4,(((1,0),),))
        with self.assertRaises(ValueError):
            verify_decomposition((2,2),(0,)*4,(((1,0),(1,0)),)*257)

    def test_all_cuts_and_bounds(self):
        ghz=(1,0,0,0,0,0,0,1)
        w=(0,1,1,0,1,0,0,0)
        self.assertEqual(all_cut_ranks((2,2,2),ghz),{(0,):2,(0,1):2,(0,2):2})
        self.assertEqual(all_cut_ranks((2,2,2),ghz),all_cut_ranks((2,2,2),w))
        self.assertEqual(rank_bounds((2,2,2),ghz),{'rank':(2,2),'subrank':(1,2)})
        self.assertEqual(rank_bounds((2,2),(0,)*4),{'rank':(0,0),'subrank':(0,0)})
        self.assertEqual(len(all_cut_ranks((1,)*6,(1,))),31)
        with self.assertRaises(ValueError):
            all_cut_ranks((4,4,4,4,1,1),(0,)*256)

    def test_exhaustive_binary_matrix_rank_and_bounds(self):
        for a,b,c,d in product(range(2),repeat=4):
            vals=(a,b,c,d)
            for p in (None,2,3):
                det=a*d-b*c
                expected=2 if (det if p is None else det%p) else int(any(vals))
                self.assertEqual(flattening_rank((2,2),vals,(0,),prime=p),expected)
                bounds=rank_bounds((2,2),vals,prime=p)
                self.assertLessEqual(bounds['rank'][0],expected)
                self.assertGreaterEqual(bounds['rank'][1],expected)

    def test_restriction_rank_monotonicity(self):
        # Exhaustive 2x2 binary matrices and row projections over F2.
        for vals in product(range(2),repeat=4):
            source_rank=flattening_rank((2,2),vals,(0,),prime=2)
            for a,b in product(range(2),repeat=2):
                out=((a*vals[0]+b*vals[2])%2,(a*vals[1]+b*vals[3])%2)
                self.assertTrue(verify_restriction((2,2),vals,(1,2),out,((a,b),(1,0,0,1)),prime=2))
                self.assertLessEqual(flattening_rank((1,2),out,(0,),prime=2),source_rank)


    def test_direct_sum_and_product(self):
        # Independent coordinate construction of direct sum and legwise product.
        a=(1,1,0,1,1,0,0,1)
        b=(1,0,0,0,0,0,0,0)
        def entry(v, ix):
            return v[4*ix[0]+2*ix[1]+ix[2]]
        ds=[]
        tp=[]
        for ix in product(range(4),repeat=3):
            ds.append(entry(a,ix) if all(i<2 for i in ix) else
                      entry(b,tuple(i-2 for i in ix)) if all(i>=2 for i in ix) else 0)
            tp.append(entry(a,tuple(i//2 for i in ix))*entry(b,tuple(i%2 for i in ix)))
        for p in (None,2,3):
            ra=all_cut_ranks((2,2,2),a,prime=p)
            rb=all_cut_ranks((2,2,2),b,prime=p)
            self.assertEqual(all_cut_ranks((4,4,4),ds,prime=p),{k:ra[k]+rb[k] for k in ra})
            self.assertEqual(all_cut_ranks((4,4,4),tp,prime=p),{k:ra[k]*rb[k] for k in ra})

    def test_fractional_decomposition_and_restriction(self):
        self.assertTrue(verify_decomposition((2,2),(F(1,2),1,F(1,3),F(2,3)),
                         (((F(1,2),F(1,3)),(1,2)),)))
        self.assertTrue(verify_restriction((2,2),(1,2,3,4),(1,1),(F(5,2),),
                         ((F(1,2),F(1,2)),(F(1,2),F(1,2)))))
        self.assertEqual(flattening_rank((2,2),(F(1,2),1,F(1,3),F(2,3)),(0,)),1)
        with self.assertRaises(ValueError):
            verify_two_error((1,),(0,),(1<<255,),(1<<255,),(-(1<<255),),b=0,q=1,epsilon=0)


if __name__ == '__main__':
    unittest.main()
