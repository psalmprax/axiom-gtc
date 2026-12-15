import unittest
from fractions import Fraction as F
from axiom_gtc.finite_certificates import verify_restriction, flattening_rank, verify_two_error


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


if __name__ == '__main__':
    unittest.main()
