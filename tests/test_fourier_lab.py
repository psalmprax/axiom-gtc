import unittest,random
from axiom_gtc.fourier_lab import P,ROOT,MAX_N,transform,multiply

class FourierLabTests(unittest.TestCase):
    def test_exact_grid_and_radix_against_direct_dft(self):
        r=random.Random(58231)
        for n in (1,2,4,8,16,32,64,128):
            for _ in range(8):
                x=[r.randrange(P) for i in range(n)]
                w=pow(ROOT,(P-1)//n,P)
                expected=[sum(v*pow(w,i*k,P) for i,v in enumerate(x))%P for k in range(n)]
                for grid in (False,True):
                    y=transform(x,grid=grid)
                    self.assertEqual(y,expected)
                    self.assertEqual(transform(y,inverse=True,grid=grid),x)

    def test_exact_integer_multiplication(self):
        r=random.Random(39101)
        for w in (0,1,7,8,31,64,256,1024,4096,16384,65536):
            for _ in range(4):
                x=r.getrandbits(w)*r.choice((-1,1))
                y=r.getrandbits(w)*r.choice((-1,1))
                for grid in (False,True):
                    self.assertEqual(multiply(x,y,grid=grid),x*y)
        for bad in ([],[1,2,3],[-1],[P],[True],[1]*(MAX_N+1)):
            with self.assertRaises(ValueError):transform(bad)
        with self.assertRaises(ValueError):multiply(0,1<<65536)
        with self.assertRaises(TypeError):multiply(True,1)
