import random,unittest
from axiom_gtc.fourier_composed import P,N,W,composed_repair,reference

class FourierComposedTests(unittest.TestCase):
    def test_selected_basis_and_random(self):
        r=random.Random(631)
        for b in range(W):
            x=[[0]*N for _ in range(W)];x[b][(b*17)%N]=1
            y,c=composed_repair(x);self.assertEqual(y,reference(x))
            self.assertEqual(c,{'predictor_applications':4,'matrix_root_stages':8,'spectral_row_conversions':16,'geometric_pair_calls':576})
        for i in range(6):
            x=[[r.randrange(P) for _ in range(N)] for _ in range(W)]
            self.assertEqual(composed_repair(x)[0],reference(x))
        with self.assertRaises(ValueError):composed_repair([])
