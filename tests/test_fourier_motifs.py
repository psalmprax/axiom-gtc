import random,unittest
from axiom_gtc.fourier_lab import P
from axiom_gtc.fourier_motifs import repair_three_queries,verify_rectangles,binary_rectangles

class FourierMotifTests(unittest.TestCase):
    def test_repair_on_basis_and_random(self):
        for b in range(8):
            for i in range(8):
                x=[[0]*8 for _ in range(8)];x[b][i]=1
                self.assertEqual(repair_three_queries(x),[[row[j^7] for j in range(8)] for row in x])
        r=random.Random(58291)
        for _ in range(500):
            x=[[r.randrange(P) for i in range(8)] for j in range(8)]
            self.assertEqual(repair_three_queries(x),[[row[j^7] for j in range(8)] for row in x])
        with self.assertRaises(ValueError):repair_three_queries([])

    def test_rectangle_identity(self):
        for l in range(2,6):self.assertTrue(verify_rectangles(l))
        with self.assertRaises(ValueError):binary_rectangles(6)
