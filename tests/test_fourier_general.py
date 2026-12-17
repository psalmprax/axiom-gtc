import random,unittest
from axiom_gtc.fourier_general import P,repair_binary_queries,matrix_root_pencil,matrix_root_reference

class GeneralFourierTests(unittest.TestCase):
    def test_finite_source_lemmas(self):
        r=random.Random(631)
        for m,u,v in ((3,1,2),(5,1,4),(7,2,5),(3,0,3)):
            W=1<<m
            if m==3:
                for i in range(W*W):
                    x=[[0]*W for _ in range(W)];x[i//W][i%W]=1
                    self.assertEqual(repair_binary_queries(x,m,u,v)[0],[[row[j^(W-1)] for j in range(W)] for row in x])
            for _ in range(3):
                x=[[r.randrange(P) for _ in range(W)] for _ in range(W)]
                self.assertEqual(repair_binary_queries(x,m,u,v)[0],[[row[j^(W-1)] for j in range(W)] for row in x])
        for b,m,h in ((2,2,2),(4,3,2),(4,3,3),(2,5,3)):
            W=b**h;N=1<<m
            mon=tuple(tuple(tuple(r.randrange(P) for _ in range(m+1)) for _ in range(b)) for _ in range(h))
            if h==2:
                for i in range(W*N):
                    x=[[0]*N for _ in range(W)];x[i//N][i%N]=1
                    self.assertEqual(matrix_root_pencil(x,mon,b,m),matrix_root_reference(x,mon,m))
            for _ in range(5):
                x=[[r.randrange(P) for _ in range(N)] for _ in range(W)]
                self.assertEqual(matrix_root_pencil(x,mon,b,m),matrix_root_reference(x,mon,m))
        with self.assertRaises(ValueError):repair_binary_queries([],7,0,0)
        with self.assertRaises(ValueError):matrix_root_pencil([],[],8,2)
