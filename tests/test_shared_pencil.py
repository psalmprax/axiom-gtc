import random,unittest
from axiom_gtc.shared_pencil import P,N,shared_pencil,reference_pencil

class SharedPencilTests(unittest.TestCase):
    def test_basis_and_random(self):
        for row in range(4):
            for i in range(N):
                x=[[0]*N for _ in range(4)];x[row][i]=1
                y,counts=shared_pencil(x,(1,2,3))
                self.assertEqual(y,reference_pencil(x,(1,2,3)))
                self.assertEqual(counts,{'routed_pair_calls':32,'direct_pair_calls':24,'shared_free_endpoint_calls':8})
        r=random.Random(63111)
        for _ in range(30):
            x=[[r.randrange(P) for i in range(N)] for _ in range(4)]
            w=tuple(r.randrange(P) for _ in range(3))
            self.assertEqual(shared_pencil(x,w)[0],reference_pencil(x,w))
        self.assertEqual(shared_pencil(x,(0,0,0))[0],[[0]*N for _ in range(4)])
        with self.assertRaises(ValueError):shared_pencil([], (1,2,3))

    def test_planned_routes_and_factored_reference(self):
        from axiom_gtc.shared_pencil import shared_pencil_optimized,factored_pencil
        for row in range(4):
            for i in range(N):
                x=[[0]*N for _ in range(4)];x[row][i]=1
                expected=reference_pencil(x,(1,2,3))
                y,counts=shared_pencil_optimized(x,(1,2,3))
                self.assertEqual(y,expected)
                self.assertEqual(counts,{'routed_pair_calls':28,'direct_pair_calls':24,'shared_free_endpoint_calls':4})
                y,counts=factored_pencil(x,(1,2,3))
                self.assertEqual(y,expected)
                self.assertEqual(counts,{'pair_calls':16})
        r=random.Random(58291)
        for _ in range(50):
            x=[[r.randrange(P) for _ in range(N)] for _ in range(4)]
            w=tuple(r.choice((0,r.randrange(P))) for _ in range(3))
            expected=reference_pencil(x,w)
            for fn in (shared_pencil_optimized,factored_pencil):
                self.assertEqual(fn(x,w)[0],expected)
