import random,unittest
from axiom_gtc.clifford_reconciliation import identity_tableau,signed_tableau,synthesize_signed_tableau,reconcile_clifford
from axiom_gtc.exact_frame_simulator import Pauli

class TestCliffordReconciliation(unittest.TestCase):
    def test_signed_random(self):
        r=random.Random(926)
        for n in (1,2,3,5,8,12):
            for seed in range(8):
                ops=[]
                for _ in range(4*n):
                    op=r.choice(("H","S","SDG","X","Y","Z","CX","CZ","SWAP") if n>1 else ("H","S","SDG","X","Y","Z"))
                    q=r.randrange(n);ops.append((op,q,(q+1+r.randrange(n-1))%n) if op in ("CX","CZ","SWAP") else (op,q))
                tab=signed_tableau(n,ops)
                for order in ("natural","sparse","reverse"):
                    for mode in ("cx","depth"):
                        out=synthesize_signed_tableau(n,tab,order=order,mode=mode)
                        self.assertEqual(signed_tableau(n,out),tab)
    def test_identity_and_sign(self):
        self.assertEqual(synthesize_signed_tableau(5,identity_tableau(5)),())
        a=reconcile_clifford(2,[("H",0),("CX",0,1),("CX",0,1),("H",0)])
        self.assertEqual(a["gates"],())
        self.assertNotEqual(signed_tableau(1,[("Z",0)]),identity_tableau(1))
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):synthesize_signed_tableau(1,(Pauli(1,0),Pauli(1,0)))
