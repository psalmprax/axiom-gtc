import random,unittest
import numpy as np
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from axiom_gtc.continuous_heisenberg import PhaseAngle
from test_continuous_heisenberg_r21 import dense_reference

class FullUnitaryPortfolioTest(unittest.TestCase):
    def test_arbitrary_input_unitary(self):
        r=random.Random(92113);n=4
        for j in range(4):
            ops=[]
            for i in range(30):
                k=r.randrange(4)
                if k==0:ops.append(("H",r.randrange(n)))
                elif k==1:ops.append(("CX",*r.sample(range(n),2)))
                elif k==2:ops.append(("S",r.randrange(n)))
                else:ops.append(("R",r.randrange(16),r.randrange(16),PhaseAngle.radians(r.uniform(-2,2))))
            U=np.stack([dense_reference(n,ops,b) for b in range(16)],axis=1)
            for route in full_unitary_candidates(n,ops,windows=(4,8,32)).values():
                V=np.stack([dense_reference(n,route["program"],b) for b in range(16)],axis=1)
                phase=np.vdot(U,V)
                self.assertGreater(abs(phase),0)
                self.assertLess(float(np.max(abs(V-U*phase/abs(phase)))),1e-10)
    def test_readout_only_not_full_state(self):
        with self.assertRaises(ValueError):full_unitary_candidates(2,[("M",0,0)])
if __name__=="__main__":unittest.main()
