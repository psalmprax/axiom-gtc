import random,unittest
import numpy as np
from axiom_gtc.segmented_observable_compiler import segmented_slice,candidate_cuts
from test_continuous_heisenberg_r21 import dense_reference

def pauli(n,x,z):
    out=np.zeros((1<<n,1<<n),complex)
    for k in range(1<<n):out[k^x,k]=(1j)**((x&z).bit_count()%4)*(-1 if (k&z).bit_count()&1 else 1)
    return out

class SegmentedObservableTest(unittest.TestCase):
    def test_partial_frames_full_operator_pullback(self):
        r=random.Random(301);n=4
        for _ in range(4):
            ops=[]
            for j in range(20):
                k=r.randrange(4)
                if k==0:ops.append(("H",r.randrange(n)))
                elif k==1:ops.append(("CX",*r.sample(range(n),2)))
                elif k==2:ops.append(("S",r.randrange(n)))
                else:ops.append(("R",r.randrange(1<<n),r.randrange(1<<n),r.uniform(-1.5,1.5)))
            obs=[(r.randrange(1<<n),r.randrange(1<<n)) for i in range(3)]
            U=np.stack([dense_reference(n,ops,b) for b in range(1<<n)],axis=1)
            for cut in (0,*candidate_cuts(ops),len(ops)-1):
                p=segmented_slice(n,ops,obs,cut)
                V=np.stack([dense_reference(n,p["program"],b) for b in range(1<<n)],axis=1)
                for (x,z),((a,b),s) in zip(obs,p["readouts"]):
                    self.assertLess(float(np.max(abs(U.conj().T@pauli(n,x,z)@U-s*V.conj().T@pauli(n,a,b)@V))),1e-10)
    def test_invalid_cut(self):
        with self.assertRaises(ValueError):segmented_slice(2,[("H",0)],[(1,0)],1)
if __name__=="__main__":unittest.main()
