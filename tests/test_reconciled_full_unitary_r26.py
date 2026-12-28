import random,unittest
import numpy as np
from axiom_gtc.reconciled_full_unitary import reconciled_full_unitary_candidates,reconciled_window
from test_rolling_pauli_frame_r25 import unitary as _unitary

def unitary(n,ops):
    out=[]
    for op,*w in ops:
        if op=="Z":out.extend((("S",w[0]),("S",w[0])))
        elif op=="X":out.extend((("H",w[0]),("S",w[0]),("S",w[0]),("H",w[0])))
        elif op=="Y":out.extend((("SDG",w[0]),("H",w[0]),("S",w[0]),("S",w[0]),("H",w[0]),("S",w[0])))
        elif op=="SWAP":out.extend((("CX",w[0],w[1]),("CX",w[1],w[0]),("CX",w[0],w[1])))
        elif op=="CNOT":out.append(("CX",*w))
        else:out.append((op,*w))
    return _unitary(n,out)

class TestReconciled(unittest.TestCase):
    def test_exact_random(self):
        r=random.Random(926)
        for n in (2,3,4):
            for _ in range(7):
                ops=[]
                for j in range(16):
                    typ=r.choice(("R","R","H","S","CX","CZ"))
                    a=r.randrange(n)
                    if typ=="R":
                        x,z=r.randrange(1<<n),r.randrange(1<<n)
                        if x|z:ops.append(("R",x,z,r.uniform(-1,1)))
                    elif typ in ("CX","CZ"):
                        b=(a+1+r.randrange(n-1))%n
                        # unitary helper supports CX only; CZ = H-CX-H.
                        ops.extend((("H",b),("CX",a,b),("H",b)) if typ=="CZ" else ((typ,a,b),))
                    else:ops.append((typ,a))
                target=unitary(n,ops)
                for mode in ("cx","depth"):
                    row=reconciled_window(n,ops,mode=mode)
                    got=unitary(n,row["program"])
                    phase=np.vdot(target,got)
                    np.testing.assert_allclose(got,target*phase/abs(phase),atol=2e-13)
                for row in reconciled_full_unitary_candidates(n,ops,windows=(4,8)).values():
                    got=unitary(n,row["program"]);phase=np.vdot(target,got);np.testing.assert_allclose(got,target*phase/abs(phase),atol=2e-13)
