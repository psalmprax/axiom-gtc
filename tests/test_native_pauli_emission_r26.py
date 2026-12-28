import unittest,random
import numpy as np
from axiom_gtc.native_pauli_emission import native_pauli_rows,recover_controlled_phases
from axiom_gtc.continuous_heisenberg import PhaseAngle
from test_rolling_pauli_frame_r25 import unitary

def expand(rows):
    out=[]
    for op,*w in rows:
        if op in ("RX","RY","RZ","RXX","RYY","RZZ"):
            a=w[-1];mask=sum(1<<j for j in w[:-1]);out.append(("R",mask if "X" in op or "Y" in op else 0,mask if "Z" in op or "Y" in op else 0,a))
        else:out.append((op,*w))
    return out
class TestNative(unittest.TestCase):
    def test_all_paulis(self):
        for x in range(8):
            for z in range(8):
                if not x|z:continue
                rows=(("R",x,z,.731),);ref=unitary(3,rows)
                for style in ("star_high","star_low","tree_high"):
                    np.testing.assert_allclose(unitary(3,expand(native_pauli_rows(3,rows,style=style))),ref,atol=2e-15)
    def test_phase_identity(self):
        from itertools import permutations
        for a in (.37,-.81,PhaseAngle.pi(1,8)):
            rows=(("R",0,1,a),("R",0,2,a),("R",0,3,-a if not isinstance(a,PhaseAngle) else -a))
            ref=unitary(2,rows)
            for block in permutations(rows):
                r,count=recover_controlled_phases(block);self.assertEqual(count,1)
                angle=r[0][-1].as_float()
                v=np.diag([1,1,1,np.exp(1j*angle)]);phase=np.vdot(ref,v)
                np.testing.assert_allclose(v,ref*phase/abs(phase),atol=2e-15)
        self.assertEqual(recover_controlled_phases((("R",0,1,.1),("R",0,2,.1),("R",0,3,-.11)))[1],0)
