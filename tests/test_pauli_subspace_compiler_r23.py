import random,unittest
import numpy as np
from axiom_gtc.pauli_subspace_compiler import block_candidate,compact_pauli_blocks,localize_span,resource_proxy,diagonal_walk
from axiom_gtc.continuous_heisenberg import PhaseAngle
from test_continuous_heisenberg_r21 import dense_reference

class PauliSubspaceTest(unittest.TestCase):
    def assert_unitary(self,n,ops,out):
        for basis in range(1<<n):
            v=dense_reference(n,ops,basis);w=dense_reference(n,out,basis)
            self.assertLess(float(np.max(abs(v-w))),1e-10)
    def test_exact_anticommuting_block(self):
        # Wide X and Z parity anticommute on an odd overlap.
        n=5;block=tuple(("R",31,0,PhaseAngle.radians(.2+j*.02)) if j%2==0 else
                      ("R",0,31,PhaseAngle.radians(.3-j*.01)) for j in range(8))
        out,rec=block_candidate(n,block)
        self.assertEqual(rec["rank"],2);self.assertEqual(rec["active_qubits"],1)
        self.assert_unitary(n,block,out)
        p=compact_pauli_blocks(n,block)
        self.assertLess(p["optimized_proxy"],p["original_proxy"])
        self.assert_unitary(n,block,p["program"])
    def test_mixed_symplectic_and_radical(self):
        n=4;rows=[("R",7,0,PhaseAngle.pi(1,7)),("R",0,3,PhaseAngle.pi(2,7)),
                  ("R",0,7,PhaseAngle.radians(.29)),("R",8,0,PhaseAngle.radians(.2))]
        out,rec=block_candidate(n,rows)
        self.assert_unitary(n,rows,out)
    def test_shared_diagonal_parity(self):
        rows=[("R",0,z,PhaseAngle.radians(.11+i*.07)) for i,z in enumerate((7,11,15,3,7,9))]
        out=diagonal_walk(rows)
        self.assert_unitary(4,rows,out)
        self.assertLess(resource_proxy(out),resource_proxy(rows))
    def test_random_span(self):
        r=random.Random(3017);n=4
        for _ in range(15):
            base=[(r.randrange(16),r.randrange(16)) for j in range(3)]
            axes=[]
            for j in range(5):
                x=z=0
                for a,b in base:
                    if r.randrange(2):x^=a;z^=b
                if x or z:axes.append((x,z))
            if not axes:continue
            rows=[("R",x,z,PhaseAngle.radians(r.uniform(-1,1))) for x,z in axes]
            out,rec=block_candidate(n,rows);self.assert_unitary(n,rows,out)
if __name__=="__main__":unittest.main()
