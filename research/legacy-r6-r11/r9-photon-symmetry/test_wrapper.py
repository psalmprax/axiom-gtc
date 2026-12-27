import unittest
from symmetry import *
from benchmark import perturb
class WrapperTests(unittest.TestCase):
    def test_exact_zero_before_cap(self):
        n=FilteredNetwork(cube_layers(3,extra=(0,)),(1,)*4+(0,)*4)
        # Find a certified forbidden output regardless of frontier cap.
        for j in range(8):
            q=[0]*8;q[0]=3;q[j]+=1
            if suppressor(n.symmetries,q):
                c,s=n.query(q,cap=1)
                self.assertEqual(c,GI(0));self.assertEqual(s['reason'],'exact_symmetry')
                self.assertEqual(c,permanent_reference(n.transfer,n.network.inputs,q));break
        else:self.fail('missing zero witness')
    def test_gate_perturbation(self):
        n=FilteredNetwork(perturb(cube_layers(3,extra=(0,))),(1,0,1,0,1,0,1,0))
        self.assertEqual(n.info['rejected_invariant_candidates'],3)
        self.assertEqual(n.info['admitted_nonidentity'],0)
        self.assertEqual(n.info['transfer_components'],1)
    def test_non_diagonal_phase_orbit(self):
        n=FilteredNetwork(cube_layers(2,extra=(0,)),(1,1,0,0))
        q=(0,0,0,2);r=(0,0,2,0)
        s=next(s for s in n.symmetries if s.transform(q)==r)
        self.assertEqual(s.character(q),2)
        a,_=n.query(q);b,_=n.query(r)
        self.assertEqual(a,GI(-2));self.assertEqual(b,GI(2))
        self.assertEqual(b,ROOTS[s.character(q)]*a)
        self.assertEqual(a,permanent_reference(n.transfer,n.network.inputs,q))
        self.assertEqual(b,permanent_reference(n.transfer,n.network.inputs,r))
if __name__=="__main__":unittest.main()
