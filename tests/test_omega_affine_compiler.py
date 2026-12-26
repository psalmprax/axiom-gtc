import unittest
from axiom_gtc.omega_affine_compiler import gaussian,compile_affine
class CompilerTests(unittest.TestCase):
    def test_swap(self):
        p=gaussian((2,1));self.assertEqual(len(p),3)
        c=dict(rows=(2,1),offset=1,phase_mask=2,phase_constant=1)
        out=compile_affine(c,p,(4,9));self.assertEqual(out[:2],(('NEG',),('Z',9)));self.assertEqual(out[-1],('X',4))
    def test_invalid_claims(self):
        with self.assertRaises(ValueError):gaussian((1,1))
        c=dict(rows=(2,1),offset=0,phase_mask=0,phase_constant=0)
        with self.assertRaises(ValueError):compile_affine(c,[],(0,1))
