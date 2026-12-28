import math,unittest
from fractions import Fraction as F
from axiom_gtc.coherent_phase_geometry import CoherentInterferometer,Branch,poisson_tail_upper,exp_negative_bound

class CoherentPhaseGeometryTest(unittest.TestCase):
    def assert_encloses(self,interval,x):
        self.assertLessEqual(interval[0]-1e-14,x)
        self.assertGreaterEqual(interval[1]+1e-14,x)
    def test_closed_loop_keeps_geometric_phase(self):
        a=CoherentInterferometer().apply([("D",1,1,0),("D",1,0,F(1,2)),
            ("D",1,-1,0),("D",1,0,F(-1,2))])
        self.assertEqual((a.one.real,a.one.imag),(0,0))
        self.assertEqual(a.one.phase,1)
        self.assert_encloses(a.fringe()["X"],math.cos(1))
        self.assert_encloses(a.fringe()["Y"],math.sin(1))
        self.assertEqual(a.fock_cutoff()["cutoff"],1)
    def test_quarter_rotation(self):
        b=Branch(F(1,2),F(2,3))
        self.assertEqual(b.rotate_quarter(1),Branch(F(2,3),F(-1,2)))
        self.assertEqual(b.rotate_quarter(4),b)
        self.assertEqual(b.mean_photons,b.rotate_quarter(1).mean_photons)
    def test_large_infinite_support_cutoff(self):
        a=CoherentInterferometer().apply([("D",2,40,0),("D",1,0,F(1,10))])
        f=a.fringe();self.assertEqual(f["mean_photons"],(F(1600),F(160001,100)))
        self.assert_encloses(f["X"],math.exp(-.005)*math.cos(8))
        r=a.fock_cutoff(1e-8)
        self.assertTrue(r["admitted"]);self.assertLessEqual(r["observable_error_upper"],1e-8)
        self.assertFalse(a.fock_cutoff(1e-8,max_cutoff=1000)["admitted"])
    def test_exponential_and_tail(self):
        for x in (0.,.1,1.,5.,100.,1000.):
            a=exp_negative_bound(x);self.assertLessEqual(a[0],math.exp(-x));self.assertGreaterEqual(a[1],math.exp(-x))
        self.assertEqual(poisson_tail_upper(0,1),0)
        self.assertEqual(poisson_tail_upper(10,9),1)
        self.assertLess(poisson_tail_upper(10,30),poisson_tail_upper(10,25))
    def test_invalid_operation(self):
        with self.assertRaises(ValueError):CoherentInterferometer().apply([("Kerr",1,1)])
        with self.assertRaises(ValueError):CoherentInterferometer().apply([("D",3,1,1)])

if __name__=="__main__":unittest.main()
