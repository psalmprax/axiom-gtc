import unittest
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None,'torch optional')
class IntervalSequenceTests(unittest.TestCase):
    def test_whole_reference(self):
        import copy
        from axiom_gtc.compressed_lm import CompressedLM
        from axiom_gtc.interval_sequence import certify_sequence,sequence_roundoff
        torch.manual_seed(47);m=CompressedLM(8,4,4,1,2,2,4).eval().requires_grad_(False)
        ids=(1,3)
        real,receipt=certify_sequence(m,ids)
        with torch.no_grad():y=copy.deepcopy(m).double()(torch.tensor([ids]))[0]
        for row,ref in zip(real,y):
            for z,q in zip(row,ref):
                self.assertLessEqual(float(z.lo)-1e-9,float(q));self.assertGreaterEqual(float(z.hi)+1e-9,float(q))
        r=sequence_roundoff(m,ids);self.assertGreater(r['roundoff_upper_bound'],0)
        self.assertLess(r['roundoff_upper_bound'],1.)
        with self.assertRaises(ValueError):certify_sequence(m,(1,2,3,4,5))
