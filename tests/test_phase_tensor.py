import unittest
import numpy as np
from axiom_gtc.phase_tensor import tensor_train,decode_train
class PhaseTensorTests(unittest.TestCase):
    def test_full_domain(self):
        f=1/np.sqrt(1024+np.arange(1024));c=tensor_train(f,4)
        self.assertLess(np.max(abs(decode_train(c)-f)/f),2**-24)
        self.assertLess(sum(a.size for a in c),len(f))
