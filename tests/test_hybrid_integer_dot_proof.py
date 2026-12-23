import unittest
from dataclasses import replace
import numpy as np
from axiom_gtc.integer_dot_proof import prove_dot,verify_dot,verify_observed
class IntegerDotProofTests(unittest.TestCase):
    def test_domain_and_offset(self):
        r=np.random.default_rng(42)
        for bits in (4,8):
            for n in (1,31,32,33,16384):
                w=r.integers(-(2**(bits-1)),2**(bits-1),n,dtype=np.int8)
                for q in (w,np.full(n,-(2**(bits-1)),np.int8)):
                    p=prove_dot(q,bits);self.assertTrue(verify_dot(p,q));self.assertLess(p.intermediate_bound,2**31)
                    self.assertFalse(verify_dot(replace(p,shift_sum=p.shift_sum+1),q))
                    for x in (r.integers(-128,128,n,dtype=np.int8),np.full(n,-128,np.int8),np.full(n,127,np.int8)):
                        ref=int(x.astype(np.int64)@q.astype(np.int64))
                        self.assertTrue(verify_observed(p,q,x,ref));self.assertFalse(verify_observed(p,q,x,ref+1))
