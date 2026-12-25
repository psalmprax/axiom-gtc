import unittest

import numpy as np

from benchmarks.artcog_incidence import incidence_exact
from benchmarks.artcog_incidence_study import dense_reference, projective_reference




class IncidenceTests(unittest.TestCase):
    def test_exact_random_cases(self):
        rng = np.random.default_rng(42)
        for d in range(1, 5):
            for magnitude in (1, 100000):
                for _ in range(4):
                    x = rng.integers(-magnitude, magnitude+1, 5**d)
                    np.testing.assert_array_equal(incidence_exact(x,d),dense_reference(x,d))
                    np.testing.assert_array_equal(incidence_exact(x,d),projective_reference(x,d))

    def test_zero_and_unit_vectors(self):
        for d in (1,2,3):
            n=5**d
            np.testing.assert_array_equal(incidence_exact(np.zeros(n,dtype=int),d),np.zeros(n))
            # All u are incident to zero, so a delta at v=0 maps to all ones.
            x=np.zeros(n,dtype=int);x[0]=1
            np.testing.assert_array_equal(incidence_exact(x,d),np.ones(n))
            x=np.ones(n,dtype=int)
            y=incidence_exact(x,d)
            self.assertEqual(y[0],n)
            np.testing.assert_array_equal(y[1:],np.full(n-1,n//5))

    def test_fail_closed(self):
        for d,values in ((0,[0]),(7,[0]),(1,[0]*4),(1,[0.0]*5),(1,[10**10]*5)):
            with self.assertRaises(ValueError):
                incidence_exact(values,d)

if __name__=="__main__":
    unittest.main()
