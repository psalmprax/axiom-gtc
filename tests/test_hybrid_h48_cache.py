import shutil,unittest
import numpy as np
from axiom_gtc.linear_circuit import synthesize_linear
from axiom_gtc.compiled_circuit import CompiledLinearCircuit
class CacheTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'),'compiler unavailable')
    def test_cache(self):
        w=np.array([[1,2],[-1,3]],np.int8);c=synthesize_linear(w)
        a=CompiledLinearCircuit(w,c);b=CompiledLinearCircuit(w,c)
        self.assertEqual(a.cache_key,b.cache_key);self.assertIs(a._lib,b._lib)
        a.close();np.testing.assert_array_equal(b.apply(np.array([[4,5]],np.int64)),[[14,11]])
        b.close()
