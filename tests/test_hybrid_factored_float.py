import unittest
import numpy as np
from axiom_gtc.factored_float import FloatFactors,attention
class FactorFloatTests(unittest.TestCase):
    def test_attention_norm(self):
        r=np.random.default_rng(42)
        def f(k):return FloatFactors(r.normal(size=(17,k)),r.normal(size=(k,64)))
        q,k,v=f(3),f(5),f(4);g,b=r.normal(size=64),r.normal(size=64)
        a=v.dense();ref=(a-a.mean(1,keepdims=True))/np.sqrt(a.var(1,keepdims=True)+1e-5)*g+b
        n=v.layernorm(g,b);np.testing.assert_allclose(n.dense(),ref,atol=1e-11,rtol=1e-11)
        self.assertLess(n.bytes,a.nbytes)
        z=q.dense()@k.dense().T/8;z[np.triu_indices(17,1)]=-np.inf;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
        out=attention(q,k,v);np.testing.assert_allclose(out.dense(),p@a,atol=1e-11,rtol=1e-11)
        self.assertLess(out.bytes,a.nbytes)
