import unittest
from fractions import Fraction as F
import numpy as np
from axiom_gtc.error_graph import BoundNode,certify_graph
from axiom_gtc.shared_dictionary import discover_shared,apply_chain
class TransformerBoundTests(unittest.TestCase):
    def test_attention_norm_gelu(self):
        nodes=(BoundNode('layernorm',0,reference=((1,1),(0,0),F(1,100),F(1,10)),approximation=((1,1),(0,0))),BoundNode('attention',1,b=(1,1),reference=1),BoundNode('gelu',2),BoundNode('add',3,0))
        z=certify_graph(2,2,F(1,100),nodes)
        self.assertEqual(z[1].error,F(3,5))
        self.assertGreater(z[-1].error,z[1].error)
        for i in range(-2,3):
            for j in range(-2,3):
                x=np.array([i,j],float);y=x+np.array([.01,-.01])
                def norm(a):return (a-a.mean())/np.sqrt(a.var()+.01)
                self.assertLessEqual(np.max(np.abs(norm(x)-norm(y))),float(z[1].error))
    def test_shared_nonlinear_chain(self):
        rng=np.random.default_rng(42);basis=rng.normal(size=(2,16));weights=tuple(rng.normal(size=(16,2))@basis for _ in range(4))
        p=discover_shared(weights,max_rank=4,max_error=1e-10);self.assertEqual(len(p.basis),2)
        x=rng.normal(size=(8,16));a=x
        for i,w in enumerate(weights):
            a=a@w.T
            if i+1<len(weights):a=np.maximum(a,0)
        np.testing.assert_allclose(apply_chain(p,x),a,atol=1e-9,rtol=1e-10)
        self.assertLess(p.bytes,sum(w.nbytes for w in weights))
