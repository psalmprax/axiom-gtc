import unittest
from dataclasses import replace
from itertools import product
import numpy as np
from axiom_gtc.linear_circuit import synthesize_linear,compose_linear_chain
from axiom_gtc.tensor_portfolio import discover_tucker,discover_portfolio
from axiom_gtc.global_precision import Choice,allocate_precision
from axiom_gtc.factored_activation import FactoredActivation

class NextMathTests(unittest.TestCase):
    def test_circuit(self):
        rng=np.random.default_rng(42);w=np.zeros((32,32),np.int8)
        w[:,:16]=1;w[:,16:]=rng.integers(-2,3,(32,16),dtype=np.int8)
        c=synthesize_linear(w);self.assertTrue(c.verify(w));self.assertLess(c.operations,sum(max(0,int(np.count_nonzero(row))-1)+int(np.count_nonzero((row!=0)&(row!=1))) for row in w))
        x=rng.integers(-127,128,32).tolist();self.assertEqual(c.apply(x),tuple(map(int,w.astype(np.int64)@x)))
        bad=replace(c,outputs=(c.n,)+c.outputs[1:]);self.assertFalse(bad.verify(w))
        a=np.array([[1,2],[0,1]],np.int8);b=np.array([[1,-1],[1,1]],np.int8)
        p=compose_linear_chain([a,b]);self.assertEqual(p.apply([7,9]),tuple(map(int,b.astype(np.int64)@a.astype(np.int64)@[7,9])))
    def test_tucker(self):
        a=np.array([1,-1,2,0,1,-1,2,0],np.int8);b=np.array([0,1,1,-1,0,1,1,-1],np.int8)
        x=a[:,None,None]*a[None,:,None]*b[None,None,:]+b[:,None,None]*b[None,:,None]*a[None,None,:]
        p=discover_tucker(x,max_rank=2);self.assertIsNotNone(p);self.assertTrue(p.verify(x));self.assertEqual(p.ranks,(2,2,2))
        y=x.copy();y[0,0,0]+=1;self.assertFalse(p.verify(y));self.assertIsNone(discover_tucker(x,max_rank=1))
        z=discover_portfolio(x,max_rank=2);self.assertLess(z['logical_payload_bytes'],x.nbytes)
    def test_precision(self):
        g=[(Choice('fp32',100,0),Choice('int8',40,2),Choice('int4',20,5)),(Choice('fp32',80,0),Choice('int8',30,1),Choice('int4',15,4))]
        p,r=allocate_precision(g,5);expected=min((sum(c.bytes for c in v),sum(c.error_units for c in v)) for v in product(*g) if sum(c.error_units for c in v)<=5)
        self.assertEqual((r['bytes'],r['error_units']),expected)
    def test_activation(self):
        a=FactoredActivation(((1,2),(3,4)),((2,0,1),(1,3,2)))
        w=((1,2,3),(-1,0,1))
        np.testing.assert_array_equal(a.linear(w).materialize(),np.array(a.materialize())@np.array(w).T)
        np.testing.assert_array_equal(a.add(a).materialize(),2*np.array(a.materialize()))
