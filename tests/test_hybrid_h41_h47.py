import unittest,shutil
from fractions import Fraction as F
import numpy as np
from axiom_gtc.factored_activation import FactoredActivation
from axiom_gtc.compressed_graph import FactoredGraph,GraphNode,SharedProjectionProgram
from axiom_gtc.error_graph import BoundNode,certify_graph
from axiom_gtc.identity_saturation import optimize
class GraphTests(unittest.TestCase):
    def test_compressed_graph(self):
        x=FactoredActivation(((1,),(2,),(3,)),((2,3),))
        g=FactoredGraph((GraphNode('linear',0,((1,2),(3,4))),GraphNode('add',0,1),GraphNode('hadamard',1,2)),(1,2,3))
        y=g.apply(x);self.assertTrue(g.verify(x,y));self.assertEqual(len(y[2].right),1)
    @unittest.skipUnless(shutil.which('c++'),'compiler')
    def test_shared(self):
        w=np.ones((8,16),np.int8);v=w.copy();v[:,0]=2
        g=SharedProjectionProgram((w,v));self.addCleanup(g.close)
        x=np.arange(32,dtype=np.int64).reshape(2,16)
        for y,a in zip(g.apply(x),(w,v)):np.testing.assert_array_equal(y,x@a.astype(np.int64).T)
        self.assertLess(g.shared_ops,g.separate_ops)
    def test_error_bound(self):
        nodes=(BoundNode('linear',0,reference=((2,1),),approximation=((F(19,10),1),)),BoundNode('relu',1),BoundNode('hadamard',2,2),BoundNode('add',3,2))
        z=certify_graph(2,2,0,nodes);self.assertEqual(z[1].error,F(1,5))
        for x in range(-2,3):
            for y in range(-2,3):
                a=max(0,2*x+y);b=max(0,F(19,10)*x+y)
                self.assertLessEqual(abs(a*a+a-b*b-b),z[-1].error)
    def test_identity(self):
        a,b,c=('var',0),('var',1),('var',2)
        expression=('add',('mul',a,b),('mul',a,c))
        r=optimize(expression,3);self.assertTrue(r.verify(expression,3));self.assertEqual(r.optimized_cost,2)
