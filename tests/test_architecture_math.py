import unittest
from fractions import Fraction as Q
import numpy as np
from axiom_gtc.factored_activation import FactoredActivation
from axiom_gtc.factored_graph import execute_factored
from axiom_gtc.graph_error import propagate,verify
from axiom_gtc.cross_layer import discover_rows,SparseDense
from axiom_gtc.multi_objective import Evidence,select_pareto
class ArchitectureMath(unittest.TestCase):
    def test_graph(self):
        a=FactoredActivation(((1,),(2,)),((2,3),));w=((2,1),(1,-1))
        z,info=execute_factored((a,),(('linear',0,w),('mul',1,1),('add',2,1)),(3,))
        x=np.array(a.materialize())@np.array(w).T
        np.testing.assert_array_equal(z[0].materialize(),x*x+x);self.assertEqual(info['dense_intermediates'],0)
    def test_error(self):
        nodes=(('affine',0,(((2,),),((Q(19,10),),),(0,),(0,))),('relu',1,None),('add',2,0))
        c=propagate(3,nodes);self.assertTrue(verify(3,nodes,c));self.assertEqual(c[-1].error,Q(3,10))
        for x in range(-3,4):self.assertLessEqual(abs(max(0,2*x)-max(0,Q(19,10)*x)),c[-1].error)
    def test_dictionary(self):
        w=np.tile(np.arange(32,dtype=np.int8),(16,1));v=-w.copy();v[0]=1
        p=discover_rows((w,v));self.assertTrue(p.verify((w,v)));self.assertLess(p.logical_bytes,w.nbytes+v.nbytes)
        x=np.arange(64,dtype=np.int64).reshape(2,32);np.testing.assert_array_equal(p.apply(x,1),x@v.astype(np.int64).T)
        v[1,:]=0;v[1,2]=3;op=SparseDense(v);np.testing.assert_array_equal(op.apply(x),x@v.astype(np.int64).T)
    def test_pareto(self):
        a=Evidence('a',1,100,.1,None);b=Evidence('b',2,50,.05,1);c=Evidence('c',3,90,.1,2)
        best,front=select_pareto((a,b,c),max_bytes=100,max_error=.1);self.assertEqual(best,a);self.assertEqual(set(front),{a,b})
        best,_=select_pareto((a,b,c),max_bytes=100,max_error=.1,max_joules=1);self.assertEqual(best,b)
