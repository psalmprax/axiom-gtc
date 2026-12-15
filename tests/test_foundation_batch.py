import os
import random
import unittest
from fractions import Fraction
from axiom_gtc import (NativeEngine, IsolatedNativeEngine, Tensor, SparseTensor, contract,
                       adaptive_contract, as_dense, verify_smith, refine_padic,
                       mean_width_bounds, rational_product_formula, integer_dot)


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class FoundationBatchTests(unittest.TestCase):
    def setUp(self):
        self.engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])

    def test_adaptive_native_and_dense_oracle(self):
        rng=random.Random(301)
        for _ in range(120):
            a=Tensor((3,4),[rng.choice([0,0,-1,2]) for _ in range(12)])
            b=Tensor((4,2),[rng.choice([0,0,-2,3]) for _ in range(8)])
            result,plan=adaptive_contract(self.engine,a,b,[1],[0])
            self.assertEqual(as_dense(result),contract(a,b,[1],[0]))
            self.assertLessEqual(plan.sparse_products,plan.dense_products)
        a=Tensor((2,),[2,3]); b=Tensor((2,),[5,7])
        result,plan=adaptive_contract(self.engine,a,b,[0],[0])
        self.assertEqual(plan.backend,'dense');self.assertEqual(result.entries,(((),31),))
        a=SparseTensor((100000,100000),[((1,1),2)])
        result,plan=adaptive_contract(self.engine,a,a,[1],[0],max_multiplications=1)
        self.assertEqual(plan.backend,'sparse');self.assertEqual(result.entries,(((1,1),4),))
        with self.assertRaises(ValueError): adaptive_contract(self.engine,a,a,[1],[0],max_multiplications=0)

    def test_smith_certificate_and_corruption(self):
        a=[[6,0],[0,10]]; d,u,v=self.engine.smith_form(a)
        self.assertTrue(verify_smith(a,(d,u,v)))
        self.assertFalse(verify_smith(a,(((2,0),(0,31)),u,v)))
        self.assertFalse(verify_smith(a,(d,((2,0),(0,1)),v)))
        with self.assertRaises(ValueError): verify_smith(a,(d,u,v),max_operations=0)

    def test_refinement_and_product_formula(self):
        x=Fraction(5,12); p=3
        b=refine_padic(self.engine,x,p,2)
        self.assertEqual(refine_padic(self.engine,x,p,8,b),self.engine.padic_ball(x,p,8))
        with self.assertRaises(ValueError): refine_padic(self.engine,x+1,p,8,b)
        with self.assertRaises(ValueError): refine_padic(self.engine,x,p,1,b)
        self.assertTrue(rational_product_formula(self.engine,x,[2,3,5]))
        with self.assertRaises(ValueError): rational_product_formula(self.engine,x,[2,3])
        with self.assertRaises(ValueError): rational_product_formula(self.engine,x,[2,2,3,5])

    def test_geometry_bounds_native_reference_and_box(self):
        rng=random.Random(95)
        for d in range(1,17):
            pts=[tuple(rng.randrange(-4,5) for _ in range(d)) for _ in range(7)]
            self.assertEqual(self.engine.mean_width_bounds(pts),mean_width_bounds(pts))
        self.assertEqual(self.engine.mean_width_bounds([(0,0,0),(4,0,0)]),(2,2))
        self.assertEqual(self.engine.mean_width_bounds([(0,0,0),(2,2,2)]),(1,3))
        self.assertEqual(self.engine.mean_width_bounds([(4,5)]),(0,0))
        for invalid in ([],[()],[(1,2),(3,)],[(True,)]):
            with self.assertRaises((ValueError,TypeError)): self.engine.mean_width_bounds(invalid)

    def test_domain_selection_and_reconstruction(self):
        a=(2**320,-2**321,7); b=(2**319,2**318,-5)
        expected=sum(x*y for x,y in zip(a,b))
        for domain in ('auto','direct','modular'):
            value,plan=integer_dot(self.engine,a,b,domain=domain)
            self.assertEqual(value,expected)
            if domain=='auto': self.assertEqual(plan.domain,'modular')
        self.assertEqual(integer_dot(self.engine,[1,2],[3,4])[0],11)
        self.assertEqual(integer_dot(self.engine,a,b,max_multiplications=3)[1].domain,'direct')
        with self.assertRaises(ValueError): integer_dot(self.engine,a,b,max_multiplications=1)

    @unittest.skipUnless(os.sys.platform.startswith('linux'),'Linux required')
    def test_worker_geometry(self):
        engine=IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        self.assertEqual(engine.mean_width_bounds([(0,0,0),(2,0,0)]),(1,1))

    def test_binary_batch_no_decimal_input(self):
        from array import array
        from axiom_gtc import NativeInputLimit
        a=array('q',[-2**63,-2**63,2,3]); b=array('q',[-2**63,-2**63,4,5])
        self.assertEqual(self.engine.dot_i64_batch(a,b,2),(2**127,23))
        self.assertEqual(list(a),[-2**63,-2**63,2,3])
        small=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'],max_input_bytes=63)
        with self.assertRaises(NativeInputLimit): small.dot_i64_batch(a,b,2)
        for bad in (array('d',[1]*4),memoryview(a)[::2],memoryview(a).toreadonly()):
            with self.assertRaises(ValueError): self.engine.dot_i64_batch(bad,b,2)
        with self.assertRaises(ValueError): self.engine.dot_i64_batch(a,b,3)
        unaligned=memoryview(bytearray(33))[1:].cast('q')
        with self.assertRaises(ValueError): self.engine.dot_i64_batch(unaligned,b,2)
