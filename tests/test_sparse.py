import itertools
import os
import random
import unittest
from fractions import Fraction
from axiom_gtc import Tensor, SparseTensor, contract, contract_sparse, NativeEngine, IsolatedNativeEngine


def indices(shape): return itertools.product(*(range(n) for n in shape))


def as_sparse(t):
    return SparseTensor(t.shape,((ix,x) for ix,x in zip(indices(t.shape),t.data) if x))


def cases(test,fn):
    rng=random.Random(3842)
    for _ in range(300):
        a_shape=tuple(rng.randint(1,3) for _ in range(rng.randint(0,4)))
        b_shape=[rng.randint(1,3) for _ in range(rng.randint(0,4))]
        k=rng.randint(0,min(len(a_shape),len(b_shape)))
        aa=rng.sample(range(len(a_shape)),k); ba=rng.sample(range(len(b_shape)),k)
        for i,j in zip(aa,ba): b_shape[j]=a_shape[i]
        def make(shape):
            return Tensor(shape,(Fraction(rng.choice([0,0,0,-2,-1,1,2]),rng.randint(1,3)) for _ in indices(shape)))
        a,b=make(a_shape),make(b_shape)
        test.assertEqual(fn(as_sparse(a),as_sparse(b),aa,ba),as_sparse(contract(a,b,aa,ba)))


def edge_cases(test,fn):
    # 10^15 logical elements each, no dense allocation or flattened size product.
    a=SparseTensor((100000,100000,100000),[((99999,2,7),2),((1,2,7),3)])
    b=SparseTensor((100000,100000,100000),[((7,8,2),5),((9,8,2),10)])
    want=SparseTensor((100000,100000,100000,100000),[((1,2,8,2),15),((99999,2,8,2),10)])
    test.assertEqual(fn(a,b,[2],[0],max_multiplications=2,max_output_entries=2),want)
    with test.assertRaises(ValueError): fn(a,b,[2],[0],max_multiplications=1)
    with test.assertRaises(ValueError): fn(a,b,[2],[0],max_output_entries=1)
    s=SparseTensor((2,),[((0,),1),((1,),-1)])
    t=SparseTensor((2,),[((0,),1),((1,),1)])
    test.assertEqual(fn(s,t,[0],[0]),SparseTensor((),[]))
    with test.assertRaises(ValueError): fn(s,t,[0],[0],max_output_entries=0) # transient nonzero
    test.assertEqual(fn(s,SparseTensor((2,),[]),[0],[0],max_multiplications=0,max_output_entries=0),SparseTensor((),[]))
    test.assertEqual(fn(SparseTensor((),[((),2)]),SparseTensor((),[((),3)]),[],[]),SparseTensor((),[((),6)]))
    with test.assertRaises(ValueError): fn(s,t,[0,0],[0,0])
    with test.assertRaises(ValueError): fn(s,SparseTensor((3,),[]),[0],[0])
    with test.assertRaises(ValueError): fn(SparseTensor((1,)*9,[]),SparseTensor((1,)*8,[]),[],[])
    with test.assertRaises(ValueError): fn(SparseTensor((),[((),2**4095)]),SparseTensor((),[((),2)]),[],[])


class SparseReferenceTests(unittest.TestCase):
    def test_constructor(self):
        self.assertEqual(SparseTensor((2,),[((1,),1),((0,),2)]).entries,(((0,),2),((1,),1)))
        for shape,values in [((0,),[]),((1,)*17,[]),((2,),[((2,),1)]),((2,),[((0,),0)]),((2,),[((0,),1),((0,),2)]),((2,),[((),1)]),((2,),[((False,),1)]),((2,),[((0,),True)])]:
            with self.assertRaises((ValueError,TypeError)): SparseTensor(shape,values)
    def test_dense_oracle(self): cases(self,contract_sparse)
    def test_edges(self): edge_cases(self,contract_sparse)


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class SparseNativeTests(unittest.TestCase):
    def setUp(self): self.engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
    def test_dense_oracle(self): cases(self,self.engine.contract_sparse)
    def test_edges(self): edge_cases(self,self.engine.contract_sparse)
    def test_worker(self): edge_cases(self,IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY']).contract_sparse)
