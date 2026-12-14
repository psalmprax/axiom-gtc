import os
import random
import unittest
from fractions import Fraction
from itertools import product
from math import prod
from axiom_gtc import NativeEngine, Tensor, contract, matmul


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])

    def test_differential_contraction(self):
        rng=random.Random(437)
        for _ in range(300):
            ar,br=rng.randrange(5),rng.randrange(5)
            k=rng.randrange(min(ar,br)+1)
            aa=rng.sample(range(ar),k); ba=rng.sample(range(br),k)
            a=[rng.randrange(1,4) for _ in range(ar)]; b=[rng.randrange(1,4) for _ in range(br)]
            for i,j in zip(aa,ba): b[j]=a[i]
            def tensor(s): return Tensor(s,[Fraction(rng.randrange(-8,9),rng.randrange(1,8)) for _ in range(prod(s))])
            x,y=tensor(a),tensor(b)
            self.assertEqual(self.engine.contract(x,y,aa,ba),contract(x,y,aa,ba))

    def test_matrix(self):
        for m,k,n in product(range(1,5),repeat=3):
            a=[[Fraction(i-j,3) for j in range(k)] for i in range(m)]
            b=[[Fraction(i+j,5) for j in range(n)] for i in range(k)]
            self.assertEqual(self.engine.matmul(a,b),matmul(a,b))

    def test_negative_controls(self):
        a=Tensor((2,),[1,2]); b=Tensor((2,),[3,4])
        for aa,ba in [([0,0],[0,0]),([-1],[0]),([True],[0]),([0],[])]:
            with self.assertRaises(ValueError): self.engine.contract(a,b,aa,ba)
        with self.assertRaises(ValueError): self.engine.contract(a,b,[0],[0],max_multiplications=1)
        with self.assertRaises(ValueError): self.engine.contract(Tensor((),[2**4095]),Tensor((),[2]),[],[])
        with self.assertRaises(ValueError): self.engine.contract(Tensor((400,),range(400)),Tensor((400,),range(400)),[],[])
        with self.assertRaises(ValueError): self.engine.contract(a,Tensor((3,),[1,2,3]),[0],[0])
        with self.assertRaises(ValueError): self.engine.contract(a,b,[0],[0],max_multiplications=-1)
        self.assertEqual(self.engine.contract(a,b,[0],[0]).data,(11,))

    def test_no_fallback(self):
        with self.assertRaises(FileNotFoundError): NativeEngine('/nonexistent/gtc.so')

    def test_native_chain_plans(self):
        from axiom_gtc import chain_plan
        for d in product(range(1,4),repeat=5):
            self.assertEqual(self.engine.chain_plan(d),chain_plan(d))
            for cap in (2,4,9):
                try:
                    expected=chain_plan(d,max_intermediate_entries=cap)
                except ValueError:
                    with self.assertRaises(ValueError):
                        self.engine.chain_plan(d,max_intermediate_entries=cap)
                else:
                    self.assertEqual(self.engine.chain_plan(d,max_intermediate_entries=cap),expected)
        for d in ([1]*129,[100000]*129):
            self.assertEqual(self.engine.chain_plan(d),chain_plan(d))

    def test_native_chain_execution(self):
        from axiom_gtc import execute_chain
        rng=random.Random(67)
        for _ in range(50):
            d=[rng.randrange(1,5) for _ in range(5)]
            matrices=[[[Fraction(rng.randrange(-4,5),rng.randrange(1,5)) for _ in range(n)] for _ in range(m)] for m,n in zip(d,d[1:])]
            self.assertEqual(self.engine.execute_chain(matrices),execute_chain(matrices))
        with self.assertRaises(ValueError): self.engine.execute_chain([[[1,2]],[[1],[2]]],max_multiplications=1)

    def test_native_padic(self):
        from axiom_gtc import valuation,padic_abs
        for p,a,b in product((2,3,5,7,2147483647),range(-8,9),range(1,8)):
            x=Fraction(a,b)
            self.assertEqual(self.engine.padic_abs(x,p),padic_abs(x,p))
            if x:
                self.assertEqual(self.engine.valuation(x,p),valuation(x,p))
        for x in (2**4095,Fraction(1,2**4095)):
            self.assertEqual(self.engine.valuation(x,2),valuation(x,2))
            self.assertEqual(self.engine.padic_abs(x,2),padic_abs(x,2))
        with self.assertRaises(ValueError): self.engine.valuation(0,2)
        for p in (4,1,2**32+2,2147483645):
            with self.assertRaises(ValueError): self.engine.padic_abs(1,p)
        with self.assertRaises(TypeError): self.engine.padic_abs(1,True)

    def test_native_crt(self):
        from axiom_gtc import crt,crt_recover
        for a,b in product(range(-7,8),repeat=2):
            self.assertEqual(self.engine.crt([a,b],[3,5]),crt([a,b],[3,5]))
        for x in range(-60,61):
            self.assertEqual(self.engine.crt_recover([x%3,x%5],[3,5],x-7,x+7),crt_recover([x%3,x%5],[3,5],x-7,x+7))
        for mod in ([3,3],[1,2],[0,2],[2**4095,3]):
            with self.assertRaises(ValueError): self.engine.crt([1,1],mod)
        for lo,hi in ((3,2),(3,4),(0,30)):
            with self.assertRaises(ValueError): self.engine.crt_recover([2,2],[3,5],lo,hi)
        self.assertEqual(self.engine.crt([2**4095,-2**4095],[17,19]),crt([2**4095,-2**4095],[17,19]))

    def test_native_rank(self):
        from axiom_gtc import finite_field_rank
        for p,a,b,c,d in product((2,3,5,7),range(-1,3),range(-1,3),range(-1,3),range(-1,3)):
            matrix=[[a,b],[c,d]]
            self.assertEqual(self.engine.finite_field_rank(matrix,p),finite_field_rank(matrix,p))
        rng=random.Random(734)
        for _ in range(100):
            m,n=rng.randrange(1,9),rng.randrange(1,9)
            matrix=[[rng.randrange(-2**80,2**80) for _ in range(n)] for _ in range(m)]
            self.assertEqual(self.engine.finite_field_rank(matrix,2147483647),finite_field_rank(matrix,2147483647))
        with self.assertRaises(ValueError): self.engine.finite_field_rank([[1]],4)
        with self.assertRaises(ValueError): self.engine.finite_field_rank([[1]],2,max_operations=1)
        with self.assertRaises(TypeError): self.engine.finite_field_rank([[Fraction(1,2)]],2)

    def test_native_smith(self):
        from axiom_gtc import smith_invariants
        for a,b,c,d in product(range(-2,3),repeat=4):
            mat=[[a,b],[c,d]]
            self.assertEqual(self.engine.smith_invariants(mat),smith_invariants(mat))
        rng=random.Random(3107)
        for _ in range(150):
            m,n=rng.randrange(1,5),rng.randrange(1,5)
            mat=[[rng.randrange(-20,21) for _ in range(n)] for _ in range(m)]
            self.assertEqual(self.engine.smith_invariants(mat),smith_invariants(mat))
        with self.assertRaises(ValueError): self.engine.smith_invariants([[1]],max_minor_work=0)
        with self.assertRaises(ValueError): self.engine.smith_invariants([[2**4095,0],[0,2**4095]])

    def test_native_geometry(self):
        from axiom_gtc import planar_cost_interval,planar_shared_bit_cost
        rng=random.Random(117)
        for d in (1,2,3,6,7,128,1009,2**64-1):
            for precision in (1,40,64,128):
                for pts in ([(0,0)],[(0,0),(3,0),(0,4)],[(0,0),(1,1)],[(0,0),(Fraction(1,2**70),0)],[(Fraction(rng.randrange(-10,11),rng.randrange(1,6)),Fraction(rng.randrange(-10,11),rng.randrange(1,6))) for _ in range(8)]):
                    self.assertEqual(self.engine.planar_cost_interval(pts,d,precision=precision),planar_cost_interval(pts,d,precision=precision))
        self.assertEqual(self.engine.planar_shared_bit_cost([(0,0),(3,0),(0,4)]),6)
        self.assertEqual(self.engine.planar_shared_bit_cost([(0.,0.),(.25,.5)]),planar_shared_bit_cost([(0.,0.),(.25,.5)]))
        with self.assertRaises(ArithmeticError): self.engine.planar_shared_bit_cost([(0,0),(Fraction(1,2**70),0)])
        for pts in ([],[(float('nan'),0)],[(True,1)]):
            with self.assertRaises(ValueError): self.engine.planar_cost_interval(pts)
        with self.assertRaises(ValueError): self.engine.planar_cost_interval([(0,0)],2**64)

    def test_native_concurrency(self):
        from concurrent.futures import ThreadPoolExecutor
        def compute(i):
            a=Tensor((2,),[Fraction(i,3),2]); b=Tensor((2,),[3,4])
            self.assertEqual(self.engine.contract(a,b,[0],[0]).data,(i+8,))
            self.assertEqual(self.engine.crt([i%3,i%5],[3,5]),(i%15,15))
            self.assertEqual(self.engine.finite_field_rank([[1,0],[0,i]],3),1+int(i%3!=0))
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(compute,range(256)))

    def test_isolated_native_contract(self):
        import sys
        from axiom_gtc import IsolatedNativeEngine
        if not sys.platform.startswith('linux'): self.skipTest('Linux only')
        e=IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        a=Tensor((2,),[Fraction(1,2),2]);b=Tensor((2,),[4,3])
        self.assertEqual(e.contract(a,b,[0],[0]),contract(a,b,[0],[0]))
        self.assertEqual(e.matmul([[1,2],[3,4]],[[5,6],[7,8]]),[[19,22],[43,50]])
        with self.assertRaises(ValueError): e.contract(a,b,[0],[0],max_multiplications=1)
        with self.assertRaises(ValueError): e.contract(a,b,[0],[])

    def test_isolated_worker_limits(self):
        import sys
        from axiom_gtc import IsolatedNativeEngine,NativeWorkerError
        if not sys.platform.startswith('linux'): self.skipTest('Linux only')
        lib=os.environ['GTC_NATIVE_LIBRARY']
        a=Tensor((),[1]);b=Tensor((),[2])
        e=IsolatedNativeEngine(lib,wall_seconds=0.000001)
        with self.assertRaises(NativeWorkerError): e.contract(a,b,[],[])
        e=IsolatedNativeEngine(lib,transfer_bytes=128)
        with self.assertRaises(ValueError): e.contract(Tensor((),[2**500]),b,[],[])
        with self.assertRaises(NativeWorkerError): e.contract(Tensor((10,),[1]*10),Tensor((10,),[1]*10),[],[])
        for kwargs in ({'memory_bytes':1},{'cpu_seconds':0},{'wall_seconds':float('nan')},{'transfer_bytes':127}):
            with self.assertRaises(ValueError): IsolatedNativeEngine(lib,**kwargs)
