import itertools
import math
import random
import unittest
import numpy as np
from axiom_gtc.geometric_phase_chart import PhaseChart, ChartLimit


def dense_reference(chart,x,z):
    # Independent explicitly expanded physical state and Pauli action.
    words=[chart.offset]
    for g in chart.basis:
        words += [w^g for w in words]
    psi={w:np.exp(1j*sum(t*(-1)**((w&m).bit_count()%2)
                         for m,t in chart.terms))/math.sqrt(len(words)) for w in words}
    return (1j)**((x&z).bit_count()%4)*sum(
        psi.get(w^x,0).conjugate()*a*(-1)**((w&z).bit_count()%2) for w,a in psi.items())


class TestChart(unittest.TestCase):
    def test_dense_random(self):
        rng=random.Random(519091)
        for n in range(1,9):
            for _ in range(12):
                # Triangular independent columns, random affine offset.
                g=tuple((1<<j)|rng.randrange(1<<j) for j in range(n) if rng.random()<.8)
                c=PhaseChart(n,g,rng.randrange(1<<n),
                    tuple((rng.randrange(1<<n),rng.uniform(-1,1)) for _ in range(18)))
                for __ in range(12):
                    x,z=(rng.randrange(1<<n) for _ in range(2))
                    actual,_=c.pauli(x,z)
                    self.assertLess(abs(actual-dense_reference(c,x,z)),2e-13)
                    self.assertLess(abs(actual.imag),2e-13)
    def test_all_paulis(self):
        c=PhaseChart(4,(3,6,12),2,((1,.4),(3,-.2),(7,.5),(8,-.25),(1,-.4),(0,.7)))
        for x,z in itertools.product(range(16),repeat=2):
            self.assertLess(abs(c.pauli(x,z)[0]-dense_reference(c,x,z)),1e-14)
    def test_both_routes(self):
        # Dense parity phase family has more nullity than rank; a disjoint
        # independent column should use the opposite route.
        terms=tuple((1|(i<<1),.012*(i+1)) for i in range(16))+((32,.31),)
        c=PhaseChart(6,tuple(1<<i for i in range(6)),terms=terms)
        value,info=c.pauli(33,32)
        self.assertEqual({q["route"] for q in info["components"]},{"dual","primal"})
        self.assertLess(abs(value-dense_reference(c,33,32)),1e-14)
    def test_budget_and_zero(self):
        c=PhaseChart(8,tuple(1<<i for i in range(8)),terms=tuple((i,.1) for i in range(1,256,2)))
        with self.assertRaises(ChartLimit):
            c.pauli(1,max_work=1)
        self.assertEqual(PhaseChart(8,(2,4)).pauli(1)[0],0)
        self.assertEqual(PhaseChart(8,(1,2)).pauli(0,1)[0],0)
    def test_invalid(self):
        for args in [(2,(1,1)),(2,(4,)),(2,(1,),0,((1,float("inf")),))]:
            with self.assertRaises(ValueError):
                PhaseChart(*args)
        with self.assertRaises(ValueError):
            PhaseChart(2,(1,)).pauli(4)


class TestGradient(unittest.TestCase):
    def test_derivative_independent_dense_difference(self):
        rng=random.Random(8152)
        c=PhaseChart(5,(1,3,7,15,31),13,
            tuple((rng.randrange(1,32),rng.uniform(-1,1)) for _ in range(13)))
        h=1e-5
        for _ in range(80):
            x,z,j=rng.randrange(32),rng.randrange(32),rng.randrange(len(c.terms))
            m,t=c.terms[j]
            a=list(c.terms);b=list(c.terms);a[j]=(m,t+h);b[j]=(m,t-h)
            ref=(dense_reference(PhaseChart(5,c.basis,13,a),x,z)-
                 dense_reference(PhaseChart(5,c.basis,13,b),x,z))/(2*h)
            self.assertLess(abs(c.pauli_derivative(x,z,j)-ref),5e-10)

class TestProgram(unittest.TestCase):
    def test_gate_by_gate(self):
        rng=random.Random(92173)
        for n in range(2,8):
            for _ in range(12):
                basis=tuple(1<<j for j in range(n) if rng.random()<.8)
                offset=rng.randrange(1<<n)
                words=[offset]
                for g in basis:words += [w^g for w in words]
                state=np.zeros(1<<n,complex);state[words]=1/math.sqrt(len(words))
                ops=[]
                for __ in range(40):
                    k=rng.randrange(4)
                    if k==0:
                        q=rng.randrange(n);ops.append(("x",q))
                        state=state[np.arange(1<<n)^(1<<q)]
                    elif k==1:
                        a,b=rng.sample(range(n),2);ops.append(("cx",a,b))
                        state=state[[i^(((i>>a)&1)<<b) for i in range(1<<n)]]
                    elif k==2:
                        a,b=rng.sample(range(n),2);ops.append(("swap",a,b))
                        state=state[[i^(((i>>a^i>>b)&1)*((1<<a)|(1<<b))) for i in range(1<<n)]]
                    else:
                        m,t=rng.randrange(1<<n),rng.uniform(-1,1);ops.append(("phase",m,t))
                        state*=np.array([np.exp(1j*t*(-1)**((i&m).bit_count()%2)) for i in range(1<<n)])
                c=PhaseChart.from_program(n,basis,offset,ops)
                for __ in range(10):
                    x,z=rng.randrange(1<<n),rng.randrange(1<<n)
                    reference=(1j)**((x&z).bit_count()%4)*sum(
                        state[w^x].conjugate()*state[w]*(-1)**((w&z).bit_count()%2)
                        for w in range(1<<n))
                    self.assertLess(abs(c.pauli(x,z)[0]-reference),2e-13)
        with self.assertRaises(ValueError):
            PhaseChart.from_program(2,(1,),0,[("h",0)])

class TestPartition(unittest.TestCase):
    def test_partition_dense(self):
        rng=random.Random(274902)
        for _ in range(24):
            c=PhaseChart(7,(1,3,7,15,31,63),rng.randrange(128),
                tuple((rng.randrange(1,128),rng.uniform(-1,1)) for _ in range(25)))
            for __ in range(10):
                x,z=rng.randrange(128),rng.randrange(128)
                mask=rng.randrange(64)
                v,_=c.pauli_partitioned(x,z,mask)
                self.assertLess(abs(v-dense_reference(c,x,z)),2e-13)
        with self.assertRaises(ChartLimit):
            PhaseChart(8,tuple(1<<j for j in range(8))).pauli_partitioned(0,0,255,max_work=1)

if __name__=="__main__":
    unittest.main()
