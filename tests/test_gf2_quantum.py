import unittest,random
from axiom_gtc.gf2_quadratic import decompose,product,joint_decompose
from axiom_gtc.gf2_schedule import direct,schedule
def sim(g,x):
    for op,a,b,*rest in g:
        if op=='CX':
            if x>>a&1:x^=1<<b
        elif op=='CCX':
            if x>>a&1 and x>>b&1:x^=1<<rest[0]
    return x
class QuantumGF2Tests(unittest.TestCase):
    def test_rank(self):
        r=random.Random(23)
        for n in range(2,7):
            for _ in range(10):
                p={x for x in range(1<<n) if x.bit_count()<=2 and r.randrange(2)}
                terms,lin,rank=decompose(p,n)
                got=set(lin)
                for a,b in terms:got^=product(a,b)
                self.assertEqual(got,p);self.assertEqual(rank,2*len(terms))
    def test_joint(self):
        p=[{3,5,6},{3,6},{3,5}]
        t,lin,_=joint_decompose(p,3);q=[set(x) for x in lin]
        for a,b,targets in t:
            for i in targets:q[i]^=product(a,b)
        self.assertEqual(q,p)
    def test_schedule(self):
        ts=[(7,3,5),(2,6,7),(4,5,2)]
        base=direct(ts,3)
        for g in (schedule(ts,3)[0],schedule(ts,3,greedy=True,tie_seed=91)[0]):
            self.assertEqual(sum(x[0]=='CCX' for x in g),3)
            for x in range(512):self.assertEqual(sim(g,x),sim(base,x))
