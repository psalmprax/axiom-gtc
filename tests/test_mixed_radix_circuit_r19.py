import random
import unittest
from axiom_gtc.mixed_radix_circuit import (
    MixedRadixCompiler,Operation,evaluate,metrics,packed_circuit,
)
from axiom_gtc.sparse_quantum import SparseQuantum


class MixedRadixTest(unittest.TestCase):
    def test_full_signed_permutation(self):
        for a,q in [(1,3),(2,3),(4,3),(2,5),(3,7),(2,9)]:
            with self.subTest(a=a,q=q):
                c=MixedRadixCompiler(a,q,2)
                ops=(Operation("add",0,0),Operation("residue",q-1),
                     Operation("add",a,1),Operation("low_phase",a-1,1),
                     Operation("binary_phase",a),Operation("add",1,1))
                for route in ("binary","crt","adaptive"):
                    gs=c.compile(ops,route)
                    outputs=[]
                    for x in range(1<<c.base):
                        y,phase=evaluate(gs,x)
                        self.assertEqual((y,phase),c.reference(x,ops))
                        self.assertEqual(y>>c.base,0)
                        outputs.append(y)
                        self.assertEqual(evaluate(gs[::-1],y),(x,phase))
                    self.assertEqual(len(set(outputs)),len(outputs))

    def test_conversion_formula(self):
        for q in (3,5,7,9,15):
            with self.subTest(q=q):
                c=MixedRadixCompiler(3,q,1)
                gs=c.conversion()
                for x in range(1<<c.n):
                    y,phase=evaluate(gs,x)
                    expected=(x&7)|(((x*c.inv)%q)<<3) if x<c.modulus else x
                    self.assertEqual((y,phase),(expected,1))
                    self.assertEqual(evaluate(gs[::-1],y),(x,1))

    def test_adaptive_keeps_negative_control(self):
        c=MixedRadixCompiler(8,3,2)
        ops=(Operation("add",0,0),)
        b,r,a=(c.compile(ops,route) for route in ("binary","crt","adaptive"))
        self.assertEqual(c.cost(a),c.cost(b))
        self.assertLess(c.cost(b),c.cost(r))

    def test_phase_heavy_positive(self):
        c=MixedRadixCompiler(8,3,2)
        ops=tuple(o for i in range(12) for o in
                  (Operation("add",i%8,i%2),Operation("residue",i%3)))
        b,r=(c.compile(ops,k) for k in ("binary","adaptive"))
        self.assertLess(metrics(r,c.base)["toffoli_like"],metrics(b,c.base)["toffoli_like"])
        rng=random.Random(123)
        for _ in range(128):
            x=rng.randrange(1<<c.base)
            self.assertEqual(evaluate(r,x),evaluate(b,x))
            self.assertEqual(evaluate(r,x),c.reference(x,ops))

    def test_large_register_samples(self):
        c=MixedRadixCompiler(62,3,2)
        ops=(Operation("add",61,1),Operation("residue",1),Operation("add",0,0),
             Operation("low_phase",47,2),Operation("binary_phase",62))
        gs=c.compile(ops)
        rng=random.Random(123)
        for _ in range(32):
            x=rng.randrange(1<<c.base)
            self.assertEqual(evaluate(gs,x),c.reference(x,ops))

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValueError):
            MixedRadixCompiler(4,4,2)
        c=MixedRadixCompiler(4,3,2)
        for op in (Operation("bad",0),Operation("residue",3),
                   Operation("add",-1),Operation("low_phase",4,0),
                   Operation("binary_phase",6)):
            with self.assertRaises(ValueError):
                c.compile((op,))

    def test_sparse_engine_exact_and_atomic_budget(self):
        c=MixedRadixCompiler(3,3,2)
        ops=(Operation("add",0,0),Operation("residue",1),Operation("low_phase",1,2))
        seq=c.compile(ops)
        width,seq=packed_circuit(seq,c.base)
        q=SparseQuantum(width,max_support=1<<c.base,max_steps=1024)
        for i in range(c.base):q.gate("H",i)
        q.gate("S",1)
        before,h=q.amplitudes()
        expected={}
        for x,(a,b) in before.items():
            y,ph=c.reference(x,ops);expected[y]=(ph*a,ph*b)
        q.monomial_circuit((g.kind,g.wires) for g in seq)
        self.assertEqual(q.amplitudes(),(expected,h))
        self.assertEqual(q.steps,c.base+1+len(seq))
        prior=q.amplitudes(),q.steps
        with self.assertRaises(ValueError):
            q.monomial_circuit([("CCX",(0,0,1))])
        self.assertEqual((q.amplitudes(),q.steps),prior)
        with self.assertRaises(ValueError):
            q.monomial_circuit([("X",(0,))]*1024)
        self.assertEqual((q.amplitudes(),q.steps),prior)
        q.monomial_circuit((g.kind,g.wires) for g in seq[::-1])
        self.assertEqual(q.amplitudes(),(before,h))

if __name__=="__main__":
    unittest.main()
