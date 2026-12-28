import random
import unittest
from axiom_gtc.mixed_radix_circuit import MixedRadixCompiler,Operation,evaluate
from axiom_gtc.mixed_radix_portfolio import normalize_operations,affine_signed_synthesis,compile_semantic_portfolio


class SemanticPortfolioTest(unittest.TestCase):
    def assert_program(self,c,ops,gs):
        for x in range(1<<c.base):
            y,ph=evaluate(gs,x)
            self.assertEqual((y,ph),c.reference(x,ops))
            self.assertEqual(y>>c.base,0)
            self.assertEqual(evaluate(gs[::-1],y),(x,ph))

    def test_strict_counterexample(self):
        for q in (3,5,7,9):
            c=MixedRadixCompiler(3,q,2)
            ops=(Operation("add",3,1),)*q
            self.assertEqual(normalize_operations(c,ops),())
            ans=compile_semantic_portfolio(c,ops)
            self.assertEqual(ans.gates,())
            self.assert_program(c,ops,ans.gates)
        c=MixedRadixCompiler(3,3,2)
        ops=(Operation("add",3,0),)*3
        self.assertGreater(len(c.compile(ops,"adaptive")),0)

    def test_random_shift_runs_and_barriers(self):
        r=random.Random(277)
        for q in (3,5,7,9):
            for seed in range(4):
                c=MixedRadixCompiler(2,q,2)
                ops=[]
                for i in range(12):
                    ops.append(Operation("add",r.randrange(7),r.randrange(2)))
                    if i%4==0:
                        ops.extend([Operation("residue",r.randrange(q))]*2)
                    if i%7==0:
                        ops.append(Operation("binary_phase",r.randrange(c.n)))
                norm=normalize_operations(c,ops)
                for allow in (False,True):
                    p=compile_semantic_portfolio(c,ops,allow_crt=allow)
                    self.assert_program(c,ops,p.gates)
                    self.assertLessEqual(c.cost(p.gates),c.cost(c.compile(norm,"binary")))

    def test_affine_phase(self):
        c=MixedRadixCompiler(3,3,2)
        ops=(Operation("residue",1),Operation("binary_phase",4),
             Operation("low_phase",2,2),Operation("residue",0))
        gs=affine_signed_synthesis(c,ops)
        self.assertIsNotNone(gs)
        self.assert_program(c,ops,gs)

    def test_nonaffine_and_width_rejection(self):
        c=MixedRadixCompiler(3,3,2)
        self.assertIsNone(affine_signed_synthesis(c,(Operation("add",0,0),)))
        self.assertIsNone(affine_signed_synthesis(MixedRadixCompiler(10,3,2),()))
        with self.assertRaises(ValueError):
            affine_signed_synthesis(c,(),cap=100)

    def test_affine_identity_binary_phase(self):
        c=MixedRadixCompiler(2,3,1)
        ops=(Operation("binary_phase",1),Operation("binary_phase",2))
        gs=affine_signed_synthesis(c,ops)
        self.assertIsNotNone(gs)
        self.assertLessEqual(len(gs),2)
        self.assert_program(c,ops,gs)

    def test_malformed_cannot_be_cancelled(self):
        c=MixedRadixCompiler(3,3,2)
        for op in (Operation("add",-1),Operation("add",1,2),Operation("residue",3),
                   Operation("low_phase",3,0),Operation("binary_phase",c.n),Operation("mistake",0)):
            with self.assertRaises(ValueError):
                normalize_operations(c,(op,op))

if __name__=="__main__":
    unittest.main()
