"""Finite-space and exact whole-circuit tests for local CX templates."""
from pathlib import Path
import json
import unittest
from axiom_gtc.axiom_ir_exact_small import shortest_paths,synthesize,optimize_exact_small
from axiom_gtc.axiom_ir_linear_network import matrix,pack_nonlinear
from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
from test_axiom_ir_ff import replay_anf

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r2'

class TestExactSmall(unittest.TestCase):
    def test_complete_enumerations(self):
        for n,nmaps in [(1,1),(2,6),(3,168),(4,20160)]:
            p=shortest_paths(n);self.assertEqual(len(p),nmaps)
            for k,step in p.items():
                if step:
                    parent,a,b=step
                    rows=list(parent);rows[b]^=rows[a]
                    self.assertEqual(tuple(rows),k)
        # A true SWAP requires 3 CX in a completely enumerated GL(2,2).
        self.assertEqual(len(synthesize([('CX',7,9),('CX',9,7),('CX',7,9)])),3)

    def test_triangle_and_negative_controls(self):
        # CNOT(a,b) CNOT(b,c) CNOT(a,b) locally costs only 2 CX.
        g=[('CX',0,1),('CX',1,2),('CX',0,1)]
        p=synthesize(g);self.assertEqual(len(p),2)
        self.assertEqual(matrix(p,3),matrix(g,3))
        self.assertNotEqual(matrix(p[:-1],3),matrix(g,3))
        for bad in ([('CX',0,0)],[('CZ',0,1)],[('CX',True,1)],[('CX',0,-1)]):
            with self.assertRaises(ValueError):synthesize(bad)
        with self.assertRaises(ValueError):shortest_paths(5)
        with self.assertRaises(ValueError):optimize_exact_small([('CX',0,12)],12)

    def test_receipt_replay_and_arbitrary_target(self):
        for name,n in [('gf12',12),('gf24',24)]:
            report=json.loads((FOLDER/f'{name}-exact-small-benchmark.json').read_text())
            source=json.loads((FOLDER/report['source']).read_text())
            self.assertEqual(canonical_hash(source),report['source_sha256'])
            r=json.loads((FOLDER/report['selected_payload']).read_text())
            self.assertEqual(canonical_hash(r),report['selected_payload_sha256'])
            replay_anf(r)
            m=r['small_exact_resynthesis'];self.assertEqual(m['original_sha256'],canonical_hash(source))
            g=source['gates']
            if m['direction']!='none':g=pack_nonlinear(g,m['direction'])[0]
            p,s=optimize_exact_small(g,n,max_window=m['max_window'])
            self.assertEqual([list(x) for x in p],r['gates'])
            self.assertEqual(s,m['statistics'])
            self.assertEqual(gate_resources(p,3*n),r['resources'])
            self.assertEqual(r['resources']['ccx'],source['resources']['ccx'])
            self.assertEqual(r['resources']['scratch'],0)
            self.assertLess(len(r['gates']),len(source['gates']))
            with self.assertRaises(AssertionError):replay_anf({**r,'gates':r['gates'][1:]})

if __name__=='__main__':unittest.main()
