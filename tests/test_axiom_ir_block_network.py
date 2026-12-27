"""Exact and adversarial controls for the new block synthesis family."""
from random import Random
import json
from pathlib import Path
import unittest

from axiom_gtc.axiom_ir_linear_network import matrix,pack_nonlinear
from axiom_gtc.axiom_ir_block_network import block_network,search,optimize_block
from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
from test_axiom_ir_ff import replay_anf

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r2'
OLD=ROOT/'docs/evidence/axiom-ir-r1'

class TestBlockNetwork(unittest.TestCase):
    def test_exact_random_maps(self):
        rng=Random(1706)
        for n in (2,3,4,8,12,24):
            for seed in range(3):
                g=tuple(('CX',*rng.sample(range(n),2)) for _ in range(3*n*n))
                rows=matrix(g,n)
                for k in range(1,min(6,n)+1):
                    for mode in ('first','light','lookahead','random'):
                        candidate=block_network(rows,k,seed=seed,representative=mode)
                        self.assertEqual(matrix(candidate,n),rows)

    def test_known_shared_block(self):
        # The input matrix has repeated 2-bit patterns and nonzero arbitrary
        # row variables. Compare the full map, not all-zero or basis only.
        g=[('CX',0,2),('CX',1,2),('CX',0,3),('CX',1,3)]
        rows=matrix(g,4)
        p=block_network(rows,2,representative='first')
        self.assertEqual(matrix(p,4),rows)
        mutant=p[:-1]
        self.assertNotEqual(matrix(mutant,4),rows)

    def test_coordinate_relabel_does_not_add_wires(self):
        rng=Random(37);n=12;offset=12;active=[12,15,20,23]
        g=[('CX',*rng.sample(active,2)) for _ in range(44)]
        p,s=search(g,n,offset,seed=107,trials=8,permute=True)
        self.assertEqual(matrix(p,n,offset),matrix(g,n,offset))
        self.assertLessEqual(len(p),len(g))
        self.assertTrue(all(w in active for x in p for w in x[1:]))
        self.assertGreater(s['attempts'],0)

    def test_reject_malformed_and_singular(self):
        for rows,k in [([1,1],1),([0,2],1),([1,4],1),([1,2],0),([True,2],1)]:
            with self.assertRaises(ValueError):block_network(rows,k)
        for g in [[('CZ',0,1)],[('CX',0,0)],[('CX',0,12)],[('CCX',0,1,1)],[('CX',False,1)]]:
            with self.assertRaises(ValueError):optimize_block(g,12)
        with self.assertRaises(ValueError):search([],12,trials=0)

    def test_frozen_receipts(self):
        for name,n in [('gf12',12),('gf24',24)]:
            report=json.loads((FOLDER/f'{name}-block-benchmark.json').read_text())
            source=json.loads((OLD/report['source_file']).read_text())
            self.assertEqual(canonical_hash(source),report['source_canonical_sha256'])
            r=json.loads((FOLDER/report['selected_payload']).read_text())
            self.assertEqual(r['block_resynthesis']['original_sha256'],canonical_hash(source))
            self.assertEqual(r['source_tensor'],source['source_tensor'])
            replay_anf(r)
            self.assertEqual(gate_resources(r['gates'],3*n),r['resources'])
            self.assertEqual(r['resources']['ccx'],source['resources']['ccx'])
            self.assertEqual(r['resources']['scratch'],0)
            self.assertLessEqual(len(r['gates']),len(source['gates']))
            self.assertEqual(canonical_hash(r),report['selected_payload_sha256'])
            mutant={**r,'gates':r['gates'][1:]}
            with self.assertRaises(AssertionError):replay_anf(mutant)
            # Pinned selected stream, deterministic search replay.
            m=r['block_resynthesis'];tag=m['policy'];g=source['gates']
            if tag.startswith('left'):g=pack_nonlinear(g,'left')[0]
            elif tag.startswith('right'):g=pack_nonlinear(g,'right')[0]
            p,s=optimize_block(g,n,seed=m['search_seed'],trials=m['statistics']['trials_per_family'],permute=m['statistics']['permute'])
            self.assertEqual([list(x) for x in p],r['gates'])
            self.assertEqual(s,m['statistics'])

if __name__=='__main__':unittest.main()
