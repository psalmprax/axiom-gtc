"""Frozen adaptive candidate/portfolio checks, exact source and phase."""
import json
from pathlib import Path
import unittest
from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
from axiom_gtc.axiom_ir_linear_network import pack_nonlinear
from axiom_gtc.axiom_ir_block_network import optimize_block
from axiom_gtc.axiom_ir_exact_small import optimize_exact_small
from test_axiom_ir_ff import replay_anf

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r2'
OLD=ROOT/'docs/evidence/axiom-ir-r1'

class TestR2Refine(unittest.TestCase):
    def test_exact_refinement(self):
        for name,n in [('gf12',12),('gf24',24)]:
            report=json.loads((FOLDER/f'{name}-r2-final-benchmark.json').read_text())
            source=json.loads((FOLDER/report['source']).read_text())
            self.assertEqual(canonical_hash(source),report['source_sha256'])
            if 'selected_payload' not in report:
                self.assertEqual(report['best'],[len(source['gates']),None])
                continue
            r=json.loads((FOLDER/report['selected_payload']).read_text());m=r['r2_adaptive_refine']
            self.assertEqual(canonical_hash(r),report['selected_payload_sha256'])
            self.assertEqual(m['original_sha256'],canonical_hash(source))
            replay_anf(r)
            p=source['gates']
            if m['direction']!='none':p=pack_nonlinear(p,m['direction'])[0]
            g,b=optimize_block(p,n,seed=m['seed'],trials=m['trials'],permute=True)
            h,s=optimize_exact_small(g,n,max_window=12)
            self.assertEqual([list(x) for x in h],r['gates'])
            self.assertEqual(b,m['block_stats']);self.assertEqual(s,m['template_stats'])
            self.assertEqual(gate_resources(h,3*n),r['resources'])
            self.assertLess(len(h),len(source['gates']))
            self.assertEqual(r['resources']['ccx'],source['resources']['ccx'])
            self.assertEqual(r['resources']['scratch'],0)
            with self.assertRaises(AssertionError):replay_anf({**r,'gates':r['gates'][1:]})

    def test_final_portfolio_source_hashes(self):
        d=json.loads((FOLDER/'frozen-isolated-portfolio-r2.json').read_text())
        self.assertEqual(d['prior_r1_2']['gates'],2431)
        for group,folder in [('prior_r1_2',OLD),('verified_intermediate',FOLDER),('new_r2',FOLDER),('depth_alternative',FOLDER)]:
            r=d[group];resources=[]
            for item in r['kernels']:
                kernel=json.loads((folder/item['file']).read_text());self.assertEqual(canonical_hash(kernel),item['canonical_sha256'])
                self.assertEqual(kernel['resources'],item['resources']);resources.append(kernel['resources'])
            self.assertEqual(sum(r['cx'] for r in resources),r['cx'])
            self.assertEqual(sum(r['ccx'] for r in resources),141)
            self.assertEqual(r['ccx'],141)
            self.assertEqual(r['cx']+r['ccx'],r['gates'])
        self.assertLess(d['new_r2']['gates'],d['prior_r1_2']['gates'])
        self.assertEqual(d['depth_alternative']['gates'],d['new_r2']['gates']+1)
        self.assertLess(d['depth_alternative']['kernels'][0]['logical_depth'],d['new_r2']['kernels'][0]['logical_depth'])

if __name__=='__main__':unittest.main()
