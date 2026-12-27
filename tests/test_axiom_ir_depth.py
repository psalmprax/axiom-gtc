"""Full layer/occurrence and independent Boolean checks for R2.1 scheduling."""
import json
from pathlib import Path
from random import Random
import unittest

from axiom_gtc.axiom_ir_depth import build_dag,dependency_height,fixed_layers,validate_layers,depth_search
from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
from test_axiom_ir_ff import replay_anf

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r2.1'
OLD=ROOT/'docs/evidence/axiom-ir-r2'

class TestDepthSchedule(unittest.TestCase):
    def test_dependency_edges_against_pair_scan(self):
        rng=Random(1706)
        for width in (4,8,12):
            gates=[tuple([op,*rng.sample(range(width),3 if op=='CCX' else 2)]) for op in [rng.choice(('CX','CCX')) for _ in range(90)]]
            g,succ,indeg,count=build_dag(gates,width)
            exact={(i,j) for i,a in enumerate(g) for j,b in enumerate(g) if i<j and (a[-1] in b[1:-1] or b[-1] in a[1:-1])}
            self.assertEqual(exact,{(i,j) for i,js in enumerate(succ) for j in js})
            self.assertEqual(len(exact),count);self.assertEqual(sum(indeg),count)
            fixed=fixed_layers(gates,width);best,s=depth_search(gates,width,seeds=(0,1))
            self.assertLessEqual(s['depth'],len(fixed))
            self.assertGreaterEqual(s['depth'],s['combined_lower_bound'])
            self.assertEqual(validate_layers(gates,s['layer_indices'],width)[0],best)
            self.assertEqual(sorted(best),sorted(g))

    def test_reject_reorder_collision_duplicates_and_omission(self):
        g=[('CX',0,1),('CCX',1,2,3),('CX',0,2)]
        for layers in (((1,),(0,),(2,)),((0,1),(2,)),((0,),(1,),(0,)),((0,),(1,)),((0,),(),(1,),(2,))):
            with self.assertRaises(ValueError):validate_layers(g,layers,4)
        # Commuting same-target operations remain serialized by physical wire;
        # order can change but cannot occupy same layer.
        g=[('CX',0,3),('CCX',1,2,3)]
        self.assertEqual(validate_layers(g,((1,),(0,)),4)[0],(g[1],g[0]))
        with self.assertRaises(ValueError):validate_layers(g,((0,1),),4)
        for bad in ([('CX',0,0)],[('CZ',0,1)],[('CCX',0,1,7)],[('CX',True,1)]):
            with self.assertRaises(ValueError):build_dag(bad,4)

    def test_exact_frozen_schedules(self):
        p=json.loads((FOLDER/'depth-portfolio.json').read_text())
        self.assertEqual(p['total_gates'],2271)
        for name,row in p['separate_fixed_gate_sources'].items():
            old=json.loads((OLD/row['source_file']).read_text())
            new=json.loads((FOLDER/row['payload_file']).read_text())
            self.assertEqual(canonical_hash(old),row['source_canonical_sha256'])
            self.assertEqual(canonical_hash(new),row['payload_canonical_sha256'])
            s=new['depth_schedule']['schedule'];width=new['resources']['width']
            self.assertEqual(new['depth_schedule']['original_sha256'],canonical_hash(old))
            self.assertEqual(new['resources'],old['resources'])
            self.assertEqual(sorted(map(tuple,old['gates'])),sorted(map(tuple,new['gates'])))
            replay_anf(new)
            layers=json.loads((FOLDER/f'{name}-layers.json').read_text())['layers']
            self.assertEqual(layers,s['layer_indices'])
            out,v=validate_layers(old['gates'],layers,width)
            self.assertEqual([list(x) for x in out],new['gates'])
            self.assertEqual(v['dependency_edges'],s['dependency_edge_count'])
            self.assertEqual(v['depth'],row['selected_depth'])
            self.assertEqual(gate_resources(out,width),row['gate_resources'])
            self.assertLess(row['selected_depth'],row['source_depth'])
            self.assertGreaterEqual(row['selected_depth'],row['lower_bounds']['combined'])
            self.assertEqual(len(s['rows']),256)
            with self.assertRaises(AssertionError):replay_anf({**new,'gates':new['gates'][1:]})

    def test_schedule_selection_replay(self):
        # Reproduce all 256 candidates for each source and assert the
        # exact selected stream, layer indices and diagnostics.
        p=json.loads((FOLDER/'depth-portfolio.json').read_text())
        for name,row in p['separate_fixed_gate_sources'].items():
            old=json.loads((OLD/row['source_file']).read_text())
            new=json.loads((FOLDER/row['payload_file']).read_text())
            out,s=depth_search(old['gates'],old['resources']['width'],seeds=range(16))
            self.assertEqual([list(x) for x in out],new['gates'])
            self.assertEqual(json.loads(json.dumps(s)),new['depth_schedule']['schedule'])

if __name__=='__main__':unittest.main()
