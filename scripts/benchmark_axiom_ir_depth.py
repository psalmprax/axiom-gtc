"""Frozen exact R2 gate portfolios, bounded scheduling-only R2.1 panel."""
import json
from pathlib import Path
from axiom_gtc.axiom_ir_depth import depth_search,validate_layers
from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r2'
OUT=ROOT/'docs/evidence/axiom-ir-r2.1'
INPUTS={'gf12-cost':'gf12-r2-final-mul.json','gf12-depth':'gf12-exact-small-mul.json','gf24-cost':'gf24-r2-final-mul.json'}

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    records={}
    for name,file in INPUTS.items():
        r=json.loads((FOLDER/file).read_text());width=r['resources']['width']
        # Prespecified candidate count 16 seeds * 8 policies * 2 directions.
        # This is schedule selection, not a held-out workload robustness test.
        g,s=depth_search(r['gates'],width,seeds=range(16))
        gate_res=gate_resources(g,width)
        if gate_res!=r['resources']:raise ValueError('resource mismatch')
        v={**r,'gates':g,'resources':gate_res,
           'depth_schedule':{'original_payload':file,'original_sha256':canonical_hash(r),'schedule':s}}
        f=f'{name}-depth-mul.json';(OUT/f).write_text(json.dumps(v,separators=(',',':'))+'\n')
        encoding={'layers':s['layer_indices'],'gate_order':'each layer in stored order; concurrent only if wire-disjoint'}
        (OUT/f'{name}-layers.json').write_text(json.dumps(encoding,separators=(',',':'))+'\n')
        # Independent validator reconstructs DAG from source and verifies all
        # occurrence IDs, pair edges and physical wire disjointness.
        h,z=validate_layers(r['gates'],s['layer_indices'],width)
        if h!=tuple(g):raise ValueError('ordered gate mismatch')
        records[name]={'source_file':file,'source_canonical_sha256':canonical_hash(r),
                       'payload_file':f,'payload_canonical_sha256':canonical_hash(v),'gate_resources':gate_res,
                       'source_depth':s['source_depth'],'selected_depth':s['depth'],'selection':[s['direction'],s['policy'],s['seed']],
                       'lower_bounds':{'dependency_chain':s['critical_path_lower_bound'],'wire_load':s['wire_load_lower_bound'],'combined':s['combined_lower_bound']},
                       'dependency_edges':s['dependency_edge_count'],'candidate_count':len(s['rows']),'ccx_bearing_layers':sum(any(r['gates'][i][0]=='CCX' for i in layer) for layer in s['layer_indices'])}
        print(name,records[name],flush=True)
    info={'schema':'axiom.ff.depth-portfolio/v1',
          'scope':'fixed all-to-all logical unit-duration layers; no physical routing/gate duration/decoder latency claim; gates and arithmetic unchanged',
          'row_schema':['seed','direction','policy','depth'],
          'separate_fixed_gate_sources':records,
          'selection':'one sequential independent invocation of GF12 cost and GF24 cost; depth sum arithmetic only',
          'prior_depth_sum':records['gf12-cost']['source_depth']+records['gf24-cost']['source_depth'],
          'selected_depth_sum':records['gf12-cost']['selected_depth']+records['gf24-cost']['selected_depth'],
          'total_gates':sum(records[n]['gate_resources']['cx']+records[n]['gate_resources']['ccx'] for n in ('gf12-cost','gf24-cost'))}
    (OUT/'depth-portfolio.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':run()
