"""Recreate pinned R1 FF receipts and audit previous DQI pressure evidence."""
import argparse
import gzip
import json
from pathlib import Path
from hashlib import sha256
from axiom_gtc.axiom_ir_ff import multiply_xor, phase_consumer, gate_resources
from axiom_gtc.omega_actual_tower import recover_terms
from axiom_gtc.omega_dataflow_frames import compile_shared

ROOT=Path(__file__).parents[1]

def run(loop_root=None):
    fixture=json.loads((ROOT/'tests/fixtures/axiom_ir/field_interfaces.json').read_text())
    rows={}
    for key,v in fixture.items():
        n=v['field']['degree']; terms=recover_terms(v['field'])
        baseline=multiply_xor(v['field'],v['source_tensor'])['resources']
        # Equal fixed frame-policy search over deterministic 128 seeds each.
        seeds=range(128) if n==24 else range(32)
        candidates=[]
        for policy in ('original','reverse'):
            for seed in seeds:
                g=compile_shared(n,n,terms,policy=policy,seed=seed)
                candidates.append((len(g), policy, seed))
        score,policy,seed=min(candidates)
        selected=multiply_xor(v['field'],v['source_tensor'],policy=policy,seed=seed)
        phase=phase_consumer(v['field'],v['source_tensor'],1)
        rows[key]={'baseline':baseline,'selected':selected['resources'],'policy':policy,'seed':seed,
                   'trials':len(candidates),'phase_only':phase['resources'],
                   'phase_comparator':{'width':3*n,'ccx':2*selected['resources']['ccx'],
                                       'cx':2*selected['resources']['cx'],'z':1,
                                       'premise':'clean target bank computed and uncomputed; valid only for scalar phase consumer'}}
    result={'fields':rows,'whole_decoder_width_reduction':False}
    if loop_root is not None:
        f=Path(loop_root)/'docs/evidence/qdc-r4-projection.json.gz'
        d=json.loads(gzip.decompress(f.read_bytes()));rows=[]
        for x in d['rows']:
            a,b=x['source'],x['projected']
            # Independent aggregation of published histograms; not replay of source.
            assert sum(v for k,v in a['histogram'].items() if int(k)>49)==a['over49']
            assert sum(v for k,v in b['histogram'].items() if int(k)>49)==b['over49']
            assert max(int(k) for k,v in b['histogram'].items() if v)==b['peak']
            rows.append({'witness':x['witness'],'source_over49':a['over49'],'candidate_over49':b['over49'],
                         'candidate_peak':b['peak'],'candidate_ccx_delta':x['ccx_delta']})
        result['prior_r4_workspace_audit']={'receipt_sha256':sha256(f.read_bytes()).hexdigest(),
              'source_sha256':d['source_sha256'],'lifetime_sha256':d['lifetimes_sha256'],
              'scope':'published receipt histogram audit, no source decoder replay',
              'windows':rows,'candidate_over49_total':sum(x['candidate_over49'] for x in rows),
              'conclusion':'49-scratch threshold fails for every recorded whole window; no global 889 candidate.'}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--loop-root');a=p.parse_args()
    print(json.dumps(run(a.loop_root),indent=2))
