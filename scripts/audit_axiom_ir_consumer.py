"""Rank actual published DQI phase/projection candidates without false admission.

Input summaries contain source-bound arithmetic receipts, not gate-complete
consumer traces. A phase-only contract is therefore never inferred from the
listed row space, physical membership, or prior pointwise witness.
"""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path


def audit(loop_root):
    root=Path(loop_root)/'docs/evidence'; hashes={}
    def read(name):
        raw=(root/name).read_bytes(); hashes[name]=hashlib.sha256(raw).hexdigest()
        return json.loads(gzip.decompress(raw) if name.endswith('.gz') else raw)
    t=read('omega-r7-trace-summary.json'); p=read('qdc-r4-projection.json.gz')
    d=read('qdc-r2-dqi-dirty-screen.json'); a=read('omega-r6-actual-tensor.json')
    s=read('omega-r11-r10-rebuild.json'); c=read('omega-r11-r10-rebuilt-clean.json')
    assert t['source_sha256']==s['source_sha256'] and s['candidate_sha256']==c['source_sha256']
    assert c['candidate_sha256']==p['source_sha256']==d['source_sha256']
    matches=[m for b in t['blocks'] for m in b['natural_matches']]
    assert len(matches)==t['natural_matches'] and len(t['blocks'])==t['actual_fields']
    histogram=collections.Counter(sum(q>=840 for q in m['wires']) for m in matches)
    rows=[]
    for block in t['blocks']:
        m={k:[r for r in block['natural_matches'] if r['kind']==k] for k in ('normalized_half0','normalized_half1')}
        if any(len(v)!=1 for v in m.values()):continue
        left,right=[v[0] for v in m.values()]
        if set(left['wires'])&set(right['wires']):raise ValueError('overlapping normalized halves')
        for omit,keep in ((left,right),(right,left)):
            scratch=[q for q in omit['wires'] if q>=840]
            if len(scratch)>=11:
                rows.append({'source_range':[block['start'],block['end']], 'source_sha256':t['source_sha256'],
                             'omitted_candidate':omit,'retained_candidate':keep,'omitted_scratch_wires':scratch,
                             'status':'BLOCKED_NO_CONSUMER_TRACE_OR_CLEAN_START_PROOF'})
    # The source offset and data/target placement of the actual GF24 fixture
    # cannot be treated as a scratch interval on the recompiled R11 source.
    return {'schema':'axiom.ff.consumer-audit/v1','receipt_sha256':hashes,
            'source_chain':[s['source_sha256'],s['candidate_sha256'],c['candidate_sha256']],
            'arithmetic_blocks':len(t['blocks']),'projection_matches':len(matches),
            'proposed_projection_scratch_wire_histogram':dict(sorted(histogram.items())),
            'width_relevant_prioritized_candidates':rows,
            'clean_state_probe_summary':t['source_boundary_screen'],
            'dirty_lifetime_probe_summary':{'tested':d['tested'],'proved':d['proved'],'status_counts':d['status_counts']},
            'actual24_fixture_target_wires':a['t'],
            'actual24_fixture_target_scratch_count':sum(q>=840 for q in a['t']),
            'fixed_data_wires':840,'required_scratch_reduction':11,
            'r11_pressure_windows':[[x['window'],x['projected']['peak']] for x in p['rows']],
            'offset_mapping_available':False,'admitted_consumer_substitutions':0,
            'whole_decoder_width_reduction':False,
            'status':'BLOCKED_SOURCE_COMPLETE_CONSUMER_TRACE_REQUIRED'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('loop_root');a=p.parse_args()
    print(json.dumps(audit(a.loop_root),indent=2))
