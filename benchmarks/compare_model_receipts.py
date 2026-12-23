"""Verify matched model receipts and select quality-constrained Pareto routes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from axiom_gtc.model_resource import ModelReceipt,select_model,select_for_mix


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--path',type=Path,required=True)
    p.add_argument('--receipts',type=Path,required=True)
    p.add_argument('--max-nll-delta',type=float,default=.005)
    p.add_argument('--min-top1',type=float,default=.98)
    p.add_argument('--max-peak-gib',type=float,default=64)
    p.add_argument('--require-corpus',action='store_true')
    p.add_argument('--workload',choices=('balanced','decode','prefill','corpus','memory'),
                   default='balanced')
    p.add_argument('--mix',nargs=3,type=int,metavar=('PREFILLS','DECODES','CORPORA'))
    p.add_argument('--memory-ms-per-gib',type=float,default=0.)
    a = p.parse_args()
    if a.mix is None and a.memory_ms_per_gib or a.mix and a.workload != 'balanced':
        p.error('supply --mix with the memory price and without a single workload')
    root, out = a.path, a.receipts
    src = json.loads((root/'source.json').read_text())
    fixture = hashlib.sha256((root/'fixture.safetensors').read_bytes()).hexdigest()
    digest = hashlib.sha256((root/'source.json').read_bytes()).hexdigest()
    corpus = None
    if a.require_corpus:
        corpus = json.loads((out/'corpus-comparison.jsonl').read_text())
        if (corpus['identity']['source_sha256'] != digest or
                corpus['identity']['model_revision'] != src['revision']):
            raise ValueError('corpus source mismatch')
    base = json.loads((out/'dense.jsonl').read_text())
    ident = (src['model'],src['revision'],src['parameters'],base['distinct_positions'],fixture)
    records = []
    excluded = {}
    optional = ('native-residual','native-residual-prefill','native-blas')
    for name in ('dense','packed','int8','native') + tuple(
            k for k in optional if (out/(k+'.jsonl')).is_file()):
        r = json.loads((out/(name+'.jsonl')).read_text())
        if (r['source_sha256'] != digest or
                (r['model'],r['revision'],r['parameters'],r['distinct_positions'],
                 r['fixture_sha256']) != ident):
            raise ValueError('receipt identity mismatch')
        if name.startswith('native'):
            expected = (name != 'native',name == 'native-residual-prefill',name == 'native-blas')
            if (r['residual_atol'] > 0,r['residual_prefill'],r['blas_prefill']) != expected:
                raise ValueError('native route mismatch')
            m = r
        else:
            if r['arm'] != name:
                raise ValueError('fixture route mismatch')
            m = r['metrics']
        peak = r['peak_rss_kib']
        elapsed = None
        delta = m['nll']-base['metrics']['nll']
        agreement = 1. if name == 'dense' else m['top1_agreement']
        if corpus is not None:
            arm = corpus['arms'].get(name)
            if (arm is None or not math.isfinite(arm['nll_delta']) or
                    arm['nll_delta'] > a.max_nll_delta or
                    not a.min_top1 <= arm['top1_agreement'] <= 1):
                excluded[name] = 'missing_or_failed_corpus_quality'
                continue
            peak = max(peak, arm['peak_rss_kib'])
            elapsed = arm['elapsed_seconds']
            delta = max(delta, arm['nll_delta'])
            agreement = min(agreement, arm['top1_agreement'])
        records.append(ModelReceipt(name,ident,m['median_prefill_ms'],m['median_decode_ms'],
                                    peak*1024,delta,agreement,corpus_seconds=elapsed))
    options = dict(max_nll_delta=a.max_nll_delta,min_top1=a.min_top1,
                   max_peak_bytes=int(a.max_peak_gib*2**30))
    if a.mix is None:
        front, report = select_model(tuple(records),workload=a.workload,**options)
    else:
        front, report = select_for_mix(tuple(records),prefills=a.mix[0],decodes=a.mix[1],
                                       corpora=a.mix[2],memory_ms_per_gib=a.memory_ms_per_gib,
                                       **options)
    report['by_workload'] = {k:select_model(tuple(records),workload=k,**options)[1]['selected']
                             for k in report['measured_costs']}
    scope = 'matched fixture plus pinned corpus subset' if corpus else 'fixed teacher-forced fixture'
    print(json.dumps(dict(kind='matched_model_pareto',frontier=[x.name for x in front],
                          **report,fixture_sha256=fixture,quality_scope=scope,
                          corpus_excluded=excluded,source_sha256=digest)),flush=True)


if __name__ == '__main__':
    main()
