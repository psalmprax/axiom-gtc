"""Verify matched model receipts and select quality-constrained Pareto routes."""
import argparse,json,hashlib
from pathlib import Path
from axiom_gtc.model_resource import ModelReceipt,select_model
def main():
    p=argparse.ArgumentParser();p.add_argument('--path',required=True);p.add_argument('--receipts',required=True);p.add_argument('--max-nll-delta',type=float,default=.02);p.add_argument('--min-top1',type=float,default=.95);p.add_argument('--max-peak-gib',type=float,default=64);p.add_argument('--require-corpus',action='store_true');a=p.parse_args()
    root=Path(a.path);out=Path(a.receipts);src=json.loads((root/'source.json').read_text())
    fixture=hashlib.sha256((root/'fixture.safetensors').read_bytes()).hexdigest()
    source_digest=hashlib.sha256((root/'source.json').read_bytes()).hexdigest()
    corpus=None
    if a.require_corpus:
        corpus=json.loads((out/'corpus-comparison.jsonl').read_text())
        if corpus['identity']['source_sha256']!=source_digest or corpus['identity']['model_revision']!=src['revision']:raise ValueError('corpus source mismatch')
    base=json.loads((out/'dense.jsonl').read_text());nll=base['metrics']['nll'];records=[]
    ident=(src['model'],src['revision'],src['parameters'],base['distinct_positions'],fixture)
    excluded={}
    for name in ('dense','packed','int8','native')+tuple(a for a in ('native-residual','native-residual-prefill','native-blas') if (out/(a+'.jsonl')).is_file()):
        r=json.loads((out/(name+'.jsonl')).read_text())
        if r['source_sha256']!=source_digest:raise ValueError('policy receipt mismatch')
        if (r['model'],r['revision'],r['parameters'],r['distinct_positions'],r['fixture_sha256'])!=ident:raise ValueError('receipt identity mismatch')
        m=r if name.startswith('native') else r['metrics']
        if corpus is not None:
            arm=corpus['arms'].get(name)
            if arm is None or not __import__('math').isfinite(arm['nll_delta']) or arm['nll_delta']>a.max_nll_delta:
                excluded[name]='missing_or_failed_corpus_quality';continue
        records.append(ModelReceipt(name,ident,m['median_prefill_ms'],m['median_decode_ms'],int(r['peak_rss_kib'])*1024,m['nll']-nll,1. if name=='dense' else m['top1_agreement']))
    f,r=select_model(tuple(records),max_nll_delta=a.max_nll_delta,min_top1=a.min_top1,max_peak_bytes=int(a.max_peak_gib*2**30))
    print(json.dumps(dict(kind='matched_model_pareto',frontier=[x.name for x in f],**r,fixture_sha256=fixture,quality_scope='matched fixture plus pinned corpus subset' if corpus is not None else 'fixed teacher-forced fixture, not full corpus',corpus_excluded=excluded,source_sha256=source_digest)),flush=True)
if __name__=='__main__':main()
