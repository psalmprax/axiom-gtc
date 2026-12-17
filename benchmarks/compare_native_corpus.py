"""Independent coverage/identity admission for matched native corpus receipts."""
import json,sys,math
from pathlib import Path
def main():
    root=Path(sys.argv[1])
    rows={a:json.loads((root/f'corpus-{a}.jsonl').read_text()) for a in ('dense','packed','native')+tuple(a for a in ('int8','native-residual','native-residual-prefill','native-blas') if (root/('corpus-'+a+'.jsonl')).is_file())}
    keys=('dataset','dataset_revision','dataset_sha256','split','token_ids_sha256','model_revision','source_sha256','corpus_tokens','evaluated_tokens','window','stride','full_test_split')
    base=rows['dense']
    if any(any(r[k]!=base[k] for k in keys) or r['arm']!=a or not math.isfinite(r['nll']) or r['evaluated_tokens']<1 for a,r in rows.items()):raise ValueError('incompatible corpus evidence')
    print(json.dumps(dict(kind='native_corpus_comparison',identity={k:base[k] for k in keys},dense_nll=base['nll'],arms={a:dict(nll=r['nll'],nll_delta=r['nll']-base['nll'],perplexity=r['perplexity'],elapsed_seconds=r['elapsed_seconds'],peak_rss_kib=r['peak_rss_kib'],logit_projection_policy=r['logit_projection_policy']) for a,r in rows.items()},packed_native_nll_difference=rows['native']['nll']-rows['packed']['nll'],quality_admission={a:r['nll']-base['nll']<=.02 for a,r in rows.items()},residual_execution=rows.get('native-residual-prefill',{}).get('native_residual_routes'))),flush=True)
if __name__=='__main__':main()
