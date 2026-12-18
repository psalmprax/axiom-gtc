"""Match position-by-position predictions and resource measurements."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np


def compare(root, model=None):
    names = ('dense', 'packed', 'native') + tuple(
        a for a in ('int8','native-residual','native-residual-prefill','native-blas',
                    'native-windows','dense-windows')
        if (root / f'corpus-{a}.jsonl').is_file())
    keys = ('dataset','dataset_revision','dataset_sha256','split','token_ids_sha256',
            'model_revision','source_sha256','corpus_tokens','evaluated_tokens',
            'window','stride','full_test_split','threads')
    rows = {a: json.loads((root / f'corpus-{a}.jsonl').read_text()) for a in names}
    base = rows['dense']
    arms = {}
    references = {}
    if 'native-windows' in rows and 'dense-windows' not in rows:
        raise ValueError('missing dense window baseline')
    names = sorted(names, key=lambda a: not a.startswith('dense'))
    for a in names:
        r = rows[a]
        if (any(r[k] != base[k] for k in keys) or r['arm'] != a
                or not math.isfinite(r['nll']) or not 1 <= r['evaluated_tokens'] <= 999999
                or not math.isfinite(r['elapsed_seconds']) or r['elapsed_seconds'] <= 0
                or type(r['peak_rss_kib']) is not int or r['peak_rss_kib'] <= 0):
            raise ValueError('incompatible corpus evidence')
        if model is None:
            raise ValueError("prediction directory required")
        data = (model / f'predictions-{a}.bin').read_bytes()
        if (len(data) != 4*r['evaluated_tokens'] or
                hashlib.sha256(data).hexdigest() != r['prediction_sha256']):
            raise ValueError('prediction identity')
        pred = np.frombuffer(data, dtype='<i4')
        if a in ('dense','dense-windows'):
            references[a] = pred
        matched = 'dense-windows' if a.endswith('-windows') else 'dense'
        baseline = rows[matched]
        ref = references[matched]
        if baseline['batch_size'] != r['batch_size']:
            raise ValueError('unmatched batch size')
        agreement = float(np.mean(pred == ref))
        delta = r['nll']-baseline['nll']
        speed = baseline['elapsed_seconds']/r['elapsed_seconds']
        arms[a] = dict(baseline=matched,nll=r['nll'], nll_delta=delta, top1_agreement=agreement,
                       perplexity=r['perplexity'], elapsed_seconds=r['elapsed_seconds'],
                       peak_rss_kib=r['peak_rss_kib'], batch_size=r['batch_size'],
                       logit_projection_policy=r['logit_projection_policy'],
                       matched_dense_speedup=speed,
                       passes_corpus_targets=delta <= .005 and agreement >= .98 and speed >= 1.25)
    # Corpus-only routes do not inherit fixture measurements from other kernels.
    eligible = [a for a,r in arms.items() if r['nll_delta'] <= .005
                and r['top1_agreement'] >= .98]
    fastest = min(eligible, key=lambda a:(arms[a]['elapsed_seconds'],arms[a]['peak_rss_kib'],a))
    return dict(corpus_only_selection=fastest,kind='native_corpus_comparison' , identity={k:base[k] for k in keys},
                dense_nll=base['nll'], arms=arms,
                packed_native_nll_difference=rows['native']['nll']-rows['packed']['nll'],
                quality_admission={a:r['nll_delta'] <= .005 and r['top1_agreement'] >= .98
                                   for a,r in arms.items()},
                residual_execution=rows.get('native-residual-prefill',{}).get('native_residual_routes'))


if __name__ == '__main__':
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('build/native-model')),allow_nan=False))
