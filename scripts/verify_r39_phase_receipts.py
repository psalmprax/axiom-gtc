"""Reconstruct the exact selected R39 phase circuits without rerunning the search."""
import gzip,json,re,hashlib
from pathlib import Path
from axiom_gtc.r39_phase_chart import _chart_candidates,_emit,_groups
from axiom_gtc.r38_phase_portfolio import _cost
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature,fast_phase_certificate,_coefficients
from axiom_gtc.pauli_subspace_compiler import diagonal_walk
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
ROOT=Path(__file__).resolve().parents[1];PATH=ROOT/'benchmarks'
def main():
    frozen=PATH/'r38_phase_portfolio_receipt.json'
    receipt=json.loads(gzip.decompress((PATH/'r39/phase_combined_receipt.json.gz').read_bytes()))
    assert receipt['input_sha256']==hashlib.sha256(frozen.read_bytes()).hexdigest()
    raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows']
    assert len(receipt['rows'])==len(raw)==48
    cases=0
    for row,r,e in zip(receipt['rows'],raw,ext):
        assert row['name']==r['name']==e['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t']);seed=tuple(v['masks']);n=row['wires']
        p=tuple(('R',0,m,A.pi(1,4)) for m in seed);original=fast_phase_certificate(stream_phase_signature(n,p))
        for label in ('strict','best'):
            key=row[label];meta=row['options'][key];m=tuple(meta['masks']);law=restore_phase(n,p,m) if tuple(sorted(seed))!=m else p
            sig=stream_phase_signature(n,law);coeff=_coefficients(sig.phases)
            if key.endswith('r38_walk'):
                circuit=diagonal_walk(tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(coeff.items())))
            else:
                q=re.search(r'chart(\d+)-(coverage|reverse|weight)-([01])$',key)
                assert q
                length=int(q[1]);mode=q[2];rev=q[3]=='1'
                chart,c=next((chart,c) for chart,c in [((),coeff)]+list(_chart_candidates(n,coeff,64)) if len(chart)==length)
                circuit=chart+_emit(c,_groups(c,mode),rev)+chart[::-1]
            assert fast_phase_certificate(stream_phase_signature(n,circuit))==original
            assert list(_cost(n,circuit))==meta['cost']
            assert hashlib.sha256(repr(circuit).encode()).hexdigest()==meta['sha256_circuit_repr']
            if label=='strict':
                assert all(a<=b for a,b in zip(meta['cost'],row['r38_strict']))
            cases+=1
    print(f'{cases} selected actual circuits independently replayed; exact source phase, SHA, gate count and strict limits verified.')
if __name__=='__main__':main()
