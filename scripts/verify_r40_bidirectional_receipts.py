"""Reconstruct selected actual phase schedules and independent depth bounds."""
import gzip,json,hashlib
from axiom_gtc.r40_commute_phase import optimize_commutation
from axiom_gtc.r40_dynamic_phase import synthesize_dynamic_phase
from axiom_gtc.r40_exact_schedule import lower_bound
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.r38_phase_portfolio import _cost
from benchmark_r40_dynamic_phase import PATH,FROZEN,_reconstruct

def main():
    data=json.loads(gzip.decompress(FROZEN.read_bytes()))['rows'];raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows'];receipt=json.loads((PATH/'r40/bidirectional_phase_receipt.json').read_text())['rows']
    assert len(data)==len(receipt)==48;out=[]
    for x,r,e,b in zip(data,raw,ext,receipt):
        assert x['name']==r['name']==e['name']==b['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t']);seed=tuple(v['masks']);n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed);key=x['strict'];meta=x['options'][key];m=tuple(meta['masks']);law=restore_phase(n,p,m) if tuple(sorted(seed))!=m else p;base,chart=_reconstruct(n,law,key)
        assert _cost(n,base)==tuple(meta['cost']);k=b['chosen']
        if k=='r39':c=base
        else:
            if k.startswith('dynamic-'):
                d=synthesize_dynamic_phase(n,law,baseline=base,seed_chart=chart);source=d['circuit'];name=k[len('dynamic-'):]
            else:source=base;name=k[len('r39-'):]
            z=optimize_commutation(n,source,bidirectional=True);c=z['options'][name]['circuit']
        assert stream_phase_signature(n,c)==stream_phase_signature(n,base)
        assert list(_cost(n,c))==b['cost'] and hashlib.sha256(repr(c).encode()).hexdigest()==b['options'][k]['digest']
        assert all(a<=v for a,v in zip(b['cost'],b['r39']))
        lb=lower_bound(c);assert lb['lower']<=b['cost'][2]
        out.append(dict(name=x['name'],cost=b['cost'],**lb,analytic_fixed_multiset_optimum=lb['lower']==b['cost'][2]))
    (PATH/'r40/bidirectional_depth_bounds.json').write_text(json.dumps(dict(rows=out),indent=2)+'\n')
    print('Replayed',len(out),'exact selected circuits; analytic depth lower bound attained',sum(v['analytic_fixed_multiset_optimum'] for v in out),'times; total lower bound',sum(v['lower'] for v in out))
if __name__=='__main__':main()
