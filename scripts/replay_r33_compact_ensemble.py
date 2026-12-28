"""Run shipped compact-memory hybrid expert pair at the actual entry point."""
from pathlib import Path
import argparse,gzip,json
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
from axiom_gtc.conditional_information_memory_r33 import BitplaneFMContext,CalibratedContextEnsemble
from benchmark_r33_coherent_residual import make_arm,ROOT,sha
from benchmark_r33_adaptive_dictionary import make_engine
from benchmark_r33_adaptive_coherence import make as make_coherence
from benchmark_r33_conditional_memory import prob_metrics
from benchmark_r4_hybrid_lifetime import data,blocks
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    base=ROOT/'benchmarks/coherent_residual_r33';read=lambda name:json.load(gzip.open(base/(name+'.json.gz'),'rt'));static={r['folder']:r for r in read('static')['rows']};adaptive={r['folder']:r for r in read('adaptive')['rows']};coherence={r['folder']:r for r in read('coherence')['rows']};memory=read('memory');mr=next(r for r in memory['selected_memory'] if r['mode']=='all');tx,y,mask=blocks(data()[0][2]);y=y[mask];index=BitplaneFMContext.load(base/'bitplane-256.npz');lib=ROOT/'native/continuum_phase/bin/linux-x86_64/libcontext_automaton_r33.so';rows=[]
    for panel in memory['rows']:
        folder=panel['folder'];s=static[folder];cd=s['discovery'];w={k:v.astype(float) for k,v in np.load(ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz',allow_pickle=False).items()}
        experts=[];temps=[]
        for name in ('entangled','classical1'):
            r=panel['experts'][name];source=r['source'];arm=r['arm'];path=base/'checkpoints'/source/f'{folder}-{arm}.npz';assert sha(path)==r['weight_sha256'];weights=dict(np.load(path,allow_pickle=False))
            if source=='static':m=make_arm(w,arm,cd,s['seed']);m.w=weights
            elif source=='adaptive':
                ar=next(v for v in adaptive[folder]['arms'] if v['arm']==arm);m=AnalyticTransformer(weights,make_engine(arm,ar['keys'],ar['edges']))
            elif source=='coherence':m=make_coherence(w,cd['product'],arm);m.w=weights
            else:m=AnalyticTransformer(weights)
            experts.append(m);temps.append(r['temperature'])
        record=next(v for v in panel['results'] if v['memory_id']==mr['id'] and v['experts']==['entangled','classical1'])
        ensemble=CalibratedContextEnsemble(experts,temps,index,mr['style'],mr['params'],record['gate'],lib)
        probs=np.concatenate([ensemble.predict_proba(tx[i:i+32]) for i in range(0,len(tx),32)])[mask];actual=prob_metrics(probs,y);old=record['adaptive_test'];assert abs(actual['nll']-old['nll'])<1e-10 and actual['accuracy']==old['accuracy']
        rows.append(dict(folder=folder,memory_bytes=index.nbytes,expected=old,actual=actual,nll_error=abs(actual['nll']-old['nll'])));print(folder,actual,flush=True)
    a.out.write_text(json.dumps({'scope':'shipped compact bitplane memory, actual model checkpoint pair and original calibrated gate, full held-out replay','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
