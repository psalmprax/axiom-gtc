"""Fresh finite probe games, pure and mixed strategies with dual checks."""
import argparse,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.arithmetic_quantum_probe import build_game,solve_probe_game,play_mixed

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);v=a.parse_args();rows=[]
    for n in (7,8,11,12):
        game=build_game(n,.04);game['mixed']=solve_probe_game(game)
        rng=np.random.default_rng(952601+n);hidden=np.tile(np.arange(len(game['labels'])),2);rng.shuffle(hidden)
        samples=rng.random((len(hidden),40));polu=rng.random(samples.shape);results={}
        for policy in ('fixed','information','minimax','weighted-risk','mixed-game','hybrid-game'):
            start=time.perf_counter();runs=[play_mixed(game,int(h),policy,u,w) for h,u,w in zip(hidden,samples,polu)]
            q=dict(trials=len(runs),final_accuracy=sum(x['correct'] for x in runs)/len(runs),
                confident=sum(x['confident_step'] is not None for x in runs),
                incorrect_confident=sum(x['confident_correct'] is False for x in runs),
                median_capped_shots=float(statistics.median(40 if x['confident_step'] is None else x['confident_step'] for x in runs)),
                mean_final_entropy=float(np.mean([x['final_entropy'] for x in runs])),seconds=time.perf_counter()-start)
            results[policy]=q;print(n,policy,q,flush=True)
        mix=game['mixed'];rows.append(dict(dimension=n,classes=len(game['labels']),pure_value=mix['pure_value'],
            mixed_lower=mix['lower'],mixed_upper=mix['upper'],active_probes=int(np.count_nonzero(mix['strategy']>1e-10)),
            strategy=mix['strategy'].tolist(),dual=mix['dual'].tolist(),results=results))
        v.out.write_text(json.dumps(dict(scope="fresh outcome seeds; finite Hellinger zero-sum mixed probe allocation with numerical primal/dual certificate",rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
