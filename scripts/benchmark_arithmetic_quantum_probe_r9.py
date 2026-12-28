"""Fresh finite quantum discrimination, matched allowed probes and shots."""
import argparse,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.arithmetic_quantum_probe import build_game,play

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);v=a.parse_args()
    rows=[]
    for n in (7,8,11,12):
        game=build_game(n,.04);rng=np.random.default_rng(952001+n)
        hidden=np.tile(np.arange(len(game['labels'])),2);rng.shuffle(hidden)
        samples=rng.random((len(hidden),40));results={}
        for policy in ('fixed','information','minimax','weighted-risk'):
            start=time.perf_counter();runs=[play(game,int(h),policy,u) for h,u in zip(hidden,samples)]
            seconds=time.perf_counter()-start
            # A common maximum of 40 shots. First confidence can be wrong,
            # and is separately counted; never drop failed runs.
            q=dict(trials=len(runs),final_accuracy=sum(x['correct'] for x in runs)/len(runs),
                confident=sum(x['confident_step'] is not None for x in runs),
                incorrect_confident=sum(x['confident_correct'] is False for x in runs),
                median_capped_shots=float(statistics.median(40 if x['confident_step'] is None else x['confident_step'] for x in runs)),
                mean_final_entropy=float(np.mean([x['final_entropy'] for x in runs])),seconds=seconds)
            results[policy]=q;print(n,policy,q,flush=True)
        rows.append(dict(dimension=n,raw_hypotheses=64,identifiable_classes=len(game['labels']),
            equivalence_groups=[g for g in game['equivalence_groups'] if len(g)>1],
            noise=game['noise'],experiments=len(game['experiments']),independent_max_error=game['independent_max_error'],results=results))
        v.out.write_text(json.dumps(dict(scope="finite synthetic quantum discrimination; number-theoretic phase family, information gain and adversarial measurement planning",rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
