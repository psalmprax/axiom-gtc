"""Exact shared-product runtime evaluation on trained phase checkpoints."""
import argparse,json,random,statistics,time
from pathlib import Path
import numpy as np
import torch
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.continuum_phase_features import OBS,WIDE_OBS
from axiom_gtc.continuum_phase_torch import full_model
from benchmark_continuum_full_training import LIB,incoming,evaluate,tensors
from benchmark_r4_hybrid_lifetime import data

def timed(fn):
    t=time.perf_counter();v=fn();return v,time.perf_counter()-t

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts,bounds=data();d=tensors(parts[2]);rng=np.random.default_rng(81575);order=random.Random(2741)
    src=Path(args.weights);receipt=json.loads((src/'full-training-receipt.json').read_text())
    rows=[]
    for panel in receipt['rows']:
        for arm in panel['arms']:
            if arm['arm'] not in ('phase','wide-phase'):continue
            mode=arm['mode'];obs=tuple(tuple(x) for x in arm['observables'])
            model=full_model(mode,library=LIB,observables=obs);model.load_state_dict(incoming(src/arm['weights_file']))
            model.eval();engine=model.block2.ffn.circuit.engine;trie=engine.plan
            dag=PhaseProductDAG(trie,LIB)
            inputs=[]
            handle=model.block2.ffn.circuit.register_forward_pre_hook(lambda module,args: inputs.append(args[0].detach().numpy().copy()))
            with torch.no_grad():model(d[0][:16])
            handle.remove();x=inputs[0];theta=model.block2.ffn.circuit.theta.detach().numpy();a=engine.angles(x,theta);u=rng.normal(size=(len(a),23))
            ref,g=trie.evaluate(a,u);q,h=dag.evaluate(a,u)
            error=max(float(np.max(abs(ref-q))),float(np.max(abs(g-h))));assert error<1e-12
            times={'trie':[],'dag':[]}
            for _ in range(41):
                keys=list(times);order.shuffle(keys)
                for k in keys:
                    _,t=timed(lambda: (trie if k=='trie' else dag).evaluate(a,u));times[k].append(t)
            med={k:statistics.median(v) for k,v in times.items()}
            def full(plan):
                engine.plan=plan;outs=[]
                with torch.no_grad():
                    for i in range(0,len(d[0]),32):outs.append(model(d[0][i:i+32]).numpy())
                return np.concatenate(outs)
            model_times={'trie':[],'dag':[]};maxerr=0.;diff=0
            for _ in range(5):
                keys=list(model_times);order.shuffle(keys);run={}
                for k in keys:
                    run[k],t=timed(lambda:full(trie if k=='trie' else dag));model_times[k].append(t)
                maxerr=max(maxerr,float(np.max(abs(run['trie']-run['dag']))))
                valid=d[2].numpy();diff=max(diff,int(np.count_nonzero(run['trie'].argmax(-1)[valid]!=run['dag'].argmax(-1)[valid])))
            assert maxerr<1e-5 and diff==0
            mm={k:statistics.median(v) for k,v in model_times.items()}
            row=dict(folder=panel['folder'],mode=mode,weights_sha256=arm['weight_sha256'],qubits=trie.n,
                trig_variables=2*trie.angle_count,trie_nodes=len(trie.nodes),dag_multiplications=len(dag.nodes),
                terms=len(trie.terms),vjp_batch=len(a),kernel_max_error=error,kernel_times=times,
                kernel_median_seconds=med,kernel_speedup=med['trie']/med['dag'],
                full_test_targets=int(d[2].sum()),full_logit_max_error=maxerr,full_argmax_differences=diff,
                full_model_times=model_times,full_model_speedup=mm['trie']/mm['dag'])
            rows.append(row);print(mode,panel['folder'],row['trie_nodes'],row['dag_multiplications'],row['kernel_speedup'],row['full_model_speedup'],maxerr,diff,flush=True)
    Path(args.out).write_text(json.dumps(dict(rows=rows,scope='same trained checkpoints, same phase geometry; exact exponent replay; kernel forward+angle VJP and whole-model inference'),indent=2)+'\n')

if __name__=='__main__':main()
