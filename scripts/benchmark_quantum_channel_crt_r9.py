"""Actual trained 30-dimensional model replay under arithmetic CRT FFT."""
import argparse,json,random,statistics,time
from pathlib import Path
import numpy as np
import torch
from axiom_gtc.quantum_channel_language import QuantumChannelLM
from benchmark_quantum_channel_language_r9 import arrays,data,evaluate
from benchmark_r4_hybrid_lifetime import sha

def main():
    a=argparse.ArgumentParser();a.add_argument('--weights',required=True,type=Path);a.add_argument('--out',required=True,type=Path);v=a.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts,bounds=data();x,y,mask=arrays(parts[2]);rows=[]
    for seed in (942101,942102):
        path=v.weights/f'q30-{seed}.npz'
        with np.load(path) as a:w={k:torch.from_numpy(a[k].copy()) for k in a.files}
        models={k:QuantumChannelLM(d=30,fourier=k) for k in ('native','crt')}
        for model in models.values():model.load_state_dict(w);model.eval()
        times={k:[] for k in models};err=0.;different=0
        with torch.no_grad():
            for _ in range(3):
                keys=list(models);random.Random(seed+_).shuffle(keys);outs={}
                for k in keys:
                    start=time.perf_counter();outs[k]=torch.cat([models[k](x[i:i+16]) for i in range(0,len(x),16)])
                    times[k].append(time.perf_counter()-start)
                err=max(err,float((outs['native']-outs['crt']).abs().max()))
                different=max(different,int(((outs['native'].argmax(-1)!=outs['crt'].argmax(-1))&mask).sum()))
            p,rho=models['native'](x[:4],True)
            trace=rho.diagonal(dim1=-2,dim2=-1).sum(-1)
            purity=torch.einsum('bij,bji->b',rho,rho).real
            min_eigen=float(torch.linalg.eigvalsh(rho).min())
        med={k:statistics.median(v) for k,v in times.items()}
        scores={k:evaluate(model,(x,y,mask)) for k,model in models.items()}
        rows.append(dict(seed=seed,weights_sha256=sha(path),targets=int(mask.sum()),max_probability_error=err,
            argmax_differences=different,scores=scores,median_s=med,crt_speedup=med['native']/med['crt'],
            actual_memory_trace_error=float((trace-1).abs().max()),actual_memory_min_eigenvalue=min_eigen,
            actual_memory_purity=purity.tolist(),timings=times))
        print(rows[-1],flush=True)
    v.out.write_text(json.dumps(dict(scope="paired trained 30-dimensional character model, same weights, exact CRT transform; FP32 numerical replay",rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
