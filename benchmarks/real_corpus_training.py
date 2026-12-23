"""Deterministic byte-level language modelling on pinned WikiText-2.

Training and validation splits are disjoint. Width changes capacity, so
compare learning curves, not only speed. Report actual split digests.
"""
import argparse,hashlib,json,math,statistics,time
from pathlib import Path
import numpy as np
import torch
from axiom_gtc.compressed_lm import CompressedLM
from standard_corpus import DATASET,REV
def load_split(split):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    path=Path(hf_hub_download(DATASET,f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet',repo_type='dataset',revision=REV))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
    return torch.from_numpy(np.frombuffer(text.encode('utf8'),dtype=np.uint8).copy()).long(),sha
def batches(data,starts,seq):
    return data[starts[:,None]+torch.arange(seq+1)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=512);p.add_argument('--threads',type=int,default=2);p.add_argument('--sequence',type=int,default=64);a=p.parse_args()
    if not 32<=a.steps<=4096 or not 1<=a.threads<=8 or not 16<=a.sequence<=128:raise ValueError('training budget')
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest')
    train,train_sha=load_split('train');val,val_sha=load_split('validation')
    rng=torch.Generator().manual_seed(2026)
    starts=torch.randint(0,len(train)-a.sequence,(a.steps,8),generator=rng)
    evalstarts=torch.randint(0,len(val)-a.sequence,(128,),generator=rng)
    for width in (64,32,16):
        torch.manual_seed(2026);m=CompressedLM(256,64,width,2,width//4,width//2,a.sequence);opt=torch.optim.AdamW(m.parameters(),lr=.003);lat=[];loss=0.
        for ids in starts:
            x=batches(train,ids,a.sequence);t=time.perf_counter_ns()
            z=m(x[:,:-1]);l=torch.nn.functional.cross_entropy(z.reshape(-1,256),x[:,1:].reshape(-1));opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            lat.append(time.perf_counter_ns()-t);loss=float(l.detach())
        m.eval();nll=0.;correct=total=0
        with torch.no_grad():
            for ids in evalstarts.split(8):
                x=batches(val,ids,a.sequence);z=m(x[:,:-1]);target=x[:,1:];total+=target.numel();correct+=int((z.argmax(-1)==target).sum());nll+=float(torch.nn.functional.cross_entropy(z.reshape(-1,256),target.reshape(-1),reduction='sum'))
        print(json.dumps(dict(dataset=DATASET,revision=REV,train_sha256=train_sha,validation_sha256=val_sha,tokenization='utf8_bytes',width=width,parameters=sum(t.numel() for t in m.parameters()),training_steps=a.steps,train_tokens=a.steps*8*a.sequence,validation_sampled_tokens=total,validation_accuracy=correct/total,validation_nll=nll/total,validation_perplexity=math.exp(nll/total),final_training_loss=loss,median_step_ns=statistics.median(lat[16:]),threads=a.threads)),flush=True)
if __name__=='__main__':main()
