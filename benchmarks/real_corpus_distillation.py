"""Real WikiText byte-language-model teacher/student experiment.

Distillation is compared to ordinary training at matched student widths,
steps and bytes. Teacher execution cost is included in student step time.
"""
import argparse,json,math,statistics,time
import torch
from real_corpus_training import load_split,batches
from axiom_gtc.compressed_lm import CompressedLM
from standard_corpus import DATASET,REV
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=512);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    if not 32<=a.steps<=4096 or not 1<=a.threads<=8:raise ValueError('training budget')
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest')
    train,ts=load_split('train');val,vs=load_split('validation');seq=64
    rng=torch.Generator().manual_seed(2026);starts=torch.randint(0,len(train)-seq,(a.steps,8),generator=rng);ev=torch.randint(0,len(val)-seq,(128,),generator=rng)
    teacher=None
    for width,distill in ((64,False),(32,False),(32,True),(16,False),(16,True)):
        torch.manual_seed(2026);m=CompressedLM(256,64,width,2,width//4,width//2,seq);opt=torch.optim.AdamW(m.parameters(),lr=.003);lat=[]
        for ids in starts:
            x=batches(train,ids,seq);t=time.perf_counter_ns();z=m(x[:,:-1])
            hard=torch.nn.functional.cross_entropy(z.reshape(-1,256),x[:,1:].reshape(-1))
            if distill:
                with torch.no_grad():target=teacher(x[:,:-1])
                temperature=2.
                soft=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(z/temperature,dim=-1),torch.nn.functional.softmax(target/temperature,dim=-1),reduction='sum')/(x.shape[0]*seq)*temperature**2
                loss=.5*hard+.5*soft
            else:loss=hard
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();lat.append(time.perf_counter_ns()-t)
        m.eval();nll=0.;correct=total=0
        with torch.no_grad():
            for ids in ev.split(8):
                x=batches(val,ids,seq);z=m(x[:,:-1]);y=x[:,1:];total+=y.numel()
                correct+=int((z.argmax(-1)==y).sum());nll+=float(torch.nn.functional.cross_entropy(z.reshape(-1,256),y.reshape(-1),reduction='sum'))
        print(json.dumps(dict(kind='real_corpus_distillation',dataset=DATASET,revision=REV,train_sha256=ts,validation_sha256=vs,width=width,distilled=distill,parameters=sum(t.numel() for t in m.parameters()),steps=a.steps,train_tokens=a.steps*8*seq,validation_tokens=total,validation_accuracy=correct/total,validation_nll=nll/total,validation_perplexity=math.exp(nll/total),median_step_ns=statistics.median(lat[16:]),teacher_in_step_timing=distill)),flush=True)
        if width==64:teacher=m.requires_grad_(False)
if __name__=='__main__':main()
