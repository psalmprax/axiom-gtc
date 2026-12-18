"""Adaptive rank reduction in a real language model, with untouched test split."""
import argparse,copy,json,math,statistics,time
import torch
from axiom_gtc.compressed_lm import CompressedLM
from axiom_gtc.latent_transformer import LowRankLinear
from real_corpus_training import load_split,batches
from standard_corpus import DATASET,REV
def compress_factor(m,rank):
    # Work on the small factor core, never reconstruct a dense weight matrix.
    a,r=torch.linalg.qr(m.up.weight.detach(),mode='reduced');b,s=torch.linalg.qr(m.down.weight.detach().T,mode='reduced')
    u,z,v=torch.linalg.svd(r@s.T,full_matrices=False)
    p=LowRankLinear(m.down.in_features,m.up.out_features,rank,bias=m.up.bias is not None).to(m.up.weight)
    with torch.no_grad():
        p.up.weight.copy_((a@u[:,:rank])*z[:rank].sqrt())
        p.down.weight.copy_(z[:rank,None].sqrt()*(v[:rank]@b.T))
        if m.up.bias is not None:p.up.bias.copy_(m.up.bias)
    return p
def metrics(m,data,starts,seq):
    total=0;nll=0.;correct=0
    m.eval()
    with torch.no_grad():
        for ids in starts.split(8):
            x=batches(data,ids,seq);z=m(x[:,:-1]);y=x[:,1:];total+=y.numel()
            nll+=float(torch.nn.functional.cross_entropy(z.reshape(-1,256),y.reshape(-1),reduction='sum'));correct+=int((z.argmax(-1)==y).sum())
    return dict(nll=nll/total,accuracy=correct/total,targets=total)
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=1024);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    if not 128<=a.steps<=4096 or not 1<=a.threads<=8:raise ValueError('training budget')
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest')
    tr,ts=load_split('train');va,vs=load_split('validation');te,es=load_split('test');seq=64
    rng=torch.Generator().manual_seed(2026);starts=torch.randint(0,len(tr)-seq,(a.steps,8),generator=rng)
    # Non-overlapping validation windows; reserve test for final evidence.
    ev=torch.randperm((len(va)-1)//seq,generator=rng)[:128]*seq
    tv=torch.randperm((len(te)-1)//seq,generator=rng)[:256]*seq
    torch.manual_seed(2026);m=CompressedLM(256,64,64,2,16,32,seq)
    def train(m,steps):
        opt=torch.optim.AdamW(m.parameters(),lr=.003);lat=[];m.train()
        for ids in steps:
            x=batches(tr,ids,seq);t=time.perf_counter_ns()
            z=m(x[:,:-1]);loss=torch.nn.functional.cross_entropy(z.reshape(-1,256),x[:,1:].reshape(-1));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();lat.append(time.perf_counter_ns()-t)
        return statistics.median(lat[16:]),sum(lat)
    cut=a.steps//2;first,first_total=train(m,starts[:cut]);base=[metrics(m,va,e,seq) for e in ev.split(64)]
    selected=None;records=[];t=time.perf_counter_ns()
    for rank in (8,16,24):
        cand=copy.deepcopy(m)
        for b in cand.blocks:b.up=compress_factor(b.up,rank);b.down=compress_factor(b.down,rank)
        rs=[metrics(cand,va,e,seq) for e in ev.split(64)]
        delta=[r['nll']-b['nll'] for r,b in zip(rs,base)]
        ok=max(delta)<=.05;records.append(dict(rank=rank,validation_delta=delta,admitted=ok))
        if ok:selected=cand;break
    search=time.perf_counter_ns()-t
    for name,obj in (('fixed',m),('adaptive',selected if selected is not None else copy.deepcopy(m))):
        ns,total=train(obj,starts[cut:]);result=metrics(obj,te,tv,seq)
        print(json.dumps(dict(kind='adaptive_real_training',route=name,dataset=DATASET,revision=REV,train_sha256=ts,validation_sha256=vs,test_sha256=es,parameters=sum(p.numel() for p in obj.parameters()),rank=obj.blocks[0].up.down.out_features,training_tokens=a.steps*8*seq,pretrain_median_ns=first,second_half_median_ns=ns,training_ns=first_total+total,search_ns=search if name=='adaptive' else 0,test=result,rank_candidates=records,optimizer_reset_both_arms=True)),flush=True)
if __name__=='__main__':main()
