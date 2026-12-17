"""Synthetic sequence next-token training in factored versus dense-materialized math."""
import copy,json,statistics,time
import torch
from torch import nn
from torch.nn import functional as F
from axiom_gtc.latent_transformer import LatentBlock

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(32,64);self.block=LatentBlock(64,8,16);self.head=nn.Linear(64,32);self.dense=False
    def forward(self,t):
        x=self.embedding(t);b=self.block
        if not self.dense:return self.head(b(x))
        def linear(l,v):return F.linear(v,l.up.weight@l.down.weight,l.up.bias)
        x=x+b.attention.dense_oracle(b.norm1(x))
        x=x+linear(b.down,F.gelu(linear(b.up,b.norm2(x))))
        return self.head(x)

def main():
    torch.set_num_threads(1);torch.manual_seed(65)
    m=TinyLM();models={'latent':copy.deepcopy(m),'dense_factor_oracle':copy.deepcopy(m)};models['dense_factor_oracle'].dense=True
    # Controlled next-token task: add a fixed per-sequence stride modulo 32.
    def sample(n):
        start=torch.randint(0,32,(n,1));stride=torch.randint(1,5,(n,1))
        return (start+stride*torch.arange(17))%32
    train=sample(2048);ev=sample(256);records={}
    torch.testing.assert_close(models['latent'](ev[:8,:-1]),models['dense_factor_oracle'](ev[:8,:-1]),atol=2e-6,rtol=2e-5)
    for name,model in models.items():
        opt=torch.optim.AdamW(model.parameters(),lr=.003);ts=[]
        for i in range(64):
            batch=train[i*32:(i+1)*32];x,y=batch[:,:-1],batch[:,1:]
            t=time.perf_counter_ns();opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x).reshape(-1,32),y.reshape(-1));loss.backward();opt.step()
            if i>=4:ts.append(time.perf_counter_ns()-t)
        with torch.no_grad():
            z=model(ev[:,:-1]);y=ev[:,1:];loss=F.cross_entropy(z.reshape(-1,32),y.reshape(-1))
            records[name]=dict(parameters=sum(p.numel() for p in model.parameters()),median_step_ns=statistics.median(ts),heldout_nll=float(loss),heldout_accuracy=float((z.argmax(-1)==y).float().mean()))
    print(json.dumps(dict(kind='latent_sequence_training',steps=64,heldout_sequences=256,same_parameterization=True,synthetic=True,records=records)),flush=True)
if __name__=='__main__':main()
