"""Matched static GPT-NeoX ONNX Runtime FP32/dynamic INT8 vs native.

Explicit eager causal graph, independently checked against the original HF
model before export. Fixed-shape prefill and one cached decode position.
Separate cache ownership is reported; no peak process memory comparison.
"""
import argparse,json,statistics,tempfile,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class FixedNeoX(nn.Module):
    def __init__(self,m,length,past):
        super().__init__();self.m=m;self.length=length;self.past=past
        c=m.config;self.h=c.num_attention_heads;self.d=c.hidden_size//self.h;self.rot=int(self.d*c.rotary_pct)
        inv=1/(float(c.rotary_emb_base)**(torch.arange(0,self.rot,2,dtype=torch.float32)/self.rot))
        theta=torch.arange(past,past+length,dtype=torch.float32)[:,None]*inv[None,:]
        phase=torch.cat((theta,theta),dim=-1)
        self.register_buffer('cos',phase.cos()[None,None]);self.register_buffer('sin',phase.sin()[None,None])
        q=torch.arange(past,past+length)[:,None];k=torch.arange(past+length)[None,:]
        self.register_buffer('mask',k>q)
    def rope(self,x):
        a,b=x[...,:self.rot],x[...,self.rot:];half=self.rot//2
        return torch.cat((a*self.cos+torch.cat((-a[...,half:],a[...,:half]),dim=-1)*self.sin,b),dim=-1)
    def forward(self,ids,cache):
        x=self.m.gpt_neox.embed_in(ids);new=[]
        for i,b in enumerate(self.m.gpt_neox.layers):
            qkv=b.attention.query_key_value(b.input_layernorm(x)).reshape(1,self.length,self.h,3,self.d)
            q,k,v=[qkv[:,:,:,j,:].transpose(1,2) for j in range(3)]
            q,k=self.rope(q),self.rope(k);new.append(torch.stack((k[0],v[0])))
            if self.past:k=torch.cat((cache[i,0][None],k),dim=2);v=torch.cat((cache[i,1][None],v),dim=2)
            score=(q@k.transpose(-1,-2))*(self.d**-.5)
            p=score.masked_fill(self.mask,float('-inf')).softmax(-1)
            att=b.attention.dense((p@v).transpose(1,2).reshape(1,self.length,-1))
            if self.m.config.use_parallel_residual:x=x+att+b.mlp(b.post_attention_layernorm(x))
            else:x=x+att;x=x+b.mlp(b.post_attention_layernorm(x))
        return self.m.embed_out(self.m.gpt_neox.final_layer_norm(x)),torch.stack(new)
def main():
    import onnx,onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic,QuantType
    from transformers import AutoModelForCausalLM
    from axiom_gtc.native_neox import NativeNeoX
    from safetensors.torch import load_file
    p=argparse.ArgumentParser();p.add_argument('--path',required=True);p.add_argument('--library',required=True);a=p.parse_args()
    root=Path(a.path);src=json.loads((root/'source.json').read_text());torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    m=AutoModelForCausalLM.from_pretrained(src['path'],local_files_only=True,use_safetensors=True,trust_remote_code=False,torch_dtype=torch.float32).eval().requires_grad_(False)
    if src['parameters']>100000000:raise ValueError('ONNX export budget')
    engines={'native_mixed':NativeNeoX.from_bundle(m.config,root/'bundle',a.library,capacity=64,threads=2)}
    for name in ('native_residual','native_integer_prefill','native_blas'):
        op=NativeNeoX.from_bundle(m.config,root/'bundle',a.library,capacity=64,threads=2)
        if name=='native_blas':
            if not op.blas_available:op.close();continue
            op.enable_blas_prefill()
        op.enable_residual(.02,prefill=name=='native_integer_prefill')
        engines[name]=op
    native=engines['native_mixed']
    x=load_file(str(root/'fixture.safetensors'))['x0'];x=torch.cat((x,x,x,x),1)[:,:64].contiguous()
    empty=torch.empty(0)
    with torch.inference_mode(),tempfile.TemporaryDirectory() as tmp:
        _,cache=FixedNeoX(m,8,0)(x[:,:8],empty)
        for length,past in ((8,0),(64,0),(1,8)):
            model=FixedNeoX(m,length,past).eval();ids=x[:,past:past+length].contiguous();c=cache if past else empty
            ref=m(x[:,:past+length],use_cache=False).logits[:,-length:]
            z,_=model(ids,c);torch.testing.assert_close(z,ref,atol=.003,rtol=.0003)
            path=Path(tmp)/'model.onnx';qpath=Path(tmp)/'quant.onnx'
            torch.onnx.export(model,(ids,c),str(path),input_names=['ids','cache'],output_names=['logits','new_cache'],opset_version=17,dynamo=False,do_constant_folding=True)
            onnx.checker.check_model(str(path))
            quantize_dynamic(str(path),str(qpath),per_channel=True,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul'],extra_options={'MatMulConstBOnly':True})
            so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
            fp=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider']);q=ort.InferenceSession(str(qpath),sess_options=so,providers=['CPUExecutionProvider'])
            def feed(session):return {i.name:ids.numpy() if i.name=='ids' else c.numpy() for i in session.get_inputs()}
            f0,f1=feed(fp),feed(q)
            def native_prepare(name):
                op=engines[name];op.reset()
                if past:op.run(x[0,:past].contiguous().numpy(),last_only=True)
            routes={'torch_explicit':lambda:model(ids,c)[0],'onnx_fp32':lambda:fp.run(None,f0)[0],'onnx_dynamic_int8':lambda:q.run(None,f1)[0]}
            routes.update({name:(lambda op=op:op.run(ids[0].numpy())) for name,op in engines.items()})
            stats={};times={k:[] for k in routes}
            for k,fn in routes.items():
                if k in engines:native_prepare(k)
                y=torch.as_tensor(fn()).reshape_as(ref);diff=y-ref
                if k=='onnx_fp32':torch.testing.assert_close(y,ref,atol=.004,rtol=.0004)
                if not torch.isfinite(y).all():raise RuntimeError('nonfinite baseline')
                stats[k]=dict(max_abs=float(diff.abs().max()),mse=float(diff.square().mean()),top1_agreement=float((y.argmax(-1)==ref.argmax(-1)).float().mean()))
                for _ in range(3):
                    if k in engines:native_prepare(k)
                    fn()
            keys=list(routes)
            for i in range(15):
                for k in keys[i%len(keys):]+keys[:i%len(keys)]:
                    if k in engines:native_prepare(k)
                    t=time.perf_counter_ns();routes[k]();times[k].append(time.perf_counter_ns()-t)
            print(json.dumps(dict(kind='onnx_native_model',model=src['model'],revision=src['revision'],length=length,past=past,threads=2,native_threads=native.threads,median_ns={k:statistics.median(v) for k,v in times.items()},errors=stats,onnx_bytes=path.stat().st_size,onnx_int8_bytes=qpath.stat().st_size,native_logical_bytes={name:op.weight_bytes for name,op in engines.items()},native_execution_stats={name:op.residual_stats() for name,op in engines.items()},cache_policy='external ONNX cache input/new cache output; native persistent cache; setup excluded',torch=torch.__version__,onnxruntime=ort.__version__)),flush=True)
            del fp,q
    for op in engines.values():op.close()
if __name__=='__main__':main()
